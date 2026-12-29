use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::ops::Range;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::assoc::{
    compute_app_unigram_boost, compute_dynamic_bigram_boost, compute_dynamic_trigram_boost,
    compute_dynamic_unigram_boost, is_cache_stopword, is_punctuation_only, static_bigrams_for,
    UserMemory,
};
use crate::t9::{
    char_to_t9_digit, matching_syllables_for_prefix_with_pins, pinyin_to_t9_digits,
};

const EMBEDDED_DICT: &str = include_str!("../data/pinyin_dict.tsv");
const BINARY_MAGIC: &[u8; 4] = b"RDIC";
const BINARY_VERSION: u32 = 2;
const HEADER_SIZE: usize = 52;
const DICT_LOG10_OFFSET: f64 = 12.5;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct FlatEntry {
    word_off: u32,
    py_off: u32,
    word_len: u16,
    py_len: u16,
    freq: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct KeySlice {
    key_off: u32,
    key_len: u32,
    post_start: u32,
    post_len: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct WordFreqKey {
    word_off: u32,
    word_len: u32,
    max_freq: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub text: String,
    pub pinyin: String,
    /// Number of raw bytes/chars to consume from the front of the composing `digits` buffer.
    pub consumed_digits: usize,
    pub score: u32,
}

#[derive(Debug, Clone)]
pub struct LookupResult {
    pub candidates: Vec<Candidate>,
    pub syllables: Vec<String>,
}

#[derive(Debug, Clone)]
struct UserPhrase {
    word: String,
    pinyin: String,
    t9_digits: String,
    jianpin_t9: String,
    count: u32,
    last_tick: u64,
}

#[derive(Debug, Clone)]
struct UserShortcut {
    code: String,
    t9_digits: String,
    text: String,
}

pub struct ImeDict {
    buf: Arc<Vec<u8>>,
    str_pool_r: Range<usize>,
    key_pool_r: Range<usize>,
    entries_r: Range<usize>,
    t9_keys_r: Range<usize>,
    t9_postings_r: Range<usize>,
    jp_keys_r: Range<usize>,
    jp_postings_r: Range<usize>,
    py_keys_r: Range<usize>,
    py_postings_r: Range<usize>,
    word_keys_r: Range<usize>,
    bigram_offsets_r: Range<usize>,
    bigram_next_r: Range<usize>,
    bigram_log10_q_r: Range<usize>,
    tri_ctx_r: Range<usize>,
    tri_next_r: Range<usize>,
    tri_q_r: Range<usize>,
    tri_ctx_count: usize,
    is_log_prob_scale: bool,
    user_tick: u64,
    smart_memory_enabled: bool,
    user_unigrams: HashMap<String, (u32, u64)>,
    user_bigrams: HashMap<String, (u32, u64)>,
    user_trigrams: HashMap<String, (u32, u64)>,
    user_app_unigrams: HashMap<String, HashMap<String, (u32, u64)>>,
    active_app: Option<String>,
    session_cache: VecDeque<String>,
    suppressed_word: Option<(String, u64)>,
    user_phrases: Vec<UserPhrase>,
    user_shortcuts: Vec<UserShortcut>,
    fuzzy_pinyin: bool,
    domain_packs: HashMap<String, Vec<(String, String, u32)>>,
    domain_t9_index: HashMap<String, Vec<(String, String, u32)>>,
}

static SHARED_BIN_BUFS: OnceLock<Mutex<Vec<Weak<Vec<u8>>>>> = OnceLock::new();

fn intern_binary_buf(data: &[u8]) -> (Arc<Vec<u8>>, usize) {
    let entries_off = HEADER_SIZE
        + u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize
        + u32::from_le_bytes(data[16..20].try_into().unwrap()) as usize;
    let shift = (4 - (entries_off % 4)) % 4;
    let slot = SHARED_BIN_BUFS.get_or_init(|| Mutex::new(Vec::new()));
    let mut list = slot.lock().unwrap_or_else(|e| e.into_inner());
    list.retain(|w| w.strong_count() > 0);
    for w in list.iter() {
        if let Some(arc) = w.upgrade() {
            if arc.len() == data.len() + shift && arc[shift..] == *data {
                return (arc, shift);
            }
        }
    }
    let mut buf = vec![0u8; shift + data.len()];
    buf[shift..].copy_from_slice(data);
    let arc = Arc::new(buf);
    list.push(Arc::downgrade(&arc));
    (arc, shift)
}

#[inline]
fn view_le<'a, T>(buf: &'a [u8], r: &Range<usize>) -> &'a [T] {
    let (pre, body, post) = unsafe { buf[r.clone()].align_to::<T>() };
    debug_assert!(pre.is_empty() && post.is_empty());
    body
}

impl ImeDict {
    #[inline] fn str_pool(&self) -> &[u8] { &self.buf[self.str_pool_r.clone()] }
    #[inline] fn key_pool(&self) -> &[u8] { &self.buf[self.key_pool_r.clone()] }
    #[inline] fn entries(&self) -> &[FlatEntry] { view_le(&self.buf, &self.entries_r) }
    #[inline] fn t9_keys(&self) -> &[KeySlice] { view_le(&self.buf, &self.t9_keys_r) }
    #[inline] fn t9_postings(&self) -> &[u32] { view_le(&self.buf, &self.t9_postings_r) }
    #[inline] fn jp_keys(&self) -> &[KeySlice] { view_le(&self.buf, &self.jp_keys_r) }
    #[inline] fn jp_postings(&self) -> &[u32] { view_le(&self.buf, &self.jp_postings_r) }
    #[inline] fn py_keys(&self) -> &[KeySlice] { view_le(&self.buf, &self.py_keys_r) }
    #[inline] fn py_postings(&self) -> &[u32] { view_le(&self.buf, &self.py_postings_r) }
    #[inline] fn word_keys(&self) -> &[WordFreqKey] { view_le(&self.buf, &self.word_keys_r) }
    #[inline] fn bigram_offsets(&self) -> &[u32] { view_le(&self.buf, &self.bigram_offsets_r) }
    #[inline] fn bigram_next(&self) -> &[u32] { view_le(&self.buf, &self.bigram_next_r) }
    #[inline] fn bigram_log10_q(&self) -> &[i16] { view_le(&self.buf, &self.bigram_log10_q_r) }
    pub fn new_embedded() -> Self {
        Self::from_tsv(EMBEDDED_DICT)
    }

    pub fn entry_count(&self) -> usize {
        self.entries().len()
    }

    pub fn set_fuzzy_pinyin(&mut self, enabled: bool) {
        self.fuzzy_pinyin = enabled;
    }

    pub fn is_fuzzy_pinyin(&self) -> bool {
        self.fuzzy_pinyin
    }

    pub fn set_domain_dict(&mut self, pack_id: &str, tsv: &str) {
        let id = pack_id.trim();
        if id.is_empty() {
            return;
        }
        if tsv.trim().is_empty() {
            self.domain_packs.remove(id);
        } else {
            let mut entries: Vec<(String, String, u32)> = Vec::new();
            for raw in tsv.lines() {
                let line = raw.trim();
                if line.is_empty() || line.starts_with('#') {
                    continue;
                }
                let mut cols = line.split('\t');
                let Some(word) = cols.next().map(str::trim).filter(|w| !w.is_empty()) else {
                    continue;
                };
                let Some(py_raw) = cols.next().map(str::trim).filter(|p| !p.is_empty()) else {
                    continue;
                };
                let py = py_raw
                    .to_ascii_lowercase()
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ");
                if py.is_empty() || pinyin_to_t9_digits(&py).is_empty() {
                    continue;
                }
                let raw_freq = cols
                    .next()
                    .and_then(|s| s.trim().parse::<u32>().ok())
                    .unwrap_or(50_000);
                // Strictly clamp below main dictionary core priority.
                let freq = raw_freq.clamp(45_000, 61_000);
                entries.push((word.to_string(), py, freq));
            }
            if entries.is_empty() {
                self.domain_packs.remove(id);
            } else {
                self.domain_packs.insert(id.to_string(), entries);
            }
        }
        self.rebuild_domain_index();
    }

    pub fn clear_domain_dicts(&mut self) {
        self.domain_packs.clear();
        self.domain_t9_index.clear();
    }

    fn rebuild_domain_index(&mut self) {
        self.domain_t9_index.clear();
        if self.domain_packs.is_empty() {
            return;
        }
        for entries in self.domain_packs.values() {
            for (word, py, freq) in entries {
                let key = pinyin_to_t9_digits(py);
                if !key.is_empty() {
                    self.domain_t9_index
                        .entry(key)
                        .or_default()
                        .push((word.clone(), py.clone(), *freq));
                }
            }
        }
        for bucket in self.domain_t9_index.values_mut() {
            bucket.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        }
    }

    #[inline]
    fn entry_word(&self, idx: usize) -> &str {
        let e = &self.entries()[idx];
        let s = e.word_off as usize;
        let end = s + (e.word_len as usize);
        std::str::from_utf8(&self.str_pool()[s..end]).unwrap_or("")
    }

    #[inline]
    fn entry_pinyin(&self, idx: usize) -> &str {
        let e = &self.entries()[idx];
        let s = e.py_off as usize;
        let end = s + (e.py_len as usize);
        std::str::from_utf8(&self.str_pool()[s..end]).unwrap_or("")
    }

    #[inline]
    fn key_bytes(&self, k: &KeySlice) -> &[u8] {
        let s = k.key_off as usize;
        let e = s + (k.key_len as usize);
        &self.key_pool()[s..e]
    }

    #[inline]
    fn word_key_bytes(&self, wk: &WordFreqKey) -> &[u8] {
        let s = wk.word_off as usize;
        let e = s + (wk.word_len as usize);
        &self.str_pool()[s..e]
    }

    pub fn from_binary(data: &[u8]) -> Result<Self, String> {
        if data.len() < HEADER_SIZE {
            return Err("RDIC: buffer smaller than header".into());
        }
        if &data[0..4] != BINARY_MAGIC {
            return Err("RDIC: invalid magic header".into());
        }
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes(data[off..off + 4].try_into().unwrap())
        };

        let version = read_u32(4);
        if version != BINARY_VERSION {
            return Err(format!("RDIC: unsupported version {version}"));
        }

        let num_entries = read_u32(8) as usize;
        let str_pool_len = read_u32(12) as usize;
        let key_pool_len = read_u32(16) as usize;
        let num_t9_keys = read_u32(20) as usize;
        let num_t9_posts = read_u32(24) as usize;
        let num_jp_keys = read_u32(28) as usize;
        let num_jp_posts = read_u32(32) as usize;
        let num_py_keys = read_u32(36) as usize;
        let num_py_posts = read_u32(40) as usize;
        let num_word_keys = read_u32(44) as usize;
        let num_bigrams = read_u32(48) as usize;

        let expected_size = HEADER_SIZE
            .checked_add(str_pool_len)
            .and_then(|v| v.checked_add(key_pool_len))
            .and_then(|v| v.checked_add(num_entries.checked_mul(16)?))
            .and_then(|v| v.checked_add(num_t9_keys.checked_mul(16)?))
            .and_then(|v| v.checked_add(num_t9_posts.checked_mul(4)?))
            .and_then(|v| v.checked_add(num_jp_keys.checked_mul(16)?))
            .and_then(|v| v.checked_add(num_jp_posts.checked_mul(4)?))
            .and_then(|v| v.checked_add(num_py_keys.checked_mul(16)?))
            .and_then(|v| v.checked_add(num_py_posts.checked_mul(4)?))
            .and_then(|v| v.checked_add(num_word_keys.checked_mul(12)?))
            .and_then(|v| v.checked_add((num_word_keys + 1).checked_mul(4)?))
            .and_then(|v| v.checked_add(num_bigrams.checked_mul(4)?))
            .and_then(|v| v.checked_add(num_bigrams.checked_mul(2)?))
            .ok_or_else(|| "RDIC: size overflow".to_string())?;

        if data.len() < expected_size {
            return Err(format!(
                "RDIC: truncated file ({} < expected {})",
                data.len(),
                expected_size
            ));
        }

        let read_u16 = |off: usize| -> u16 {
            u16::from_le_bytes(data[off..off + 2].try_into().unwrap())
        };
        let mut cursor = HEADER_SIZE;
        cursor += str_pool_len;
        cursor += key_pool_len;

        for _ in 0..num_entries {
            let word_off = read_u32(cursor) as usize;
            let py_off = read_u32(cursor + 4) as usize;
            let wlen = read_u16(cursor + 8) as usize;
            let plen = read_u16(cursor + 10) as usize;
            if word_off + wlen > str_pool_len || py_off + plen > str_pool_len {
                return Err("RDIC: entry string offset out of bounds".into());
            }
            cursor += 16;
        }

        let validate_key_table = |cur: &mut usize, n_keys: usize, max_post: usize| -> Result<(), String> {
            for _ in 0..n_keys {
                let key_off = read_u32(*cur) as usize;
                let key_len = read_u32(*cur + 4) as usize;
                let post_start = read_u32(*cur + 8) as usize;
                let post_len = read_u32(*cur + 12) as usize;
                if key_off + key_len > key_pool_len || post_start + post_len > max_post {
                    return Err("RDIC: key slice out of bounds".into());
                }
                *cur += 16;
            }
            Ok(())
        };
        let validate_postings = |cur: &mut usize, n_posts: usize| -> Result<(), String> {
            for _ in 0..n_posts {
                let id = read_u32(*cur) as usize;
                if id >= num_entries {
                    return Err("RDIC: posting entry id out of bounds".into());
                }
                *cur += 4;
            }
            Ok(())
        };

        validate_key_table(&mut cursor, num_t9_keys, num_t9_posts)?;
        validate_postings(&mut cursor, num_t9_posts)?;
        validate_key_table(&mut cursor, num_jp_keys, num_jp_posts)?;
        validate_postings(&mut cursor, num_jp_posts)?;
        validate_key_table(&mut cursor, num_py_keys, num_py_posts)?;
        validate_postings(&mut cursor, num_py_posts)?;

        for _ in 0..num_word_keys {
            let word_off = read_u32(cursor) as usize;
            let word_len = read_u32(cursor + 4) as usize;
            if word_off + word_len > str_pool_len {
                return Err("RDIC: word key out of bounds".into());
            }
            cursor += 12;
        }

        for _ in 0..=num_word_keys {
            let off = read_u32(cursor) as usize;
            if off > num_bigrams {
                return Err("RDIC: bigram offset out of bounds".into());
            }
            cursor += 4;
        }
        for _ in 0..num_bigrams {
            let nxt = read_u32(cursor) as usize;
            if nxt >= num_word_keys {
                return Err("RDIC: bigram next word id out of bounds".into());
            }
            cursor += 4;
        }

        let (buf, shift) = intern_binary_buf(data);
        let mut c = shift + HEADER_SIZE;
        let mut take = |len: usize| -> Range<usize> {
            let r = c..c + len;
            c += len;
            r
        };
        let str_pool_r = take(str_pool_len);
        let key_pool_r = take(key_pool_len);
        let entries_r = take(num_entries * 16);
        let t9_keys_r = take(num_t9_keys * 16);
        let t9_postings_r = take(num_t9_posts * 4);
        let jp_keys_r = take(num_jp_keys * 16);
        let jp_postings_r = take(num_jp_posts * 4);
        let py_keys_r = take(num_py_keys * 16);
        let py_postings_r = take(num_py_posts * 4);
        let word_keys_r = take(num_word_keys * 12);
        let bigram_offsets_r = take((num_word_keys + 1) * 4);
        let bigram_next_r = take(num_bigrams * 4);
        let bigram_log10_q_r = take(num_bigrams * 2);
        let v2_end = bigram_log10_q_r.end;
        let mut tri_ctx_r = 0..0;
        let mut tri_next_r = 0..0;
        let mut tri_q_r = 0..0;
        let mut tri_ctx_count = 0usize;
        if v2_end + 12 <= buf.len() && &buf[v2_end..v2_end + 4] == b"TRI3" {
            let nctx = u32::from_le_bytes(buf[v2_end + 4..v2_end + 8].try_into().unwrap()) as usize;
            let ntri = u32::from_le_bytes(buf[v2_end + 8..v2_end + 12].try_into().unwrap()) as usize;
            let ctx_start = v2_end + 12;
            let ctx_end = ctx_start.checked_add(nctx.saturating_mul(16));
            let nxt_end = ctx_end.and_then(|v| v.checked_add(ntri.saturating_mul(4)));
            let q_end = nxt_end.and_then(|v| v.checked_add(ntri.saturating_mul(2)));
            if let (Some(cs), Some(ns), Some(qe)) = (ctx_end, nxt_end, q_end) {
                if qe <= buf.len() {
                    tri_ctx_r = ctx_start..cs;
                    tri_next_r = cs..ns;
                    tri_q_r = ns..qe;
                    tri_ctx_count = nctx;
                }
            }
        }

        Ok(Self {
            buf,
            str_pool_r,
            key_pool_r,
            entries_r,
            t9_keys_r,
            t9_postings_r,
            jp_keys_r,
            jp_postings_r,
            py_keys_r,
            py_postings_r,
            word_keys_r,
            bigram_offsets_r,
            bigram_next_r,
            bigram_log10_q_r,
            tri_ctx_r,
            tri_next_r,
            tri_q_r,
            tri_ctx_count,
            is_log_prob_scale: true,
            user_tick: 0,
            smart_memory_enabled: false,
            user_unigrams: HashMap::new(),
            user_bigrams: HashMap::new(),
            user_trigrams: HashMap::new(),
            user_app_unigrams: HashMap::new(),
            active_app: None,
            session_cache: VecDeque::new(),
            suppressed_word: None,
            user_phrases: Vec::new(),
            user_shortcuts: Vec::new(),
            fuzzy_pinyin: false,
            domain_packs: HashMap::new(),
            domain_t9_index: HashMap::new(),
        })
    }

    pub fn from_tsv(tsv: &str) -> Self {
        let mut dedup: HashMap<(String, String), u32> = HashMap::new();
        for raw_line in tsv.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let mut cols = line.split('\t');
            let word = match cols.next() {
                Some(w) if !w.trim().is_empty() => w.trim().to_string(),
                _ => continue,
            };
            let pinyin_raw = match cols.next() {
                Some(p) if !p.trim().is_empty() => p.trim().to_lowercase(),
                _ => continue,
            };
            let freq: u32 = cols
                .next()
                .and_then(|f| f.trim().parse::<u32>().ok())
                .unwrap_or(100);

            let normalized_pinyin: String = pinyin_raw
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if normalized_pinyin.is_empty() || pinyin_to_t9_digits(&normalized_pinyin).is_empty() {
                continue;
            }

            let key = (word, normalized_pinyin);
            let prev = dedup.entry(key).or_insert(0);
            if freq > *prev {
                *prev = freq;
            }
        }

        let mut raw_entries: Vec<(String, String, u32)> = dedup
            .into_iter()
            .filter_map(|((w, py), f)| {
                if w.len() <= u16::MAX as usize && py.len() <= u16::MAX as usize {
                    Some((w, py, f))
                } else {
                    None
                }
            })
            .collect();

        raw_entries.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then_with(|| a.0.chars().count().cmp(&b.0.chars().count()))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });

        let mut str_pool: Vec<u8> = Vec::new();
        let mut str_intern: HashMap<String, (u32, u16)> = HashMap::new();
        let mut intern_str = |s: &str| -> (u32, u16) {
            if let Some(&pair) = str_intern.get(s) {
                return pair;
            }
            let off = str_pool.len() as u32;
            let bytes = s.as_bytes();
            str_pool.extend_from_slice(bytes);
            let pair = (off, bytes.len() as u16);
            str_intern.insert(s.to_string(), pair);
            pair
        };

        let mut entries = Vec::with_capacity(raw_entries.len());
        let mut by_t9: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut by_jp: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut by_py: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut word_max: HashMap<String, u32> = HashMap::new();

        for (idx, (word, py, freq)) in raw_entries.iter().enumerate() {
            let (word_off, word_len) = intern_str(word);
            let (py_off, py_len) = intern_str(py);
            entries.push(FlatEntry {
                word_off,
                py_off,
                word_len,
                py_len,
                freq: *freq,
            });

            let mut t9_key = String::new();
            let mut jp_key = String::new();
            let mut syl_cnt = 0usize;
            for syl in py.split(' ') {
                let d = pinyin_to_t9_digits(syl);
                if let Some(first) = d.chars().next() {
                    jp_key.push(first);
                }
                t9_key.push_str(&d);
                syl_cnt += 1;
            }
            let id = idx as u32;
            by_t9.entry(t9_key).or_default().push(id);
            if syl_cnt >= 2 && !jp_key.is_empty() {
                by_jp.entry(jp_key).or_default().push(id);
            }
            by_py.entry(py.clone()).or_default().push(id);
            word_max
                .entry(word.clone())
                .and_modify(|f| {
                    if *freq > *f {
                        *f = *freq;
                    }
                })
                .or_insert(*freq);
        }

        let mut key_pool: Vec<u8> = Vec::new();
        let mut key_intern: HashMap<Vec<u8>, (u32, u32)> = HashMap::new();
        let mut intern_key = |kb: &[u8]| -> (u32, u32) {
            if let Some(&pair) = key_intern.get(kb) {
                return pair;
            }
            let off = key_pool.len() as u32;
            key_pool.extend_from_slice(kb);
            let pair = (off, kb.len() as u32);
            key_intern.insert(kb.to_vec(), pair);
            pair
        };

        let mut pack_index = |map: BTreeMap<String, Vec<u32>>| -> (Vec<KeySlice>, Vec<u32>) {
            let mut keys = Vec::with_capacity(map.len());
            let mut posts = Vec::new();
            for (k, ids) in map {
                let (key_off, key_len) = intern_key(k.as_bytes());
                let post_start = posts.len() as u32;
                let post_len = ids.len() as u32;
                posts.extend(ids);
                keys.push(KeySlice {
                    key_off,
                    key_len,
                    post_start,
                    post_len,
                });
            }
            (keys, posts)
        };

        let (t9_keys, t9_postings) = pack_index(by_t9);
        let (jp_keys, jp_postings) = pack_index(by_jp);
        let (py_keys, py_postings) = pack_index(by_py);

        let mut sorted_words: Vec<(String, u32)> = word_max.into_iter().collect();
        sorted_words.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        let mut word_keys = Vec::with_capacity(sorted_words.len());
        for (w, mf) in sorted_words {
            let (word_off, word_len) = intern_str(&w);
            word_keys.push(WordFreqKey {
                word_off,
                word_len: word_len as u32,
                max_freq: mf,
            });
        }

        let mut buf: Vec<u8> = Vec::new();
        let align4 = |b: &mut Vec<u8>| { while b.len() % 4 != 0 { b.push(0); } };
        let str_pool_r = { align4(&mut buf); let s = buf.len(); buf.extend_from_slice(&str_pool); s..buf.len() };
        let key_pool_r = { align4(&mut buf); let s = buf.len(); buf.extend_from_slice(&key_pool); s..buf.len() };
        let entries_r = {
            align4(&mut buf);
            let s = buf.len();
            for e in &entries {
                buf.extend_from_slice(&e.word_off.to_le_bytes());
                buf.extend_from_slice(&e.py_off.to_le_bytes());
                buf.extend_from_slice(&e.word_len.to_le_bytes());
                buf.extend_from_slice(&e.py_len.to_le_bytes());
                buf.extend_from_slice(&e.freq.to_le_bytes());
            }
            s..buf.len()
        };
        let pack_keys = |b: &mut Vec<u8>, v: &[KeySlice]| -> Range<usize> {
            align4(b);
            let s = b.len();
            for k in v {
                b.extend_from_slice(&k.key_off.to_le_bytes());
                b.extend_from_slice(&k.key_len.to_le_bytes());
                b.extend_from_slice(&k.post_start.to_le_bytes());
                b.extend_from_slice(&k.post_len.to_le_bytes());
            }
            s..b.len()
        };
        let pack_u32 = |b: &mut Vec<u8>, v: &[u32]| -> Range<usize> {
            align4(b);
            let s = b.len();
            for &x in v { b.extend_from_slice(&x.to_le_bytes()); }
            s..b.len()
        };
        let t9_keys_r = pack_keys(&mut buf, &t9_keys);
        let t9_postings_r = pack_u32(&mut buf, &t9_postings);
        let jp_keys_r = pack_keys(&mut buf, &jp_keys);
        let jp_postings_r = pack_u32(&mut buf, &jp_postings);
        let py_keys_r = pack_keys(&mut buf, &py_keys);
        let py_postings_r = pack_u32(&mut buf, &py_postings);
        let mut wk_flat: Vec<u32> = Vec::with_capacity(word_keys.len() * 3);
        for wk in &word_keys { wk_flat.extend_from_slice(&[wk.word_off, wk.word_len, wk.max_freq]); }
        let word_keys_r = pack_u32(&mut buf, &wk_flat);

        Self {
            buf: Arc::new(buf),
            str_pool_r,
            key_pool_r,
            entries_r,
            t9_keys_r,
            t9_postings_r,
            jp_keys_r,
            jp_postings_r,
            py_keys_r,
            py_postings_r,
            word_keys_r,
            bigram_offsets_r: 0..0,
            bigram_next_r: 0..0,
            bigram_log10_q_r: 0..0,
            tri_ctx_r: 0..0,
            tri_next_r: 0..0,
            tri_q_r: 0..0,
            tri_ctx_count: 0,
            is_log_prob_scale: false,
            user_tick: 0,
            smart_memory_enabled: false,
            user_unigrams: HashMap::new(),
            user_bigrams: HashMap::new(),
            user_trigrams: HashMap::new(),
            user_app_unigrams: HashMap::new(),
            active_app: None,
            session_cache: VecDeque::new(),
            suppressed_word: None,
            user_phrases: Vec::new(),
            user_shortcuts: Vec::new(),
            fuzzy_pinyin: false,
            domain_packs: HashMap::new(),
            domain_t9_index: HashMap::new(),
        }
    }

    #[inline]
    fn word_by_id(&self, id: u32) -> &str {
        let Some(wk) = self.word_keys().get(id as usize) else {
            return "";
        };
        std::str::from_utf8(self.word_key_bytes(wk)).unwrap_or("")
    }

    pub fn word_id(&self, word: &str) -> Option<u32> {
        let target = word.as_bytes();
        self.word_keys()
            .binary_search_by(|wk| self.word_key_bytes(wk).cmp(target))
            .ok()
            .map(|pos| pos as u32)
    }

    pub fn bigram_log10(&self, prev_id: u32, next_id: u32) -> Option<f64> {
        let pid = prev_id as usize;
        if pid + 1 >= self.bigram_offsets().len() {
            return None;
        }
        let start = self.bigram_offsets()[pid] as usize;
        let end = self.bigram_offsets()[pid + 1] as usize;
        if start >= end || end > self.bigram_next().len() {
            return None;
        }
        self.bigram_next()[start..end]
            .binary_search(&next_id)
            .ok()
            .map(|rel| (self.bigram_log10_q()[start + rel] as f64) / 1000.0)
    }

    #[inline]
    pub fn is_log_prob_scale(&self) -> bool {
        self.is_log_prob_scale
    }

    pub fn word_score_for_lm(&self, word: &str) -> Option<u32> {
        let id = self.word_id(word)?;
        let base = self.word_keys().get(id as usize)?.max_freq;
        let boost = self
            .user_unigrams
            .get(word)
            .map(|&(cnt, last_tick)| compute_dynamic_unigram_boost(cnt, last_tick, self.user_tick))
            .unwrap_or(0);
        let mut score = base.saturating_add(boost);
        if self.smart_memory_enabled {
            if let Some(app) = self.active_app.as_deref() {
                if let Some(&(cnt, lt)) = self
                    .user_app_unigrams
                    .get(app)
                    .and_then(|m| m.get(word))
                {
                    score = score.saturating_add(compute_app_unigram_boost(cnt, lt, self.user_tick));
                }
            }
            score = score.saturating_add(self.cache_boost_for(word, base));
        }
        if score > 0 {
            Some(score)
        } else {
            None
        }
    }

    pub fn bigram_log10_by_words(&self, prev: &str, next: &str) -> Option<f64> {
        let base = match (self.word_id(prev), self.word_id(next)) {
            (Some(pid), Some(nid)) => self.bigram_log10(pid, nid),
            _ => None,
        };
        let key = format!("{prev}\t{next}");
        if let Some(&(cnt, _)) = self.user_bigrams.get(&key) {
            if cnt > 0 {
                let user_floor = -2.2 + (cnt.min(20) as f64) * 0.08;
                return Some(base.unwrap_or(-3.5).max(user_floor));
            }
        }
        base
    }

    /// Returns top offline statistical Bigram continuations for `prev_word` from the LM table.
    pub fn bigram_associations(&self, prev_word: &str, limit: usize) -> Vec<(String, i16)> {
        if prev_word.is_empty() || limit == 0 || is_punctuation_only(prev_word) {
            return Vec::new();
        }
        let Some(pid) = self.word_id(prev_word) else {
            return Vec::new();
        };
        let pid_idx = pid as usize;
        if pid_idx + 1 >= self.bigram_offsets().len() {
            return Vec::new();
        }
        let start = self.bigram_offsets()[pid_idx] as usize;
        let end = self.bigram_offsets()[pid_idx + 1] as usize;
        if start >= end || end > self.bigram_next().len() {
            return Vec::new();
        }
        let mut items: Vec<(String, i16)> = (start..end)
            .filter_map(|idx| {
                let w = self.word_by_id(self.bigram_next()[idx]);
                if w.is_empty() || is_punctuation_only(w) {
                    None
                } else {
                    Some((w.to_string(), self.bigram_log10_q()[idx]))
                }
            })
            .collect();
        items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        items.truncate(limit);
        items
    }

    pub fn word_freq(&self, word: &str) -> Option<u32> {
        let target = word.as_bytes();
        self.word_keys()
            .binary_search_by(|wk| self.word_key_bytes(wk).cmp(target))
            .ok()
            .map(|pos| self.word_keys()[pos].max_freq)
    }

    pub fn set_smart_memory(&mut self, enabled: bool) {
        self.smart_memory_enabled = enabled;
        if !enabled {
            self.session_cache.clear();
            self.suppressed_word = None;
        }
    }

    pub fn is_smart_memory_enabled(&self) -> bool {
        self.smart_memory_enabled
    }

    pub fn set_active_app(&mut self, app_id: Option<&str>) {
        self.active_app = app_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string());
    }

    pub fn active_app(&self) -> Option<&str> {
        self.active_app.as_deref()
    }

    pub fn push_session_cache_word(&mut self, word: &str) {
        if !self.smart_memory_enabled || word.is_empty() || is_punctuation_only(word) {
            return;
        }
        self.session_cache.push_back(word.to_string());
        while self.session_cache.len() > 64 {
            self.session_cache.pop_front();
        }
    }

    pub fn remove_latest_session_cache_word(&mut self, word: &str) {
        if let Some(pos) = self.session_cache.iter().rposition(|w| w == word) {
            self.session_cache.remove(pos);
        }
    }

    pub fn clear_session_cache(&mut self) {
        self.session_cache.clear();
    }

    pub fn set_suppressed_word(&mut self, word: Option<&str>, cur_tick: u64) {
        self.user_tick = self.user_tick.max(cur_tick);
        self.suppressed_word = word
            .filter(|w| !w.is_empty())
            .map(|w| (w.to_string(), cur_tick));
    }

    pub fn sync_user_unigram(
        &mut self,
        word: &str,
        count: u32,
        last_tick: u64,
        current_tick: u64,
    ) {
        self.user_tick = self.user_tick.max(current_tick);
        if word.is_empty() {
            return;
        }
        if count == 0 {
            self.user_unigrams.remove(word);
            return;
        }
        self.user_unigrams
            .insert(word.to_string(), (count, last_tick));
    }

    pub fn sync_user_bigram(
        &mut self,
        prev: &str,
        next: &str,
        entry: Option<(u32, u64)>,
        current_tick: u64,
    ) {
        self.user_tick = self.user_tick.max(current_tick);
        if prev.is_empty() || next.is_empty() {
            return;
        }
        let key = format!("{prev}\t{next}");
        match entry {
            Some((cnt, lt)) if cnt > 0 => {
                self.user_bigrams.insert(key, (cnt.min(50), lt));
            }
            _ => {
                self.user_bigrams.remove(&key);
            }
        }
    }

    pub fn sync_user_trigram(
        &mut self,
        prev2: &str,
        prev1: &str,
        next: &str,
        entry: Option<(u32, u64)>,
        current_tick: u64,
    ) {
        self.user_tick = self.user_tick.max(current_tick);
        if prev2.is_empty() || prev1.is_empty() || next.is_empty() {
            return;
        }
        let key = format!("{prev2}\t{prev1}\t{next}");
        match entry {
            Some((cnt, lt)) if cnt > 0 => {
                self.user_trigrams.insert(key, (cnt.min(50), lt));
            }
            _ => {
                self.user_trigrams.remove(&key);
            }
        }
    }

    pub fn sync_user_app_unigram(
        &mut self,
        app: &str,
        word: &str,
        entry: Option<(u32, u64)>,
        current_tick: u64,
    ) {
        self.user_tick = self.user_tick.max(current_tick);
        if app.is_empty() || word.is_empty() {
            return;
        }
        match entry {
            Some((cnt, lt)) if cnt > 0 => {
                self.user_app_unigrams
                    .entry(app.to_string())
                    .or_default()
                    .insert(word.to_string(), (cnt.min(50), lt));
            }
            _ => {
                let remove_outer = if let Some(m) = self.user_app_unigrams.get_mut(app) {
                    m.remove(word);
                    m.is_empty()
                } else {
                    false
                };
                if remove_outer {
                    self.user_app_unigrams.remove(app);
                }
            }
        }
    }

    pub fn record_bigram(&mut self, prev: &str, next: &str) {
        if prev.is_empty() || next.is_empty() {
            return;
        }
        let key = format!("{prev}\t{next}");
        let entry = self.user_bigrams.entry(key).or_insert((0, self.user_tick));
        entry.0 = (entry.0 + 1).min(50);
        entry.1 = self.user_tick;
    }

    /// Segments the trailing clause before the cursor (up to 16 chars after the last
    /// sentence punctuation) using greedy longest dictionary match (4/3/2/1 chars).
    pub fn extract_trailing_context_words(&self, before_text: &str) -> Vec<String> {
        if before_text.is_empty() {
            return Vec::new();
        }
        let is_boundary = |c: char| {
            matches!(
                c,
                '，' | '。' | '？' | '！' | '；' | '：' | '\n' | '\r' | '\t' | ' ' | ',' | '.'
                    | '?' | '!' | ';' | ':' | '(' | ')' | '[' | ']' | '"' | '\'' | '（' | '）'
                    | '“' | '”' | '‘' | '’'
            )
        };
        let tail_slice = match before_text.rfind(is_boundary) {
            Some(pos) => {
                let ch = before_text[pos..].chars().next().unwrap();
                &before_text[pos + ch.len_utf8()..]
            }
            None => before_text,
        };
        let chars: Vec<char> = tail_slice.chars().collect();
        let start = chars.len().saturating_sub(16);
        let window = &chars[start..];
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < window.len() {
            if is_punctuation_only(&window[i].to_string()) {
                i += 1;
                continue;
            }
            let mut matched = None;
            let max_len = (window.len() - i).min(4);
            for len in (2..=max_len).rev() {
                let sub: String = window[i..i + len].iter().collect();
                if self.word_freq(&sub).is_some() {
                    matched = Some((sub, len));
                    break;
                }
            }
            if let Some((w, len)) = matched {
                out.push(w);
                i += len;
            } else {
                out.push(window[i].to_string());
                i += 1;
            }
        }
        out
    }

    pub fn record_user_phrase(
        &mut self,
        word: &str,
        pinyin: &str,
        count: u32,
        last_tick: u64,
        current_tick: u64,
    ) {
        self.user_tick = self.user_tick.max(current_tick);
        if word.is_empty() || pinyin.is_empty() || count == 0 {
            return;
        }
        if let Some(existing) = self
            .user_phrases
            .iter_mut()
            .find(|p| p.word == word && p.pinyin == pinyin)
        {
            existing.count = existing.count.max(count);
            existing.last_tick = existing.last_tick.max(last_tick);
            return;
        }
        let t9_digits = pinyin_to_t9_digits(pinyin);
        let jianpin_t9: String = pinyin
            .split(' ')
            .filter_map(|s| s.chars().next().and_then(char_to_t9_digit))
            .collect();
        if !t9_digits.is_empty() {
            self.user_phrases.push(UserPhrase {
                word: word.to_string(),
                pinyin: pinyin.to_string(),
                t9_digits,
                jianpin_t9,
                count,
                last_tick,
            });
        }
    }

    pub fn apply_user_memory(&mut self, memory: &UserMemory) {
        self.user_tick = memory.current_tick();
        self.user_unigrams.clear();
        for (word, &(cnt, last_tick)) in memory.unigrams() {
            self.user_unigrams.insert(word.clone(), (cnt, last_tick));
        }
        self.user_bigrams.clear();
        for (prev, nexts) in memory.bigrams() {
            for (next, &(cnt, lt)) in nexts {
                self.user_bigrams
                    .insert(format!("{prev}\t{next}"), (cnt.min(50), lt));
            }
        }
        self.user_trigrams.clear();
        for ((p2, p1), nexts) in memory.trigrams() {
            for (next, &(cnt, lt)) in nexts {
                self.user_trigrams
                    .insert(format!("{p2}\t{p1}\t{next}"), (cnt.min(50), lt));
            }
        }
        self.user_app_unigrams.clear();
        for (app, words) in memory.app_unigrams() {
            let entry = self.user_app_unigrams.entry(app.clone()).or_default();
            for (w, &(cnt, lt)) in words {
                entry.insert(w.clone(), (cnt.min(50), lt));
            }
        }
        self.user_phrases.clear();
        for ((word, py), &(cnt, last_tick)) in memory.phrases() {
            self.record_user_phrase(word, py, cnt, last_tick, self.user_tick);
        }
    }

    #[cfg(test)]
    pub(crate) fn lookup_by_word_py_for_test(&self, word: &str) -> Option<String> {
        for i in 0..self.entries().len() {
            if self.entry_word(i) == word {
                return Some(self.entry_pinyin(i).to_string());
            }
        }
        None
    }

    pub fn forget_user_word(&mut self, word: &str) {
        if word.is_empty() {
            return;
        }
        self.user_unigrams.remove(word);
        self.user_bigrams.retain(|k, _| {
            let mut it = k.split('\t');
            it.next() != Some(word) && it.next() != Some(word)
        });
        self.user_trigrams.retain(|k, _| {
            let mut it = k.split('\t');
            it.next() != Some(word) && it.next() != Some(word) && it.next() != Some(word)
        });
        self.user_app_unigrams.retain(|_, words| {
            words.remove(word);
            !words.is_empty()
        });
        self.session_cache.retain(|w| w != word);
        if self.suppressed_word.as_ref().is_some_and(|(w, _)| w == word) {
            self.suppressed_word = None;
        }
        self.user_phrases.retain(|up| up.word != word);
    }

    pub fn set_shortcuts_tsv(&mut self, tsv: &str) {
        self.user_shortcuts.clear();
        let mut seen: HashSet<(String, String)> = HashSet::new();
        for raw in tsv.lines() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((code_raw, text_raw)) = line.split_once('\t') else {
                continue;
            };
            let code: String = code_raw
                .trim()
                .to_ascii_lowercase()
                .chars()
                .filter(|c| c.is_ascii_lowercase())
                .collect();
            let text = text_raw.trim().to_string();
            if code.is_empty() || text.is_empty() {
                continue;
            }
            let t9_digits = pinyin_to_t9_digits(&code);
            if t9_digits.len() != code.len() {
                continue;
            }
            if seen.insert((code.clone(), text.clone())) {
                self.user_shortcuts.push(UserShortcut {
                    code,
                    t9_digits,
                    text,
                });
            }
        }
    }

    /// Binary-searches sorted `word_keys` in O(log W + M) for words starting with `prefix_word`.
    pub fn suffix_associations(&self, prefix_word: &str, limit: usize) -> Vec<(String, u32)> {
        if prefix_word.is_empty() || is_punctuation_only(prefix_word) {
            return Vec::new();
        }
        let pref = prefix_word.as_bytes();
        let start = self
            .word_keys()
            .partition_point(|wk| self.word_key_bytes(wk) < pref);
        let mut ranked: Vec<(String, u32, usize)> = Vec::new();
        for wk in &self.word_keys()[start..] {
            let wb = self.word_key_bytes(wk);
            if !wb.starts_with(pref) {
                break;
            }
            if wb.len() <= pref.len() {
                continue;
            }
            let suffix = std::str::from_utf8(&wb[pref.len()..]).unwrap_or("");
            if suffix.is_empty() {
                continue;
            }
            let full_word = std::str::from_utf8(wb).unwrap_or("");
            let boost = self
                .user_unigrams
                .get(full_word)
                .map(|&(cnt, last_tick)| {
                    compute_dynamic_unigram_boost(cnt, last_tick, self.user_tick)
                })
                .unwrap_or(0);
            let score = wk.max_freq.saturating_add(boost);
            ranked.push((suffix.to_string(), score, suffix.chars().count()));
        }
        ranked.sort_by(|a, b| {
            b.1.cmp(&a.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked
            .into_iter()
            .take(limit)
            .map(|(s, sc, _)| (s, sc))
            .collect()
    }

    #[inline]
    pub(crate) fn cache_boost_for(&self, word: &str, base_freq: u32) -> u32 {
        if !self.smart_memory_enabled || self.session_cache.is_empty() || is_cache_stopword(word) {
            return 0;
        }
        let is_multi = word.chars().count() >= 2;
        if !is_multi && base_freq >= 86_000 {
            return 0;
        }
        for (dist, cached) in self.session_cache.iter().rev().enumerate() {
            if cached == word {
                return if is_multi {
                    (9_000.0 * 0.5_f64.powf(dist as f64 / 16.0)).round() as u32
                } else {
                    (4_500.0 * 0.5_f64.powf(dist as f64 / 12.0)).round() as u32
                };
            }
        }
        0
    }

    #[inline]
    fn effective_score_idx(&self, idx: usize) -> u32 {
        let base = self.entries()[idx].freq;
        let word = self.entry_word(idx);
        let boost = self
            .user_unigrams
            .get(word)
            .map(|&(cnt, last_tick)| compute_dynamic_unigram_boost(cnt, last_tick, self.user_tick))
            .unwrap_or(0);
        let mut score = base.saturating_add(boost);
        if self.smart_memory_enabled {
            if let Some(app) = self.active_app.as_deref() {
                if let Some(&(cnt, lt)) = self
                    .user_app_unigrams
                    .get(app)
                    .and_then(|m| m.get(word))
                {
                    score = score.saturating_add(compute_app_unigram_boost(cnt, lt, self.user_tick));
                }
            }
            score = score.saturating_add(self.cache_boost_for(word, base));
            if let Some((sup, sup_tick)) = &self.suppressed_word {
                if self.user_tick.saturating_sub(*sup_tick) <= 4 && sup == word {
                    score = score.saturating_sub(12_000);
                }
            }
        }
        score
    }

    fn lookup_postings<'a>(
        &'a self,
        keys: &[KeySlice],
        postings: &'a [u32],
        target: &[u8],
    ) -> &'a [u32] {
        match keys.binary_search_by(|k| self.key_bytes(k).cmp(target)) {
            Ok(pos) => {
                let k = &keys[pos];
                let s = k.post_start as usize;
                let e = s + (k.post_len as usize);
                &postings[s..e]
            }
            Err(_) => &[],
        }
    }

    /// Exports spaceless lowercase pinyin keys with natural-log frequency priors for
    /// Chinese 26-key Swype `LexiconTrie` construction (zero extra asset bytes).
    pub fn export_pinyin_swype_lexicon(&self) -> Vec<(String, f32)> {
        let mut py_max: HashMap<String, u32> = HashMap::new();
        for i in 0..self.entries().len() {
            let raw_py = self.entry_pinyin(i);
            if raw_py.is_empty() {
                continue;
            }
            let py: String = raw_py.bytes().filter(|&b| b != b' ').map(|b| b as char).collect();
            if py.is_empty() || !py.bytes().all(|b| b.is_ascii_lowercase()) {
                continue;
            }
            let freq = self.entries()[i].freq;
            let slot = py_max.entry(py).or_insert(0);
            if freq > *slot {
                *slot = freq;
            }
        }
        let mut out: Vec<(String, f32)> = Vec::with_capacity(py_max.len() + 420);
        for (py, max_freq) in py_max {
            let lp = if self.is_log_prob_scale {
                ((max_freq as f32 / 10_000.0) - DICT_LOG10_OFFSET as f32) * std::f32::consts::LN_10
            } else {
                ((max_freq as f32 + 1.0).ln() - 12.0).min(-1.0)
            };
            out.push((py, lp));
        }
        let existing: HashSet<&str> = out.iter().map(|(k, _)| k.as_str()).collect();
        let mut missing: Vec<String> = Vec::new();
        for syl in crate::t9::all_valid_syllables() {
            if !existing.contains(syl) {
                missing.push(syl.to_string());
            }
        }
        for syl in missing {
            out.push((syl, -14.0f32));
        }
        out
    }

    /// Jointly ranks Chinese candidates for CTC pinyin hypotheses using
    /// Swype score + relative dictionary unigram prior + context bigram/user memory.
    pub fn rank_zh_swype_hypotheses(
        &self,
        py_hyps: &[(String, f32)],
        prev_word: Option<&str>,
        limit: usize,
    ) -> Vec<String> {
        self.rank_zh_swype_hypotheses_rich(py_hyps, None, prev_word, limit)
    }

    pub fn rank_zh_swype_hypotheses_rich(
        &self,
        py_hyps: &[(String, f32)],
        prev2_word: Option<&str>,
        prev_word: Option<&str>,
        limit: usize,
    ) -> Vec<String> {
        if py_hyps.is_empty() || limit == 0 {
            return Vec::new();
        }
        let prev_ctx: Option<(&str, Option<u32>)> = prev_word
            .map(str::trim)
            .filter(|w| !w.is_empty() && !is_punctuation_only(w))
            .map(|w| (w, self.word_id(w)));

        let best_swype = py_hyps[0].1;
        let dict_ln_of = |c: &Candidate, is_real_word: bool| -> f32 {
            if self.is_log_prob_scale {
                if is_real_word {
                    let f = self.word_freq(&c.text).unwrap_or(c.score);
                    ((f as f32) / 10_000.0 - DICT_LOG10_OFFSET as f32) * std::f32::consts::LN_10
                } else {
                    ((c.score as f32) / 1_000.0 - 40.0) * std::f32::consts::LN_10
                }
            } else {
                (c.score as f32 + 1.0).ln()
            }
        };

        // First gather exact full-pinyin matches per hypothesis so we can compare real
        // dictionary word priors globally (preventing rare pinyins like "penyou"/"喷油"
        // or Viterbi concatenations like "喷有/盆有" from burying "朋友"/"电脑").
        let mut hyp_matches: Vec<(f32, Candidate, f32, bool)> = Vec::new();
        let mut global_best_real_ln = f32::NEG_INFINITY;
        let mut global_best_any_ln = f32::NEG_INFINITY;
        for (rank_idx, (py, swype_score)) in py_hyps.iter().take(6).enumerate() {
            if *swype_score < best_swype - 6.0 {
                break;
            }
            let digits = pinyin_to_t9_digits(py);
            if digits.is_empty() || digits.len() != py.len() {
                continue;
            }
            let pins: Vec<Option<char>> = py.chars().map(Some).collect();
            let res =
                self.lookup_with_rich_context(&digits, &[], &pins, prev2_word, prev_word, 12);
            let per_hyp_cap = if rank_idx == 0 { 6 } else { 2 };
            let mut taken = 0usize;
            for cand in res.candidates {
                if cand.consumed_digits == digits.len()
                    && !cand.pinyin.is_empty()
                    && cand.pinyin.replace(' ', "") == *py
                {
                    let is_real_word = self.word_freq(&cand.text).is_some();
                    if !is_real_word && taken >= 2 {
                        continue;
                    }
                    let dln = dict_ln_of(&cand, is_real_word);
                    if is_real_word && dln > global_best_real_ln {
                        global_best_real_ln = dln;
                    }
                    if dln > global_best_any_ln {
                        global_best_any_ln = dln;
                    }
                    hyp_matches.push((*swype_score, cand, dln, is_real_word));
                    taken += 1;
                    if taken >= per_hyp_cap {
                        break;
                    }
                }
            }
        }
        let global_best_dict_ln = if global_best_real_ln.is_finite() {
            global_best_real_ln
        } else {
            global_best_any_ln
        };
        if !global_best_dict_ln.is_finite() {
            return Vec::new();
        }

        let mut best_by_word: HashMap<String, f32> = HashMap::new();
        for (swype_score, cand, dict_ln, is_real_word) in hyp_matches {
            let ctx_ln = if self.is_log_prob_scale {
                (self.context_transition_boost(prev2_word, prev_ctx, &cand.text, cand.score) as f32
                    / 10_000.0)
                    * std::f32::consts::LN_10
            } else {
                0.0
            };
            let viterbi_penalty = if is_real_word { 0.0 } else { -1.5 };
            let joint_score =
                swype_score + 0.60 * (dict_ln - global_best_dict_ln) + 0.35 * ctx_ln + viterbi_penalty;
            best_by_word
                .entry(cand.text.clone())
                .and_modify(|prev| {
                    if joint_score > *prev {
                        *prev = joint_score;
                    }
                })
                .or_insert(joint_score);
        }

        let mut ranked: Vec<(String, f32)> = best_by_word.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(limit);
        ranked.into_iter().map(|(w, _)| w).collect()
    }

    pub fn lookup(
        &self,
        digits: &str,
        locked_syllable: Option<&str>,
        limit: usize,
    ) -> LookupResult {
        let locked_vec: Vec<String> = locked_syllable.map(|s| vec![s.to_string()]).unwrap_or_default();
        self.lookup_with_constraints(digits, &locked_vec, &[], limit)
    }

    /// Computes a context-aware transition boost in the dictionary score scale for `word`
    /// given the immediately preceding committed word(s).
    fn context_transition_boost(
        &self,
        prev2_word: Option<&str>,
        prev_ctx: Option<(&str, Option<u32>)>,
        word: &str,
        base_freq: u32,
    ) -> i64 {
        let Some((prev_word, prev_id)) = prev_ctx else {
            return 0;
        };
        if word.is_empty() {
            return 0;
        }
        // 1. User trigram + bigram memory (strongest personal signal).
        let bg_key = format!("{prev_word}\t{word}");
        if self.smart_memory_enabled {
            let mut personal_boost = 0i64;
            if let Some(&(cnt, lt)) = self.user_bigrams.get(&bg_key) {
                personal_boost += compute_dynamic_bigram_boost(cnt, lt, self.user_tick);
            }
            if let Some(p2) = prev2_word
                .map(str::trim)
                .filter(|w| !w.is_empty() && !is_punctuation_only(w))
            {
                let tri_key = format!("{p2}\t{prev_word}\t{word}");
                if let Some(&(tcnt, tlt)) = self.user_trigrams.get(&tri_key) {
                    personal_boost += compute_dynamic_trigram_boost(tcnt, tlt, self.user_tick);
                }
            }
            if personal_boost > 0 {
                return personal_boost.min(22_000);
            }
        } else if let Some(&(cnt, _)) = self.user_bigrams.get(&bg_key) {
            return 11_000 + (cnt.min(12) as i64) * 1_200;
        }
        // 2. Offline statistical ARPA bigram (PMI-based lift above unigram baseline).
        if self.is_log_prob_scale {
            if let Some(bg_ll) = prev_id
                .zip(self.word_id(word))
                .and_then(|(pid, cid)| self.bigram_log10(pid, cid))
            {
                let uni_ll = (base_freq as f64) / 10_000.0 - DICT_LOG10_OFFSET;
                let pmi = (bg_ll - uni_ll).clamp(-0.4, 2.8);
                if pmi > 0.0 {
                    return (pmi * 7_500.0).round() as i64;
                }
            }
        }
        // 3. Compound continuation (e.g. "输入" + "法" -> "输入法").
        if prev_word.chars().count() + word.chars().count() <= 4 {
            let pair = format!("{prev_word}{word}");
            if let Some(cf) = self.word_freq(&pair) {
                if self.is_log_prob_scale {
                    if cf >= 52_000 {
                        return (((cf as i64 - 50_000).clamp(0, 35_000)) * 4 / 10 + 4_500)
                            .min(18_000);
                    }
                } else {
                    return 6_000;
                }
            }
        }
        // 4. Static everyday bigram fallback.
        if static_bigrams_for(prev_word).contains(&word) {
            return 9_500;
        }
        0
    }

    pub fn lookup_with_constraints(
        &self,
        digits: &str,
        locked_syllables: &[String],
        pinned_letters: &[Option<char>],
        limit: usize,
    ) -> LookupResult {
        self.lookup_with_context(digits, locked_syllables, pinned_letters, None, limit)
    }

    pub fn lookup_with_context(
        &self,
        digits: &str,
        locked_syllables: &[String],
        pinned_letters: &[Option<char>],
        prev_word: Option<&str>,
        limit: usize,
    ) -> LookupResult {
        self.lookup_with_rich_context(digits, locked_syllables, pinned_letters, None, prev_word, limit)
    }

    pub fn lookup_with_rich_context(
        &self,
        digits: &str,
        locked_syllables: &[String],
        pinned_letters: &[Option<char>],
        prev2_word: Option<&str>,
        prev_word: Option<&str>,
        limit: usize,
    ) -> LookupResult {
        let mut res = self.lookup_with_rich_context_inner(
            digits, locked_syllables, pinned_letters, prev2_word, prev_word, limit,
        );
        if res.candidates.is_empty() || limit == 0 {
            return res;
        }
        let (clean_digits, required_boundaries, clean_pins) =
            parse_digits_boundaries_pins(digits, pinned_letters);
        if is_whole_input_top1_candidate(&res.candidates[0], &clean_digits, &clean_pins, &required_boundaries) {
            return res;
        }
        let wide_limit = limit.saturating_mul(4).clamp(32, 96).min(96);
        if wide_limit > res.candidates.len() {
            let wide = self.lookup_with_rich_context_inner(
                digits, locked_syllables, pinned_letters, prev2_word, prev_word, wide_limit,
            );
            if wide.candidates.iter().any(|c| is_whole_input_top1_candidate(c, &clean_digits, &clean_pins, &required_boundaries)) {
                res.candidates = wide.candidates;
                res.syllables = wide.syllables;
            }
        }
        if let Some(pos) = res.candidates.iter().position(|c| {
            is_whole_input_top1_candidate(c, &clean_digits, &clean_pins, &required_boundaries)
        }) {
            let chosen = res.candidates.remove(pos);
            res.candidates.insert(0, chosen);
        } else if clean_digits.len() >= 2 && clean_digits.len() <= 24 {
            let prev_ctx: Option<(&str, Option<u32>)> = prev_word
                .map(str::trim)
                .filter(|w| !w.is_empty() && !is_punctuation_only(w))
                .map(|w| (w, self.word_id(w)));
            let effective_locked =
                validate_locked_prefix(locked_syllables, &clean_digits, &required_boundaries);
            let vits = self.viterbi_sentences(
                digits, &clean_digits, &required_boundaries, &effective_locked, &clean_pins, prev_ctx,
            );
            let best_vit = vits.into_iter().find_map(|(vc, raw_sc)| {
                let syls = py_syllable_count(&vc.pinyin).max(1) as f64;
                if raw_sc / syls >= -4.2
                    && is_whole_input_top1_candidate(&vc, &clean_digits, &clean_pins, &required_boundaries)
                {
                    Some(vc)
                } else {
                    None
                }
            });
            if let Some(chosen) = best_vit {
                if let Some(old_pos) = res.candidates.iter().position(|c| c.text == chosen.text) {
                    res.candidates.remove(old_pos);
                }
                res.candidates.insert(0, chosen);
            }
        }
        if res.candidates.len() > limit {
            res.candidates.truncate(limit);
        }
        res
    }

    fn lookup_with_rich_context_inner(
        &self,
        digits: &str,
        locked_syllables: &[String],
        pinned_letters: &[Option<char>],
        prev2_word: Option<&str>,
        prev_word: Option<&str>,
        limit: usize,
    ) -> LookupResult {
        let (clean_digits, required_boundaries, clean_pins) =
            parse_digits_boundaries_pins(digits, pinned_letters);
        if clean_digits.is_empty() || limit == 0 {
            return LookupResult { candidates: Vec::new(), syllables: Vec::new() };
        }

        let prev_ctx: Option<(&str, Option<u32>)> = prev_word
            .map(str::trim)
            .filter(|w| !w.is_empty() && !is_punctuation_only(w))
            .map(|w| (w, self.word_id(w)));

        let syllables: Vec<String> = matching_syllables_for_prefix_with_pins(digits, pinned_letters)
            .into_iter()
            .map(|s| s.to_string())
            .collect();

        let effective_locked =
            validate_locked_prefix(locked_syllables, &clean_digits, &required_boundaries);
        let is_single_syllable = required_boundaries.is_empty()
            && crate::t9::has_exact_single_syllable(&clean_digits, &effective_locked, &clean_pins);
        let pins_all_some = !clean_pins.is_empty() && clean_pins.iter().all(|p| p.is_some());
        let constrained = !effective_locked.is_empty() || !required_boundaries.is_empty();

        let mut candidates: Vec<Candidate> = Vec::new();
        let mut seen_words: HashSet<String> = HashSet::new();
        let mut shortcut_count: usize = 0;
        let mut has_full_pinyin_zh = false;
        let mut has_any_full_zh = false;
        let mut deferred_extra: Vec<Candidate> = Vec::new();
        let mut overflow_exact_all: Vec<Candidate> = Vec::new();

        // Shortcuts (Tier 00).
        for sc in &self.user_shortcuts {
            if sc.t9_digits == clean_digits
                && matches_shortcut_pins(&sc.code, &clean_pins)
                && (effective_locked.is_empty()
                    || effective_locked.first().is_some_and(|l| sc.code.starts_with(l)))
            {
                if seen_words.insert(sc.text.clone()) {
                    candidates.push(Candidate {
                        text: sc.text.clone(),
                        pinyin: String::new(),
                        consumed_digits: digits.len(),
                        score: 20_000_000,
                    });
                    shortcut_count += 1;
                    if candidates.len() >= limit {
                        return LookupResult { candidates, syllables };
                    }
                }
            }
        }

        // User learned phrases (Tier 0).
        let mut user_full_hits: Vec<(u64, &str, &str)> = Vec::new();
        let mut user_jp_hits: Vec<(u64, &str, &str)> = Vec::new();
        for up in &self.user_phrases {
            let dyn_boost =
                compute_dynamic_unigram_boost(up.count, up.last_tick, self.user_tick) as u64;
            if up.t9_digits == clean_digits
                && respects_boundaries(&up.pinyin, &required_boundaries)
                && matches_locked_syllables(&up.pinyin, &effective_locked, false, true)
                && matches_entry_pins(&up.pinyin, &clean_pins, false)
            {
                user_full_hits.push((10_000_000 + dyn_boost + (up.count as u64), up.word.as_str(), up.pinyin.as_str()));
            } else if clean_digits.len() >= 2
                && up.jianpin_t9 == clean_digits
                && respects_jianpin_boundaries(py_syllable_count(&up.pinyin), &required_boundaries)
                && matches_locked_syllables(&up.pinyin, &effective_locked, true, true)
                && matches_entry_pins(&up.pinyin, &clean_pins, true)
            {
                user_jp_hits.push((5_000_000 + dyn_boost + (up.count as u64), up.word.as_str(), up.pinyin.as_str()));
            }
        }
        user_full_hits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        user_jp_hits.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(b.1)));
        for (score, word, py) in user_full_hits {
            if seen_words.insert(word.to_string()) {
                has_full_pinyin_zh = true;
                has_any_full_zh = true;
                candidates.push(Candidate {
                    text: word.to_string(), pinyin: py.to_string(),
                    consumed_digits: digits.len(), score: score as u32,
                });
                if candidates.len() >= limit {
                    return LookupResult { candidates, syllables };
                }
            }
        }

        let deferred_user_jp: Vec<(u64, &str, &str)> = if is_single_syllable {
            user_jp_hits
        } else {
            for (score, word, py) in user_jp_hits {
                if seen_words.insert(word.to_string()) {
                    has_any_full_zh = true;
                    candidates.push(Candidate {
                        text: word.to_string(), pinyin: py.to_string(),
                        consumed_digits: digits.len(), score: score as u32,
                    });
                    if candidates.len() >= limit {
                        return LookupResult { candidates, syllables };
                    }
                }
            }
            Vec::new()
        };

        // Collect exact and fuzzy full-digit matches separately (librime lane separation).
        let mut exact_pool: Vec<(f64, usize, u32)> = Vec::new(); // (score_ll, entry_idx, eff)
        let mut fuzzy_pool: Vec<(f64, usize, u32)> = Vec::new();
        let allow_fuzzy = self.fuzzy_pinyin && effective_locked.is_empty()
            && clean_pins.iter().all(|p| p.is_none());
        for &id in self.lookup_postings(self.t9_keys(), self.t9_postings(), clean_digits.as_bytes()).iter().take(600) {
            let i = id as usize;
            let py = self.entry_pinyin(i);
            if respects_boundaries(py, &required_boundaries)
                && matches_locked_syllables(py, &effective_locked, false, true)
                && matches_entry_pins(py, &clean_pins, false)
            {
                let eff = self.effective_score_idx(i);
                let ctx = self.context_transition_boost(prev2_word, prev_ctx, self.entry_word(i), self.entries()[i].freq);
                let sc = (eff as f64 + ctx as f64) / 10_000.0 - DICT_LOG10_OFFSET;
                exact_pool.push((sc, i, eff));
            }
        }
        if allow_fuzzy {
            for variant in expand_fuzzy_t9_variants(&clean_digits, 16) {
                if variant == clean_digits { continue; }
                for &id in self.lookup_postings(self.t9_keys(), self.t9_postings(), variant.as_bytes()).iter().take(24) {
                    let i = id as usize;
                    let py = self.entry_pinyin(i);
                    if pinyin_fuzzy_matches_digits(py, &clean_digits, &required_boundaries)
                        && matches_entry_pins(py, &clean_pins, false)
                        && matches_locked_syllables(py, &effective_locked, false, true)
                    {
                        let eff = self.effective_score_idx(i);
                        let ctx = self.context_transition_boost(prev2_word, prev_ctx, self.entry_word(i), self.entries()[i].freq);
                        // Explicit fuzzy credibility penalty (probability x ~0.05).
                        let sc = (eff as f64 + ctx as f64) / 10_000.0 - DICT_LOG10_OFFSET - 1.3;
                        fuzzy_pool.push((sc, i, eff.saturating_sub(13_000)));
                    }
                }
            }
            fuzzy_pool.sort_by(|a, b| b.0.total_cmp(&a.0));
            fuzzy_pool.dedup_by_key(|x| x.1);
        }
        exact_pool.sort_by(|a, b| b.0.total_cmp(&a.0));

        if is_single_syllable {
            let mut leading_singles = 0usize;
            for &(_, i, score) in &exact_pool {
                if self.entry_pinyin(i).contains(' ') { continue; }
                let word = self.entry_word(i);
                if seen_words.insert(word.to_string()) {
                    has_full_pinyin_zh = true;
                    has_any_full_zh = true;
                    candidates.push(Candidate {
                        text: word.to_string(), pinyin: self.entry_pinyin(i).to_string(),
                        consumed_digits: digits.len(), score,
                    });
                    leading_singles += 1;
                    if candidates.len() >= limit || leading_singles >= 3 { break; }
                }
            }
            for (score, word, py) in deferred_user_jp {
                if seen_words.insert(word.to_string()) {
                    has_any_full_zh = true;
                    candidates.push(Candidate {
                        text: word.to_string(), pinyin: py.to_string(),
                        consumed_digits: digits.len(), score: score as u32,
                    });
                    if candidates.len() >= limit {
                        return LookupResult { candidates, syllables };
                    }
                }
            }
            // Merge remaining exact matches with quality-filtered, penalized jianpin.
            let mut jp_tier1: Vec<(u64, usize, u32)> = Vec::new();
            if clean_digits.len() >= 2 {
                for &id in self.lookup_postings(self.jp_keys(), self.jp_postings(), clean_digits.as_bytes()) {
                    let i = id as usize;
                    let eff = self.effective_score_idx(i);
                    if self.is_log_prob_scale && eff < 68_000 {
                        continue;
                    }
                    if respects_jianpin_boundaries(py_syllable_count(self.entry_pinyin(i)), &required_boundaries)
                        && matches_locked_syllables(self.entry_pinyin(i), &effective_locked, true, true)
                        && matches_entry_pins(self.entry_pinyin(i), &clean_pins, true)
                    {
                        jp_tier1.push((eff as u64, i, eff));
                    }
                }
                jp_tier1.sort_by(|a, b| b.0.cmp(&a.0));
                jp_tier1.truncate(16);
            }
            let mut merged: Vec<(f64, usize, u32)> = exact_pool.iter().map(|&(s, i, e)| (s, i, e)).collect();
            for &(r, i, score) in &jp_tier1 {
                let sc = score as f64 / 10_000.0 - DICT_LOG10_OFFSET - 1.8;
                let _ = r;
                merged.push((sc, i, score));
            }
            merged.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (_, i, score) in merged {
                if candidates.len() >= limit { break; }
                let word = self.entry_word(i);
                if seen_words.insert(word.to_string()) {
                    has_any_full_zh = true;
                    candidates.push(Candidate {
                        text: word.to_string(), pinyin: self.entry_pinyin(i).to_string(),
                        consumed_digits: digits.len(), score,
                    });
                }
            }
            // Fuzzy single-syllable matches go strictly after exact ones (never top-2).
            for (_, i, score) in fuzzy_pool {
                if candidates.len() >= limit { break; }
                let word = self.entry_word(i);
                if seen_words.insert(word.to_string()) {
                    candidates.push(Candidate {
                        text: word.to_string(), pinyin: self.entry_pinyin(i).to_string(),
                        consumed_digits: digits.len(), score,
                    });
                }
            }
        } else {
            // Segment-graph partial-syllable (简全混) matches on exact-letter input (e.g. haox).
            let seg_mix_entries: Vec<(f64, usize, u32)> = if !constrained && pins_all_some {
                self.match_partial_syllable_words(digits.len(), &clean_digits, &clean_pins, &required_boundaries, prev2_word, prev_ctx)
            } else { Vec::new() };

            // Quality-filtered jianpin pool.
            let mut jp_list: Vec<(u32, Candidate)> = Vec::new(); // (eff_adj, cand)
            if clean_digits.len() >= 2 {
                for &id in self.lookup_postings(self.jp_keys(), self.jp_postings(), clean_digits.as_bytes()).iter().take(80) {
                    let i = id as usize;
                    let py = self.entry_pinyin(i);
                    let eff = self.effective_score_idx(i);
                    if self.is_log_prob_scale {
                        if pins_all_some && eff < 68_000 { continue; }
                        if !pins_all_some && eff < 62_000 { continue; }
                    }
                    if respects_jianpin_boundaries(py_syllable_count(py), &required_boundaries)
                        && matches_locked_syllables(py, &effective_locked, true, true)
                        && matches_entry_pins(py, &clean_pins, true)
                    {
                        let jp_pen_eff: f64 = if !self.is_log_prob_scale {
                            0.0
                        } else if pins_all_some {
                            if clean_digits.len() >= 4 { 1_200.0 } else { 3_500.0 }
                        } else if clean_digits.len() >= 4 { 1_500.0 } else { 6_000.0 };
                        let eff_adj = ((eff as f64 - jp_pen_eff).max(0.0)) as u32;
                        let cand = Candidate {
                            text: self.entry_word(i).to_string(), pinyin: py.to_string(),
                            consumed_digits: digits.len(), score: eff,
                        };
                        jp_list.push((eff_adj, cand));
                    }
                }
            }

            let pref_cands = if !constrained {
                self.prefix_completion_phrases(digits.len(), &clean_digits, &clean_pins, &HashSet::new(), 30)
            } else { Vec::new() };

            let mut seg_list: Vec<(u32, Candidate)> = seg_mix_entries.iter().map(|&(_, i, eff)| {
                (eff, Candidate {
                    text: self.entry_word(i).to_string(), pinyin: self.entry_pinyin(i).to_string(),
                    consumed_digits: digits.len(), score: eff,
                })
            }).collect();
            seg_list.sort_by(|a, b| b.0.cmp(&a.0));
            jp_list.sort_by(|a, b| b.0.cmp(&a.0));
            let best_jp = jp_list.first().map(|(_, c)| c.clone());
            let second_jp = jp_list.get(1).map(|(_, c)| c.clone());
            let seg_ranked: Vec<Candidate> = seg_list.into_iter().map(|(_, c)| c).collect();
            let mut jp_pref_merged: Vec<(u32, Candidate)> = jp_list;
            for pc in pref_cands {
                let extra_d = pinyin_to_t9_digits(&pc.pinyin).len().saturating_sub(clean_digits.len()) as u32;
                let key = pc.score.saturating_sub(extra_d.saturating_mul(600));
                jp_pref_merged.push((key, pc));
            }
            jp_pref_merged.sort_by(|a, b| b.0.cmp(&a.0));

            // Quality Viterbi sentences.
            let mut viterbi_hits: Vec<Candidate> = Vec::new();
            if clean_digits.len() >= 4 && clean_digits.len() <= 64 {
                let raw_viterbi = self.viterbi_sentences(
                    digits,
                    &clean_digits,
                    &required_boundaries,
                    &effective_locked,
                    &clean_pins,
                    prev_ctx,
                );
                let best_raw = raw_viterbi.first().map(|(_, sc)| *sc).unwrap_or(-99.0);
                let is_long_sentence = clean_digits.len() >= 8 && exact_pool.is_empty();
                let digit_len_f = clean_digits.len().max(1) as f64;
                for (vc, raw_sc) in raw_viterbi {
                    if !constrained {
                        if is_long_sentence {
                            // Never discard top Viterbi sentence on long inputs; only drop far outliers.
                            if raw_sc < best_raw - 4.0 {
                                continue;
                            }
                        } else if raw_sc / digit_len_f < -1.05 {
                            // Short-input quality floor normalized by digit length (never syllable count),
                            // so splitting one syllable (geng=4364) into two (he'ni) can never cheat.
                            continue;
                        }
                    }
                    viterbi_hits.push(vc);
                }
            }

            // Exact candidates.
            let exact_cands: Vec<Candidate> = exact_pool.iter().map(|&(_, i, score)| Candidate {
                text: self.entry_word(i).to_string(), pinyin: self.entry_pinyin(i).to_string(),
                consumed_digits: digits.len(), score,
            }).collect();

            // Lead long-input Viterbi sentences when there are no exact full-pinyin words.
            let lead_with_viterbi = exact_cands.is_empty() && !constrained && clean_digits.len() >= 8 && !viterbi_hits.is_empty();
            if lead_with_viterbi {
                for vc in viterbi_hits.iter().take(4) {
                    if seen_words.insert(vc.text.clone()) {
                        has_full_pinyin_zh = true;
                        has_any_full_zh = true;
                        candidates.push(vc.clone());
                    }
                }
            }

            // 1. Exact full-pinyin head with libime-style Score Filter: homophone variants far
            // below the strongest lane hit (>~1.4 log10 units rarer) go to overflow instead of head.
            let max_exact_head: usize = if constrained { 6 } else { 4 };
            let ref_eff = exact_cands.first().map(|c| c.score).unwrap_or(0);
            let exact_floor = ref_eff.saturating_sub(14_000);
            let mut exact_head_n = 0usize;
            for c in exact_cands {
                if exact_head_n < max_exact_head && (constrained || c.score >= exact_floor) {
                    if seen_words.insert(c.text.clone()) {
                        has_full_pinyin_zh = true;
                        has_any_full_zh = true;
                        candidates.push(c);
                        exact_head_n += 1;
                        continue;
                    }
                }
                overflow_exact_all.push(c);
            }

            // 2. Partial-syllable mix (26-key 简全混 like haox -> 好像) follows exact words,
            // so partial last syllables (ke+y -> 刻印) never outrank exact syllables (ke+yi -> 可以).
            let mut seg_emitted = 0usize;
            for c in seg_ranked {
                if seg_emitted >= 2 { deferred_extra.push(c); continue; }
                if seen_words.insert(c.text.clone()) {
                    has_any_full_zh = true;
                    candidates.push(c);
                    seg_emitted += 1;
                }
            }

            // 3. Jianpin and forward-prefix completions compete on comparable adjusted scores,
            // capped to 4 new head entries so downstream tiers still have room.
            let mut merged_emitted = 0usize;
            for (_, c) in jp_pref_merged {
                if merged_emitted >= 4 { deferred_extra.push(c); continue; }
                if seen_words.insert(c.text.clone()) {
                    has_any_full_zh = true;
                    candidates.push(c);
                    merged_emitted += 1;
                }
            }

            // 4. Guarantee top jianpin initial match (e.g. 半途而废 for btef) a spot in top 4.
            if let Some(best_jp) = best_jp {
                if !candidates.iter().take(4).any(|c| c.text == best_jp.text) {
                    if let Some(old_pos) = candidates.iter().position(|c| c.text == best_jp.text) {
                        let existing = candidates.remove(old_pos);
                        let pos = candidates.len().min(3);
                        candidates.insert(pos, existing);
                    } else {
                        seen_words.insert(best_jp.text.clone());
                        let pos = candidates.len().min(3);
                        candidates.insert(pos, best_jp);
                    }
                    has_any_full_zh = true;
                }
            }

            if !pins_all_some {
                if let Some(sjp) = second_jp {
                    if !candidates.iter().take(6).any(|c| c.text == sjp.text) {
                        if let Some(old_pos) = candidates.iter().position(|c| c.text == sjp.text) {
                            let existing = candidates.remove(old_pos);
                            let pos = candidates.len().min(5);
                            candidates.insert(pos, existing);
                        } else {
                            seen_words.insert(sjp.text.clone());
                            let pos = candidates.len().min(5);
                            candidates.insert(pos, sjp);
                        }
                    }
                }
            }

            if !lead_with_viterbi && !viterbi_hits.is_empty() {
                let v_limit = if constrained || !self.is_log_prob_scale { 2 } else { 1 };
                for vc in viterbi_hits.into_iter().take(v_limit) {
                    if !seen_words.contains(&vc.text) {
                        seen_words.insert(vc.text.clone());
                        has_any_full_zh = true;
                        let pos = candidates.len().min(6);
                        candidates.insert(pos, vc);
                    }
                }
            }


            // Fuzzy pool after exact/main pools, band-filtered.
            if !fuzzy_pool.is_empty() {
                const FUZZY_BAND: f64 = 1.7;
                let ftop = fuzzy_pool.first().map(|x| x.0).unwrap_or(-10.0);
                for (sc, i, score) in fuzzy_pool {
                    if sc < ftop - FUZZY_BAND { continue; }
                    let word = self.entry_word(i);
                    if seen_words.insert(word.to_string()) {
                        has_any_full_zh = true;
                        candidates.push(Candidate {
                            text: word.to_string(), pinyin: self.entry_pinyin(i).to_string(),
                            consumed_digits: digits.len(), score,
                        });
                    }
                }
            }
        }

        for c in overflow_exact_all {
            if candidates.len() >= limit { break; }
            if seen_words.insert(c.text.clone()) {
                has_any_full_zh = true;
                candidates.push(c);
            }
        }
        // Full-code-length deferred jianpin/prefix matches outrank shorter-prefix Tier 2 matches;
        // cap to 8 here so Tier 2.5 completions and Tier 3 singles still have room.
        if !deferred_extra.is_empty() {
            let keep_from = deferred_extra.len().min(8);
            for c in deferred_extra.iter().take(8) {
                if candidates.len() >= limit { break; }
                if seen_words.insert(c.text.clone()) {
                    candidates.push(c.clone());
                }
            }
            deferred_extra.drain(..keep_from);
        }

        // Tier 1.6: Optional user-enabled domain extension packs (strictly lower priority
        // than main dictionary exact matches so everyday Top-1 is never hijacked).
        if !self.domain_t9_index.is_empty() && clean_digits.len() >= 2 && candidates.len() < limit {
            if let Some(bucket) = self.domain_t9_index.get(clean_digits.as_str()) {
                for (word, py, freq) in bucket {
                    if respects_boundaries(py, &required_boundaries)
                        && matches_locked_syllables(py, &effective_locked, false, true)
                        && matches_entry_pins(py, &clean_pins, false)
                        && seen_words.insert(word.clone())
                    {
                        has_any_full_zh = true;
                        candidates.push(Candidate {
                            text: word.clone(),
                            pinyin: py.clone(),
                            consumed_digits: digits.len(),
                            score: *freq,
                        });
                        if candidates.len() >= limit {
                            return LookupResult {
                                candidates,
                                syllables,
                            };
                        }
                    }
                }
            }
        }

        // Tier 1.8: Mixed Chinese-English candidates (for both 26-key exact letters and 9-key T9).
        if effective_locked.is_empty() && required_boundaries.is_empty() && clean_digits.len() >= 2 {
            let all_pinned =
                clean_pins.len() == clean_digits.len() && clean_pins.iter().all(|p| p.is_some());
            let mut mixed_words: Vec<String> = Vec::new();
            let mut insert_at: Option<usize> = None;

            if all_pinned {
                let raw_en: String = clean_pins.iter().filter_map(|p| *p).collect();
                let exact_en = crate::en_dict::en_exact_weight(&raw_en).map(|_| raw_en.clone());
                let clean_full_py = crate::t9::segment_t9_constrained(digits, &[], &clean_pins)
                    .iter()
                    .any(|seg| {
                        !seg.is_empty()
                            && seg.iter().all(|s| s.chars().count() >= 2)
                            && seg.iter().map(|s| s.chars().count()).sum::<usize>() == clean_digits.len()
                    });
                if !has_full_pinyin_zh {
                    if let Some(ref w) = exact_en {
                        mixed_words.push(w.clone());
                    }
                    if raw_en.len() >= 3 {
                        for comp in crate::en_dict::en_completions(&raw_en, 5) {
                            if mixed_words.len() >= 5 {
                                break;
                            }
                            if !mixed_words.contains(&comp) {
                                mixed_words.push(comp);
                            }
                        }
                    }
                    if mixed_words.is_empty() && raw_en.len() >= 2 {
                        if clean_full_py {
                            deferred_extra.push(Candidate {
                                text: raw_en.clone(),
                                pinyin: String::new(),
                                consumed_digits: digits.len(),
                                score: 40_000,
                            });
                        } else {
                            mixed_words.push(raw_en.clone());
                        }
                    }
                    if !mixed_words.is_empty() {
                        let pos = if has_any_full_zh || !candidates.is_empty() {
                            candidates.len()
                        } else {
                            shortcut_count
                        };
                        insert_at = Some(pos);
                    }
                } else if let Some(w) = exact_en {
                    mixed_words.push(w);
                    insert_at = Some((shortcut_count + 3).min(candidates.len()));
                }
            } else {
                let min_w = if clean_digits.len() == 2 || has_any_full_zh {
                    22_000
                } else {
                    16_000
                };
                let t9_limit = if has_any_full_zh { 2 } else { 4 };
                let t9_en = crate::en_dict::en_t9_matches(&clean_digits, &clean_pins, min_w, t9_limit);
                if !t9_en.is_empty() {
                    for (w, _) in t9_en {
                        mixed_words.push(w.to_string());
                    }
                    let pos = if !has_any_full_zh {
                        shortcut_count
                    } else if is_single_syllable {
                        let lead_singles = candidates.iter().take_while(|c| c.text.chars().count() == 1).count();
                        (shortcut_count + lead_singles.max(3)).min(candidates.len())
                    } else {
                        (shortcut_count + 3).min(candidates.len())
                    };
                    insert_at = Some(pos);
                }
            }

            if let Some(mut pos) = insert_at {
                for word in mixed_words {
                    if seen_words.insert(word.clone()) {
                        candidates.insert(
                            pos,
                            Candidate {
                                text: word,
                                pinyin: String::new(),
                                consumed_digits: digits.len(),
                                score: 1_500_000,
                            },
                        );
                        pos += 1;
                    }
                }
                if candidates.len() > limit {
                    candidates.truncate(limit);
                }
                if candidates.len() >= limit {
                    return LookupResult {
                        candidates,
                        syllables,
                    };
                }
            }
        }

        // Tier 2: Prefix-matching multi-syllable phrases + Jianpin prefixes (longest prefix first).
        if clean_digits.len() >= 2 {
            for k in (2..clean_digits.len()).rev() {
                let prefix = &clean_digits[..k];
                let prefix_pins = &clean_pins[..k];
                let mut tier2: Vec<(i64, usize, u32)> = Vec::new();
                let posts =
                    self.lookup_postings(self.t9_keys(), self.t9_postings(), prefix.as_bytes());
                for &id in posts.iter().take(60) {
                    let i = id as usize;
                    let py = self.entry_pinyin(i);
                    if py.contains(' ')
                        && respects_boundaries(py, &required_boundaries)
                        && matches_locked_syllables(py, &effective_locked, false, false)
                        && matches_entry_pins(py, prefix_pins, false)
                    {
                        let eff = self.effective_score_idx(i);
                        let ctx = self.context_transition_boost(
                            prev2_word,
                            prev_ctx,
                            self.entry_word(i),
                            self.entries()[i].freq,
                        );
                        tier2.push((eff as i64 + ctx, i, eff));
                    }
                }
                tier2.sort_by(|a, b| b.0.cmp(&a.0));

                let mut tier2_jp: Vec<(i64, usize, u32)> = Vec::new();
                // Restrict Tier 2 jianpin prefixes to pure-jianpin queries (no full-pinyin match)
                // so full-pinyin inputs like 96636/94222653 are never flooded by unrelated 3-4 char words.
                if !has_full_pinyin_zh && k <= 6 {
                    let jp_posts =
                        self.lookup_postings(self.jp_keys(), self.jp_postings(), prefix.as_bytes());
                    for &id in jp_posts.iter().take(60) {
                        let i = id as usize;
                        let py = self.entry_pinyin(i);
                        let syl_cnt = py_syllable_count(py);
                        if respects_jianpin_boundaries(syl_cnt, &required_boundaries)
                            && matches_locked_syllables(py, &effective_locked, true, false)
                            && matches_entry_pins(py, prefix_pins, true)
                        {
                            let eff = self.effective_score_idx(i);
                            let ctx = self.context_transition_boost(
                                prev2_word,
                                prev_ctx,
                                self.entry_word(i),
                                self.entries()[i].freq,
                            );
                            tier2_jp.push((eff as i64 + ctx * 6 / 10, i, eff));
                        }
                    }
                    tier2_jp.sort_by(|a, b| b.0.cmp(&a.0));
                    tier2_jp.truncate(12);
                }

                let consumed = raw_consumed_len(digits, k);
                for (_, i, score) in tier2.into_iter().chain(tier2_jp.into_iter()) {
                    let word = self.entry_word(i);
                    if seen_words.insert(word.to_string()) {
                        candidates.push(Candidate {
                            text: word.to_string(),
                            pinyin: self.entry_pinyin(i).to_string(),
                            consumed_digits: consumed,
                            score,
                        });
                        if candidates.len() >= limit {
                            return LookupResult {
                                candidates,
                                syllables,
                            };
                        }
                    }
                }
            }
        }

        // Tier 2.5: Fast 1-digit (and light 2-digit) forward completion ("边打边看") so typing
        // e.g. 942692 surfaces 现在 before Tier 3 dumps single characters.
        if clean_digits.len() >= 3 && candidates.len() < limit {
            let clean_bytes = clean_digits.as_bytes();
            let lo = self.t9_keys().partition_point(|k| self.key_bytes(k) < clean_bytes);
            let mut fwd: Vec<(i64, usize, u32)> = Vec::new();
            let mut scanned_fwd = 0usize;
            for key in &self.t9_keys()[lo..] {
                let kb = self.key_bytes(key);
                if !kb.starts_with(clean_bytes) {
                    break;
                }
                let extra = kb.len().saturating_sub(clean_bytes.len());
                if extra == 0 || extra > 2 {
                    continue;
                }
                let ps = key.post_start as usize;
                let pe = ps + (key.post_len as usize);
                for &id in self.t9_postings()[ps..pe].iter().take(12) {
                    let i = id as usize;
                    let py = self.entry_pinyin(i);
                    if !py.contains(' ') && extra > 1 {
                        continue;
                    }
                    if respects_boundaries(py, &required_boundaries)
                        && matches_locked_syllables(py, &effective_locked, false, false)
                        && matches_entry_pins(py, &clean_pins, false)
                    {
                        let eff = self.effective_score_idx(i);
                        if eff < 62_000 {
                            continue;
                        }
                        let ctx = self.context_transition_boost(
                            prev2_word,
                            prev_ctx,
                            self.entry_word(i),
                            self.entries()[i].freq,
                        );
                        let phrase_bonus = if py.contains(' ') { 2_500 } else { 0 };
                        let rank =
                            (eff as i64) + ctx + phrase_bonus - (extra as i64) * 2_200;
                        fwd.push((rank, i, eff));
                    }
                }
                scanned_fwd += 1;
                if scanned_fwd >= 80 || fwd.len() >= 120 {
                    break;
                }
            }
            fwd.sort_by(|a, b| b.0.cmp(&a.0));
            let mut inserted_early = 0usize;
            let insert_base = (shortcut_count + 4).min(candidates.len());
            for (_, i, score) in fwd.into_iter().take(12) {
                let word = self.entry_word(i);
                let cand = Candidate {
                    text: word.to_string(),
                    pinyin: self.entry_pinyin(i).to_string(),
                    consumed_digits: digits.len(),
                    score,
                };
                let promote = clean_digits.len() >= 4
                    && inserted_early < 2
                    && score >= 78_000
                    && pinyin_to_t9_digits(&cand.pinyin).len() == clean_digits.len() + 1;
                if promote {
                    if let Some(old_pos) = candidates.iter().position(|c| c.text == cand.text) {
                        if old_pos >= insert_base + inserted_early {
                            let existing = candidates.remove(old_pos);
                            let pos = (insert_base + inserted_early).min(candidates.len());
                            candidates.insert(pos, existing);
                            inserted_early += 1;
                        }
                        continue;
                    }
                }
                if seen_words.insert(word.to_string()) {
                    if promote {
                        let pos = (insert_base + inserted_early).min(candidates.len());
                        candidates.insert(pos, cand);
                        inserted_early += 1;
                    } else {
                        candidates.push(cand);
                    }
                    if candidates.len() >= limit {
                        candidates.truncate(limit);
                        return LookupResult {
                            candidates,
                            syllables,
                        };
                    }
                }
            }
        }

        for c in deferred_extra {
            if candidates.len() >= limit { break; }
            if seen_words.insert(c.text.clone()) {
                candidates.push(c);
            }
        }

        // Tier 3: Leading-syllable single characters + single-letter initial fallback (for Jianpin).
        let leading_syls: Vec<&str> = match effective_locked.first().copied() {
            Some(locked) if locked.len() >= 2 => {
                if syllables.iter().any(|s| s == locked) {
                    vec![locked]
                } else {
                    Vec::new()
                }
            }
            Some(locked_char) => syllables
                .iter()
                .map(|s| s.as_str())
                .filter(|s| {
                    (s.len() >= 2 || matches!(*s, "a" | "e" | "o"))
                        && s.starts_with(locked_char)
                })
                .collect(),
            None => syllables
                .iter()
                .map(|s| s.as_str())
                .filter(|s| s.len() >= 2 || matches!(*s, "a" | "e" | "o"))
                .collect(),
        };

        let mut tier3: Vec<(usize, i64, u32, usize)> = Vec::new();
        for syl in leading_syls {
            let syl_t9_len = pinyin_to_t9_digits(syl).len();
            for &id in self.lookup_postings(self.py_keys(), self.py_postings(), syl.as_bytes()) {
                let i = id as usize;
                if self.entry_word(i).chars().count() == 1 {
                    let eff = self.effective_score_idx(i);
                    let ctx = self.context_transition_boost(
                        prev2_word,
                        prev_ctx,
                        self.entry_word(i),
                        self.entries()[i].freq,
                    );
                    tier3.push((syl_t9_len, eff as i64 + ctx, eff, i));
                }
            }
        }
        let first_chunk_len = digits
            .trim_start_matches('\'')
            .split('\'')
            .next()
            .map_or(0, |s| s.chars().filter(|c| ('2'..='9').contains(c)).count());
        let need_initial_fallback = matches!(effective_locked.first(), Some(l) if l.len() == 1)
            || tier3.is_empty()
            || first_chunk_len == 1;
        if need_initial_fallback && tier3.len() < limit {
            let initial_filters: Vec<&str> = match effective_locked.first().copied() {
                Some(locked) if locked.len() >= 2 => Vec::new(),
                Some(locked_char) => vec![locked_char],
                None => syllables
                    .iter()
                    .map(|s| s.as_str())
                    .filter(|s| s.len() == 1 && !matches!(*s, "a" | "e" | "o"))
                    .collect(),
            };
            for init in initial_filters {
                let ib = init.as_bytes();
                let lo = self.py_keys().partition_point(|k| self.key_bytes(k) < ib);
                let mut scanned = 0usize;
                for key in &self.py_keys()[lo..] {
                    let kb = self.key_bytes(key);
                    if !kb.starts_with(ib) {
                        break;
                    }
                    if kb.contains(&b' ') {
                        continue;
                    }
                    let ps = key.post_start as usize;
                    let pe = ps + (key.post_len as usize);
                    for &id in self.py_postings()[ps..pe].iter().take(24) {
                        let i = id as usize;
                        if self.entry_word(i).chars().count() == 1 {
                            let eff = self.effective_score_idx(i);
                            let ctx = self.context_transition_boost(
                                prev2_word,
                                prev_ctx,
                                self.entry_word(i),
                                self.entries()[i].freq,
                            );
                            tier3.push((1, eff as i64 + ctx, eff, i));
                        }
                    }
                    scanned += 1;
                    if scanned >= 40 {
                        break;
                    }
                }
            }
        }
        tier3.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));
        for (syl_t9_len, _, score, i) in tier3 {
            let word = self.entry_word(i);
            if seen_words.insert(word.to_string()) {
                candidates.push(Candidate {
                    text: word.to_string(),
                    pinyin: self.entry_pinyin(i).to_string(),
                    consumed_digits: raw_consumed_len(digits, syl_t9_len),
                    score,
                });
                if candidates.len() >= limit {
                    return LookupResult {
                        candidates,
                        syllables,
                    };
                }
            }
        }

        // Tier 4: Prefix-completion fallback for incomplete syllables (O(log K) partition scan).
        let clean_bytes = clean_digits.as_bytes();
        let lo = self.t9_keys().partition_point(|k| self.key_bytes(k) < clean_bytes);
        let mut tier4: Vec<(i64, usize, u32)> = Vec::new();
        let mut scanned = 0usize;
        for key in &self.t9_keys()[lo..] {
            let kb = self.key_bytes(key);
            if !kb.starts_with(clean_bytes) {
                break;
            }
            if kb == clean_bytes {
                continue;
            }
            let ps = key.post_start as usize;
            let pe = ps + (key.post_len as usize);
            for &id in self.t9_postings()[ps..pe].iter().take(12) {
                let i = id as usize;
                let py = self.entry_pinyin(i);
                if respects_boundaries(py, &required_boundaries)
                    && matches_locked_syllables(py, &effective_locked, false, false)
                    && matches_entry_pins(py, &clean_pins, false)
                {
                    let extra_len = (kb.len().saturating_sub(clean_bytes.len())) as i64;
                    let eff = self.effective_score_idx(i);
                    let char_bonus = if !py.contains(' ') { 4_000 } else { 0 };
                    let rank = (eff as i64) + char_bonus - extra_len * 2_500;
                    tier4.push((rank, i, eff));
                    if tier4.len() >= 250 {
                        break;
                    }
                }
                scanned += 1;
                if scanned >= 2000 {
                    break;
                }
            }
            if tier4.len() >= 250 || scanned >= 2000 {
                break;
            }
        }
        tier4.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, i, score) in tier4 {
            let word = self.entry_word(i);
            if seen_words.insert(word.to_string()) {
                candidates.push(Candidate {
                    text: word.to_string(),
                    pinyin: self.entry_pinyin(i).to_string(),
                    consumed_digits: digits.len(),
                    score,
                });
                if candidates.len() >= limit {
                    break;
                }
            }
        }

        LookupResult {
            candidates,
            syllables,
        }
    }

    /// Segment-graph match for partial-syllable (简全混) queries such as `haox` -> `hao` + `x`.
    /// Non-last segments must be complete syllables matching exact span digits and pins;
    /// only the final segment may be an incomplete syllable prefix. Returns top entries by freq.
    fn match_partial_syllable_words(
        &self,
        digits_len: usize,
        clean_digits: &str,
        clean_pins: &[Option<char>],
        required_boundaries: &[usize],
        prev2_word: Option<&str>,
        prev_ctx: Option<(&str, Option<u32>)>,
    ) -> Vec<(f64, usize, u32)> {
        let n = clean_digits.len();
        if n < 2 || n > 32 {
            return Vec::new();
        }
        // Precompute valid full-syllable spans (start, end) over clean_digits for fast DP pruning.
        let mut full_next: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for pos in 0..n {
            for end in (pos + 1)..=n.min(pos + 6) {
                let span = &clean_digits[pos..end];
                if required_boundaries.iter().any(|&b| b > pos && b < end) {
                    continue;
                }
                // Only include spans that correspond to at least one valid full syllable matching pins.
                let has_syl = crate::t9::matching_syllables_for_prefix_with_pins(span, &clean_pins[pos..end])
                    .into_iter()
                    .any(|s| pinyin_to_t9_digits(s) == span);
                if has_syl {
                    full_next[pos].push(end);
                }
            }
        }

        let mut found: Vec<(f64, usize, u32)> = Vec::new();
        let keys = self.t9_keys();
        let lo = keys.partition_point(|k| self.key_bytes(k) < clean_digits.as_bytes());
        let mut postings_scanned = 0usize;
        for key in &keys[lo..] {
            let kb = self.key_bytes(key);
            if !kb.starts_with(clean_digits.as_bytes()) {
                break;
            }
            if kb == clean_digits.as_bytes() {
                // Exact full-length keys belong to exact pool; still evaluate below only if partial path matches.
            }
            let ps = key.post_start as usize;
            let pe = (ps + key.post_len as usize).min(self.t9_postings().len());
            for &id in &self.t9_postings()[ps..pe.min(ps + 12)] {
                postings_scanned += 1;
                if postings_scanned > 6_000 || found.len() >= 200 {
                    break;
                }
                let i = id as usize;
                let py = self.entry_pinyin(i);
                if !py.contains(' ') { continue; }
                if !respects_boundaries(py, required_boundaries)
                    || !matches_entry_pins(py, clean_pins, false)
                    || !matches_locked_syllables(py, &[], false, false)
                {
                    continue;
                }
                if !py_matches_seg_mix(py, clean_digits, clean_pins, &full_next, required_boundaries) {
                    continue;
                }
                // Skip if input is just exact full-length digits with no partial last segment matched.
                let eff = self.effective_score_idx(i);
                let ctx = self.context_transition_boost(prev2_word, prev_ctx, self.entry_word(i), self.entries()[i].freq);
                let sc = (eff as f64 + ctx as f64) / 10_000.0 - DICT_LOG10_OFFSET;
                found.push((sc, i, eff));
            }
            if postings_scanned > 6_000 || found.len() >= 200 {
                break;
            }
        }
        found.sort_by(|a, b| b.0.total_cmp(&a.0));
        found.truncate(80);
        let _ = digits_len;
        found
    }

    #[inline]
    fn read_u32_off(&self, off: usize) -> u32 {
        u32::from_le_bytes(self.buf[off..off + 4].try_into().unwrap())
    }

    fn trigram_top(&self, p2_id: u32, p1_id: u32, k: usize, out: &mut Vec<(u32, f64)>) {
        out.clear();
        if self.tri_ctx_count == 0 || k == 0 {
            return;
        }
        let ctx_base = self.tri_ctx_r.start;
        let mut lo = 0usize;
        let mut hi = self.tri_ctx_count;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let o = ctx_base + mid * 16;
            if (self.read_u32_off(o), self.read_u32_off(o + 4)) < (p2_id, p1_id) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo >= self.tri_ctx_count {
            return;
        }
        let o = ctx_base + lo * 16;
        if self.read_u32_off(o) != p2_id || self.read_u32_off(o + 4) != p1_id {
            return;
        }
        let start = self.read_u32_off(o + 8) as usize;
        let len = self.read_u32_off(o + 12) as usize;
        for j in 0..len.min(k) {
            let idx = start + j;
            let nxt_off = self.tri_next_r.start + idx * 4;
            let q_off = self.tri_q_r.start + idx * 2;
            let q = i16::from_le_bytes(self.buf[q_off..q_off + 2].try_into().unwrap());
            out.push((self.read_u32_off(nxt_off), (q as f64) / 1000.0));
        }
    }

    fn bigram_top_successors(&self, w1_id: u32, k: usize, out: &mut Vec<(u32, f64)>) {
        out.clear();
        let bo = self.bigram_offsets();
        if (w1_id as usize) + 1 >= bo.len() {
            return;
        }
        let s = bo[w1_id as usize] as usize;
        let e = bo[w1_id as usize + 1] as usize;
        if s >= e || e > self.bigram_next().len() {
            return;
        }
        let nexts = self.bigram_next();
        let qs = self.bigram_log10_q();
        for j in s..e {
            let val = qs[j] as f64 / 1000.0;
            if out.len() < k {
                out.push((nexts[j], val));
                if out.len() == k {
                    out.sort_by(|a, b| b.1.total_cmp(&a.1));
                }
            } else if val > out[k - 1].1 {
                out[k - 1] = (nexts[j], val);
                out.sort_by(|a, b| b.1.total_cmp(&a.1));
            }
        }
    }

    fn prefix_completion_phrases(
        &self,
        digits_len: usize,
        clean_digits: &str,
        clean_pins: &[Option<char>],
        seen: &HashSet<String>,
        max_out: usize,
    ) -> Vec<Candidate> {
        let mut found: Vec<(u32, usize)> = Vec::new(); // (rank_score, idx)
        if clean_digits.len() < 2 {
            return Vec::new();
        }
        let keys = self.t9_keys();
        let lo = keys.partition_point(|k| self.key_bytes(k) < clean_digits.as_bytes());
        let mut p_scanned = 0usize;
        for key in &keys[lo..] {
            let kb = self.key_bytes(key);
            if !kb.starts_with(clean_digits.as_bytes()) {
                break;
            }
            let extra = kb.len().saturating_sub(clean_digits.len());
            if extra == 0 || extra > 18 {
                continue;
            }
            let ps = key.post_start as usize;
            let pe = (ps + key.post_len as usize).min(self.t9_postings().len());
            p_scanned += 1;
            for &id in &self.t9_postings()[ps..pe.min(ps + 6)] {
                p_scanned += 1;
                let i = id as usize;
                let py = self.entry_pinyin(i);
                if py.contains(' ') && matches_entry_pins(py, clean_pins, false) {
                    let eff = self.effective_score_idx(i);
                    // Penalize distant completions (librime-style completion penalty) so near,
                    // high-frequency continuations lead far-away high-freq phrases.
                    let dist_pen = (extra as u32).saturating_mul(if self.is_log_prob_scale { 600 } else { 400 });
                    let rank_score = eff.saturating_sub(dist_pen);
                    found.push((rank_score, i));
                }
                if p_scanned > 4_500 { break; }
            }
            if p_scanned > 4_500 { break; }
        }
        found.sort_by(|a, b| b.0.cmp(&a.0));
        let mut out = Vec::new();
        let mut seen_pref: HashSet<&str> = HashSet::new();
        for (_, i) in found {
            let w = self.entry_word(i);
            if seen.contains(w) || !seen_pref.insert(w) {
                continue;
            }
            out.push(Candidate {
                text: w.to_string(),
                pinyin: self.entry_pinyin(i).to_string(),
                consumed_digits: digits_len,
                score: self.effective_score_idx(i),
            });
            if out.len() >= max_out {
                break;
            }
        }
        out
    }

    /// LM continuation: starting from words matching the input, roll forward along
    /// trigram/bigram contexts to predict complete multi-word sentences longer than the input.
    pub fn predict_sentences(
        &self,
        digits: &str,
        clean_digits: &str,
        clean_pins: &[Option<char>],
        prev_word: Option<&str>,
        max_out: usize,
    ) -> Vec<Candidate> {
        struct State<'a> {
            words: Vec<&'a str>,
            last_wid: Option<u32>,
            prev2_wid: Option<u32>,
            score: f64,
            chars: usize,
        }

        if clean_digits.len() < 2 || clean_digits.len() > 40 || max_out == 0 {
            return Vec::new();
        }
        let mut starts: Vec<(&str, u32)> = Vec::new();
        let mut seen_start: HashSet<&str> = HashSet::new();
        for &id in self
            .lookup_postings(self.t9_keys(), self.t9_postings(), clean_digits.as_bytes())
            .iter()
            .take(40)
        {
            let i = id as usize;
            if matches_entry_pins(self.entry_pinyin(i), clean_pins, false) {
                let w = self.entry_word(i);
                if seen_start.insert(w) {
                    starts.push((w, self.entries()[i].freq));
                    if starts.len() >= 10 {
                        break;
                    }
                }
            }
        }

        let keys = self.t9_keys();
        let lo = keys.partition_point(|k| self.key_bytes(k) < clean_digits.as_bytes());
        let mut scanned = 0usize;
        for key in &keys[lo..] {
            let kb = self.key_bytes(key);
            if !kb.starts_with(clean_digits.as_bytes()) {
                break;
            }
            let extra = kb.len().saturating_sub(clean_digits.len());
            scanned += 1;
            if scanned > 200 {
                break;
            }
            if extra == 0 || extra > 10 {
                continue;
            }
            let ps = key.post_start as usize;
            let pe = (ps + key.post_len as usize).min(self.t9_postings().len());
            for &id in &self.t9_postings()[ps..pe.min(ps + 4)] {
                let i = id as usize;
                if matches_entry_pins(self.entry_pinyin(i), clean_pins, false) {
                    let w = self.entry_word(i);
                    if seen_start.insert(w) {
                        starts.push((w, self.entries()[i].freq.saturating_sub(3000)));
                    }
                }
            }
            if starts.len() >= 32 {
                break;
            }
        }

        starts.sort_by(|a, b| b.1.cmp(&a.1));
        starts.truncate(16);
        if starts.is_empty() {
            return Vec::new();
        }

        let mut beam: Vec<State<'_>> = starts
            .iter()
            .map(|&(w, freq)| State {
                words: vec![w],
                last_wid: self.word_id(w),
                prev2_wid: prev_word.and_then(|pw| self.word_id(pw)),
                score: 0.8 * (freq as f64 / 10_000.0 - DICT_LOG10_OFFSET),
                chars: w.chars().count(),
            })
            .collect();
        beam.truncate(10);

        let mut finished: Vec<(f64, Vec<&str>)> = Vec::new();
        let mut tri_buf: Vec<(u32, f64)> = Vec::with_capacity(12);
        let mut bi_buf: Vec<(u32, f64)> = Vec::with_capacity(12);
        const MAX_STEPS: usize = 6;

        for _step in 0..MAX_STEPS {
            let mut next_beam: Vec<State<'_>> = Vec::new();
            for st in &beam {
                let Some(lwid) = st.last_wid else {
                    continue;
                };
                tri_buf.clear();
                if let Some(p2) = st.prev2_wid {
                    self.trigram_top(p2, lwid, 10, &mut tri_buf);
                }
                bi_buf.clear();
                self.bigram_top_successors(lwid, 12, &mut bi_buf);

                let mut succ: Vec<(u32, Option<f64>, f64)> = Vec::with_capacity(20);
                for &(nid, tri_ll) in &tri_buf {
                    succ.push((nid, Some(tri_ll), 0.0));
                }
                for &(nid, bi_ll) in &bi_buf {
                    if let Some(slot) = succ.iter_mut().find(|x| x.0 == nid) {
                        slot.2 = bi_ll;
                    } else if succ.len() < 16 {
                        succ.push((nid, None, bi_ll));
                    }
                }

                let last_word = *st.words.last().unwrap();
                for (nid, tri_opt, bi_ll_raw) in succ {
                    let w = self.word_by_id(nid);
                    if w.is_empty() || w == last_word || is_punctuation_only(w) || st.words.contains(&w) {
                        continue;
                    }
                    if st.words.len() >= 2 && st.words[st.words.len() - 2] == w {
                        continue;
                    }
                    let mf = self.word_keys().get(nid as usize).map(|wk| wk.max_freq).unwrap_or(62_000);
                    let uni_ll = mf as f64 / 10_000.0 - DICT_LOG10_OFFSET;
                    let uni_p = 10f64.powf(uni_ll).max(1e-12);
                    let bi_p = if bi_ll_raw != 0.0 || tri_opt.is_none() {
                        10f64.powf(bi_ll_raw).max(0.0)
                    } else {
                        0.0
                    };
                    let p_est = match tri_opt {
                        Some(tll) => {
                            let tp = 10f64.powf(tll).max(0.0);
                            let b = if bi_p > 0.0 { bi_p } else { uni_p };
                            0.62 * tp + 0.26 * b + 0.12 * uni_p
                        }
                        None => {
                            if bi_p > 0.0 {
                                0.80 * bi_p + 0.20 * uni_p
                            } else {
                                0.22 * uni_p
                            }
                        }
                    };
                    let step_ll = p_est.max(1e-12).log10();
                    let mut nw = st.words.clone();
                    nw.push(w);
                    let nchars = st.chars + w.chars().count();
                    let nscore = st.score + step_ll;
                    if nchars >= 7 && nw.len() >= 2 {
                        finished.push((nscore + 0.22 * nchars as f64, nw.clone()));
                    }
                    next_beam.push(State {
                        words: nw,
                        last_wid: Some(nid),
                        prev2_wid: Some(lwid),
                        score: nscore,
                        chars: nchars,
                    });
                }
            }
            next_beam.sort_by(|a, b| b.score.total_cmp(&a.score));
            let mut dedup: HashSet<(u32, u32)> = HashSet::new();
            beam = next_beam
                .into_iter()
                .filter(|s| dedup.insert((s.last_wid.unwrap_or(u32::MAX), s.prev2_wid.unwrap_or(u32::MAX))))
                .take(10)
                .collect();
            if beam.is_empty() {
                break;
            }
        }

        finished.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut out = Vec::new();
        let mut seen_text: HashSet<String> = HashSet::new();
        for (rank_sc, ws) in finished {
            if !ws.iter().all(|w| self.word_freq(w).unwrap_or(60_000) >= 48_000) {
                continue;
            }
            let text: String = ws.iter().copied().collect();
            if text.chars().count() < 6 || !seen_text.insert(text.clone()) {
                continue;
            }
            out.push(Candidate {
                text,
                pinyin: String::new(),
                consumed_digits: digits.len(),
                score: (rank_sc + 40.0).clamp(1.0, u32::MAX as f64) as u32,
            });
            if out.len() >= max_out {
                break;
            }
        }
        out
    }

    fn viterbi_sentences(
        &self,
        raw_digits: &str,
        clean_digits: &str,
        required_boundaries: &[usize],
        effective_locked: &[&str],
        clean_pins: &[Option<char>],
        prev_ctx: Option<(&str, Option<u32>)>,
    ) -> Vec<(Candidate, f64)> {
        const BEAM: usize = 24;
        const MAX_WORD_DIGITS: usize = 20;
        const MAX_TRANSITIONS: usize = 140_000;
        const FNV_OFFSET: u64 = 0xcbf29ce484222325;
        let n = clean_digits.len();
        let mut dp: Vec<Vec<DpNode<'_>>> = vec![Vec::new(); n + 1];
        let (init_word, init_wid) = match prev_ctx {
            Some((w, wid)) => (w, wid),
            None => ("", None),
        };
        dp[0].push(DpNode {
            prev_pos: u16::MAX,
            prev_idx: 0,
            word: init_word,
            pinyin: "",
            word_id: init_wid,
            score: 0.0,
            path_hash: FNV_OFFSET,
            word_count: 0,
            locked_consumed: 0,
        });

        let has_user_bigrams = !self.user_bigrams.is_empty();
        let mut bg_buf = String::with_capacity(32);
        let mut pair_buf = String::with_capacity(24);
        let mut valid_words: Vec<(&str, &str, u32, usize, Option<u32>, f64)> = Vec::with_capacity(28);
        let mut seen_span_ids: HashSet<usize> = HashSet::new();
        let mut py_count_buf: Vec<(&str, usize)> = Vec::with_capacity(32);

        let mut budget = MAX_TRANSITIONS;
        'outer_dp: for pos in 0..n {
            if budget == 0 {
                break 'outer_dp;
            }
            if dp[pos].is_empty() {
                continue;
            }
            if dp[pos].len() > BEAM {
                prune_sentence_beam(&mut dp[pos], BEAM);
            }
            let max_end = (pos + MAX_WORD_DIGITS).min(n);

            for end in (pos + 1)..=max_end {
                let span_digits = &clean_digits[pos..end];
                let posts = self.lookup_postings(
                    &self.t9_keys(),
                    &self.t9_postings(),
                    span_digits.as_bytes(),
                );

                // Fast diverse span sampling without per-span HashMap allocations.
                // Postings are pre-sorted by frequency descending, so first matches lead.
                // Keep caps consistent regardless of locked_syllables so tapping an already-matching
                // leading syllable never mysteriously resurrects previously pruned homophones.
                valid_words.clear();
                py_count_buf.clear();
                let span_word_cap: usize = 26;
                let scan_limit: usize = posts.len().min(180);
                for &id in posts.iter().take(scan_limit) {
                    let i = id as usize;
                    let py = self.entry_pinyin(i);
                    if !respects_span_boundaries(py, pos, end, required_boundaries) {
                        continue;
                    }
                    if !matches_entry_pins(py, &clean_pins[pos..end], false) {
                        continue;
                    }
                    let per_py_cap: usize = if py.contains(' ') { 3 } else { 5 };
                    if let Some(slot) = py_count_buf.iter_mut().find(|(k, _)| *k == py) {
                        if slot.1 >= per_py_cap {
                            continue;
                        }
                        slot.1 += 1;
                    } else {
                        py_count_buf.push((py, 1));
                    }
                    let eff = self.effective_score_idx(i);
                    let syl_cnt = py_syllable_count(py);
                    let w = self.entry_word(i);
                    let cur_wid = self.word_id(w).filter(|&wid| {
                        // Secondary/minor single-char readings (e.g. 不=fou, 是=ti, 的=di, 了=liao)
                        // must not steal the primary reading's Bigrams (e.g. 不(bu)->知道).
                        syl_cnt > 1
                            || eff.saturating_add(10_000) >= self.word_keys()[wid as usize].max_freq
                    });
                    valid_words.push((w, py, eff, syl_cnt, cur_wid, 0.0));
                    if valid_words.len() >= span_word_cap {
                        break;
                    }
                }
                valid_words.sort_by(|a, b| b.2.cmp(&a.2));

                // Inject matching full-pinyin user phrases as lattice edges so personal phrases
                // participate inside multi-word sentences.
                for up in &self.user_phrases {
                    if up.t9_digits == span_digits
                        && respects_span_boundaries(&up.pinyin, pos, end, required_boundaries)
                        && matches_entry_pins(&up.pinyin, &clean_pins[pos..end], false)
                    {
                        let dyn_boost =
                            compute_dynamic_unigram_boost(up.count, up.last_tick, self.user_tick);
                        let eff = 85_000u32.saturating_add(dyn_boost);
                        let syl_cnt = py_syllable_count(&up.pinyin);
                        let cur_wid = self.word_id(&up.word);
                        if !valid_words
                            .iter()
                            .any(|&(w, py, _, _, _, _)| w == up.word && py == up.pinyin)
                        {
                            valid_words.push((
                                up.word.as_str(),
                                up.pinyin.as_str(),
                                eff,
                                syl_cnt,
                                cur_wid,
                                0.0,
                            ));
                        }
                    }
                }

                if self.fuzzy_pinyin
                    && valid_words.is_empty()
                    && span_digits.len() <= 10
                    && clean_pins[pos..end].iter().all(|p| p.is_none())
                {
                    for variant in expand_fuzzy_t9_variants(span_digits, 6) {
                        for &id in self
                            .lookup_postings(self.t9_keys(), self.t9_postings(), variant.as_bytes())
                            .iter()
                            .take(16)
                        {
                            let i = id as usize;
                            if !seen_span_ids.insert(i) {
                                continue;
                            }
                            let py = self.entry_pinyin(i);
                            if !respects_span_boundaries(py, pos, end, required_boundaries) {
                                continue;
                            }
                            if pinyin_fuzzy_matches_digits(py, span_digits, &[]) {
                                let syl_cnt = py_syllable_count(py);
                                let w = self.entry_word(i);
                                let cur_wid = self.word_id(w);
                                valid_words.push((
                                    w,
                                    py,
                                    self.effective_score_idx(i),
                                    syl_cnt,
                                    cur_wid,
                                    -1.5,
                                ));
                                if valid_words.len() >= 10 {
                                    break;
                                }
                            }
                        }
                        if valid_words.len() >= 10 {
                            break;
                        }
                    }
                }
                if valid_words.is_empty() {
                    continue;
                }

                let (left, right) = dp.split_at_mut(pos + 1);
                let prev_paths = &left[pos];
                let target_beam = &mut right[end - pos - 1];

                for (p_idx, prev) in prev_paths.iter().enumerate() {
                    for &(word, py, eff_score, syl_cnt, cur_wid, fuzzy_penalty) in &valid_words {
                        if budget == 0 {
                            break 'outer_dp;
                        }
                        budget -= 1;
                        if !matches_locked_at(py, prev.locked_consumed as usize, effective_locked, false) {
                            continue;
                        }
                        let step_score = if self.is_log_prob_scale {
                            let unigram_ll = (eff_score as f64) / 10000.0 - DICT_LOG10_OFFSET;
                            let word_penalty = if syl_cnt <= 1 { -0.75 } else { -0.12 };
                            let trans_ll = if prev.word.is_empty() {
                                unigram_ll
                            } else if prev.word_count == 0 {
                                // Cross-sentence boundary from previously committed word:
                                // allow a genuine bigram to gently boost, but never apply a -1.25
                                // backoff penalty when the user starts a new clause/topic.
                                let user_bg = if has_user_bigrams {
                                    bg_buf.clear();
                                    bg_buf.push_str(prev.word);
                                    bg_buf.push('\t');
                                    bg_buf.push_str(word);
                                    self.user_bigrams.get(bg_buf.as_str()).copied()
                                } else {
                                    None
                                };
                                if let Some((cnt, lt)) = user_bg {
                                    let eff_cnt = if self.smart_memory_enabled {
                                        (cnt as f64)
                                            * 0.5_f64.powf(
                                                self.user_tick.saturating_sub(lt) as f64 / 800.0,
                                            )
                                    } else {
                                        cnt as f64
                                    };
                                    (unigram_ll + 0.8 + eff_cnt.min(8.0) * 0.08).min(-0.15)
                                } else if let Some(bg_ll) = prev
                                    .word_id
                                    .zip(cur_wid)
                                    .and_then(|(pid, cid)| self.bigram_log10(pid, cid))
                                {
                                    bg_ll.max(unigram_ll).min(unigram_ll + 0.85)
                                } else if static_bigrams_for(prev.word).contains(&word) {
                                    (unigram_ll + 0.65).min(-0.35)
                                } else {
                                    unigram_ll
                                }
                            } else {
                                let user_bg = if has_user_bigrams {
                                    bg_buf.clear();
                                    bg_buf.push_str(prev.word);
                                    bg_buf.push('\t');
                                    bg_buf.push_str(word);
                                    self.user_bigrams.get(bg_buf.as_str()).copied()
                                } else {
                                    None
                                };
                                if let Some((cnt, lt)) = user_bg {
                                    let eff_cnt = if self.smart_memory_enabled {
                                        (cnt as f64)
                                            * 0.5_f64.powf(
                                                self.user_tick.saturating_sub(lt) as f64 / 800.0,
                                            )
                                    } else {
                                        cnt as f64
                                    };
                                    (unigram_ll + 1.5 + eff_cnt.min(8.0) * 0.12).min(-0.15)
                                } else if let Some(bg_ll) = prev
                                    .word_id
                                    .zip(cur_wid)
                                    .and_then(|(pid, cid)| self.bigram_log10(pid, cid))
                                {
                                    bg_ll
                                } else if static_bigrams_for(prev.word).contains(&word) {
                                    (unigram_ll + 1.1).min(-0.35)
                                } else if prev.word.chars().count() + word.chars().count() <= 4 && {
                                    pair_buf.clear();
                                    pair_buf.push_str(prev.word);
                                    pair_buf.push_str(word);
                                    self.word_freq(pair_buf.as_str()).is_some()
                                } {
                                    (unigram_ll + 0.35).min(-0.8)
                                } else {
                                    unigram_ll - 1.25
                                }
                            };
                            trans_ll + word_penalty + fuzzy_penalty
                        } else {
                            let unigram_ll = ((eff_score as f64) + 10.0).ln() - 11.5;
                            let word_penalty = -2.2;
                            let lm_bonus = if prev.word.is_empty() {
                                0.0
                            } else {
                                let user_bg = if has_user_bigrams {
                                    bg_buf.clear();
                                    bg_buf.push_str(prev.word);
                                    bg_buf.push('\t');
                                    bg_buf.push_str(word);
                                    self.user_bigrams.get(bg_buf.as_str()).copied()
                                } else {
                                    None
                                };
                                if let Some((cnt, lt)) = user_bg {
                                    let eff_cnt = if self.smart_memory_enabled {
                                        (cnt as f64)
                                            * 0.5_f64.powf(
                                                self.user_tick.saturating_sub(lt) as f64 / 800.0,
                                            )
                                    } else {
                                        cnt as f64
                                    };
                                    2.2 + eff_cnt.min(8.0) * 0.15
                                } else if static_bigrams_for(prev.word).contains(&word) {
                                    2.4
                                } else {
                                    pair_buf.clear();
                                    pair_buf.push_str(prev.word);
                                    pair_buf.push_str(word);
                                    if self.word_freq(pair_buf.as_str()).is_some() {
                                        1.5
                                    } else {
                                        0.0
                                    }
                                }
                            };
                            unigram_ll + word_penalty + lm_bonus + fuzzy_penalty
                        };
                        let next_locked =
                            (prev.locked_consumed as usize + syl_cnt).min(effective_locked.len());
                        target_beam.push(DpNode {
                            prev_pos: pos as u16,
                            prev_idx: p_idx as u16,
                            word,
                            pinyin: py,
                            word_id: cur_wid,
                            score: prev.score + step_score,
                            path_hash: fnv_mix_word(prev.path_hash, word),
                            word_count: prev.word_count.saturating_add(1),
                            locked_consumed: next_locked as u16,
                        });
                    }
                }
                if target_beam.len() > BEAM * 4 {
                    prune_sentence_beam(target_beam, BEAM);
                }
            }
        }

        let mut out_fallback: Vec<(String, String, f64)> = Vec::new();
        prune_sentence_beam(&mut dp[n], BEAM);
        if dp[n].is_empty() {
            // Greedy fallback chain so budget exhaustion can never drop all sentence candidates.
            let mut cur_pos = 0usize;
            let mut chain: Vec<(usize, usize, &str, &str, Option<u32>, f64, u16)> = Vec::new();
            while cur_pos < n {
                let max_end = (cur_pos + MAX_WORD_DIGITS).min(n);
                let mut best: Option<(usize, &str, &str, u32, usize)> = None;
                for end in (cur_pos + 1)..=max_end {
                    let posts = self.lookup_postings(self.t9_keys(), self.t9_postings(), clean_digits[cur_pos..end].as_bytes());
                    for &id in posts.iter().take(24) {
                        let i = id as usize;
                        let py = self.entry_pinyin(i);
                        if !matches_entry_pins(py, &clean_pins[cur_pos..end], false) {
                            continue;
                        }
                        if !respects_span_boundaries(py, cur_pos, end, required_boundaries) {
                            continue;
                        }
                        let syls = py_syllable_count(py);
                        let cand_rank = self.entries()[i].freq + (syls as u32) * 800;
                        let cur_best_rank = best.map(|b| b.3 + (b.4 as u32) * 800).unwrap_or(0);
                        if best.is_none() || cand_rank > cur_best_rank {
                            best = Some((end, self.entry_word(i), py, self.entries()[i].freq, syls));
                        }
                    }
                }
                if let Some((end, w, py, ef, syls)) = best {
                    chain.push((cur_pos, end, w, py, self.word_id(w), ef as f64 / 10_000.0 - DICT_LOG10_OFFSET, syls as u16));
                    cur_pos = end;
                } else {
                    break;
                }
            }
            if cur_pos == n && chain.len() >= 2 {
                let mut text = String::new();
                let mut py_join = String::new();
                let mut score = 0.0f64;
                for (i, item) in chain.iter().enumerate() {
                    text.push_str(item.2);
                    if i > 0 { py_join.push(' '); }
                    py_join.push_str(item.3);
                    score += item.5 - 0.3;
                }
                let total_syls: usize = chain.iter().map(|c| c.6 as usize).sum();
                if score / (total_syls.max(1) as f64) >= -2.4 {
                    out_fallback.push((text, py_join, score));
                }
            }
        }

        let mut out: Vec<(Candidate, f64)> = Vec::new();
        let mut seen_text: HashSet<String> = HashSet::new();
        for (idx, p) in dp[n].iter().enumerate() {
            if p.word_count < 2 || (p.locked_consumed as usize) < effective_locked.len() {
                continue;
            }
            let (text, pinyin) = reconstruct_sentence_path(&dp, n, idx);
            if !seen_text.insert(text.clone()) {
                continue;
            }
            let base = if self.is_log_prob_scale { 40.0 } else { 20.0 };
            let score = ((p.score + base).max(1.0) * 1000.0) as u32;
            out.push((
                Candidate {
                    text,
                    pinyin,
                    consumed_digits: raw_digits.len(),
                    score,
                },
                p.score,
            ));
            if out.len() >= 6 {
                break;
            }
        }
        for (text, py, sc) in out_fallback {
            out.push((Candidate { text, pinyin: py, consumed_digits: raw_digits.len(), score: ((sc + 40.0).max(1.0) * 1000.0) as u32 }, sc));
        }
        out
    }
}

#[derive(Clone, Copy)]
struct DpNode<'a> {
    prev_pos: u16,
    prev_idx: u16,
    word: &'a str,
    pinyin: &'a str,
    word_id: Option<u32>,
    score: f64,
    path_hash: u64,
    word_count: u16,
    locked_consumed: u16,
}

#[inline]
fn fnv_mix_word(mut h: u64, w: &str) -> u64 {
    for &b in w.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn reconstruct_sentence_path(dp: &[Vec<DpNode<'_>>], end_pos: usize, node_idx: usize) -> (String, String) {
    let mut rev_words: Vec<&str> = Vec::new();
    let mut rev_py: Vec<&str> = Vec::new();
    let mut pos = end_pos;
    let mut idx = node_idx;
    while pos > 0 {
        let node = dp[pos][idx];
        rev_words.push(node.word);
        rev_py.push(node.pinyin);
        if node.prev_pos == u16::MAX {
            break;
        }
        pos = node.prev_pos as usize;
        idx = node.prev_idx as usize;
    }
    rev_words.reverse();
    rev_py.reverse();
    let text_cap: usize = rev_words.iter().map(|s| s.len()).sum();
    let py_cap: usize = rev_py.iter().map(|s| s.len() + 1).sum();
    let mut text = String::with_capacity(text_cap);
    for w in rev_words {
        text.push_str(w);
    }
    let mut pinyin = String::with_capacity(py_cap);
    for (i, py) in rev_py.iter().enumerate() {
        if i > 0 {
            pinyin.push(' ');
        }
        pinyin.push_str(py);
    }
    (text, pinyin)
}

fn prune_sentence_beam(beam: &mut Vec<DpNode<'_>>, width: usize) {
    beam.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut kept: Vec<DpNode<'_>> = Vec::with_capacity(width);
    for p in beam.drain(..) {
        if kept.iter().any(|k| k.path_hash == p.path_hash && k.word == p.word) {
            continue;
        }
        kept.push(p);
        if kept.len() >= width {
            break;
        }
    }
    *beam = kept;
}

#[inline]
fn py_syllable_count(py: &str) -> usize {
    py.bytes().filter(|&b| b == b' ').count() + 1
}

/// Expands T9 digit sequences along common Mandarin fuzzy-pinyin confusions
/// (`zh↔z`, `ch↔c`, `sh↔s`, `ang↔an`, `eng↔en`, `ing↔in`, `n↔l`, `f↔h`).
fn expand_fuzzy_t9_variants(clean_digits: &str, max_variants: usize) -> Vec<String> {
    const RULES: &[(&str, &str)] = &[
        ("94", "9"),
        ("9", "94"),
        ("24", "2"),
        ("2", "24"),
        ("74", "7"),
        ("7", "74"),
        ("264", "26"),
        ("26", "264"),
        ("364", "36"),
        ("36", "364"),
        ("464", "46"),
        ("46", "464"),
        ("6", "5"),
        ("5", "6"),
        ("3", "4"),
        ("4", "3"),
    ];
    let max_len = (clean_digits.len() + 3).min(24);
    let mut visited: HashSet<String> = HashSet::new();
    visited.insert(clean_digits.to_string());
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(clean_digits.to_string());
    let mut out: Vec<String> = Vec::new();

    while let Some(curr) = queue.pop_front() {
        for pos in 0..curr.len() {
            let tail = &curr[pos..];
            for &(from, to) in RULES {
                if tail.starts_with(from) {
                    let next_len = curr.len() - from.len() + to.len();
                    if next_len < 2 || next_len > max_len {
                        continue;
                    }
                    let mut cand = String::with_capacity(next_len);
                    cand.push_str(&curr[..pos]);
                    cand.push_str(to);
                    cand.push_str(&curr[pos + from.len()..]);
                    if visited.insert(cand.clone()) {
                        out.push(cand.clone());
                        if out.len() >= max_variants {
                            return out;
                        }
                        queue.push_back(cand);
                    }
                }
            }
        }
    }
    out
}

fn syllable_fuzzy_t9_options(syl: &str) -> Vec<String> {
    let init_alts: [Option<(&str, &str)>; 2] = if let Some(rest) = syl.strip_prefix("zh") {
        [Some(("zh", rest)), Some(("z", rest))]
    } else if let Some(rest) = syl.strip_prefix("ch") {
        [Some(("ch", rest)), Some(("c", rest))]
    } else if let Some(rest) = syl.strip_prefix("sh") {
        [Some(("sh", rest)), Some(("s", rest))]
    } else if let Some(rest) = syl.strip_prefix('z') {
        [Some(("z", rest)), Some(("zh", rest))]
    } else if let Some(rest) = syl.strip_prefix('c') {
        [Some(("c", rest)), Some(("ch", rest))]
    } else if let Some(rest) = syl.strip_prefix('s') {
        [Some(("s", rest)), Some(("sh", rest))]
    } else if let Some(rest) = syl.strip_prefix('n') {
        [Some(("n", rest)), Some(("l", rest))]
    } else if let Some(rest) = syl.strip_prefix('l') {
        [Some(("l", rest)), Some(("n", rest))]
    } else if let Some(rest) = syl.strip_prefix('f') {
        [Some(("f", rest)), Some(("h", rest))]
    } else if let Some(rest) = syl.strip_prefix('h') {
        [Some(("h", rest)), Some(("f", rest))]
    } else {
        [Some(("", syl)), None]
    };

    let mut out: Vec<String> = Vec::with_capacity(4);
    for (init, rest) in init_alts.into_iter().flatten() {
        let mut push_variant = |r: &str| {
            let mut full = String::with_capacity(init.len() + r.len() + 1);
            full.push_str(init);
            full.push_str(r);
            let t9 = pinyin_to_t9_digits(&full);
            if !out.contains(&t9) {
                out.push(t9);
            }
        };
        push_variant(rest);
        if let Some(stem) = rest.strip_suffix("ang") {
            push_variant(&format!("{stem}an"));
        } else if let Some(stem) = rest.strip_suffix("an") {
            push_variant(&format!("{stem}ang"));
        } else if let Some(stem) = rest.strip_suffix("eng") {
            push_variant(&format!("{stem}en"));
        } else if let Some(stem) = rest.strip_suffix("en") {
            push_variant(&format!("{stem}eng"));
        } else if let Some(stem) = rest.strip_suffix("ing") {
            push_variant(&format!("{stem}in"));
        } else if let Some(stem) = rest.strip_suffix("in") {
            push_variant(&format!("{stem}ing"));
        }
    }
    out
}

fn match_syl_t9_segments(
    opts: &[Vec<String>],
    idx: usize,
    target: &str,
    pos: usize,
    boundaries: &[usize],
) -> bool {
    if idx == opts.len() {
        return pos == target.len();
    }
    for opt in &opts[idx] {
        let next_pos = pos + opt.len();
        if next_pos <= target.len() && target[pos..next_pos] == *opt {
            if boundaries.iter().any(|&b| b > pos && b < next_pos) {
                continue;
            }
            if match_syl_t9_segments(opts, idx + 1, target, next_pos, boundaries) {
                return true;
            }
        }
    }
    false
}

fn pinyin_fuzzy_matches_digits(
    py: &str,
    target_digits: &str,
    required_boundaries: &[usize],
) -> bool {
    let opts: Vec<Vec<String>> = py.split(' ').map(syllable_fuzzy_t9_options).collect();
    match_syl_t9_segments(&opts, 0, target_digits, 0, required_boundaries)
}

/// Checks whether `py` syllables match a partial-syllable segmentation of `clean_digits`:
/// non-last syllables match their full T9 digit span; last syllable matches the remaining
/// digit prefix (and pin letters if present) and extends beyond the typed partial segment.
fn py_matches_seg_mix(
    py: &str,
    clean_digits: &str,
    clean_pins: &[Option<char>],
    full_next: &[Vec<usize>],
    required_boundaries: &[usize],
) -> bool {
    let syls: Vec<&str> = py.split(' ').collect();
    let n = clean_digits.len();
    let k = syls.len();
    if k < 2 || n < 2 {
        return false;
    }
    // DP states (syl_idx, digit_pos) -> bool computed with memoization via visited Vec.
    let mut memo: Vec<Option<bool>> = vec![None; (k + 1) * (n + 1)];
    fn dfs(
        si: usize,
        pos: usize,
        k: usize,
        n: usize,
        syls: &[&str],
        clean_digits: &str,
        clean_pins: &[Option<char>],
        full_next: &[Vec<usize>],
        required_boundaries: &[usize],
        memo: &mut [Option<bool>],
    ) -> bool {
        if si >= k { return pos == n; }
        if pos >= n { return false; }
        let m_idx = si * (n + 1) + pos;
        if let Some(v) = memo[m_idx] { return v; }
        // Bounds check key before storing false default to avoid cycles (DAG pos strictly increases anyway).
        memo[m_idx] = Some(false);
        if si + 1 == k {
            // Last syllable: partial (or exact) prefix of remaining digits, must be non-empty and
            // must not cross manual boundary; must be genuinely partial if letter pins present.
            if required_boundaries.iter().any(|&b| b > pos && b < n) {
                memo[m_idx] = Some(false);
                return false;
            }
            let rem = &clean_digits[pos..n];
            let s_t9 = pinyin_to_t9_digits(syls[si]);
            let digit_prefix_ok = s_t9.starts_with(rem);
            let pins = &clean_pins[pos..n.min(clean_pins.len())];
            let mut letter_prefix_ok = true;
            for (ch, pin_opt) in syls[si].chars().zip(pins.iter()) {
                if let Some(req) = pin_opt {
                    if ch != *req { letter_prefix_ok = false; break; }
                }
            }
            let partial_len_ok = if pins.iter().any(|p| p.is_some()) {
                // Typed letters count in last segment equals number of digits in remaining span.
                syls[si].chars().count() > pins.len().max(rem.len())
            } else {
                s_t9.len() > rem.len()
            };
            let ok = digit_prefix_ok && letter_prefix_ok && partial_len_ok;
            memo[m_idx] = Some(ok);
            return ok;
        }
        // Non-last syllable: must consume a full syllable span ending before n and before last partial.
        let s_t9 = pinyin_to_t9_digits(syls[si]);
        for &end in &full_next[pos] {
            if end >= n { continue; }
            if end - pos != s_t9.len() { continue; }
            if clean_digits[pos..end] != s_t9 { continue; }
            if required_boundaries.iter().any(|&b| b > pos && b < end) { continue; }
            // Pins exact match on this span's letters.
            let pins = &clean_pins[pos..end.min(clean_pins.len())];
            if !syl_letters_match_pins(syls[si], pins) { continue; }
            if dfs(si + 1, end, k, n, syls, clean_digits, clean_pins, full_next, required_boundaries, memo) {
                memo[m_idx] = Some(true);
                return true;
            }
        }
        false
    }
    dfs(0, 0, k, n, &syls, clean_digits, clean_pins, full_next, required_boundaries, &mut memo)
}

fn syl_letters_match_pins(syl: &str, pins: &[Option<char>]) -> bool {
    for (ch, pin) in syl.chars().zip(pins.iter()) {
        if let Some(req) = pin {
            if ch != *req { return false; }
        }
    }
    true
}

#[inline]
fn t9_digit_byte(b: u8) -> u8 {
    match b {
        b'a' | b'b' | b'c' => b'2',
        b'd' | b'e' | b'f' => b'3',
        b'g' | b'h' | b'i' => b'4',
        b'j' | b'k' | b'l' => b'5',
        b'm' | b'n' | b'o' => b'6',
        b'p' | b'q' | b'r' | b's' => b'7',
        b't' | b'u' | b'v' => b'8',
        b'w' | b'x' | b'y' | b'z' => b'9',
        _ => 0,
    }
}

fn is_whole_input_top1_candidate(
    c: &Candidate,
    clean_digits: &str,
    clean_pins: &[Option<char>],
    required_boundaries: &[usize],
) -> bool {
    if c.pinyin.is_empty() || c.text.is_empty() || c.pinyin.bytes().any(|b| b.is_ascii_uppercase() || b >= 128) {
        return false;
    }
    let syl_cnt = py_syllable_count(&c.pinyin);
    if syl_cnt == 0 || c.text.chars().count() != syl_cnt {
        return false;
    }
    let clean_bytes = clean_digits.as_bytes();

    let mut non_space_count = 0usize;
    let mut full_match = true;
    let mut idx = 0usize;
    for &b in c.pinyin.as_bytes() {
        if b == b' ' { continue; }
        non_space_count += 1;
        if idx >= clean_bytes.len() || t9_digit_byte(b) != clean_bytes[idx] {
            full_match = false;
        }
        idx += 1;
    }
    if full_match && non_space_count == clean_bytes.len()
        && respects_boundaries(&c.pinyin, required_boundaries)
        && matches_entry_pins(&c.pinyin, clean_pins, false)
    {
        return true;
    }

    if syl_cnt == clean_digits.len() && syl_cnt > 0 {
        let mut j_ok = true;
        for (i, syl) in c.pinyin.split(' ').enumerate() {
            let fb = syl.as_bytes().first().copied().unwrap_or(0);
            if i >= clean_bytes.len() || t9_digit_byte(fb) != clean_bytes[i] {
                j_ok = false;
                break;
            }
        }
        if j_ok && respects_jianpin_boundaries(syl_cnt, required_boundaries) {
            return true;
        }
    }

    if syl_cnt >= 2 {
        if let Some(pos) = c.pinyin.rfind(' ') {
            let head_bytes = &c.pinyin.as_bytes()[..pos];
            let last_bytes = &c.pinyin.as_bytes()[pos + 1..];
            let head_len = head_bytes.iter().filter(|&&b| b != b' ').count();
            if head_len > 0 && head_len < clean_bytes.len() {
                let mut head_ok = true;
                let mut k = 0usize;
                for &b in head_bytes {
                    if b == b' ' { continue; }
                    if t9_digit_byte(b) != clean_bytes[k] { head_ok = false; break; }
                    k += 1;
                }
                if head_ok {
                    let rem = &clean_bytes[head_len..];
                    let mut m = 0usize;
                    let mut last_ok = true;
                    for &b in last_bytes {
                        if b == b' ' { continue; }
                        if m >= rem.len() || t9_digit_byte(b) != rem[m] { last_ok = false; break; }
                        m += 1;
                    }
                    if last_ok && respects_boundaries(&c.pinyin, required_boundaries)
                        && matches_entry_pins(&c.pinyin, clean_pins, false)
                    {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn parse_digits_boundaries_pins(
    digits: &str,
    pinned_letters: &[Option<char>],
) -> (String, Vec<usize>, Vec<Option<char>>) {
    let mut clean = String::with_capacity(digits.len());
    let mut boundaries = Vec::new();
    let mut clean_pins = Vec::with_capacity(digits.len());
    for (idx, ch) in digits.chars().enumerate() {
        if ('2'..='9').contains(&ch) {
            clean.push(ch);
            clean_pins.push(pinned_letters.get(idx).copied().flatten());
        } else if ch == '\'' && !clean.is_empty() && boundaries.last() != Some(&clean.len()) {
            boundaries.push(clean.len());
        }
    }
    (clean, boundaries, clean_pins)
}

fn validate_locked_prefix<'a>(
    locked_syllables: &'a [String],
    clean_digits: &str,
    required_boundaries: &[usize],
) -> Vec<&'a str> {
    let mut valid = Vec::new();
    let mut offset = 0usize;
    for syl in locked_syllables {
        let t9 = pinyin_to_t9_digits(syl);
        if t9.is_empty() || !clean_digits[offset..].starts_with(&t9) {
            break;
        }
        let end = offset + t9.len();
        if required_boundaries.iter().any(|&b| b > offset && b < end) {
            break;
        }
        valid.push(syl.as_str());
        offset = end;
    }
    valid
}

fn respects_boundaries(py: &str, required_boundaries: &[usize]) -> bool {
    if required_boundaries.is_empty() {
        return true;
    }
    let total: usize = py.chars().filter(|&c| c != ' ').count();
    for &b in required_boundaries {
        if b >= total {
            continue;
        }
        let mut acc = 0usize;
        let mut matched = false;
        for syl in py.split(' ') {
            acc += syl.chars().count();
            if acc == b {
                matched = true;
                break;
            }
            if acc > b {
                break;
            }
        }
        if !matched {
            return false;
        }
    }
    true
}

fn respects_span_boundaries(
    py: &str,
    span_start: usize,
    span_end: usize,
    required_boundaries: &[usize],
) -> bool {
    for &b in required_boundaries {
        if b > span_start && b < span_end {
            let rel = b - span_start;
            let mut acc = 0usize;
            let mut matched = false;
            for syl in py.split(' ') {
                acc += syl.chars().count();
                if acc == rel {
                    matched = true;
                    break;
                }
                if acc > rel {
                    break;
                }
            }
            if !matched {
                return false;
            }
        }
    }
    true
}

fn respects_jianpin_boundaries(syl_cnt: usize, required_boundaries: &[usize]) -> bool {
    required_boundaries.iter().all(|&b| b <= syl_cnt)
}

fn matches_shortcut_pins(code: &str, clean_pins: &[Option<char>]) -> bool {
    if clean_pins.is_empty() {
        return true;
    }
    let bytes = code.as_bytes();
    if bytes.len() != clean_pins.len() {
        return false;
    }
    for (i, &pin) in clean_pins.iter().enumerate() {
        if let Some(p) = pin {
            if bytes[i] as char != p {
                return false;
            }
        }
    }
    true
}

fn matches_locked_syllables(py: &str, locked: &[&str], is_jianpin: bool, require_all: bool) -> bool {
    if is_jianpin {
        if locked.iter().any(|l| l.len() > 1) {
            return false;
        }
        let mut syls = py.split(' ');
        for (idx, &lock) in locked.iter().enumerate() {
            let Some(esyl) = syls.next() else {
                return !require_all && idx > 0;
            };
            if !esyl.starts_with(lock) {
                return false;
            }
        }
        return true;
    }
    matches_locked_at(py, 0, locked, require_all)
}

fn matches_locked_at(py: &str, locked_offset: usize, locked: &[&str], require_all: bool) -> bool {
    if locked_offset >= locked.len() {
        return true;
    }
    let rem = &locked[locked_offset..];
    let mut syls = py.split(' ');
    for (idx, &lock) in rem.iter().enumerate() {
        let Some(esyl) = syls.next() else {
            return !require_all && idx > 0;
        };
        if lock.len() == 1 {
            if idx + 1 == rem.len() {
                if !esyl.starts_with(lock) {
                    return false;
                }
            } else if esyl != lock {
                return false;
            }
        } else if esyl != lock {
            return false;
        }
    }
    true
}

fn matches_entry_pins(py: &str, clean_pins: &[Option<char>], is_jianpin: bool) -> bool {
    if clean_pins.iter().all(|p| p.is_none()) {
        return true;
    }
    if is_jianpin {
        for (idx, (&pin, syl)) in clean_pins.iter().zip(py.split(' ')).enumerate() {
            let _ = idx;
            if let Some(req) = pin {
                if syl.chars().next() != Some(req) {
                    return false;
                }
            }
        }
        return true;
    }
    let mut pos = 0usize;
    for syl in py.split(' ') {
        for ch in syl.chars() {
            if pos >= clean_pins.len() {
                return true;
            }
            if let Some(req) = clean_pins[pos] {
                if ch != req {
                    return false;
                }
            }
            pos += 1;
        }
    }
    true
}

fn raw_consumed_len(raw_digits: &str, clean_count: usize) -> usize {
    if clean_count == 0 {
        return 0;
    }
    let mut count = 0usize;
    let mut end = 0usize;
    for (idx, ch) in raw_digits.char_indices() {
        if ('2'..='9').contains(&ch) {
            count += 1;
            end = idx + ch.len_utf8();
            if count == clean_count {
                break;
            }
        } else {
            end = idx + ch.len_utf8();
        }
    }
    while raw_digits[end..].starts_with('\'') {
        end += 1;
    }
    end
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn exact_phrase_and_single_char_lookup() {
        let dict = ImeDict::new_embedded();
        let res = dict.lookup("64426", None, 20);
        assert_eq!(res.candidates.first().map(|c| c.text.as_str()), Some("你好"));
        assert_eq!(res.candidates[0].consumed_digits, 5);

        let ni = res.candidates.iter().find(|c| c.text == "你").unwrap();
        assert_eq!(ni.consumed_digits, 2);
    }

    #[test]
    fn locked_syllable_filters_candidates() {
        let dict = ImeDict::new_embedded();
        let res = dict.lookup("64426", Some("mi"), 20);
        assert!(!res.candidates.iter().any(|c| c.text == "你好"));
        assert!(res.candidates.iter().any(|c| c.text == "米"));
    }

    #[test]
    fn delimiter_prevents_merging_syllables() {
        let dict = ImeDict::new_embedded();
        let res = dict.lookup("94'26", None, 20);
        assert!(res.candidates.iter().any(|c| c.text == "西安"));
        assert!(!res.candidates.iter().any(|c| c.text == "先"));
    }

    #[test]
    fn single_digit_returns_completions() {
        let dict = ImeDict::new_embedded();
        let res = dict.lookup("9", None, 10);
        assert!(!res.candidates.is_empty());
    }

    #[test]
    fn jianpin_64_includes_nihao_and_initial_filters() {
        let dict = ImeDict::new_embedded();
        let res = dict.lookup("64", None, 20);
        assert!(res.syllables.contains(&"ni".to_string()));
        assert!(res.syllables.contains(&"mi".to_string()));
        assert!(res.syllables.contains(&"n".to_string()));
        assert!(res.syllables.contains(&"m".to_string()));
        assert!(res.syllables.contains(&"o".to_string()));
        assert!(res.candidates.iter().any(|c| c.text == "你好"));

        let n_only = dict.lookup("64", Some("n"), 20);
        assert!(n_only.candidates.iter().any(|c| c.text == "你好"));
        assert!(n_only.candidates.iter().any(|c| c.text == "你"));
        assert!(!n_only.candidates.iter().any(|c| c.text == "米"));

        let m_only = dict.lookup("64", Some("m"), 20);
        assert!(m_only.candidates.iter().any(|c| c.text == "米"));
        assert!(!m_only.candidates.iter().any(|c| c.text == "你好"));
    }

    #[test]
    fn all_embedded_syllables_are_valid() {
        let dict = ImeDict::new_embedded();
        assert!(dict.entry_count() > 1000);
        for i in 0..dict.entry_count() {
            for syl in dict.entry_pinyin(i).split(' ') {
                assert!(
                    crate::t9::is_valid_syllable(syl),
                    "Invalid syllable '{}' for word '{}'",
                    syl,
                    dict.entry_word(i)
                );
            }
        }
    }

    #[test]
    fn binary_dict_roundtrip_and_viterbi_whole_sentence() {
        let embedded = ImeDict::new_embedded();
        // "今天天气" -> "5468426842674" (6+ digits, 2 words joined via Viterbi)
        let em_res = embedded.lookup("5468426842674", None, 20);
        assert_eq!(
            em_res.candidates.first().map(|c| c.text.as_str()),
            Some("今天天气"),
            "Expected Viterbi whole-sentence '今天天气', got: {:?}",
            em_res.candidates
        );

        let bin_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        assert!(bin_path.is_file(), "Missing ime_dict.bin at {:?}", bin_path);
        let raw = std::fs::read(&bin_path).unwrap();
        let full = ImeDict::from_binary(&raw).unwrap();
        assert!(full.entry_count() > 50_000);

        let nh = full.lookup("64426", None, 20);
        assert_eq!(nh.candidates.first().map(|c| c.text.as_str()), Some("你好"));

        // Whole sentence with full 90k binary dictionary: "今天天气真好"
        let sent = full.lookup("54684268426749436426", None, 20);
        assert_eq!(
            sent.candidates.first().map(|c| c.text.as_str()),
            Some("今天天气真好"),
            "Expected Viterbi whole sentence '今天天气真好', got: {:?}",
            sent.candidates
        );
    }

    #[test]
    fn fuzzy_pinyin_matches_z_zh_and_in_ing_when_enabled() {
        let mut dict = ImeDict::new_embedded();

        // Off by default: "zan" (926) does not return "战/站" ("zhan"), "lin" (546) does not return "零/领" ("ling").
        let exact_z = dict.lookup("926", None, 30);
        assert!(
            !exact_z.candidates.iter().any(|c| c.pinyin == "zhan"),
            "Fuzzy zh/z must stay disabled by default"
        );
        let exact_in = dict.lookup("546", None, 30);
        assert!(
            !exact_in.candidates.iter().any(|c| c.pinyin == "ling"),
            "Fuzzy in/ing must stay disabled by default"
        );

        dict.set_fuzzy_pinyin(true);
        let fuzzy_z = dict.lookup("926", None, 80);
        assert!(
            fuzzy_z.candidates.iter().any(|c| c.pinyin == "zhan"),
            "Expected fuzzy z->zh match on '926', got: {:?}",
            fuzzy_z.candidates
        );
        let fuzzy_zh = dict.lookup("9426", None, 80);
        assert!(
            fuzzy_zh.candidates.iter().any(|c| c.pinyin == "zan"),
            "Expected fuzzy zh->z match on '9426', got: {:?}",
            fuzzy_zh.candidates
        );
        let fuzzy_in = dict.lookup("546", None, 80);
        assert!(
            fuzzy_in.candidates.iter().any(|c| c.pinyin == "ling"),
            "Expected fuzzy in->ing match on '546', got: {:?}",
            fuzzy_in.candidates
        );
    }

    #[test]
    fn everyday_t9_dialogue_sentences_rank_top() {
        let bin_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();
        let dict = ImeDict::from_binary(&raw).unwrap();

        let cases = [
            ("54684268426749436426", "今天天气真好"),
            ("642443265362", "你吃饭了吗"),
            ("96942692448678", "我现在过去"),
            ("3364949429247486", "等一下再说"),
            ("936634847442", "怎么回事啊"),
            ("9628944326", "我不知道"),
            ("64924426743663", "你在干什么"),
            ("22649652694942", "帮我看一下"),
            ("96874366393684", "有什么问题"),
            ("64648426542622", "明天见吧"),
        ];

        for (digits, expected) in cases {
            let res = dict.lookup(digits, None, 20);
            let pos = res.candidates.iter().position(|c| c.text == expected);
            assert!(
                matches!(pos, Some(0 | 1)),
                "Expected '{}' in top-2 for '{}', got pos {:?}, top6: {:?}",
                expected,
                digits,
                pos,
                res.candidates.iter().take(6).map(|c| &c.text).collect::<Vec<_>>()
            );
        }

        // Verify offline statistical Bigram LM associations for everyday words.
        for prev in ["吃饭", "今天", "明天", "问题"] {
            let assocs = dict.bigram_associations(prev, 8);
            assert!(
                !assocs.is_empty(),
                "Expected statistical bigram associations for '{}'",
                prev
            );
        }
    }

    #[test]
    fn multi_syllable_locking_preserves_viterbi_and_exact_phrases() {
        // 1. Embedded dict: locking 2 syllables must keep 2-char Viterbi candidates instead of collapsing to single chars.
        let embedded = ImeDict::new_embedded();
        let nm = embedded.lookup_with_constraints(
            "6464",
            &["ni".to_string(), "mi".to_string()],
            &[],
            20,
        );
        assert!(
            nm.candidates.iter().any(|c| c.text == "你米"),
            "Expected Viterbi 2-char '你米' when locking [ni, mi], got: {:?}",
            nm.candidates
        );

        // 2. Full 95k binary dict: "现在" must survive both single-syllable ("xian") and two-syllable ("xian", "zai") locks.
        let bin_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();
        let full = ImeDict::from_binary(&raw).unwrap();

        let lock1 = full.lookup_with_constraints("9426924", &["xian".to_string()], &[], 20);
        assert!(
            lock1.candidates.iter().any(|c| c.text == "现在"),
            "Expected '现在' with lock ['xian'], got: {:?}",
            lock1.candidates.iter().take(10).map(|c| &c.text).collect::<Vec<_>>()
        );

        let lock2 = full.lookup_with_constraints(
            "9426924",
            &["xian".to_string(), "zai".to_string()],
            &[],
            20,
        );
        assert!(
            lock2.candidates.iter().any(|c| c.text == "现在"),
            "Expected '现在' with lock ['xian', 'zai'], got: {:?}",
            lock2.candidates.iter().take(10).map(|c| &c.text).collect::<Vec<_>>()
        );
    }

    #[test]
    fn single_syllable_26key_and_9key_top1_not_hijacked() {
        let bin_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();
        let dict = ImeDict::from_binary(&raw).unwrap();

        let exact_cases: &[(&str, &[&str])] = &[
            ("xian", &["先"]),
            ("tian", &["天"]),
            ("dian", &["点"]),
            ("bian", &["边", "便"]),
            ("jian", &["见"]),
            ("qian", &["前"]),
            ("lian", &["连"]),
            ("mei", &["没"]),
            ("wa", &["哇", "挖"]),
            ("ha", &["哈"]),
            ("ka", &["卡"]),
        ];
        for &(py, allowed) in exact_cases {
            let digits = pinyin_to_t9_digits(py);
            let pins: Vec<Option<char>> = py.chars().map(Some).collect();
            let res = dict.lookup_with_constraints(&digits, &[], &pins, 10);
            let top = res.candidates.first().map(|c| c.text.as_str()).unwrap_or("");
            assert!(
                allowed.contains(&top),
                "26k '{py}' expected one of {allowed:?}, got '{top}', top6: {:?}",
                res.candidates.iter().take(6).map(|c| &c.text).collect::<Vec<_>>()
            );
        }

        let t9_cases: &[(&str, &[&str])] = &[
            ("9426", &["先", "小", "找", "笑"]),
            ("3426", &["点"]),
            ("8426", &["天"]),
            ("3264", &["放", "当"]),
            ("5464", &["经", "竟"]),
            ("634", &["没"]),
        ];
        for &(digits, allowed) in t9_cases {
            let res = dict.lookup(digits, None, 10);
            let top = res.candidates.first().map(|c| c.text.as_str()).unwrap_or("");
            assert!(
                allowed.contains(&top) && top.chars().count() == 1,
                "T9 '{digits}' expected single char in {allowed:?}, got '{top}', top6: {:?}",
                res.candidates.iter().take(6).map(|c| &c.text).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn full_pinyin_viterbi_beats_four_char_jianpin_idioms() {
        let bin_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();
        let dict = ImeDict::from_binary(&raw).unwrap();

        let res = dict.lookup("9643", None, 10);
        let top = res.candidates.first().expect("expected candidates for 9643");
        assert_eq!(
            top.text.chars().count(),
            2,
            "Expected 2-char full-pinyin candidate #1 for '9643', got '{}', top6: {:?}",
            top.text,
            res.candidates.iter().take(6).map(|c| (&c.text, &c.pinyin)).collect::<Vec<_>>()
        );
        assert_eq!(
            pinyin_to_t9_digits(&top.pinyin),
            "9643",
            "Expected full-pinyin match for '9643', got '{}' ({})",
            top.text,
            top.pinyin
        );
    }

    #[test]
    fn long_t9_sentence_stays_fast_with_binary_dict() {
        let bin_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();
        let mut dict = ImeDict::from_binary(&raw).unwrap();

        // 16-char (48-digit) continuous Chinese T9 sequence typed digit by digit.
        let sentence = "965468426488634266248342664943649642669682864744";
        let start = std::time::Instant::now();
        for fuzzy in [false, true] {
            dict.set_fuzzy_pinyin(fuzzy);
            for len in 1..=sentence.len() {
                let res = dict.lookup(&sentence[..len], None, 96);
                assert!(!res.candidates.is_empty(), "empty for len={len} fuzzy={fuzzy}");
            }
        }
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        assert!(
            elapsed_ms < 1500.0,
            "96 long-T9 lookups took {elapsed_ms:.1}ms (expected < 1500ms)"
        );
    }

    #[test]
    fn colloquial_t9_top1_forward_completion_and_no_jp_pollution() {
        let bin_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();
        let dict = ImeDict::from_binary(&raw).unwrap();

        let top1_cases: &[(&str, &str)] = &[
            ("74264226", "上班"),
            ("634744", "没事"),
            ("3364484", "等会"),
            ("94363354233", "真的假的"),
            ("42662", "干嘛"),
            ("92442662", "在干嘛"),
            ("946422", "行吧"),
            ("3267453", "烦死了"),
            ("94267453", "笑死了"),
            ("634342653", "没电了"),
            ("924624", "外卖"),
        ];
        for &(digits, expected) in top1_cases {
            let res = dict.lookup(digits, None, 12);
            let top = res.candidates.first().map(|c| c.text.as_str()).unwrap_or("");
            assert_eq!(
                top, expected,
                "T9 '{digits}' expected top1 '{expected}', got '{top}', top6: {:?}",
                res.candidates.iter().take(6).map(|c| &c.text).collect::<Vec<_>>()
            );
        }

        // Forward completion (R4): typing 942692 (missing final 4) must surface 现在 in top 12.
        let fwd = dict.lookup("942692", None, 24);
        assert!(
            fwd.candidates.iter().take(12).any(|c| c.text == "现在"),
            "Expected forward completion '现在' in top 12 for '942692', got: {:?}",
            fwd.candidates.iter().take(12).map(|c| &c.text).collect::<Vec<_>>()
        );

        // No Tier-2 jianpin short-prefix garbage flooding full-pinyin queries (R3).
        let women = dict.lookup("96636", None, 24);
        let women_texts: Vec<&str> = women.candidates.iter().map(|c| c.text.as_str()).collect();
        assert!(
            !women_texts.contains(&"洗面奶") && !women_texts.contains(&"小妹妹"),
            "Unexpected jp garbage in '96636': {women_texts:?}"
        );
        let xiabanle = dict.lookup("94222653", None, 24);
        let xiabanle_texts: Vec<&str> = xiabanle.candidates.iter().map(|c| c.text.as_str()).collect();
        assert!(
            !xiabanle_texts.contains(&"性高潮") && !xiabanle_texts.contains(&"文化传播"),
            "Unexpected jp garbage in '94222653': {xiabanle_texts:?}"
        );
    }
}


#[cfg(test)]
mod shared_buf_tests {
    use super::*;

    #[test]
    fn binary_dict_shares_single_backing_buffer() {
        assert_eq!(std::mem::size_of::<FlatEntry>(), 16);
        assert_eq!(std::mem::align_of::<FlatEntry>(), 4);
        assert_eq!(std::mem::offset_of!(FlatEntry, freq), 12);
        assert_eq!(std::mem::size_of::<KeySlice>(), 16);
        assert_eq!(std::mem::size_of::<WordFreqKey>(), 12);

        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(path).expect("read ime_dict.bin");
        let d1 = ImeDict::from_binary(&raw).expect("parse 1");
        let d2 = ImeDict::from_binary(&raw).expect("parse 2");
        assert!(Arc::ptr_eq(&d1.buf, &d2.buf), "expected shared Arc<Vec<u8>> backing buffer");
        assert_eq!(d1.entry_count(), d2.entry_count());

        let id = d1.word_id("你好").expect("word in dict");
        assert_eq!(d2.word_id("你好"), Some(id));
        assert_eq!(d1.bigram_log10(id, id), d2.bigram_log10(id, id));
        let res = d1.lookup("nihao", None, 10);
        let res2 = d2.lookup("nihao", None, 10);
        assert_eq!(res.candidates.len(), res2.candidates.len());
    }
}


#[cfg(test)]
mod dict_quality_tests {
    use super::*;

    fn load_bin() -> ImeDict {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        ImeDict::from_binary(&std::fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn everyday_top5_and_jianpin_idiom_priority_no_unrequested_long_lm() {
        let dict = load_bin();
        // T9 jianpin btef (半途而废) should now be visible within top 5.
        let t9_idiom = dict.lookup("2833", None, 20);
        let top8: Vec<&str> = t9_idiom.candidates.iter().take(8).map(|c| c.text.as_str()).collect();
        println!("T9 btef top8: {:?}", top8);
        assert!(t9_idiom.candidates.iter().take(5).any(|c| c.text == "半途而废"), "半途而废 not in T9 top5: {:?}", top8);

        // Multi-syllable words with few exact homophones should not fill top-5 with junk fragments.
        for input in ["jintian", "zhoumo", "mingtian"] {
            let td = pinyin_to_t9_digits(input);
            let res = dict.lookup(&td, None, 20);
            let words: Vec<&str> = res.candidates.iter().take(6).map(|c| c.text.as_str()).collect();
            println!("{} ({}) top6: {:?}", input, td, words);
            assert!(!words.contains(&"周魔"), "junk Viterbi fragment in top6: {:?}", words);
        }

        // Single-syllable inputs must not inject unprefixed 6+ char LM rollouts into early candidates.
        let wo = dict.lookup_with_constraints("96", &[], &[Some('w'), Some('o')], 20);
        println!("26 wo candidates sample: {:?}", wo.candidates.iter().take(8).map(|c| (&c.text, c.pinyin.as_str())).collect::<Vec<_>>());
        let has_lm_spam = wo.candidates.iter().take(6).any(|c| c.pinyin.is_empty() && c.text.chars().count() >= 6 && !c.text.is_ascii());
        assert!(!has_lm_spam, "unexpected unrequested long LM rollout in top 6 for 'wo': {:?}", wo.candidates.iter().take(6).map(|c| &c.text).collect::<Vec<_>>());
    }

    #[test]
    fn extreme_long_t9_inputs_never_panic_or_blow_up() {
        let dict = load_bin();
        for n in [40usize, 64, 120] {
            let s: String = std::iter::repeat('6').take(n).collect();
            let t0 = std::time::Instant::now();
            let res = dict.lookup(&s, None, 96);
            let dt = t0.elapsed().as_millis();
            println!("long T9 n={} elapsed={}ms cands={}", n, dt, res.candidates.len());
            assert!(res.candidates.len() <= 96);
        }
    }
}


#[cfg(test)]
mod lexicon_coverage_regression_tests {
    use super::*;

    #[test]
    fn idioms_poems_and_long_sayings_hit_top() {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let dict = ImeDict::from_binary(&std::fs::read(path).unwrap()).unwrap();

        let cases: &[(&str, &str)] = &[
            ("掩耳盗铃", "yan er dao ling"),
            ("半途而废", "ban tu er fei"),
            ("杯弓蛇影", "bei gong she ying"),
            ("画蛇添足", "hua she tian zu"),
            ("驴唇不对马嘴", "lv chun bu dui ma zui"),
            ("床前明月光", "chuang qian ming yue guang"),
            ("两个黄鹂鸣翠柳", "liang ge huang li ming cui liu"),
            ("一行白鹭上青天", "yi hang bai lu shang qing tian"),
        ];
        for &(word, py) in cases {
            let td = pinyin_to_t9_digits(py);
            let pins: Vec<Option<char>> = py.chars().filter(|c| *c != ' ').map(Some).collect();
            let full_res = dict.lookup_with_constraints(&td, &[], &pins, 12);
            assert_eq!(full_res.candidates.first().map(|c| c.text.as_str()), Some(word),
                "full pinyin for {} should be #1", word);

            let inits: Vec<Option<char>> = py.split(' ').map(|s| s.chars().next()).collect();
            let jp_str: String = py.split(' ').filter_map(|s| s.chars().next()).collect();
            let jp_td = pinyin_to_t9_digits(&jp_str);
            let jp_res = dict.lookup_with_constraints(&jp_td, &[], &inits, 12);
            assert_eq!(jp_res.candidates.first().map(|c| c.text.as_str()), Some(word),
                "jianpin for {} should be #1, got {:?}", word, jp_res.candidates.iter().map(|c| &c.text).collect::<Vec<_>>());
        }
    }
}

#[cfg(test)]
mod reported_bad_case_tests {
    use super::*;

    fn dict() -> ImeDict {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        ImeDict::from_binary(&std::fs::read(path).unwrap()).unwrap()
    }

    #[test]
    fn reported_4269_haoxiang_and_x_candidates_and_no_cold_idiom_flood() {
        let d = dict();
        // 26-key jianquan mix "haox" -> T9 digits 4269, pins h,a,o,x.
        let r26 = d.lookup_with_constraints("4269", &[], &[Some('h'), Some('a'), Some('o'), Some('x')], 20);
        println!("26 'haox' top8: {:?}", r26.candidates.iter().take(8).map(|c| c.text.as_str()).collect::<Vec<_>>());
        assert!(r26.candidates.iter().take(2).any(|c| c.text == "好像"), "haox expected 好像 in top2: {:?}", r26.candidates.iter().take(8).map(|c| &c.text).collect::<Vec<_>>());
        assert!(!r26.candidates.iter().take(5).any(|c| c.text == "何彼襛矣" || c.text == "国步灭资"), "cold idioms in top5");

        // T9 digits 4269 without pins -> 好像 should also be visible in top-5 and cold idioms excluded.
        let rt9 = d.lookup("4269", None, 20);
        println!("T9 4269 top8: {:?}", rt9.candidates.iter().take(8).map(|c| c.text.as_str()).collect::<Vec<_>>());
        assert!(rt9.candidates.iter().take(5).any(|c| c.text == "好像"), "T9 4269 expected 好像 in top5");
        assert!(!rt9.candidates.iter().take(5).any(|c| c.text == "何彼襛矣" || c.text == "国步灭资"), "T9 cold idioms in top5");

        // 26-key single letter 'x' should produce x-initial common characters.
        let rx = d.lookup_with_constraints("9", &[], &[Some('x')], 20);
        println!("26 'x' top8: {:?}", rx.candidates.iter().take(8).map(|c| (&c.text, c.pinyin.as_str())).collect::<Vec<_>>());
        assert!(rx.candidates.iter().take(5).any(|c| c.pinyin.starts_with('x')), "expected x-initial chars in top5");
        assert!(rx.candidates.iter().take(12).any(|c| c.pinyin.starts_with('x')), "expected x chars present");
    }

    #[test]
    fn reported_colloquial_single_chars_and_prefix_ranking_regressions() {
        let d = dict();

        let bi26 = d.lookup_with_constraints(&pinyin_to_t9_digits("bi"), &[], &[Some('b'), Some('i')], 12);
        let bi_texts: Vec<&str> = bi26.candidates.iter().take(8).map(|c| c.text.as_str()).collect();
        assert_eq!(bi_texts.first().copied(), Some("比"), "bi top1: {bi_texts:?}");
        assert!(bi_texts.iter().any(|t| *t == "笔"), "bi should contain 笔: {bi_texts:?}");
        assert!(bi26.candidates.iter().take(8).any(|c| c.text == "逼"), "bi should contain 逼 in top 8: {bi_texts:?}");
        assert!(!bi26.candidates.iter().take(6).any(|c| c.pinyin.is_empty() && c.text.chars().count() >= 6 && !c.text.is_ascii()), "no LM rollout in bi top 6");

        let mei26 = d.lookup_with_constraints(&pinyin_to_t9_digits("mei"), &[], "mei".chars().map(Some).collect::<Vec<_>>().as_slice(), 10);
        assert!(mei26.candidates.iter().take(3).any(|c| c.text == "没"), "mei top3 should have 没: {:?}", mei26.candidates.iter().take(5).map(|c| &c.text).collect::<Vec<_>>());

        let di26 = d.lookup_with_constraints(&pinyin_to_t9_digits("di"), &[], &[Some('d'), Some('i')], 10);
        assert!(di26.candidates.iter().take(5).any(|c| c.text == "底"), "di top5 should have 底: {:?}", di26.candidates.iter().take(6).map(|c| &c.text).collect::<Vec<_>>());

        let dei26 = d.lookup_with_constraints(&pinyin_to_t9_digits("dei"), &[], "dei".chars().map(Some).collect::<Vec<_>>().as_slice(), 10);
        assert_eq!(dei26.candidates.first().map(|c| c.text.as_str()), Some("得"), "dei top1 should be 得");
        let dei9_locked = d.lookup_with_constraints("334", &["dei".to_string()], &[], 10);
        assert_eq!(dei9_locked.candidates.first().map(|c| c.text.as_str()), Some("得"), "9key dei locked top1 should be 得");

        for locked in [Vec::<String>::new(), vec!["chi".to_string()]] {
            let r = d.lookup_with_constraints("24433", &locked, &[], 12);
            assert_eq!(r.candidates.first().map(|c| c.text.as_str()), Some("吃的"), "chi'de top1 must be 吃的 (locked={locked:?}): {:?}", r.candidates.iter().take(6).map(|c| &c.text).collect::<Vec<_>>());
            assert!(!r.candidates.iter().take(5).any(|c| c.text == "吃的我"), "吃的我 fragment must not be in chi'de top5");
        }

        let sp = "shunshougepi";
        let pins: Vec<Option<char>> = sp.chars().map(Some).collect();
        let r_sp = d.lookup_with_constraints(&pinyin_to_t9_digits(sp), &[], &pins, 12);
        assert!(!r_sp.candidates.first().is_some_and(|c| c.text.is_ascii()), "raw latin string must not be #1 for shunshougepi: {:?}", r_sp.candidates.first().map(|c| &c.text));
        assert!(r_sp.candidates.first().is_some_and(|c| !c.text.is_ascii() && !c.pinyin.is_empty()), "shunshougepi top1 should be Chinese: {:?}", r_sp.candidates.first().map(|c| &c.text));

        let wo = d.lookup_with_constraints("96", &[], &[Some('w'), Some('o')], 12);
        assert!(!wo.candidates.iter().take(6).any(|c| c.pinyin.is_empty() && c.text.chars().count() >= 6 && !c.text.is_ascii()), "wo top6 must not contain 6+ char LM rollouts");
    }

    #[test]
    fn reported_top1_must_match_typed_syllables_and_extensions_from_top2() {
        let d = dict();
        for (clean, label) in [
            ("263", "a ne"),
            ("96822968", "you ba you"),
            ("6382736", "ne ta ren"),
            ("967486636", "wo shuo men"),
            ("6374264636", "me shang men"),
        ] {
            let r = d.lookup(clean, None, 16);

            if let Some(t0) = r.candidates.first() {
                assert!(
                    is_whole_input_top1_candidate(t0, clean, &[], &[]),
                    "{label}: top1 should be whole-input for these inputs, got {} (py={}, cons={})",
                    t0.text, t0.pinyin, t0.consumed_digits,
                );
            }
            if let Some(t0) = r.candidates.first() {
                assert!(!t0.text.is_empty(), "{label} top1 non-empty");
            }
        }
    }

    #[test]
    fn reported_viterbi_cross_ctx_pseudo_word_cleanup_and_2026_slang() {
        let d = dict();
        // 1. "现在终于" + "更正常一点了" must produce 更正常一点了 at #1 (both with and without prev="终于")
        for prev in [None, Some("终于")] {
            let r = d.lookup_with_rich_context("4364943642426494342653", &[], &[], None, prev, 10);
            let top5: Vec<&str> = r.candidates.iter().take(5).map(|c| c.text.as_str()).collect();
            eprintln!("更正常一点了 (prev={prev:?}): {top5:?}");
            assert_eq!(top5.first().copied(), Some("更正常一点了"), "prev={prev:?} top5={top5:?}");
        }
        // 2. 像这个 (9426494343) must appear in Top-2 without locking xiang
        let r_xzg = d.lookup("9426494343", None, 10);
        let top5_xzg: Vec<&str> = r_xzg.candidates.iter().take(5).map(|c| c.text.as_str()).collect();
        eprintln!("像这个 (9426494343): {top5_xzg:?}");
        assert!(top5_xzg.iter().take(2).any(|&w| w == "像这个"), "像这个 not in top2: {top5_xzg:?}");

        // 3. 好多次 / 好多词 (42638624) must lead over 好多比 / 好多此
        let r_hdc = d.lookup("42638624", None, 10);
        let top5_hdc: Vec<&str> = r_hdc.candidates.iter().take(5).map(|c| c.text.as_str()).collect();
        eprintln!("好多次/好多词 (42638624): {top5_hdc:?}");
        assert!(top5_hdc.iter().take(2).any(|&w| w == "好多次"), "好多次 not in top2: {top5_hdc:?}");
        assert!(top5_hdc.iter().take(3).any(|&w| w == "好多词"), "好多词 not in top3: {top5_hdc:?}");

        // 4. 牛逼 (64824) must beat/exclude pseudo-word 你太
        let r_nb = d.lookup("64824", None, 10);
        let top5_nb: Vec<&str> = r_nb.candidates.iter().take(5).map(|c| c.text.as_str()).collect();
        eprintln!("牛逼 (64824): {top5_nb:?}");
        assert_eq!(top5_nb.first().copied(), Some("牛逼"), "牛逼 should be #1: {top5_nb:?}");
        assert!(!top5_nb.contains(&"你太"), "你太 pseudo-word still in top5: {top5_nb:?}");

        // 5. 滚木 (48668), 牢大 (52632), 哈基米 (425464)
        let r_gm = d.lookup("48668", None, 10);
        let top5_gm: Vec<&str> = r_gm.candidates.iter().take(5).map(|c| c.text.as_str()).collect();
        eprintln!("滚木 (48668): {top5_gm:?}");
        assert_eq!(top5_gm.first().copied(), Some("滚木"), "滚木 should be #1: {top5_gm:?}");

        let r_ld = d.lookup("52632", None, 10);
        let top5_ld: Vec<&str> = r_ld.candidates.iter().take(5).map(|c| c.text.as_str()).collect();
        eprintln!("牢大 (52632): {top5_ld:?}");
        assert!(top5_ld.iter().take(3).any(|&w| w == "牢大"), "牢大 not in top3: {top5_ld:?}");
        assert!(!top5_ld.iter().take(3).any(|&w| w == "看大"), "看大 fragment still in top3: {top5_ld:?}");

        let r_hjm = d.lookup("425464", None, 10);
        let top5_hjm: Vec<&str> = r_hjm.candidates.iter().take(5).map(|c| c.text.as_str()).collect();
        eprintln!("哈基米 (425464): {top5_hjm:?}");
        assert_eq!(top5_hjm.first().copied(), Some("哈基米"), "哈基米 should be #1: {top5_hjm:?}");

        // 6. Single-char spoken inversions: 像 in xiang top2, 次/词 in ci top2
        let r_xiang = d.lookup_with_constraints("94264", &["xiang".to_string()], &[], 10);
        let top4_xiang: Vec<&str> = r_xiang.candidates.iter().take(4).map(|c| c.text.as_str()).collect();
        eprintln!("xiang singles: {top4_xiang:?}");
        assert!(top4_xiang.iter().take(2).any(|&w| w == "像"), "像 not in xiang top2: {top4_xiang:?}");

        let r_ci = d.lookup_with_constraints("24", &["ci".to_string()], &[], 10);
        let top4_ci: Vec<&str> = r_ci.candidates.iter().take(4).map(|c| c.text.as_str()).collect();
        eprintln!("ci singles: {top4_ci:?}");
        assert!(top4_ci.iter().take(2).any(|&w| w == "次") && top4_ci.iter().take(2).any(|&w| w == "词"), "次/词 not in ci top2: {top4_ci:?}");

        // 7. Left sidebar stays fixed length + alphabetical order (gun before guo, geng before he)
        assert_eq!(r_gm.syllables.first().map(|s| s.as_str()), Some("gun"));
        let r_4364 = d.lookup("4364943642426494342653", None, 10);
        eprintln!("4364 sidebar: {:?}", &r_4364.syllables[..r_4364.syllables.len().min(6)]);
        assert_eq!(r_4364.syllables.first().map(|s| s.as_str()), Some("geng"));

        // 8. Archaic polyphone readings (不=fou, 是=ti, 有=wei) must never hijack sentences!
        for prev in [None, Some("已经")] {
            let r_dzd = d.lookup_with_rich_context("368944326", &[], &[], None, prev, 10);
            let top5_dzd: Vec<&str> = r_dzd.candidates.iter().take(5).map(|c| c.text.as_str()).collect();
            eprintln!("都知道 (368944326, prev={prev:?}): {top5_dzd:?}");
            assert_eq!(top5_dzd.first().copied(), Some("都知道"), "368944326 top1 must be 都知道: {top5_dzd:?}");
            assert!(!top5_dzd.contains(&"不知道"), "fou'zhi'dao must NEVER produce 不知道: {top5_dzd:?}");
        }
    }
}
