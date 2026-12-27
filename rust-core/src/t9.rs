use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// Mapping from a single lowercase ASCII letter (or 'v' for ü) to its T9 digit.
pub fn char_to_t9_digit(c: char) -> Option<char> {
    match c.to_ascii_lowercase() {
        'a' | 'b' | 'c' => Some('2'),
        'd' | 'e' | 'f' => Some('3'),
        'g' | 'h' | 'i' => Some('4'),
        'j' | 'k' | 'l' => Some('5'),
        'm' | 'n' | 'o' => Some('6'),
        'p' | 'q' | 'r' | 's' => Some('7'),
        't' | 'u' | 'v' | 'ü' => Some('8'),
        'w' | 'x' | 'y' | 'z' => Some('9'),
        _ => None,
    }
}

/// Converts a pinyin string (single syllable or space-separated syllables) to T9 digits.
pub fn pinyin_to_t9_digits(pinyin: &str) -> String {
    pinyin.chars().filter_map(char_to_t9_digit).collect()
}

/// Standard Mandarin pinyin syllables with a heuristic commonness weight (higher = more common).
/// Used to order T9 syllable filter candidates and break ties during segmentation.
const SYLLABLE_TABLE: &[(&str, u16)] = &[
    // Zero-initial
    ("a", 65), ("ai", 80), ("an", 85), ("ang", 45), ("ao", 60),
    ("e", 65), ("ei", 20), ("en", 50), ("eng", 10), ("er", 85),
    ("o", 45), ("ou", 55),
    // b
    ("ba", 88), ("bai", 82), ("ban", 84), ("bang", 75), ("bao", 85),
    ("bei", 85), ("ben", 80), ("beng", 40), ("bi", 85), ("bian", 82),
    ("biao", 78), ("bie", 78), ("bin", 48), ("bing", 78), ("bo", 72), ("bu", 96),
    // p
    ("pa", 65), ("pai", 68), ("pan", 64), ("pang", 58), ("pao", 66),
    ("pei", 68), ("pen", 45), ("peng", 70), ("pi", 68), ("pian", 70),
    ("piao", 62), ("pie", 38), ("pin", 66), ("ping", 78), ("po", 64),
    ("pou", 30), ("pu", 68),
    // m
    ("ma", 88), ("mai", 74), ("man", 76), ("mang", 64), ("mao", 72),
    ("me", 85), ("mei", 92), ("men", 92), ("meng", 72), ("mi", 74),
    ("mian", 80), ("miao", 62), ("mie", 48), ("min", 72), ("ming", 84),
    ("miu", 25), ("mo", 70), ("mou", 52), ("mu", 76),
    // f
    ("fa", 88), ("fan", 80), ("fang", 86), ("fei", 80), ("fen", 84),
    ("feng", 80), ("fo", 45), ("fou", 55), ("fu", 84),
    // d
    ("da", 94), ("dai", 82), ("dan", 86), ("dang", 84), ("dao", 92),
    ("de", 99), ("dei", 35), ("den", 10), ("deng", 84), ("di", 88),
    ("dia", 15), ("dian", 88), ("diao", 70), ("die", 52), ("ding", 82),
    ("diu", 48), ("dong", 86), ("dou", 90), ("du", 82), ("duan", 74),
    ("dui", 92), ("dun", 56), ("duo", 90),
    // t
    ("ta", 94), ("tai", 86), ("tan", 74), ("tang", 68), ("tao", 72),
    ("te", 78), ("teng", 54), ("ti", 86), ("tian", 92), ("tiao", 76),
    ("tie", 60), ("ting", 82), ("tong", 88), ("tou", 82), ("tu", 78),
    ("tuan", 64), ("tui", 72), ("tun", 36), ("tuo", 62),
    // n
    ("na", 92), ("nai", 62), ("nan", 80), ("nang", 32), ("nao", 68),
    ("ne", 84), ("nei", 78), ("nen", 36), ("neng", 90), ("ni", 97),
    ("nian", 88), ("niang", 52), ("niao", 50), ("nie", 38), ("nin", 76),
    ("ning", 60), ("niu", 68), ("nong", 64), ("nou", 10), ("nu", 54),
    ("nuan", 52), ("nun", 10), ("nuo", 50), ("nv", 78), ("nve", 32),
    // l
    ("la", 78), ("lai", 92), ("lan", 68), ("lang", 58), ("lao", 84),
    ("le", 97), ("lei", 74), ("leng", 60), ("li", 92), ("lia", 40),
    ("lian", 82), ("liang", 86), ("liao", 70), ("lie", 62), ("lin", 70),
    ("ling", 76), ("liu", 78), ("lo", 15), ("long", 68), ("lou", 66),
    ("lu", 82), ("luan", 60), ("lun", 70), ("luo", 74), ("lv", 74),
    ("lve", 50),
    // g
    ("ga", 28), ("gai", 84), ("gan", 86), ("gang", 78), ("gao", 86),
    ("ge", 95), ("gei", 88), ("gen", 82), ("geng", 84), ("gong", 88),
    ("gou", 78), ("gu", 78), ("gua", 60), ("guai", 58), ("guan", 88),
    ("guang", 76), ("gui", 76), ("gun", 48), ("guo", 94),
    // k
    ("ka", 68), ("kai", 90), ("kan", 90), ("kang", 64), ("kao", 72),
    ("ke", 94), ("kei", 12), ("ken", 62), ("keng", 42), ("kong", 80),
    ("kou", 78), ("ku", 66), ("kua", 48), ("kuai", 82), ("kuan", 62),
    ("kuang", 66), ("kui", 46), ("kun", 56), ("kuo", 54),
    // h
    ("ha", 72), ("hai", 92), ("han", 76), ("hang", 64), ("hao", 95),
    ("he", 94), ("hei", 68), ("hen", 90), ("heng", 56), ("hong", 76),
    ("hou", 90), ("hu", 76), ("hua", 88), ("huai", 68), ("huan", 82),
    ("huang", 72), ("hui", 94), ("hun", 56), ("huo", 84),
    // j
    ("ji", 90), ("jia", 92), ("jian", 88), ("jiang", 84), ("jiao", 86),
    ("jie", 88), ("jin", 88), ("jing", 90), ("jiong", 24), ("jiu", 94),
    ("ju", 82), ("juan", 54), ("jue", 82), ("jun", 70),
    // q
    ("qi", 92), ("qia", 42), ("qian", 88), ("qiang", 78), ("qiao", 62),
    ("qie", 74), ("qin", 68), ("qing", 88), ("qiong", 48), ("qiu", 76),
    ("qu", 90), ("quan", 84), ("que", 78), ("qun", 64),
    // x
    ("xi", 88), ("xia", 90), ("xian", 90), ("xiang", 92), ("xiao", 90),
    ("xie", 88), ("xin", 90), ("xing", 88), ("xiong", 56), ("xiu", 70),
    ("xu", 84), ("xuan", 74), ("xue", 84), ("xun", 66),
    // zh
    ("zha", 54), ("zhai", 48), ("zhan", 76), ("zhang", 80), ("zhao", 84),
    ("zhe", 96), ("zhei", 35), ("zhen", 86), ("zheng", 88), ("zhi", 94),
    ("zhong", 94), ("zhou", 76), ("zhu", 86), ("zhua", 54), ("zhuai", 32),
    ("zhuan", 74), ("zhuang", 76), ("zhui", 58), ("zhun", 72), ("zhuo", 62),
    // ch
    ("cha", 76), ("chai", 48), ("chan", 72), ("chang", 86), ("chao", 74),
    ("che", 80), ("chen", 68), ("cheng", 88), ("chi", 82), ("chong", 66),
    ("chou", 60), ("chu", 92), ("chua", 10), ("chuai", 26), ("chuan", 76),
    ("chuang", 70), ("chui", 52), ("chun", 64), ("chuo", 34),
    // sh
    ("sha", 66), ("shai", 46), ("shan", 76), ("shang", 94), ("shao", 82),
    ("she", 76), ("shei", 72), ("shen", 90), ("sheng", 88), ("shi", 98),
    ("shou", 88), ("shu", 88), ("shua", 50), ("shuai", 52), ("shuan", 28),
    ("shuang", 66), ("shui", 84), ("shun", 62), ("shuo", 92),
    // r
    ("ran", 78), ("rang", 86), ("rao", 48), ("re", 68), ("ren", 95),
    ("reng", 56), ("ri", 82), ("rong", 70), ("rou", 62), ("ru", 86),
    ("rua", 10), ("ruan", 68), ("rui", 46), ("run", 44), ("ruo", 60),
    // z
    ("za", 52), ("zai", 95), ("zan", 62), ("zang", 46), ("zao", 78),
    ("ze", 74), ("zei", 38), ("zen", 80), ("zeng", 68), ("zi", 90),
    ("zong", 80), ("zou", 84), ("zu", 74), ("zuan", 38), ("zui", 86),
    ("zun", 52), ("zuo", 92),
    // c
    ("ca", 40), ("cai", 86), ("can", 66), ("cang", 52), ("cao", 62),
    ("ce", 70), ("cen", 20), ("ceng", 58), ("ci", 78), ("cong", 86),
    ("cou", 36), ("cu", 50), ("cuan", 30), ("cui", 48), ("cun", 68),
    ("cuo", 74),
    // s
    ("sa", 44), ("sai", 56), ("san", 82), ("sang", 36), ("sao", 48),
    ("se", 68), ("sen", 48), ("seng", 30), ("si", 82), ("song", 74),
    ("sou", 54), ("su", 72), ("suan", 70), ("sui", 76), ("sun", 52),
    ("suo", 88),
    // y
    ("ya", 64), ("yan", 82), ("yang", 90), ("yao", 94), ("ye", 94),
    ("yi", 98), ("yin", 88), ("ying", 88), ("yo", 26), ("yong", 90),
    ("you", 96), ("yu", 90), ("yuan", 84), ("yue", 84), ("yun", 76),
    // w
    ("wa", 52), ("wai", 80), ("wan", 88), ("wang", 84), ("wei", 94),
    ("wen", 88), ("weng", 32), ("wo", 98), ("wu", 92),
];

struct T9Tables {
    /// Exact T9 digits -> list of matching valid syllables sorted by weight desc.
    by_t9: HashMap<String, Vec<(&'static str, u16)>>,
    /// All valid non-empty prefixes of syllables -> best syllable weight for tie breaking.
    valid_prefixes: HashSet<String>,
    /// Max syllable weight for every valid non-empty prefix (lengths 1..=6).
    prefix_max_weight: HashMap<String, u16>,
    /// T9 digits of partial prefixes -> best (prefix_string, best_full_weight) sorted by weight desc.
    prefix_by_t9: HashMap<String, Vec<(&'static str, u16)>>,
    /// Set of all valid full syllables for O(1) validation.
    valid_syllables: HashSet<&'static str>,
}

fn tables() -> &'static T9Tables {
    static TABLES: OnceLock<T9Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut by_t9: HashMap<String, Vec<(&'static str, u16)>> = HashMap::new();
        let mut valid_prefixes: HashSet<String> = HashSet::new();
        let mut prefix_best: HashMap<String, u16> = HashMap::new();
        let mut valid_syllables: HashSet<&'static str> = HashSet::new();

        for &(syl, weight) in SYLLABLE_TABLE {
            valid_syllables.insert(syl);
            let t9 = pinyin_to_t9_digits(syl);
            by_t9.entry(t9).or_default().push((syl, weight));

            for len in 1..=syl.len() {
                let p = &syl[..len];
                valid_prefixes.insert(p.to_string());
                let entry = prefix_best.entry(p.to_string()).or_insert(0);
                if weight > *entry {
                    *entry = weight;
                }
            }
        }

        for list in by_t9.values_mut() {
            list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        }

        // Store canonical &'static str prefix slices via SYLLABLE_TABLE matching.
        let mut prefix_by_t9: HashMap<String, Vec<(&'static str, u16)>> = HashMap::new();
        let mut seen_prefix: HashSet<&'static str> = HashSet::new();
        for &(syl, _) in SYLLABLE_TABLE {
            for len in 1..=syl.len() {
                let p = &syl[..len];
                if seen_prefix.insert(p) {
                    let w = prefix_best.get(p).copied().unwrap_or(1);
                    let pt9 = pinyin_to_t9_digits(p);
                    prefix_by_t9.entry(pt9).or_default().push((p, w));
                }
            }
        }
        for list in prefix_by_t9.values_mut() {
            list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        }

        T9Tables {
            by_t9,
            valid_prefixes,
            prefix_max_weight: prefix_best,
            prefix_by_t9,
            valid_syllables,
        }
    })
}

pub fn is_valid_syllable(syllable: &str) -> bool {
    tables().valid_syllables.contains(syllable)
}

pub fn all_valid_syllables() -> impl Iterator<Item = &'static str> {
    SYLLABLE_TABLE.iter().map(|&(s, _)| s)
}

pub fn is_valid_prefix(prefix: &str) -> bool {
    tables().valid_prefixes.contains(prefix)
}

pub fn pinyin_continuation_weight(prefix: &str, next: char) -> Option<u16> {
    let ch = next.to_ascii_lowercase();
    if !ch.is_ascii_lowercase() {
        return None;
    }
    let mut key = String::with_capacity(prefix.len() + 1);
    for p in prefix.chars() {
        key.push(p.to_ascii_lowercase());
    }
    key.push(ch);
    tables().prefix_max_weight.get(&key).copied()
}

pub fn pinyin_initial_weight(c: char) -> Option<u16> {
    let ch = c.to_ascii_lowercase();
    if !ch.is_ascii_lowercase() {
        return None;
    }
    let mut buf = [0u8; 4];
    let key = ch.encode_utf8(&mut buf);
    tables().prefix_max_weight.get(key).copied()
}

/// Returns the letters on a T9 digit key (`'2'..='9'`).
pub fn t9_digit_letters(d: char) -> &'static str {
    match d {
        '2' => "abc",
        '3' => "def",
        '4' => "ghi",
        '5' => "jkl",
        '6' => "mno",
        '7' => "pqrs",
        '8' => "tuv",
        '9' => "wxyz",
        _ => "",
    }
}

/// Returns true iff every character position in `text` satisfies its optional pin in `pins`.
pub fn matches_pins(text: &str, pins: &[Option<char>]) -> bool {
    text.chars().enumerate().all(|(idx, ch)| {
        match pins.get(idx).copied().flatten() {
            Some(req) => ch == req,
            None => true,
        }
    })
}

/// Returns true iff `clean_digits` (respecting `locked` and `clean_pins`) can match an exact
/// single Mandarin pinyin syllable.
pub fn has_exact_single_syllable(
    clean_digits: &str,
    locked: &[&str],
    clean_pins: &[Option<char>],
) -> bool {
    if clean_digits.is_empty() || clean_digits.len() > 6 || locked.len() > 1 {
        return false;
    }
    let Some(list) = tables().by_t9.get(clean_digits) else {
        return false;
    };
    list.iter().any(|&(syl, _)| {
        if !matches_pins(syl, clean_pins) {
            return false;
        }
        if let Some(&lock) = locked.first() {
            (lock.len() == 1 && syl.starts_with(lock)) || syl == lock
        } else {
            true
        }
    })
}

/// Formats a space-separated pinyin string into apostrophe-separated jianpin initials
/// if its initials match `clean_digits` and `clean_pins`.
pub fn format_jianpin_display(
    pinyin: &str,
    clean_digits: &str,
    clean_pins: &[Option<char>],
) -> Option<String> {
    if pinyin.is_empty() || clean_digits.is_empty() {
        return None;
    }
    let initials: Vec<char> = pinyin
        .split(' ')
        .filter_map(|s| s.chars().next())
        .collect();
    if initials.len() != clean_digits.len() {
        return None;
    }
    let mut digits_match = String::with_capacity(initials.len());
    for (idx, &ch) in initials.iter().enumerate() {
        digits_match.push(char_to_t9_digit(ch)?);
        if let Some(req) = clean_pins.get(idx).copied().flatten() {
            if ch != req {
                return None;
            }
        }
    }
    if digits_match != clean_digits {
        return None;
    }
    let mut out = String::with_capacity(initials.len() * 2);
    for (idx, ch) in initials.iter().enumerate() {
        if idx > 0 {
            out.push('\'');
        }
        out.push(*ch);
    }
    Some(out)
}

/// Returns valid pinyin syllables AND valid single initial letters matching a leading
/// prefix of `digits` for the left sidebar. Ordered longest-first, alphabetical within
/// the same length; single-letter initials sort alphabetically last (e.g. `"426"` ->
/// `gan, gao, han, hao, ...`, `"6"` -> `m, n, o`) so sidebar positions stay predictable.
pub fn matching_syllables_for_prefix(digits: &str) -> Vec<&'static str> {
    matching_syllables_for_prefix_with_pins(digits, &[])
}

/// Same as `matching_syllables_for_prefix`, filtered by exact pinned letters aligned with `digits`.
pub fn matching_syllables_for_prefix_with_pins(
    digits: &str,
    pins: &[Option<char>],
) -> Vec<&'static str> {
    let leading_quotes = digits.len() - digits.trim_start_matches('\'').len();
    let trimmed = &digits[leading_quotes..];
    let chunk = trimmed.split('\'').next().unwrap_or("");
    if chunk.is_empty() {
        return Vec::new();
    }
    let chunk_pins: &[Option<char>] = if pins.len() > leading_quotes {
        let rem = &pins[leading_quotes..];
        let take = chunk.len().min(rem.len());
        &rem[..take]
    } else {
        &[]
    };

    let tbl = tables();
    let max_len = chunk.len().min(6);
    let mut out: Vec<&'static str> = Vec::new();
    let mut seen: HashSet<&'static str> = HashSet::new();

    for len in 2..=max_len {
        let sub = &chunk[..len];
        if !sub.chars().all(|c| ('2'..='9').contains(&c)) {
            continue;
        }
        let sub_pins = if chunk_pins.len() >= len {
            &chunk_pins[..len]
        } else {
            chunk_pins
        };
        if let Some(list) = tbl.by_t9.get(sub) {
            for &(syl, _) in list {
                if matches_pins(syl, sub_pins) && seen.insert(syl) {
                    out.push(syl);
                }
            }
        }
    }

    // Single-letter initials/prefixes for the leading digit (m, n, o for '6'), sorted alphabetically.
    if let Some(first_digit) = chunk.chars().next() {
        let first_str = &chunk[..first_digit.len_utf8()];
        let first_pins = if chunk_pins.is_empty() {
            &[]
        } else {
            &chunk_pins[..1]
        };
        if let Some(list) = tbl.prefix_by_t9.get(first_str) {
            for &(letter, _) in list {
                if letter.len() == 1 && matches_pins(letter, first_pins) && seen.insert(letter) {
                    out.push(letter);
                }
            }
        }
    }

    out.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    out
}

#[derive(Clone, Copy)]
struct SegNode {
    prev_pos: u16,
    prev_idx: u16,
    token: &'static str,
    pinned_char: char,
    penalty: i64,
    path_hash: u64,
    is_complete: bool,
}

#[inline]
fn fnv_mix_str(mut h: u64, s: &str) -> u64 {
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= b'\'' as u64;
    h.wrapping_mul(0x100000001b3)
}

#[inline]
fn fnv_mix_char(mut h: u64, c: char) -> u64 {
    let mut buf = [0u8; 4];
    for &b in c.encode_utf8(&mut buf).as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h ^= b'\'' as u64;
    h.wrapping_mul(0x100000001b3)
}

fn prune_seg_beam(beam: &mut Vec<SegNode>, width: usize) {
    beam.sort_by(|a, b| a.penalty.cmp(&b.penalty));
    let mut kept: Vec<SegNode> = Vec::with_capacity(width);
    for node in beam.drain(..) {
        if kept.iter().any(|k| k.path_hash == node.path_hash) {
            continue;
        }
        kept.push(node);
        if kept.len() >= width {
            break;
        }
    }
    *beam = kept;
}

fn reconstruct_seg_tokens(states: &[Vec<SegNode>], end_pos: usize, node_idx: usize) -> Vec<String> {
    let mut rev: Vec<String> = Vec::new();
    let mut pos = end_pos;
    let mut idx = node_idx;
    while pos > 0 {
        let node = states[pos][idx];
        if !node.token.is_empty() {
            rev.push(node.token.to_string());
        } else {
            rev.push(node.pinned_char.to_string());
        }
        if node.prev_pos == u16::MAX {
            break;
        }
        pos = node.prev_pos as usize;
        idx = node.prev_idx as usize;
    }
    rev.reverse();
    rev
}

/// Segments a single contiguous digit chunk (containing only `'2'..='9'`) into valid
/// syllable sequences, optionally filtering the leading letter or trailing partial prefix by `pins`.
/// Uses zero-allocation `Copy` backpointer nodes so long inputs never clone `Vec<String>`.
fn segment_chunk_with_pins(
    chunk: &str,
    locked_initial_filter: Option<&str>,
    pins: &[Option<char>],
    allow_partial_tail: bool,
) -> Vec<Vec<String>> {
    let n = chunk.len();
    if n == 0 {
        return Vec::new();
    }
    let tbl = tables();
    const BEAM_WIDTH: usize = 16;
    const FNV_OFFSET: u64 = 0xcbf29ce484222325;

    let mut states: Vec<Vec<SegNode>> = vec![Vec::new(); n + 1];
    states[0].push(SegNode {
        prev_pos: u16::MAX,
        prev_idx: 0,
        token: "",
        pinned_char: '\0',
        penalty: 0,
        path_hash: FNV_OFFSET,
        is_complete: true,
    });

    for i in 0..n {
        if states[i].is_empty() {
            continue;
        }
        prune_seg_beam(&mut states[i], BEAM_WIDTH);

        // Try complete syllables starting at i.
        let max_len = (n - i).min(6);
        for len in 1..=max_len {
            let sub = &chunk[i..i + len];
            let sub_pins = if pins.len() >= i + len {
                &pins[i..i + len]
            } else if i < pins.len() {
                &pins[i..]
            } else {
                &[]
            };
            if let Some(syls) = tbl.by_t9.get(sub) {
                let (left, right) = states.split_at_mut(i + 1);
                let current = &left[i];
                let target = &mut right[len - 1];
                for &(syl, weight) in syls.iter().take(6) {
                    if !matches_pins(syl, sub_pins) {
                        continue;
                    }
                    if i == 0 {
                        if let Some(req) = locked_initial_filter {
                            if !syl.starts_with(req) {
                                continue;
                            }
                        }
                    }
                    // Strongly favor fewer syllables (longer matches) and higher commonness.
                    let step_penalty = 10_000 - (len as i64 * 1_200) - (weight as i64 * 10);
                    for (idx, node) in current.iter().enumerate() {
                        if !node.is_complete {
                            continue;
                        }
                        target.push(SegNode {
                            prev_pos: i as u16,
                            prev_idx: idx as u16,
                            token: syl,
                            pinned_char: '\0',
                            penalty: node.penalty + step_penalty,
                            path_hash: fnv_mix_str(node.path_hash, syl),
                            is_complete: true,
                        });
                    }
                }
            }
        }

        // Penalized 1-digit pinyin-initial fallback so mixed full+Jianpin or stray digits
        // keep valid syllable segmentation alive without ever emitting raw digits.
        if let Some(p) = pins.get(i).copied().flatten() {
            let allowed = i != 0
                || locked_initial_filter
                    .map(|req| req.starts_with(p))
                    .unwrap_or(true);
            if allowed {
                let (left, right) = states.split_at_mut(i + 1);
                let current = &left[i];
                let target = &mut right[0];
                for (idx, node) in current.iter().enumerate() {
                    if !node.is_complete {
                        continue;
                    }
                    target.push(SegNode {
                        prev_pos: i as u16,
                        prev_idx: idx as u16,
                        token: "",
                        pinned_char: p,
                        penalty: node.penalty + 24_000,
                        path_hash: fnv_mix_char(node.path_hash, p),
                        is_complete: true,
                    });
                }
            }
        } else if let Some(prefixes) = tbl.prefix_by_t9.get(&chunk[i..i + 1]) {
            let (left, right) = states.split_at_mut(i + 1);
            let current = &left[i];
            let target = &mut right[0];
            for &(pref, weight) in prefixes
                .iter()
                .filter(|&&(pref, _)| {
                    pref.len() == 1
                        && (i != 0
                            || locked_initial_filter
                                .map(|req| pref.starts_with(req))
                                .unwrap_or(true))
                })
                .take(2)
            {
                let step_penalty = 24_000 - (weight as i64 * 5);
                for (idx, node) in current.iter().enumerate() {
                    if !node.is_complete {
                        continue;
                    }
                    target.push(SegNode {
                        prev_pos: i as u16,
                        prev_idx: idx as u16,
                        token: pref,
                        pinned_char: '\0',
                        penalty: node.penalty + step_penalty,
                        path_hash: fnv_mix_str(node.path_hash, pref),
                        is_complete: true,
                    });
                }
            }
        }

        // Try partial trailing prefix syllable at the tail of the chunk.
        if allow_partial_tail && n - i <= 5 {
            let tail = &chunk[i..n];
            let tail_pins = if pins.len() >= n {
                &pins[i..n]
            } else if i < pins.len() {
                &pins[i..]
            } else {
                &[]
            };
            if let Some(prefixes) = tbl.prefix_by_t9.get(tail) {
                let matched_pref = prefixes.iter().copied().find(|&(p, _)| {
                    matches_pins(p, tail_pins)
                        && (i != 0
                            || locked_initial_filter
                                .map(|req| p.starts_with(req))
                                .unwrap_or(true))
                });
                if let Some((pref, weight)) = matched_pref {
                    let step_penalty = 12_500 - (tail.len() as i64 * 900) - (weight as i64 * 5);
                    let (left, right) = states.split_at_mut(i + 1);
                    let current = &left[i];
                    let target = &mut right[n - i - 1];
                    for (idx, node) in current.iter().enumerate() {
                        if !node.is_complete {
                            continue;
                        }
                        target.push(SegNode {
                            prev_pos: i as u16,
                            prev_idx: idx as u16,
                            token: pref,
                            pinned_char: '\0',
                            penalty: node.penalty + step_penalty,
                            path_hash: fnv_mix_str(node.path_hash, pref),
                            is_complete: false,
                        });
                    }
                }
            }
        }
    }

    if !states[n].is_empty() {
        prune_seg_beam(&mut states[n], 12);
        let mut out: Vec<Vec<String>> = Vec::with_capacity(states[n].len());
        let mut seen: HashSet<String> = HashSet::new();
        for idx in 0..states[n].len() {
            let tokens = reconstruct_seg_tokens(&states, n, idx);
            let key = tokens.join("'");
            if seen.insert(key) {
                out.push(tokens);
                if out.len() >= 12 {
                    break;
                }
            }
        }
        return out;
    }

    // Fallback: take the furthest reachable position and append leftover raw digits/pins.
    for pos in (0..n).rev() {
        if !states[pos].is_empty() {
            prune_seg_beam(&mut states[pos], 1);
            let mut best = reconstruct_seg_tokens(&states, pos, 0);
            best.push(render_pinned_tail(&chunk[pos..], pins.get(pos..).unwrap_or(&[])));
            return vec![best];
        }
    }

    vec![vec![render_pinned_tail(chunk, pins)]]
}

pub(crate) fn render_pinned_tail(chunk: &str, pins: &[Option<char>]) -> String {
    chunk
        .chars()
        .enumerate()
        .map(|(i, d)| {
            pins.get(i).copied().flatten().unwrap_or(match d {
                '2' => 'a',
                '3' => 'd',
                '4' => 'g',
                '5' => 'j',
                '6' => 'n',
                '7' => 's',
                '8' => 't',
                '9' => 'y',
                _ => d,
            })
        })
        .collect()
}

/// Segments a T9 digit string (supporting `'` delimiters, multi-segment locked syllables,
/// and per-position exact pinned letters) into candidate pinyin syllable sequences.
pub fn segment_t9_constrained(
    digits: &str,
    locked_syllables: &[String],
    pins: &[Option<char>],
) -> Vec<Vec<String>> {
    if digits.is_empty() {
        return Vec::new();
    }

    let bytes = digits.as_bytes();
    let mut raw_pos = 0usize;
    let mut fixed_tokens: Vec<String> = Vec::new();
    let mut initial_filter: Option<&str> = None;

    for (lock_idx, lock) in locked_syllables.iter().enumerate() {
        while raw_pos < bytes.len() && bytes[raw_pos] == b'\'' {
            raw_pos += 1;
        }
        let lock_t9 = pinyin_to_t9_digits(lock);
        if lock_t9.is_empty() {
            break;
        }

        // Collect clean digits from raw_pos within current check to verify prefix match.
        let mut temp_clean = String::new();
        let mut end_pos = raw_pos;
        let mut crossed_quote = false;
        while end_pos < bytes.len() && temp_clean.len() < lock_t9.len() {
            if bytes[end_pos] == b'\'' {
                crossed_quote = true;
                end_pos += 1;
            } else {
                temp_clean.push(bytes[end_pos] as char);
                end_pos += 1;
            }
        }
        if crossed_quote || temp_clean != lock_t9 {
            break;
        }

        // If this is the sole lock, a 1-letter non-syllable initial (e.g. "n"), and the same
        // quote-delimited chunk continues with more digits, treat it as a leading filter so
        // "64" + ["n"] segments as "ni" rather than "n'4".
        let next_is_same_chunk = end_pos < bytes.len() && bytes[end_pos] != b'\'';
        if lock_idx == 0
            && locked_syllables.len() == 1
            && lock.len() == 1
            && !is_valid_syllable(lock)
            && next_is_same_chunk
        {
            initial_filter = Some(lock.as_str());
            break;
        }

        fixed_tokens.push(lock.clone());
        raw_pos = end_pos;
        while raw_pos < bytes.len() && bytes[raw_pos] == b'\'' {
            raw_pos += 1;
        }
    }

    // Extract remaining chunks along with their aligned pins slices.
    let mut chunks: Vec<(&str, &[Option<char>])> = Vec::new();
    let mut idx = raw_pos;
    while idx < bytes.len() {
        while idx < bytes.len() && bytes[idx] == b'\'' {
            idx += 1;
        }
        if idx >= bytes.len() {
            break;
        }
        let start = idx;
        while idx < bytes.len() && bytes[idx] != b'\'' {
            idx += 1;
        }
        let sub = &digits[start..idx];
        if sub.chars().all(|c| ('2'..='9').contains(&c)) {
            let sub_pins: &[Option<char>] = if pins.len() >= idx {
                &pins[start..idx]
            } else if start < pins.len() {
                &pins[start..]
            } else {
                &[]
            };
            chunks.push((sub, sub_pins));
        }
    }

    if chunks.is_empty() {
        return if fixed_tokens.is_empty() {
            Vec::new()
        } else {
            vec![fixed_tokens]
        };
    }

    let mut combined: Vec<Vec<String>> = vec![fixed_tokens];
    for (c_idx, (chunk, chunk_pins)) in chunks.iter().enumerate() {
        let filter = if c_idx == 0 { initial_filter } else { None };
        let allow_partial = c_idx + 1 == chunks.len();
        let segs = segment_chunk_with_pins(chunk, filter, chunk_pins, allow_partial);
        if segs.is_empty() {
            return Vec::new();
        }
        let mut next = Vec::new();
        for prefix in &combined {
            for seg in segs.iter().take(4) {
                let mut merged = prefix.clone();
                merged.extend(seg.iter().cloned());
                next.push(merged);
                if next.len() >= 12 {
                    break;
                }
            }
            if next.len() >= 12 {
                break;
            }
        }
        combined = next;
    }
    combined
}

/// Segments a T9 digit string (supporting `'` manual delimiters from key `1`)
/// into candidate pinyin syllable sequences, ranked best-first.
pub fn segment_t9(digits: &str, locked_syllable: Option<&str>) -> Vec<Vec<String>> {
    let locked: Vec<String> = locked_syllable.map(|s| vec![s.to_string()]).unwrap_or_default();
    segment_t9_constrained(digits, &locked, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_pinyin_to_t9() {
        assert_eq!(pinyin_to_t9_digits("ni hao"), "64426");
        assert_eq!(pinyin_to_t9_digits("zhong wen"), "94664936");
        assert_eq!(pinyin_to_t9_digits("lv"), "58");
    }

    #[test]
    fn prefix_syllables_longest_first() {
        let syls = matching_syllables_for_prefix("64426");
        assert!(syls.contains(&"ni"));
        assert!(syls.contains(&"mi"));
        let ni_pos = syls.iter().position(|&s| s == "ni").unwrap();
        let o_pos = syls.iter().position(|&s| s == "o").unwrap();
        assert!(ni_pos < o_pos);
    }

    #[test]
    fn prefix_syllables_alphabetical_for_spatial_memory() {
        let s426 = matching_syllables_for_prefix("426");
        assert_eq!(&s426[..4], &["gan", "gao", "han", "hao"]);
        assert_eq!(s426.iter().find(|&&s| s == "m").map(|s| s.len()), None);
        let s6 = matching_syllables_for_prefix("6");
        let singles: Vec<&str> = s6.iter().copied().filter(|s| s.len() == 1).collect();
        assert_eq!(singles, vec!["m", "n", "o"]);
        let s64 = matching_syllables_for_prefix("64");
        let mi_pos = s64.iter().position(|&s| s == "mi").unwrap();
        let ni_pos = s64.iter().position(|&s| s == "ni").unwrap();
        assert!(mi_pos < ni_pos);
    }

    #[test]
    fn segment_t9_basic_and_delimiter() {
        let segs = segment_t9("64426", None);
        assert!(!segs.is_empty());
        assert_eq!(segs[0], vec!["ni".to_string(), "hao".to_string()]);

        let xian = segment_t9("94'26", None);
        assert!(xian.iter().any(|s| s == &vec!["xi".to_string(), "an".to_string()]));
        assert!(!xian.iter().any(|s| s == &vec!["xian".to_string()]));
    }

    #[test]
    fn segment_t9_with_locked_syllable() {
        let segs = segment_t9("64426", Some("mi"));
        assert!(!segs.is_empty());
        assert_eq!(segs[0][0], "mi");
        assert_eq!(segs[0][1], "hao");
    }

    #[test]
    fn pinned_letters_filter_syllables_and_segmentation() {
        let pins = [Some('j'), None];
        let syls = matching_syllables_for_prefix_with_pins("54", &pins);
        assert!(syls.contains(&"ji"));
        assert!(syls.contains(&"j"));
        assert!(!syls.contains(&"li"));
        assert!(!syls.contains(&"l"));

        let segs = segment_t9_constrained("54", &[], &pins);
        assert_eq!(segs[0], vec!["ji".to_string()]);
    }

    #[test]
    fn long_and_mixed_t9_never_emit_raw_digits() {
        let segs = segment_t9("46898262494926433", None);
        assert!(!segs.is_empty());
        assert_eq!(
            segs[0],
            vec!["hou", "yuan", "bi", "yi", "yang", "de"]
                .into_iter()
                .map(String::from)
                .collect::<Vec<_>>()
        );

        let mixed = segment_t9("4689826249926433", None);
        assert!(!mixed.is_empty());
        assert!(mixed[0]
            .iter()
            .all(|t| !t.chars().any(|c| c.is_ascii_digit())));
        assert!(mixed[0].iter().any(|t| t == "yang"));
        assert!(mixed[0].iter().any(|t| t == "de"));

        let jp = segment_t9("57525", None);
        assert!(!jp.is_empty());
        assert!(jp[0].iter().all(|t| !t.chars().any(|c| c.is_ascii_digit())));
    }
}
