use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::assoc::{static_bigrams_for, CommitSnapshot, UserMemory};
use crate::dict::{Candidate, ImeDict};
use crate::t9::{
    char_to_t9_digit, is_valid_prefix, is_valid_syllable, matches_pins,
    matching_syllables_for_prefix_with_pins, pinyin_to_t9_digits, segment_t9_constrained,
};

const MAX_CANDIDATES: usize = 96;
const MAX_COMPOSING_DIGITS: usize = 64;
const MAX_ASSOCIATIONS: usize = 12;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImeMode {
    ChineseT9,
    EnglishQwerty,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImeState {
    pub mode: ImeMode,
    pub composing_display: String,
    pub digits: String,
    pub locked_syllable: Option<String>,
    pub locked_syllables: Vec<String>,
    pub syllables: Vec<String>,
    pub candidates: Vec<String>,
    pub associations: Vec<String>,
    pub committed_text: Option<String>,
    pub delete_before_cursor: bool,
}

pub struct ImeEngine {
    mode: ImeMode,
    digits: String,
    pinned_letters: Vec<Option<char>>,
    t9_taps: Vec<Option<crate::t9_spatial::RawT9Tap>>,
    cur_t9_sess_ctx: Option<(Vec<f32>, usize, f32)>,
    last_t9_sess_ctx: Option<(Vec<f32>, std::time::Instant, f32)>,
    locked_syllables: Vec<String>,
    dict: ImeDict,
    fuzzy_pinyin: bool,
    emoji_candidates_enabled: bool,
    smart_memory_enabled: bool,
    private_mode: bool,
    active_app: Option<String>,
    memory: UserMemory,
    shortcuts_tsv: String,
    domain_pack_tsvs: HashMap<String, String>,
    prev2_committed: Option<String>,
    last_committed: Option<String>,
    last_commit_receipt: Option<(CommitSnapshot, usize)>,
    session_pieces: Vec<(String, String)>,
    cached_candidates: Vec<Candidate>,
    cached_syllables: Vec<String>,
    cached_active_locked: Option<String>,
    cached_display: String,
    cached_associations: Vec<String>,
}

impl Default for ImeEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl ImeEngine {
    pub fn new() -> Self {
        Self {
            mode: ImeMode::ChineseT9,
            digits: String::new(),
            pinned_letters: Vec::new(),
            t9_taps: Vec::new(),
            cur_t9_sess_ctx: None,
            last_t9_sess_ctx: None,
            locked_syllables: Vec::new(),
            dict: ImeDict::new_embedded(),
            fuzzy_pinyin: false,
            emoji_candidates_enabled: true,
            smart_memory_enabled: false,
            private_mode: false,
            active_app: None,
            memory: UserMemory::new(),
            shortcuts_tsv: String::new(),
            domain_pack_tsvs: HashMap::new(),
            prev2_committed: None,
            last_committed: None,
            last_commit_receipt: None,
            session_pieces: Vec::new(),
            cached_candidates: Vec::new(),
            cached_syllables: Vec::new(),
            cached_active_locked: None,
            cached_display: String::new(),
            cached_associations: Vec::new(),
        }
    }

    pub fn mode(&self) -> ImeMode {
        self.mode
    }

    pub fn dict(&self) -> &ImeDict {
        &self.dict
    }

    pub fn set_mode(&mut self, mode: ImeMode) -> ImeState {
        self.mode = mode;
        self.digits.clear();
        self.pinned_letters.clear();
        self.t9_taps.clear();
        self.locked_syllables.clear();
        self.cached_active_locked = None;
        self.prev2_committed = None;
        self.last_committed = None;
        self.last_commit_receipt = None;
        self.session_pieces.clear();
        self.cached_associations.clear();
        self.recompute();
        self.snapshot(None, false)
    }

    fn is_number_mode(&self) -> bool {
        self.digits.starts_with('1')
    }

    pub fn input_t9_digit(&mut self, digit: char) -> ImeState {
        if self.mode != ImeMode::ChineseT9 {
            return self.snapshot(None, false);
        }
        if self.is_number_mode() {
            if ('0'..='9').contains(&digit) {
                self.cached_associations.clear();
                self.digits.push(digit);
                self.pinned_letters.push(None);
                self.t9_taps.push(None);
                self.recompute();
            }
            return self.snapshot(None, false);
        }
        match digit {
            '2'..='9' => {
                let auto_committed = if self.digits.len() >= MAX_COMPOSING_DIGITS {
                    self.commit_top_or_space()
                        .committed_text
                        .filter(|s| s != " ")
                } else {
                    None
                };
                self.cached_associations.clear();
                self.digits.push(digit);
                self.pinned_letters.push(None);
                self.t9_taps.push(None);
                self.validate_locked_syllables();
                self.recompute();
                self.snapshot(auto_committed, false)
            }
            '1' => {
                if self.digits.is_empty() {
                    self.cached_associations.clear();
                    self.prev2_committed = None;
                    self.last_committed = None;
                    self.last_commit_receipt = None;
                    self.digits.push('1');
                    self.pinned_letters.push(None);
                    self.t9_taps.push(None);
                    self.recompute();
                    return self.snapshot(None, false);
                }
                if !self.digits.ends_with('\'') {
                    self.cached_associations.clear();
                    self.digits.push('\'');
                    self.pinned_letters.push(None);
                    self.t9_taps.push(None);
                    self.recompute();
                }
                self.snapshot(None, false)
            }
            _ => self.snapshot(None, false),
        }
    }

    /// Streams a raw T9 3x3 grid tap through T9SpatialNet v2 (with Hybrid Core Guardrail).
    /// When the current composing buffer consists purely of unpinned, unlocked taps, the
    /// entire tap sequence is re-decoded so BiGRU + Session FiLM can retroactively correct
    /// earlier edge taps as drift context accumulates.
    pub fn input_t9_tap(
        &mut self,
        tap: crate::t9_spatial::RawT9Tap,
        key_rects_norm: &[[f32; 4]; 9],
        aspect: f32,
    ) -> ImeState {
        let fallback_idx =
            crate::t9_spatial::nearest_key_idx(tap.up_x, tap.up_y, key_rects_norm, aspect);
        let fallback_digit = (b'1' + fallback_idx as u8) as char;

        if self.mode != ImeMode::ChineseT9
            || self.is_number_mode()
            || !crate::t9_spatial::is_global_t9_spatial_ready()
        {
            return self.input_t9_digit(fallback_digit);
        }

        let auto_committed = if self.digits.len() >= MAX_COMPOSING_DIGITS {
            self.commit_top_or_space()
                .committed_text
                .filter(|s| s != " ")
        } else {
            None
        };

        let prev_ctx_vec: Option<Vec<f32>> = match &self.last_t9_sess_ctx {
            Some((ctx, ts, prev_aspect))
                if ts.elapsed().as_secs() <= 60 && (aspect - *prev_aspect).abs() <= 0.05 =>
            {
                Some(ctx.clone())
            }
            Some(_) => {
                self.last_t9_sess_ctx = None;
                None
            }
            None => None,
        };

        let pure_tap_stream = self.locked_syllables.is_empty()
            && self.pinned_letters.iter().all(|p| p.is_none())
            && self.t9_taps.len() == self.digits.len()
            && self.t9_taps.iter().all(|t| t.is_some());

        if pure_tap_stream {
            let mut seq: Vec<crate::t9_spatial::RawT9Tap> =
                self.t9_taps.iter().filter_map(|t| *t).collect();
            seq.push(tap);
            let mut decoded = match crate::t9_spatial::decode_with_global_t9_spatial_ctx(
                &seq,
                key_rects_norm,
                aspect,
                prev_ctx_vec.as_deref(),
            ) {
                Some((s, ctx)) => {
                    if !ctx.is_empty() {
                        self.cur_t9_sess_ctx = Some((ctx, seq.len(), aspect));
                    }
                    s
                }
                None => {
                    let mut s = self.digits.clone();
                    s.push(fallback_digit);
                    s
                }
            };

            // Guard C: on the very first tap, never enter number mode unless down or up
            // actually landed on key '1'.
            if seq.len() == 1 && decoded == "1" {
                let down_idx = crate::t9_spatial::nearest_key_idx(
                    tap.down_x,
                    tap.down_y,
                    key_rects_norm,
                    aspect,
                );
                if fallback_digit != '1' && down_idx != 0 {
                    decoded = fallback_digit.to_string();
                }
            }

            self.cached_associations.clear();
            if decoded.len() == 1 && decoded == "1" {
                self.prev2_committed = None;
                self.last_committed = None;
                self.last_commit_receipt = None;
                self.digits.clear();
                self.pinned_letters.clear();
                self.t9_taps.clear();
                self.cur_t9_sess_ctx = None;
                self.digits.push('1');
                self.pinned_letters.push(None);
                self.t9_taps.push(Some(tap));
                self.recompute();
                return self.snapshot(auto_committed, false);
            }

            self.digits.clear();
            self.pinned_letters.clear();
            self.t9_taps.clear();
            for (idx, ch) in decoded.chars().enumerate() {
                let raw_t = seq.get(idx).copied();
                match ch {
                    '2'..='9' => {
                        self.digits.push(ch);
                        self.pinned_letters.push(None);
                        self.t9_taps.push(raw_t);
                    }
                    '1' => {
                        if idx == 0 {
                            self.digits.push('1');
                            self.pinned_letters.push(None);
                            self.t9_taps.push(raw_t);
                        } else if !self.digits.ends_with('\'') {
                            self.digits.push('\'');
                            self.pinned_letters.push(None);
                            self.t9_taps.push(raw_t);
                        }
                    }
                    _ => {}
                }
            }
            self.validate_locked_syllables();
            self.recompute();
            return self.snapshot(auto_committed, false);
        }

        // Mixed session (has locked syllables or pinned flick letters): decode using available
        // tap context and apply only the newly resolved trailing digit.
        let mut seq: Vec<crate::t9_spatial::RawT9Tap> =
            self.t9_taps.iter().filter_map(|t| *t).collect();
        seq.push(tap);
        let chosen = crate::t9_spatial::decode_with_global_t9_spatial_ctx(
            &seq,
            key_rects_norm,
            aspect,
            prev_ctx_vec.as_deref(),
        )
        .and_then(|(s, ctx)| {
            if !ctx.is_empty() {
                self.cur_t9_sess_ctx = Some((ctx, seq.len(), aspect));
            }
            s.chars().last()
        })
        .unwrap_or(fallback_digit);
        let before_len = self.digits.len();
        let mut st = self.input_t9_digit(chosen);
        if self.digits.len() > before_len {
            if let Some(last) = self.t9_taps.last_mut() {
                *last = Some(tap);
            }
        }
        if st.committed_text.is_none() {
            st.committed_text = auto_committed;
        }
        st
    }

    /// Inputs an exact pinyin letter (e.g. from 9-key directional flick) as both its T9
    /// digit and an exact letter constraint at that position, skipping ambiguous syllables.
    pub fn input_exact_pinyin_letter(&mut self, letter: char) -> ImeState {
        if self.mode != ImeMode::ChineseT9 {
            return self.snapshot(None, false);
        }
        let lower = letter.to_ascii_lowercase();
        let Some(digit) = char_to_t9_digit(lower) else {
            return self.snapshot(None, false);
        };
        let normalized = if lower == 'ü' { 'v' } else { lower };
        let committed = if self.is_number_mode() {
            let num = std::mem::take(&mut self.digits);
            self.pinned_letters.clear();
            self.t9_taps.clear();
            self.locked_syllables.clear();
            self.session_pieces.clear();
            self.prev2_committed = None;
            self.last_committed = None;
            self.last_commit_receipt = None;
            Some(num)
        } else if self.digits.len() >= MAX_COMPOSING_DIGITS {
            self.commit_top_or_space()
                .committed_text
                .filter(|s| s != " ")
        } else {
            None
        };
        self.cached_associations.clear();
        self.digits.push(digit);
        self.pinned_letters.push(Some(normalized));
        self.t9_taps.push(None);
        self.validate_locked_syllables();
        self.recompute();
        self.snapshot(committed, false)
    }

    pub fn select_syllable(&mut self, syllable: &str) -> ImeState {
        let normalized = syllable.trim().to_ascii_lowercase();
        if normalized.is_empty() || self.digits.is_empty() {
            return self.snapshot(None, false);
        }

        let clean_len = self.clean_digit_len();
        let locked_clean_len = self.locked_clean_len();

        if locked_clean_len < clean_len {
            if self.is_valid_lock_at(&normalized, locked_clean_len) {
                self.locked_syllables.push(normalized);
            }
        } else if let Some(last_len) = self
            .locked_syllables
            .last()
            .map(|s| pinyin_to_t9_digits(s).len())
        {
            if self.locked_syllables.last().map(|s| s.as_str()) == Some(normalized.as_str()) {
                self.locked_syllables.pop();
            } else {
                let prev_offset = locked_clean_len.saturating_sub(last_len);
                if self.is_valid_lock_at(&normalized, prev_offset) {
                    if let Some(last_mut) = self.locked_syllables.last_mut() {
                        *last_mut = normalized;
                    }
                }
            }
        }

        self.recompute();
        self.snapshot(None, false)
    }

    pub fn select_candidate(&mut self, index: usize) -> ImeState {
        let Some(chosen) = self.cached_candidates.get(index).cloned() else {
            return self.snapshot(None, false);
        };

        if self.is_number_mode() {
            self.digits.clear();
            self.pinned_letters.clear();
            self.t9_taps.clear();
            self.cur_t9_sess_ctx = None;
            self.locked_syllables.clear();
            self.session_pieces.clear();
            self.cached_associations.clear();
            self.prev2_committed = None;
            self.last_committed = None;
            self.last_commit_receipt = None;
            self.recompute();
            return self.snapshot(Some(chosen.text), false);
        }

        let is_emoji = crate::emoji::is_emoji_text(&chosen.text);
        let mut commit_snap: Option<CommitSnapshot> = None;
        if !is_emoji && !self.private_mode {
            commit_snap = self.record_commit_to_memory(&chosen.text);
        }

        let consume = chosen.consumed_digits.min(self.digits.len());
        let clean_consumed = self.digits[..consume]
            .chars()
            .filter(|c| ('2'..='9').contains(c))
            .count();

        let mut acc = 0usize;
        let mut consumed_locks = 0usize;
        for syl in &self.locked_syllables {
            let l = pinyin_to_t9_digits(syl).len();
            if acc + l <= clean_consumed {
                acc += l;
                consumed_locks += 1;
            } else {
                break;
            }
        }
        if acc == clean_consumed && consumed_locks > 0 {
            self.locked_syllables.drain(..consumed_locks);
        } else {
            self.locked_syllables.clear();
        }

        if is_emoji {
            if let Some((ctx, n_taps, aspect)) = self.cur_t9_sess_ctx.take() {
            if n_taps >= 3 && !self.private_mode {
                self.last_t9_sess_ctx = Some((ctx, std::time::Instant::now(), aspect));
            }
        }
        self.consume_front_digits(consume);
            self.validate_locked_syllables();
            self.prev2_committed = None;
            self.last_committed = None;
            self.last_commit_receipt = None;
            self.recompute();
            if self.digits.is_empty() {
                self.session_pieces.clear();
                self.cached_associations.clear();
            }
            return self.snapshot(Some(chosen.text), false);
        }

        if !chosen.text.is_empty() && !chosen.pinyin.is_empty() {
            self.session_pieces
                .push((chosen.text.clone(), chosen.pinyin.clone()));
        }

        if let Some((ctx, n_taps, aspect)) = self.cur_t9_sess_ctx.take() {
            if n_taps >= 3 && !self.private_mode {
                self.last_t9_sess_ctx = Some((ctx, std::time::Instant::now(), aspect));
            }
        }
        self.consume_front_digits(consume);
        self.validate_locked_syllables();
        if !self.private_mode {
            self.prev2_committed = self.last_committed.take();
            self.last_committed = Some(chosen.text.clone());
        } else {
            self.prev2_committed = None;
            self.last_committed = None;
        }
        self.recompute();

        if self.digits.is_empty() {
            if self.smart_memory_enabled && !self.private_mode {
                if let Some(snap) = commit_snap {
                    let rem = snap.word.chars().count();
                    self.last_commit_receipt = Some((snap, rem));
                }
            } else {
                self.last_commit_receipt = None;
            }
            if !self.private_mode && self.session_pieces.len() >= 2 {
                let mut full_word = String::new();
                let mut full_py = String::new();
                for (idx, (w, py)) in self.session_pieces.iter().enumerate() {
                    if idx > 0 {
                        full_py.push(' ');
                    }
                    full_word.push_str(w);
                    full_py.push_str(py);
                }
                if (2..=6).contains(&full_word.chars().count()) {
                    let (cnt, last_tick) = self.memory.record_phrase(&full_word, &full_py);
                    if cnt > 0 {
                        self.dict.record_user_phrase(
                            &full_word,
                            &full_py,
                            cnt,
                            last_tick,
                            self.memory.current_tick(),
                        );
                    }
                }
            } else if !self.private_mode
                && self.session_pieces.len() == 1
                && (2..=6).contains(&chosen.text.chars().count())
                && !chosen.pinyin.is_empty()
                && self.dict.word_freq(&chosen.text).is_none()
            {
                let (cnt, last_tick) = self.memory.record_phrase(&chosen.text, &chosen.pinyin);
                if cnt > 0 {
                    self.dict.record_user_phrase(
                        &chosen.text,
                        &chosen.pinyin,
                        cnt,
                        last_tick,
                        self.memory.current_tick(),
                    );
                }
            }
            self.session_pieces.clear();
            self.cached_associations = self.compute_associations(&chosen.text);
        } else {
            self.cached_associations.clear();
        }

        self.snapshot(Some(chosen.text), false)
    }

    pub fn select_association(&mut self, index: usize) -> ImeState {
        let Some(chosen) = self.cached_associations.get(index).cloned() else {
            return self.snapshot(None, false);
        };
        if crate::emoji::is_emoji_text(&chosen) {
            self.prev2_committed = None;
            self.last_committed = None;
            self.last_commit_receipt = None;
            self.cached_associations.clear();
            return self.snapshot(Some(chosen), false);
        }
        if !self.private_mode {
            let snap = self.record_commit_to_memory(&chosen);
            self.prev2_committed = self.last_committed.take();
            self.last_committed = Some(chosen.clone());
            self.last_commit_receipt = if self.smart_memory_enabled {
                snap.map(|s| {
                    let rem = s.word.chars().count();
                    (s, rem)
                })
            } else {
                None
            };
        } else {
            self.prev2_committed = None;
            self.last_committed = None;
            self.last_commit_receipt = None;
        }
        self.cached_associations = self.compute_associations(&chosen);
        self.snapshot(Some(chosen), false)
    }

    pub fn clear_associations(&mut self) -> ImeState {
        self.cached_associations.clear();
        self.prev2_committed = None;
        self.last_committed = None;
        self.last_commit_receipt = None;
        self.snapshot(None, false)
    }

    pub fn import_memory_tsv(&mut self, data: &str) {
        self.memory.import_tsv(data);
        self.dict.apply_user_memory(&self.memory);
    }

    pub fn set_fuzzy_pinyin(&mut self, enabled: bool) -> ImeState {
        self.fuzzy_pinyin = enabled;
        self.dict.set_fuzzy_pinyin(enabled);
        self.recompute();
        self.snapshot(None, false)
    }

    pub fn set_emoji_candidates(&mut self, enabled: bool) -> ImeState {
        self.emoji_candidates_enabled = enabled;
        crate::emoji::set_global_emoji_candidates_enabled(enabled);
        self.recompute();
        if self.digits.is_empty() {
            if let Some(prev) = self.last_committed.clone() {
                self.cached_associations = self.compute_associations(&prev);
            }
        }
        self.snapshot(None, false)
    }

    pub fn set_smart_memory(&mut self, enabled: bool) -> ImeState {
        self.smart_memory_enabled = enabled;
        self.dict.set_smart_memory(enabled);
        if !enabled {
            self.last_commit_receipt = None;
        }
        self.recompute();
        if self.digits.is_empty() {
            if let Some(prev) = self.last_committed.clone() {
                self.cached_associations = self.compute_associations(&prev);
            }
        }
        self.snapshot(None, false)
    }

    pub fn set_session_context(&mut self, app_id: &str, private_mode: bool) {
        self.private_mode = private_mode;
        let next_app = if private_mode {
            None
        } else {
            let trimmed = app_id.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        };
        let app_changed = next_app != self.active_app;
        self.active_app = next_app;
        self.dict.set_active_app(self.active_app.as_deref());
        self.last_commit_receipt = None;
        if app_changed || private_mode {
            self.prev2_committed = None;
            self.last_t9_sess_ctx = None;
            self.cur_t9_sess_ctx = None;
            self.last_committed = None;
            self.dict.clear_session_cache();
        }
    }

    pub fn set_cursor_context(&mut self, before_text: &str) {
        if !self.smart_memory_enabled || self.private_mode || !self.digits.is_empty() {
            return;
        }
        let words = self.dict.extract_trailing_context_words(before_text);
        if words.is_empty() {
            self.prev2_committed = None;
            self.last_committed = None;
            return;
        }
        for w in &words {
            self.dict.push_session_cache_word(w);
        }
        if words.len() >= 2 {
            self.prev2_committed = Some(words[words.len() - 2].clone());
            self.last_committed = Some(words[words.len() - 1].clone());
        } else {
            self.prev2_committed = None;
            self.last_committed = Some(words[0].clone());
        }
    }

    pub fn notify_host_delete(&mut self, deleted_codepoints: usize) {
        if !self.smart_memory_enabled || deleted_codepoints == 0 {
            self.last_commit_receipt = None;
            return;
        }
        let should_rollback = if let Some((_, ref mut rem)) = self.last_commit_receipt {
            if deleted_codepoints >= *rem {
                *rem = 0;
                true
            } else {
                *rem -= deleted_codepoints;
                false
            }
        } else {
            false
        };
        if should_rollback {
            self.rollback_last_commit();
        }
    }

    fn record_commit_to_memory(&mut self, word: &str) -> Option<CommitSnapshot> {
        let prev2 = if self.smart_memory_enabled {
            self.prev2_committed.as_deref()
        } else {
            None
        };
        let app = if self.smart_memory_enabled {
            self.active_app.as_deref()
        } else {
            None
        };
        let snap = self
            .memory
            .record_commit_rich(prev2, self.last_committed.as_deref(), word, app)?;
        let cur_tick = self.memory.current_tick();
        if let Some((cnt, lt)) = self.memory.unigram_entry(&snap.word) {
            self.dict.sync_user_unigram(&snap.word, cnt, lt, cur_tick);
        }
        if let Some(prev) = snap.prev_word.as_deref() {
            self.dict.sync_user_bigram(
                prev,
                &snap.word,
                self.memory.bigram_entry(prev, &snap.word),
                cur_tick,
            );
            if let Some(p2) = snap.prev2_word.as_deref() {
                self.dict.sync_user_trigram(
                    p2,
                    prev,
                    &snap.word,
                    self.memory.trigram_entry(p2, prev, &snap.word),
                    cur_tick,
                );
            }
        }
        if let Some(a) = snap.app_id.as_deref() {
            self.dict.sync_user_app_unigram(
                a,
                &snap.word,
                self.memory.app_unigram_entry(a, &snap.word),
                cur_tick,
            );
        }
        if self.smart_memory_enabled {
            self.dict.push_session_cache_word(&snap.word);
        }
        Some(snap)
    }

    fn rollback_last_commit(&mut self) {
        let Some((snap, _)) = self.last_commit_receipt.take() else {
            return;
        };
        self.memory.revert_commit(&snap);
        let cur_tick = self.memory.current_tick();
        match self.memory.unigram_entry(&snap.word) {
            Some((cnt, lt)) => self.dict.sync_user_unigram(&snap.word, cnt, lt, cur_tick),
            None => self.dict.sync_user_unigram(&snap.word, 0, 0, cur_tick),
        }
        if let Some(prev) = snap.prev_word.as_deref() {
            self.dict.sync_user_bigram(
                prev,
                &snap.word,
                self.memory.bigram_entry(prev, &snap.word),
                cur_tick,
            );
            if let Some(p2) = snap.prev2_word.as_deref() {
                self.dict.sync_user_trigram(
                    p2,
                    prev,
                    &snap.word,
                    self.memory.trigram_entry(p2, prev, &snap.word),
                    cur_tick,
                );
            }
        }
        if let Some(a) = snap.app_id.as_deref() {
            self.dict.sync_user_app_unigram(
                a,
                &snap.word,
                self.memory.app_unigram_entry(a, &snap.word),
                cur_tick,
            );
        }
        self.dict.remove_latest_session_cache_word(&snap.word);
        self.dict.set_suppressed_word(Some(&snap.word), cur_tick);
        self.prev2_committed = snap.prev2_word;
        self.last_committed = snap.prev_word;
    }

    pub fn load_binary_dict(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut dict = ImeDict::from_binary(bytes)?;
        dict.set_fuzzy_pinyin(self.fuzzy_pinyin);
        dict.set_smart_memory(self.smart_memory_enabled);
        dict.set_active_app(self.active_app.as_deref());
        dict.apply_user_memory(&self.memory);
        dict.set_shortcuts_tsv(&self.shortcuts_tsv);
        for (pack_id, tsv) in &self.domain_pack_tsvs {
            dict.set_domain_dict(pack_id, tsv);
        }
        crate::swype::set_global_zh_lexicon(&dict.export_pinyin_swype_lexicon());
        self.dict = dict;
        self.recompute();
        Ok(())
    }

    pub fn rank_zh_swype_candidates(
        &self,
        py_hyps: &[(String, f32)],
        limit: usize,
    ) -> Vec<String> {
        let prev2 = if self.smart_memory_enabled {
            self.prev2_committed.as_deref()
        } else {
            None
        };
        let mut out = self.dict.rank_zh_swype_hypotheses_rich(
            py_hyps,
            prev2,
            self.last_committed.as_deref(),
            limit,
        );
        crate::emoji::inject_emojis_into_words(&mut out, self.emoji_candidates_enabled, limit);
        out
    }

    pub fn record_committed_word(&mut self, word: &str) {
        let trimmed = word.trim();
        if trimmed.is_empty()
            || crate::assoc::is_punctuation_only(trimmed)
            || crate::emoji::is_emoji_text(trimmed)
            || self.private_mode
        {
            return;
        }
        let snap = self.record_commit_to_memory(trimmed);
        self.prev2_committed = self.last_committed.take();
        self.last_committed = Some(trimmed.to_string());
        self.last_commit_receipt = if self.smart_memory_enabled {
            snap.map(|s| {
                let rem = s.word.chars().count();
                (s, rem)
            })
        } else {
            None
        };
        self.cached_associations = self.compute_associations(trimmed);
    }

    pub fn export_memory_tsv(&self) -> String {
        self.memory.export_tsv()
    }

    pub fn set_shortcuts_tsv(&mut self, tsv: &str) {
        self.shortcuts_tsv = tsv.to_string();
        self.dict.set_shortcuts_tsv(tsv);
        self.recompute();
    }

    pub fn set_domain_dict(&mut self, pack_id: &str, tsv: &str) -> ImeState {
        let id = pack_id.trim();
        if !id.is_empty() {
            if tsv.trim().is_empty() {
                self.domain_pack_tsvs.remove(id);
            } else {
                self.domain_pack_tsvs.insert(id.to_string(), tsv.to_string());
            }
            self.dict.set_domain_dict(id, tsv);
            self.recompute();
        }
        self.snapshot(None, false)
    }

    pub fn clear_domain_dicts(&mut self) -> ImeState {
        self.domain_pack_tsvs.clear();
        self.dict.clear_domain_dicts();
        self.recompute();
        self.snapshot(None, false)
    }

    #[cfg(test)]
    pub(crate) fn word_pinyin_for_test(&self, word: &str) -> Option<String> {
        self.dict.lookup_by_word_py_for_test(word)
    }

    pub fn forget_word(&mut self, word: &str) -> ImeState {
        let trimmed = word.trim();
        if trimmed.is_empty() {
            return self.snapshot(None, false);
        }
        self.memory.forget_word(trimmed);
        self.dict.forget_user_word(trimmed);
        if self.last_committed.as_deref() == Some(trimmed) {
            self.last_committed = None;
        }
        if self.prev2_committed.as_deref() == Some(trimmed) {
            self.prev2_committed = None;
        }
        if self
            .last_commit_receipt
            .as_ref()
            .is_some_and(|(s, _)| s.word == trimmed)
        {
            self.last_commit_receipt = None;
        }
        if self.digits.is_empty() {
            self.cached_associations.retain(|w| w != trimmed);
        }
        self.recompute();
        self.snapshot(None, false)
    }

    pub fn commit_top_or_space(&mut self) -> ImeState {
        if self.mode == ImeMode::ChineseT9 && !self.digits.is_empty() {
            if !self.cached_candidates.is_empty() {
                return self.select_candidate(0);
            }
            let raw = std::mem::take(&mut self.digits);
            let display = std::mem::take(&mut self.cached_display);
            self.pinned_letters.clear();
            self.t9_taps.clear();
            self.cur_t9_sess_ctx = None;
            self.locked_syllables.clear();
            self.session_pieces.clear();
            self.cached_associations.clear();
            self.last_committed = None;
            self.recompute();
            let out = if display.is_empty() { raw } else { display };
            return self.snapshot(Some(out), false);
        }
        self.cached_associations.clear();
        self.last_committed = None;
        self.snapshot(Some(" ".to_string()), false)
    }

    pub fn backspace(&mut self) -> ImeState {
        if !self.locked_syllables.is_empty() {
            self.locked_syllables.pop();
            self.recompute();
            return self.snapshot(None, false);
        }
        if !self.digits.is_empty() {
            self.digits.pop();
            self.pinned_letters.pop();
            self.t9_taps.pop();
            if self.digits.is_empty() {
                self.session_pieces.clear();
            }
            self.cached_associations.clear();
            self.recompute();
            return self.snapshot(None, false);
        }
        self.session_pieces.clear();
        self.cached_associations.clear();
        if self.smart_memory_enabled && self.last_commit_receipt.is_some() {
            self.notify_host_delete(1);
        } else {
            self.prev2_committed = None;
            self.last_committed = None;
            self.last_commit_receipt = None;
        }
        self.snapshot(None, true)
    }

    pub fn clear_composing(&mut self) -> ImeState {
        self.digits.clear();
        self.pinned_letters.clear();
        self.t9_taps.clear();
        self.cur_t9_sess_ctx = None;
        self.locked_syllables.clear();
        self.session_pieces.clear();
        self.cached_associations.clear();
        self.recompute();
        self.snapshot(None, false)
    }

    pub fn get_state(&self) -> ImeState {
        self.snapshot(None, false)
    }

    /// Returns the active trailing chunk's exact pinned lowercase ASCII letters (for 26-key
    /// Chinese dynamic hitbox), or empty string if the trailing chunk has unpinned T9 digits.
    pub fn pinned_letter_prefix(&self) -> String {
        if self.digits.is_empty() || self.is_number_mode() {
            return String::new();
        }
        let start = self
            .digits
            .rfind('\'')
            .map(|idx| idx + 1)
            .unwrap_or(0);
        let tail_len = self.digits.len().saturating_sub(start);
        if tail_len == 0 || self.pinned_letters.len() < start + tail_len {
            return String::new();
        }
        let mut out = String::with_capacity(tail_len);
        for p in &self.pinned_letters[start..start + tail_len] {
            match p {
                Some(ch) => out.push(*ch),
                None => return String::new(),
            }
        }
        out
    }

    fn clean_digit_len(&self) -> usize {
        self.digits
            .bytes()
            .filter(|&b| (b'2'..=b'9').contains(&b))
            .count()
    }

    fn locked_clean_len(&self) -> usize {
        self.locked_syllables
            .iter()
            .map(|s| pinyin_to_t9_digits(s).len())
            .sum()
    }

    fn consume_front_digits(&mut self, consume: usize) {
        let mut start = consume.min(self.digits.len());
        let bytes = self.digits.as_bytes();
        while start < bytes.len() && bytes[start] == b'\'' {
            start += 1;
        }
        self.digits.drain(..start);
        self.pinned_letters.drain(..start.min(self.pinned_letters.len()));
        self.t9_taps.drain(..start.min(self.t9_taps.len()));
    }

    fn slice_from_clean_offset(&self, clean_offset: usize) -> (&str, &[Option<char>]) {
        let bytes = self.digits.as_bytes();
        let mut idx = 0usize;
        let mut seen = 0usize;
        while idx < bytes.len() && seen < clean_offset {
            if (b'2'..=b'9').contains(&bytes[idx]) {
                seen += 1;
            }
            idx += 1;
        }
        while idx < bytes.len() && bytes[idx] == b'\'' {
            idx += 1;
        }
        let pins = if idx < self.pinned_letters.len() {
            &self.pinned_letters[idx..]
        } else {
            &[]
        };
        (&self.digits[idx..], pins)
    }

    fn is_valid_lock_at(&self, syl: &str, clean_offset: usize) -> bool {
        let valid_token = is_valid_syllable(syl) || (syl.len() == 1 && is_valid_prefix(syl));
        if !valid_token {
            return false;
        }
        let (rem_digits, rem_pins) = self.slice_from_clean_offset(clean_offset);
        let chunk = rem_digits.split('\'').next().unwrap_or("");
        let syl_t9 = pinyin_to_t9_digits(syl);
        if syl_t9.is_empty() || !chunk.starts_with(&syl_t9) {
            return false;
        }
        let chunk_pins = if rem_pins.len() >= syl_t9.len() {
            &rem_pins[..syl_t9.len()]
        } else {
            rem_pins
        };
        matches_pins(syl, chunk_pins)
    }

    fn validate_locked_syllables(&mut self) {
        let mut valid = Vec::with_capacity(self.locked_syllables.len());
        let mut offset = 0usize;
        for syl in &self.locked_syllables {
            if self.is_valid_lock_at(syl, offset) {
                offset += pinyin_to_t9_digits(syl).len();
                valid.push(syl.clone());
            } else {
                break;
            }
        }
        self.locked_syllables = valid;
    }

    fn recompute(&mut self) {
        if self.digits.is_empty() {
            self.cached_candidates.clear();
            self.cached_syllables.clear();
            self.cached_active_locked = None;
            self.cached_display.clear();
            return;
        }
        if self.is_number_mode() {
            self.cached_candidates = vec![Candidate {
                text: self.digits.clone(),
                pinyin: String::new(),
                consumed_digits: self.digits.len(),
                score: 1_000_000,
            }];
            self.cached_syllables.clear();
            self.cached_active_locked = None;
            self.cached_display = self.digits.clone();
            return;
        }

        let prev2 = if self.smart_memory_enabled {
            self.prev2_committed.as_deref()
        } else {
            None
        };
        let res = self.dict.lookup_with_rich_context(
            &self.digits,
            &self.locked_syllables,
            &self.pinned_letters,
            prev2,
            self.last_committed.as_deref(),
            MAX_CANDIDATES,
        );
        self.cached_candidates = res.candidates;

        let clean_len = self.clean_digit_len();
        let locked_len = self.locked_clean_len();
        if locked_len < clean_len {
            let (rem_digits, rem_pins) = self.slice_from_clean_offset(locked_len);
            self.cached_syllables = matching_syllables_for_prefix_with_pins(rem_digits, rem_pins)
                .into_iter()
                .map(|s| s.to_string())
                .collect();
            self.cached_active_locked = None;
        } else {
            let last_len = self
                .locked_syllables
                .last()
                .map(|s| pinyin_to_t9_digits(s).len())
                .unwrap_or(0);
            let prev_offset = locked_len.saturating_sub(last_len);
            let (last_digits, last_pins) = self.slice_from_clean_offset(prev_offset);
            self.cached_syllables = matching_syllables_for_prefix_with_pins(last_digits, last_pins)
                .into_iter()
                .map(|s| s.to_string())
                .collect();
            self.cached_active_locked = self.locked_syllables.last().cloned();
        }

        let clean_digits: String = self
            .digits
            .chars()
            .filter(|c| ('2'..='9').contains(c))
            .collect();
        let clean_pins: Vec<Option<char>> = self
            .digits
            .chars()
            .enumerate()
            .filter(|&(_, c)| ('2'..='9').contains(&c))
            .map(|(idx, _)| self.pinned_letters.get(idx).copied().flatten())
            .collect();
        let top_full_pinyin = self.cached_candidates.first().and_then(|top| {
            if top.consumed_digits == self.digits.len()
                && !top.pinyin.is_empty()
                && pinyin_to_t9_digits(&top.pinyin) == clean_digits
            {
                Some(top.pinyin.replace(' ', "'"))
            } else {
                None
            }
        });
        let top_jianpin_display = self.cached_candidates.first().and_then(|top| {
            if top.consumed_digits == self.digits.len() && !top.pinyin.is_empty() {
                crate::t9::format_jianpin_display(&top.pinyin, &clean_digits, &clean_pins)
            } else {
                None
            }
        });

        let all_pinned_no_quote = !self.digits.contains('\'')
            && self.pinned_letters.len() == self.digits.len()
            && self.pinned_letters.iter().all(|p| p.is_some());
        let top_is_mixed_ascii = all_pinned_no_quote
            && self.cached_candidates.first().is_some_and(|top| {
                top.consumed_digits == self.digits.len()
                    && top.pinyin.is_empty()
                    && !top.text.is_empty()
                    && top.text.is_ascii()
            });

        let mut display = if top_is_mixed_ascii {
            self.pinned_letters.iter().filter_map(|p| *p).collect()
        } else if let Some(py) = top_full_pinyin {
            py
        } else if let Some(jp) = top_jianpin_display {
            jp
        } else {
            let segs =
                segment_t9_constrained(&self.digits, &self.locked_syllables, &self.pinned_letters);
            if let Some(first) = segs.first() {
                first.join("'")
            } else {
                crate::t9::render_pinned_tail(&self.digits, &self.pinned_letters)
            }
        };
        if self.digits.ends_with('\'') && !display.ends_with('\'') {
            display.push('\'');
        }
        self.cached_display = display;
        crate::emoji::inject_emojis_into_candidates(
            &mut self.cached_candidates,
            self.emoji_candidates_enabled,
        );
    }

    fn compute_associations(&self, prev_word: &str) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();

        // 0. User trigram memory (when experimental smart memory is enabled).
        if self.smart_memory_enabled {
            if let Some(prev2) = self.prev2_committed.as_deref() {
                for (word, _) in self.memory.user_trigrams_for(prev2, prev_word) {
                    if seen.insert(word.clone()) {
                        out.push(word);
                        if out.len() >= MAX_ASSOCIATIONS {
                            crate::emoji::inject_emoji_into_associations(
                                prev_word,
                                &mut out,
                                self.emoji_candidates_enabled,
                                MAX_ASSOCIATIONS,
                            );
                            return out;
                        }
                    }
                }
            }
        }

        // 1. User bigram memory (personal typing habits first)
        for (word, _) in self.memory.user_bigrams_for(prev_word) {
            if seen.insert(word.clone()) {
                out.push(word);
                if out.len() >= MAX_ASSOCIATIONS {
                    crate::emoji::inject_emoji_into_associations(
                        prev_word,
                        &mut out,
                        self.emoji_candidates_enabled,
                        MAX_ASSOCIATIONS,
                    );
                    return out;
                }
            }
        }

        // 2. Smartly interleave phrase-suffix completions, curated spoken bigrams, and
        //    non-filler ARPA bigrams so generic function words (的/是/了/在/也/就/...) never
        //    crowd out useful continuations.
        let is_assoc_filler = |w: &str| -> bool {
            matches!(
                w,
                "的" | "地" | "得" | "了" | "是" | "在" | "也" | "就" | "不" | "都" | "和"
                    | "与" | "及" | "或" | "而" | "但" | "为" | "被" | "把" | "对" | "于" | "之"
                    | "其" | "此" | "该" | "各" | "等" | "中" | "上" | "下" | "里" | "后" | "时"
                    | "一" | "个" | "着" | "过"
            )
        };
        let push_unique = |out: &mut Vec<String>, seen: &mut HashSet<String>, w: String| -> bool {
            if out.len() >= MAX_ASSOCIATIONS {
                return true;
            }
            if seen.insert(w.clone()) {
                out.push(w);
            }
            out.len() >= MAX_ASSOCIATIONS
        };

        let suffixes = self.dict.suffix_associations(prev_word, MAX_ASSOCIATIONS);
        let static_bgs = static_bigrams_for(prev_word);
        let arpa_bgs = self.dict.bigram_associations(prev_word, MAX_ASSOCIATIONS * 2);

        // 2a. Leading dictionary suffix completions (e.g. "不好" -> "意思", "输入" -> "法")
        for (suffix, _) in suffixes.iter().take(3) {
            if !is_assoc_filler(suffix) && push_unique(&mut out, &mut seen, suffix.clone()) {
                break;
            }
        }

        // 2b. Curated colloquial spoken continuations
        for &next in static_bgs.iter().take(4) {
            if !is_assoc_filler(next) && push_unique(&mut out, &mut seen, next.to_string()) {
                break;
            }
        }

        // 2c. Non-filler offline statistical ARPA Bigram continuations
        let mut filler_deferred: Vec<String> = Vec::new();
        for (word, _) in &arpa_bgs {
            if out.len() >= MAX_ASSOCIATIONS {
                break;
            }
            if is_assoc_filler(word) {
                if filler_deferred.len() < 2 {
                    filler_deferred.push(word.clone());
                }
            } else {
                push_unique(&mut out, &mut seen, word.clone());
            }
        }

        // 2d. Remaining suffix + static continuations
        for (suffix, _) in suffixes.iter().skip(3) {
            if out.len() >= MAX_ASSOCIATIONS {
                break;
            }
            push_unique(&mut out, &mut seen, suffix.clone());
        }
        for &next in static_bgs.iter().skip(4) {
            if out.len() >= MAX_ASSOCIATIONS {
                break;
            }
            push_unique(&mut out, &mut seen, next.to_string());
        }

        // 2e. At most 2 generic single-char filler words near the tail
        for word in filler_deferred {
            if out.len() >= MAX_ASSOCIATIONS {
                break;
            }
            push_unique(&mut out, &mut seen, word);
        }

        // 2f. Backfill any remaining slots from leftover ARPA items
        for (word, _) in arpa_bgs {
            if out.len() >= MAX_ASSOCIATIONS {
                break;
            }
            push_unique(&mut out, &mut seen, word);
        }

        crate::emoji::inject_emoji_into_associations(
            prev_word,
            &mut out,
            self.emoji_candidates_enabled,
            MAX_ASSOCIATIONS,
        );
        out
    }

    fn snapshot(&self, committed_text: Option<String>, delete_before_cursor: bool) -> ImeState {
        ImeState {
            mode: self.mode,
            composing_display: self.cached_display.clone(),
            digits: self.digits.clone(),
            locked_syllable: self.cached_active_locked.clone(),
            locked_syllables: self.locked_syllables.clone(),
            syllables: self.cached_syllables.clone(),
            candidates: self
                .cached_candidates
                .iter()
                .map(|c| c.text.clone())
                .collect(),
            associations: self.cached_associations.clone(),
            committed_text,
            delete_before_cursor,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t9_64426_produces_nihao() {
        let mut engine = ImeEngine::new();
        for d in ['6', '4', '4', '2', '6'] {
            engine.input_t9_digit(d);
        }
        let state = engine.get_state();
        assert_eq!(state.composing_display, "ni'hao");
        assert_eq!(state.candidates.first().map(|s| s.as_str()), Some("你好"));
        assert!(state.syllables.contains(&"ni".to_string()));
        assert!(state.syllables.contains(&"mi".to_string()));
    }

    #[test]
    fn locking_syllable_filters_mi_vs_ni() {
        let mut engine = ImeEngine::new();
        for d in ['6', '4', '4', '2', '6'] {
            engine.input_t9_digit(d);
        }
        let locked_state = engine.select_syllable("mi");
        assert_eq!(locked_state.locked_syllables, vec!["mi".to_string()]);
        assert_eq!(locked_state.locked_syllable, None);
        assert!(locked_state.syllables.contains(&"hao".to_string()));
        assert!(!locked_state.candidates.contains(&"你好".to_string()));
        assert!(locked_state.candidates.contains(&"米".to_string()));

        // Selecting "hao" locks the final segment and keeps it highlighted on the last segment.
        let both_locked = engine.select_syllable("hao");
        assert_eq!(
            both_locked.locked_syllables,
            vec!["mi".to_string(), "hao".to_string()]
        );
        assert_eq!(both_locked.locked_syllable.as_deref(), Some("hao"));

        // Selecting "hao" again toggles only the last lock off.
        let after_toggle = engine.select_syllable("hao");
        assert_eq!(after_toggle.locked_syllables, vec!["mi".to_string()]);
        assert_eq!(after_toggle.locked_syllable, None);
    }

    #[test]
    fn partial_candidate_selection_retains_remaining_digits() {
        let mut engine = ImeEngine::new();
        for d in ['6', '4', '4', '2', '6'] {
            engine.input_t9_digit(d);
        }
        let ni_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "你")
            .expect("'你' should be in candidates for 64426");

        let after = engine.select_candidate(ni_idx);
        assert_eq!(after.committed_text.as_deref(), Some("你"));
        assert_eq!(after.digits, "426");
        assert_eq!(after.composing_display, "hao");
        assert!(after.candidates.contains(&"好".to_string()));
    }

    #[test]
    fn key_one_starts_number_mode_when_idle_and_delimiters_between_pinyin() {
        let mut engine = ImeEngine::new();
        let idle_one = engine.input_t9_digit('1');
        assert_eq!(idle_one.digits, "1");
        assert_eq!(idle_one.composing_display, "1");
        assert_eq!(idle_one.candidates, vec!["1".to_string()]);
        assert!(idle_one.syllables.is_empty());
        assert_eq!(idle_one.committed_text, None);

        for d in ['3', '8', '1', '9'] {
            engine.input_t9_digit(d);
        }
        let num_state = engine.get_state();
        assert_eq!(num_state.digits, "13819");
        assert_eq!(num_state.composing_display, "13819");
        assert_eq!(num_state.candidates, vec!["13819".to_string()]);
        assert!(num_state.syllables.is_empty());

        let committed = engine.commit_top_or_space();
        assert_eq!(committed.committed_text.as_deref(), Some("13819"));
        assert!(committed.digits.is_empty());
        assert!(committed.associations.is_empty());

        for d in ['9', '4', '1', '2', '6'] {
            engine.input_t9_digit(d);
        }
        let state = engine.get_state();
        assert_eq!(state.digits, "94'26");
        assert_eq!(state.composing_display, "xi'an");
        assert!(state.candidates.contains(&"西安".to_string()));
        assert!(!state.candidates.contains(&"先".to_string()));
    }

    #[test]
    fn backspace_clears_lock_then_digits_then_host_delete() {
        let mut engine = ImeEngine::new();
        engine.input_t9_digit('6');
        engine.input_t9_digit('4');
        engine.select_syllable("mi");

        // 1st backspace clears locked_syllable
        let s1 = engine.backspace();
        assert_eq!(s1.locked_syllable, None);
        assert_eq!(s1.digits, "64");
        assert!(!s1.delete_before_cursor);

        // 2nd & 3rd backspaces clear digits
        let s2 = engine.backspace();
        assert_eq!(s2.digits, "6");
        assert!(!s2.delete_before_cursor);

        let s3 = engine.backspace();
        assert!(s3.digits.is_empty());
        assert!(!s3.delete_before_cursor);

        // 4th backspace when idle signals host edit deletion
        let s4 = engine.backspace();
        assert!(s4.delete_before_cursor);
    }

    #[test]
    fn mode_switch_clears_composing() {
        let mut engine = ImeEngine::new();
        engine.input_t9_digit('6');
        engine.input_t9_digit('4');
        let en = engine.set_mode(ImeMode::EnglishQwerty);
        assert_eq!(en.mode, ImeMode::EnglishQwerty);
        assert!(en.digits.is_empty());
        assert!(en.candidates.is_empty());
    }

    #[test]
    fn t9_64_jianpin_and_initial_lock_flow() {
        let mut engine = ImeEngine::new();
        engine.input_t9_digit('6');
        engine.input_t9_digit('4');
        let s = engine.get_state();
        assert!(s.syllables.contains(&"n".to_string()));
        assert!(s.syllables.contains(&"m".to_string()));
        assert!(s.candidates.contains(&"你好".to_string()));

        let locked_n = engine.select_syllable("n");
        assert_eq!(locked_n.locked_syllables, vec!["n".to_string()]);
        assert!(locked_n.syllables.contains(&"h".to_string()));
        assert!(locked_n.candidates.contains(&"你好".to_string()));
        assert!(!locked_n.candidates.contains(&"米".to_string()));

        let locked_nh = engine.select_syllable("h");
        assert_eq!(
            locked_nh.locked_syllables,
            vec!["n".to_string(), "h".to_string()]
        );
        assert_eq!(locked_nh.locked_syllable.as_deref(), Some("h"));
        assert!(locked_nh.candidates.contains(&"你好".to_string()));
    }

    #[test]
    fn multi_segment_progressive_locking_and_backspace() {
        let mut engine = ImeEngine::new();
        for d in ['6', '4', '4', '2', '6'] {
            engine.input_t9_digit(d);
        }
        let s0 = engine.get_state();
        assert!(s0.syllables.contains(&"ni".to_string()));
        assert!(s0.syllables.contains(&"mi".to_string()));

        // Lock segment 0 -> sidebar advances to segment 1 (hao / gao / h / g)
        let s1 = engine.select_syllable("ni");
        assert_eq!(s1.locked_syllables, vec!["ni".to_string()]);
        assert_eq!(s1.locked_syllable, None);
        assert!(s1.syllables.contains(&"hao".to_string()));
        assert!(s1.syllables.contains(&"gao".to_string()));

        // Lock last segment -> sidebar stays on segment 1 with "hao" highlighted
        let s2 = engine.select_syllable("hao");
        assert_eq!(s2.locked_syllables, vec!["ni".to_string(), "hao".to_string()]);
        assert_eq!(s2.locked_syllable.as_deref(), Some("hao"));
        assert!(s2.syllables.contains(&"hao".to_string()));
        assert!(s2.syllables.contains(&"gao".to_string()));

        // Switching last segment option replaces last lock
        let s3 = engine.select_syllable("gao");
        assert_eq!(s3.locked_syllables, vec!["ni".to_string(), "gao".to_string()]);
        assert_eq!(s3.locked_syllable.as_deref(), Some("gao"));

        // Backspace unlocks last segment first ("gao")
        let b1 = engine.backspace();
        assert_eq!(b1.locked_syllables, vec!["ni".to_string()]);
        assert_eq!(b1.locked_syllable, None);
        assert_eq!(b1.digits, "64426");
        assert!(b1.syllables.contains(&"hao".to_string()));

        // Second backspace unlocks "ni" and restores segment 0 sidebar
        let b2 = engine.backspace();
        assert!(b2.locked_syllables.is_empty());
        assert_eq!(b2.locked_syllable, None);
        assert_eq!(b2.digits, "64426");
        assert!(b2.syllables.contains(&"ni".to_string()));

        // Third backspace pops trailing digit '6'
        let b3 = engine.backspace();
        assert_eq!(b3.digits, "6442");
        assert!(!b3.delete_before_cursor);
    }

    #[test]
    fn exact_pinyin_letter_flick_filters_ambiguous_t9() {
        let mut engine = ImeEngine::new();
        let after_j = engine.input_exact_pinyin_letter('j');
        assert_eq!(after_j.digits, "5");
        assert!(after_j.syllables.contains(&"j".to_string()));
        assert!(!after_j.syllables.contains(&"k".to_string()));
        assert!(!after_j.syllables.contains(&"l".to_string()));

        let after_ji = engine.input_t9_digit('4');
        assert_eq!(after_ji.digits, "54");
        assert_eq!(after_ji.composing_display, "ji");
        assert!(after_ji.syllables.contains(&"ji".to_string()));
        assert!(!after_ji.syllables.contains(&"li".to_string()));
        assert!(after_ji.candidates.contains(&"几".to_string()) || after_ji.candidates.contains(&"机".to_string()));
        assert!(!after_ji.candidates.contains(&"里".to_string()));
        assert!(!after_ji.candidates.contains(&"力".to_string()));
    }

    #[test]
    fn offline_associations_and_persistent_user_memory() {
        let mut engine = ImeEngine::new();

        // 1. Dictionary suffix association: committing "你" suggests "好", "们"
        for d in ['6', '4'] {
            engine.input_t9_digit(d);
        }
        let ni_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "你")
            .unwrap();
        let after_ni = engine.select_candidate(ni_idx);
        assert!(after_ni.associations.contains(&"好".to_string()));
        assert!(after_ni.associations.contains(&"们".to_string()));

        // Selecting an association commits it and updates associations
        let hao_idx = after_ni
            .associations
            .iter()
            .position(|a| a == "好")
            .unwrap();
        let after_hao = engine.select_association(hao_idx);
        assert_eq!(after_hao.committed_text.as_deref(), Some("好"));

        // 2. Static bigram association: "今天" (5468426) -> "天气"
        for d in ['5', '4', '6', '8', '4', '2', '6'] {
            engine.input_t9_digit(d);
        }
        let jt_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "今天")
            .unwrap();
        let after_jt = engine.select_candidate(jt_idx);
        assert!(after_jt.associations.contains(&"天气".to_string()));

        // 3. Learn user bigram: "今天" -> "测试", then export & re-import into fresh engine
        for d in ['2', '3', '7', '4', '4'] {
            engine.input_t9_digit(d);
        }
        let cs_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "测试")
            .unwrap();
        engine.select_candidate(cs_idx);

        let saved_tsv = engine.export_memory_tsv();
        let mut fresh = ImeEngine::new();
        fresh.import_memory_tsv(&saved_tsv);

        for d in ['5', '4', '6', '8', '4', '2', '6'] {
            fresh.input_t9_digit(d);
        }
        let jt2_idx = fresh
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "今天")
            .unwrap();
        let fresh_after_jt = fresh.select_candidate(jt2_idx);
        assert_eq!(
            fresh_after_jt.associations.first().map(|s| s.as_str()),
            Some("测试")
        );

        // 4. Typing a new digit or idle backspace clears associations
        let next_digit = fresh.input_t9_digit('6');
        assert!(next_digit.associations.is_empty());
        fresh.clear_composing();
        let idle_bs = fresh.backspace();
        assert!(idle_bs.delete_before_cursor);
        assert!(idle_bs.associations.is_empty());
    }

    #[test]
    fn qwerty_26_chinese_exact_pinyin_and_jianpin() {
        let mut engine = ImeEngine::new();
        for ch in "nihao".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let s = engine.get_state();
        assert_eq!(s.candidates.first().map(|c| c.as_str()), Some("你好"));
        assert_eq!(s.composing_display, "ni'hao");

        // Partial/Jianpin exact letters should show letters cleanly and surface phrase candidates.
        engine.clear_composing();
        engine.input_exact_pinyin_letter('n');
        let nh = engine.input_exact_pinyin_letter('h');
        assert_eq!(nh.composing_display, "n'h");
        assert!(nh.candidates.iter().any(|c| c == "你好"));

        // Multi-word sentence via 26-key exact letters.
        engine.clear_composing();
        for ch in "jintiantianqi".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let sent = engine.get_state();
        assert_eq!(sent.candidates.first().map(|c| c.as_str()), Some("今天天气"));
    }

    #[test]
    fn partial_selection_learns_user_phrase_and_persists() {
        let mut engine = ImeEngine::new();
        for d in ['6', '4', '6', '4'] {
            engine.input_t9_digit(d);
        }
        // Step 1: pick single char "你" (consumes "64", leaves "64").
        let ni_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "你")
            .unwrap();
        let mid = engine.select_candidate(ni_idx);
        assert_eq!(mid.digits, "64");

        // Step 2: pick single char "米" (consumes remaining "64", completes "你米").
        let mi_idx = mid.candidates.iter().position(|c| c == "米").unwrap();
        let done = engine.select_candidate(mi_idx);
        assert_eq!(done.committed_text.as_deref(), Some("米"));
        assert!(done.digits.is_empty());

        // Immediately afterwards, "6464" should surface "你米" as candidate #1.
        for d in ['6', '4', '6', '4'] {
            engine.input_t9_digit(d);
        }
        assert_eq!(
            engine.get_state().candidates.first().map(|c| c.as_str()),
            Some("你米")
        );

        // Export & re-import TSV into a fresh engine, lock ["ni", "mi"], and test 26-key "nimi".
        let saved = engine.export_memory_tsv();
        assert!(saved.contains("P\t你米\tni mi\t1"));
        let mut fresh = ImeEngine::new();
        fresh.import_memory_tsv(&saved);

        for d in ['6', '4', '6', '4'] {
            fresh.input_t9_digit(d);
        }
        fresh.select_syllable("ni");
        let locked = fresh.select_syllable("mi");
        assert_eq!(locked.candidates.first().map(|c| c.as_str()), Some("你米"));

        fresh.clear_composing();
        for ch in "nimi".chars() {
            fresh.input_exact_pinyin_letter(ch);
        }
        assert_eq!(
            fresh.get_state().candidates.first().map(|c| c.as_str()),
            Some("你米")
        );
    }

    #[test]
    fn single_selection_promotes_homophone_and_decays_naturally() {
        let bin_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();

        let mut engine = ImeEngine::new();
        engine.load_binary_dict(&raw).unwrap();

        // Dynamic pair from initial ranking to test promotion & decay mechanism (independent of corpus tie order).
        for d in ['7', '4', '6', '4', '9', '4', '6', '4'] {
            engine.input_t9_digit(d);
        }
        let init = engine.get_state();
        let first_text = init.candidates[0].clone();
        let base_score = engine.cached_candidates[0].score;
        let mut best_gap_opt: Option<(usize, u32)> = None;
        for (i, c) in engine.cached_candidates.iter().enumerate().skip(1) {
            if c.text == first_text || c.score >= base_score || c.pinyin != "qing xing" || c.text.chars().count() != 2 { continue; }
            let gap = base_score - c.score;
            if gap < 7_500 && best_gap_opt.map(|(_, g)| gap > g).unwrap_or(true) {
                best_gap_opt = Some((i, gap));
            }
        }
        let (other_idx, gap) = best_gap_opt.unwrap_or((1, base_score.saturating_sub(engine.cached_candidates[1].score).max(100)));
        let decay_ticks: u64 = (1..=5_000u64).find(|&t| {
            crate::assoc::compute_dynamic_unigram_boost(1, 0, t) < gap.saturating_sub(250)
        }).unwrap_or(5_000);
        let other_text = engine.cached_candidates[other_idx].text.clone();
        engine.select_candidate(other_idx);

        // Selecting the non-#1 candidate once immediately promotes it to #1 on the next input.
        for d in ['7', '4', '6', '4', '9', '4', '6', '4'] {
            engine.input_t9_digit(d);
        }
        assert_eq!(engine.get_state().candidates.first().map(|s| s.as_str()), Some(other_text.as_str()));
        engine.clear_composing();

        // After 260 unrelated commits, the one-off selection naturally decays back to original #1.
        for _ in 0..decay_ticks {
            engine.input_t9_digit('6');
            engine.input_t9_digit('4');
            engine.select_candidate(0);
        }
        for d in ['7', '4', '6', '4', '9', '4', '6', '4'] {
            engine.input_t9_digit(d);
        }
        let after_decay = engine.get_state();
        assert_eq!(after_decay.candidates.first().map(|s| s.as_str()), Some(first_text.as_str()),
            "Expected decay back to '{}', got first {:?} (promoted '{}')", first_text, after_decay.candidates.first(), other_text);
    }

    #[test]
    fn viterbi_sentence_selection_promotes_lailailai_immediately() {
        let bin_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();

        let mut engine = ImeEngine::new();
        engine.load_binary_dict(&raw).unwrap();

        for d in ['5', '2', '4', '5', '2', '4', '5', '2', '4'] {
            engine.input_t9_digit(d);
        }
        let init = engine.get_state();
        let lll_idx = init.candidates.iter().position(|c| c == "来来来").unwrap();
        engine.select_candidate(lll_idx);

        // Next input with full digits ("524524524") AND jianpin ("555") must put "来来来" #1.
        for d in ['5', '2', '4', '5', '2', '4', '5', '2', '4'] {
            engine.input_t9_digit(d);
        }
        assert_eq!(
            engine.get_state().candidates.first().map(|c| c.as_str()),
            Some("来来来")
        );

        engine.clear_composing();
        for d in ['5', '5', '5'] {
            engine.input_t9_digit(d);
        }
        assert!(
            engine.get_state().candidates.iter().take(2).any(|c| c == "来来来"),
            "Expected '来来来' in top 2 for jianpin '555', got: {:?}",
            engine.get_state().candidates.iter().take(5).collect::<Vec<_>>()
        );
    }

    #[test]
    fn jianpin_kskbl_returns_candidates_and_learns_full_phrase() {
        let bin_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();

        let mut engine = ImeEngine::new();
        engine.load_binary_dict(&raw).unwrap();

        for ch in "kskbl".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let init = engine.get_state();
        assert!(!init.candidates.is_empty());
        assert!(init.candidates.contains(&"开始".to_string()));
        assert!(init.candidates.contains(&"康".to_string()));

        // Step-select 康 -> 神 -> 开 -> 播 -> 了 via 26-key jianpin "kskbl".
        for target in ["康", "神", "开", "播", "了"] {
            let st = engine.get_state();
            let idx = st
                .candidates
                .iter()
                .position(|c| c == target)
                .unwrap_or_else(|| {
                    panic!(
                        "Missing '{}' in candidates for '{}': {:?}",
                        target, st.digits, st.candidates
                    )
                });
            engine.select_candidate(idx);
        }
        assert!(engine.get_state().digits.is_empty());

        for ch in "kskbl".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        assert_eq!(
            engine.get_state().candidates.first().map(|c| c.as_str()),
            Some("康神开播了")
        );
    }

    #[test]
    fn long_t9_and_stray_digits_never_leak_numbers_into_pinyin_display() {
        let bin_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();

        let mut engine = ImeEngine::new();
        engine.load_binary_dict(&raw).unwrap();

        for d in "46898262494926433".chars() {
            engine.input_t9_digit(d);
        }
        let s1 = engine.get_state();
        assert!(!s1.composing_display.chars().any(|c| c.is_ascii_digit()));
        assert!(s1
            .syllables
            .iter()
            .all(|syl| !syl.chars().any(|c| c.is_ascii_digit())));

        engine.clear_composing();
        for d in "4689826249926433".chars() {
            engine.input_t9_digit(d);
        }
        let s2 = engine.get_state();
        assert!(!s2.composing_display.chars().any(|c| c.is_ascii_digit()));
        assert!(s2
            .syllables
            .iter()
            .all(|syl| !syl.chars().any(|c| c.is_ascii_digit())));
    }

    #[test]
    fn forget_word_removes_learned_phrase_and_unigram_boost() {
        let bin_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();

        let mut engine = ImeEngine::new();
        engine.load_binary_dict(&raw).unwrap();

        for d in ['5', '5', '5'] {
            engine.input_t9_digit(d);
        }
        // Pick a multi-char candidate initially at rank >= 2 on '555' and find its matching full pinyin digits.
        let init_555 = engine.get_state().candidates.clone();
        let mut chosen_info: Option<(String, String, usize)> = None;
        for (pos, word) in init_555.iter().enumerate().skip(2) {
            if word.chars().count() < 3 { continue; }
            // Try common 'lai' based phrases via known T9 from dict? Instead use engine's internal pinyin lookup.
            if let Some(py) = engine.word_pinyin_for_test(word) {
                let td = crate::t9::pinyin_to_t9_digits(&py);
                chosen_info = Some((word.clone(), td, pos));
                break;
            }
        }
        let (chosen, full_td, initial_pos) = chosen_info.expect("expected a multi-char candidate with pinyin");

        engine.clear_composing();
        for ch in full_td.chars() {
            engine.input_t9_digit(ch);
        }
        let idx_full = engine.get_state().candidates.iter().position(|c| c == &chosen).expect("chosen in full candidates");
        engine.select_candidate(idx_full);

        for d in ['5', '5', '5'] {
            engine.input_t9_digit(d);
        }
        let pos_after_learn = engine.get_state().candidates.iter().position(|c| c == &chosen);
        assert!(pos_after_learn.is_some_and(|p| p < initial_pos),
            "Expected learned '{}' rank to improve from {} on '555', got {:?}", chosen, initial_pos, pos_after_learn);

        let after_forget = engine.forget_word(&chosen);
        let pos_after_forget = after_forget.candidates.iter().position(|c| c == &chosen);
        assert!(pos_after_forget.map(|p| p >= initial_pos).unwrap_or(true),
            "Expected '{}' to fall back to >= {} after forget, got {:?}", chosen, initial_pos, pos_after_forget);
        assert!(!engine.export_memory_tsv().contains(&chosen));
    }

    #[test]
    fn local_shortcuts_match_both_26key_and_9key_and_survive_dict_load() {
        let bin_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();

        let mut engine = ImeEngine::new();
        engine.set_shortcuts_tsv("kskbl\t康神开播了\nzdjd\t真的假的\n");
        engine.load_binary_dict(&raw).unwrap();

        for ch in "kskbl".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        assert_eq!(
            engine.get_state().candidates.first().map(|c| c.as_str()),
            Some("康神开播了")
        );

        engine.clear_composing();
        for d in "57525".chars() {
            engine.input_t9_digit(d);
        }
        assert_eq!(
            engine.get_state().candidates.first().map(|c| c.as_str()),
            Some("康神开播了")
        );
    }

    #[test]
    fn zh26_mixed_english_words_and_fallback() {
        let bin_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();

        let mut engine = ImeEngine::new();
        engine.load_binary_dict(&raw).unwrap();

        // 1. Exact mixed words without full pinyin rank #1 with clean composing_display
        for word in ["app", "wifi", "rust"] {
            engine.clear_composing();
            for ch in word.chars() {
                engine.input_exact_pinyin_letter(ch);
            }
            let st = engine.get_state();
            assert_eq!(engine.pinned_letter_prefix(), word);
            assert_eq!(st.composing_display, word);
            assert_eq!(
                st.candidates.first().map(|s| s.as_str()),
                Some(word),
                "expected {word} first, got {:?}",
                &st.candidates[..st.candidates.len().min(6)]
            );
        }

        // Selecting a mixed candidate commits it and clears digits cleanly
        let wifi_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "wifi");
        engine.clear_composing();
        for ch in "wifi".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        assert_eq!(wifi_idx, None); // sanity: "rust" was currently in engine above
        let committed = engine.select_candidate(0);
        assert_eq!(committed.committed_text.as_deref(), Some("wifi"));
        assert!(committed.digits.is_empty());

        // 2. Prefix completion in 26-key Chinese ("gith" -> "github")
        engine.clear_composing();
        for ch in "gith".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let gith_st = engine.get_state();
        assert_eq!(gith_st.composing_display, "gith");
        assert!(
            gith_st.candidates.iter().take(4).any(|c| c == "github"),
            "expected github in top 4 for 'gith', got {:?}",
            &gith_st.candidates[..gith_st.candidates.len().min(6)]
        );

        // 3. Unlisted English identifier fallback ("aozaink")
        engine.clear_composing();
        for ch in "aozaink".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let fb_st = engine.get_state();
        assert_eq!(fb_st.composing_display, "aozaink");
        assert_eq!(fb_st.candidates.first().map(|s| s.as_str()), Some("aozaink"));

        // 4. Ambiguous Chinese+English ("ai", "name"): Chinese stays #1, English stays in top 4
        for word in ["ai", "name"] {
            engine.clear_composing();
            for ch in word.chars() {
                engine.input_exact_pinyin_letter(ch);
            }
            let st = engine.get_state();
            assert_ne!(st.candidates.first().map(|s| s.as_str()), Some(word));
            assert!(
                st.candidates
                    .iter()
                    .filter(|c| !crate::emoji::is_emoji_text(c))
                    .take(4)
                    .any(|c| c == word),
                "expected {word} in top 4 non-emoji candidates, got {:?}",
                &st.candidates[..st.candidates.len().min(6)]
            );
        }
    }

    #[test]
    fn t9_mixed_english_words_preserve_chinese_top_ranking() {
        let bin_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();

        let mut engine = ImeEngine::new();
        engine.load_binary_dict(&raw).unwrap();

        // 448482 -> github #1, 798466 -> python #1 (no full Chinese collision)
        for (digits, expected) in [("448482", "github"), ("798466", "python")] {
            engine.clear_composing();
            for d in digits.chars() {
                engine.input_t9_digit(d);
            }
            let st = engine.get_state();
            assert_eq!(
                st.candidates.first().map(|s| s.as_str()),
                Some(expected),
                "digits {digits} -> {:?}",
                &st.candidates[..st.candidates.len().min(6)]
            );
        }

        // 9434 -> Chinese ("异地") stays #1 while "wifi" appears in top 4
        engine.clear_composing();
        for d in "9434".chars() {
            engine.input_t9_digit(d);
        }
        let wifi_st = engine.get_state();
        assert_ne!(wifi_st.candidates.first().map(|s| s.as_str()), Some("wifi"));
        assert!(
            wifi_st.candidates.iter().take(4).any(|c| c == "wifi"),
            "9434 -> {:?}",
            &wifi_st.candidates[..wifi_st.candidates.len().min(6)]
        );

        // 277 -> "app" in top candidates while preserving Chinese top ranking
        engine.clear_composing();
        for d in "277".chars() {
            engine.input_t9_digit(d);
        }
        let app_st = engine.get_state();
        assert!(
            app_st.candidates.iter().take(5).any(|c| c == "app"),
            "277 -> {:?}",
            &app_st.candidates[..app_st.candidates.len().min(6)]
        );

        // 65 -> "ok" present while Chinese Jianpin/chars not displaced
        engine.clear_composing();
        for d in "65".chars() {
            engine.input_t9_digit(d);
        }
        let ok_st = engine.get_state();
        assert!(
            ok_st.candidates.iter().take(5).any(|c| c == "ok"),
            "65 -> {:?}",
            &ok_st.candidates[..ok_st.candidates.len().min(6)]
        );

        // 64 -> "你好" / "你" still leads
        engine.clear_composing();
        for d in "64".chars() {
            engine.input_t9_digit(d);
        }
        let ni_st = engine.get_state();
        assert!(
            ni_st
                .candidates
                .first()
                .is_some_and(|c| c == "你好" || c == "你"),
            "64 -> {:?}",
            &ni_st.candidates[..ni_st.candidates.len().min(5)]
        );
    }

    #[test]
    fn user_phrase_jianpin_does_not_hijack_single_syllable_and_display_aligns() {
        let bin_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();

        let mut engine = ImeEngine::new();
        engine.load_binary_dict(&raw).unwrap();
        engine.import_memory_tsv("T\t10\nP\t我爱\two ai\t5\t10\nP\t你好\tni hao\t5\t10\nP\t来来来\tlai lai lai\t3\t10\n");

        // 26-key "wa" must still keep single char #1 with composing_display == "wa".
        for ch in "wa".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let wa_st = engine.get_state();
        assert_eq!(wa_st.composing_display, "wa");
        assert!(
            wa_st.candidates.first().is_some_and(|c| c == "哇" || c == "挖"),
            "Expected single char #1 for 'wa', got {:?}",
            &wa_st.candidates[..wa_st.candidates.len().min(6)]
        );
        assert!(
            wa_st.candidates.iter().take(5).any(|c| c == "我爱"),
            "Expected deferred user jianpin '我爱' in top 5 for 'wa', got {:?}",
            &wa_st.candidates[..wa_st.candidates.len().min(6)]
        );

        // 9-key "64" must still keep "你" #1 with composing_display == "ni".
        engine.clear_composing();
        for d in "64".chars() {
            engine.input_t9_digit(d);
        }
        let ni_st = engine.get_state();
        assert_eq!(ni_st.composing_display, "ni");
        assert_eq!(
            ni_st.candidates.first().map(|c| c.as_str()),
            Some("你"),
            "Expected '你' #1 for '64', got {:?}",
            &ni_st.candidates[..ni_st.candidates.len().min(6)]
        );

        // Non-single-syllable jianpin "555" must promote learned "来来来" #1 with aligned display.
        engine.clear_composing();
        for d in "555".chars() {
            engine.input_t9_digit(d);
        }
        let lll_st = engine.get_state();
        assert_eq!(lll_st.candidates.first().map(|c| c.as_str()), Some("来来来"));
        assert_eq!(lll_st.composing_display, "l'l'l");
    }

    #[test]
    fn context_aware_lookup_uses_last_committed_word() {
        let bin_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let raw = std::fs::read(&bin_path).unwrap();

        let mut engine = ImeEngine::new();
        engine.load_binary_dict(&raw).unwrap();

        // 1. After committing "吃", typing 26-key "fan" ranks "饭" #1.
        for ch in "chi".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let chi_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "吃")
            .expect("missing '吃'");
        engine.select_candidate(chi_idx);
        for ch in "fan".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let fan_st = engine.get_state();
        assert_eq!(
            fan_st.candidates.first().map(|c| c.as_str()),
            Some("饭"),
            "Expected '饭' #1 after '吃', got {:?}",
            &fan_st.candidates[..fan_st.candidates.len().min(6)]
        );

        // 2. After committing "输入", typing 26-key "fa" ranks "法" #1 (compound continuation).
        engine.clear_composing();
        for ch in "shuru".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let sr_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "输入")
            .expect("missing '输入'");
        engine.select_candidate(sr_idx);
        for ch in "fa".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let fa_st = engine.get_state();
        assert_eq!(
            fa_st.candidates.first().map(|c| c.as_str()),
            Some("法"),
            "Expected '法' #1 after '输入', got {:?}",
            &fa_st.candidates[..fa_st.candidates.len().min(6)]
        );

        // 3. Learned user bigram "今天" -> "测试" promotes "测试" on next lookup.
        engine.clear_composing();
        engine.import_memory_tsv("T\t10\nB\t今天\t测试\t3\n");
        for ch in "jintian".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let jt_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "今天")
            .expect("missing '今天'");
        engine.select_candidate(jt_idx);
        for ch in "ceshi".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let cs_st = engine.get_state();
        assert_eq!(
            cs_st.candidates.first().map(|c| c.as_str()),
            Some("测试"),
            "Expected '测试' #1 after '今天' with user bigram, got {:?}",
            &cs_st.candidates[..cs_st.candidates.len().min(6)]
        );
    }

    #[test]
    fn emoji_candidates_respect_slot4_whole_word_and_never_learn() {
        let mut engine = ImeEngine::new();
        let dict_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let bytes = std::fs::read(&dict_path).expect("missing ime_dict.bin");
        engine.load_binary_dict(&bytes).expect("failed to load dict");

        // 1. Typing "ma" yields 🐎 at index >= 3 (after 马), never in top-3.
        for ch in "ma".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let st = engine.get_state();
        let ma_pos = st.candidates.iter().position(|c| c == "马").expect("missing 马");
        let emoji_pos = st
            .candidates
            .iter()
            .position(|c| c == "🐎")
            .expect("missing 🐎");
        assert!(
            emoji_pos >= 3 && emoji_pos > ma_pos,
            "Expected 🐎 after 马 at slot>=4, got ma={ma_pos}, emoji={emoji_pos}, cands={:?}",
            &st.candidates[..st.candidates.len().min(8)]
        );

        // 2. Selecting 🐎 5 times must NOT pollute UserMemory or promote 🐎.
        for _ in 0..5 {
            engine.clear_composing();
            for ch in "ma".chars() {
                engine.input_exact_pinyin_letter(ch);
            }
            let idx = engine
                .get_state()
                .candidates
                .iter()
                .position(|c| c == "🐎")
                .expect("missing 🐎");
            let sel = engine.select_candidate(idx);
            assert_eq!(sel.committed_text.as_deref(), Some("🐎"));
            assert!(sel.digits.is_empty());
        }
        assert!(
            !engine.export_memory_tsv().contains("🐎"),
            "UserMemory must never contain emoji: {}",
            engine.export_memory_tsv()
        );
        engine.clear_composing();
        for ch in "ma".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let after_pos = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "🐎")
            .expect("missing 🐎");
        assert!(after_pos >= 3, "Emoji must stay at slot>=4, got {after_pos}");

        // 3. Multi-char word "malu" (马路) must NOT split 马 -> 🐎.
        engine.clear_composing();
        for ch in "malu".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        assert!(
            !engine.get_state().candidates.iter().any(|c| c == "🐎"),
            "Expected no 🐎 for 马路, got {:?}",
            &engine.get_state().candidates[..engine.get_state().candidates.len().min(8)]
        );

        // 4. Selecting 马 produces 🐎 in associations (index <= 3), and picking it doesn't learn.
        engine.clear_composing();
        for ch in "ma".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let ma_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "马")
            .expect("missing 马");
        let ma_sel = engine.select_candidate(ma_idx);
        let assoc_pos = ma_sel
            .associations
            .iter()
            .position(|w| w == "🐎")
            .expect("missing 🐎 in associations");
        assert!(assoc_pos <= 3, "Expected 🐎 at assoc index<=3, got {assoc_pos}");
        let pick_assoc = engine.select_association(assoc_pos);
        assert_eq!(pick_assoc.committed_text.as_deref(), Some("🐎"));
        assert!(!engine.export_memory_tsv().contains("🐎"));

        // 5. Disabling emoji candidates hides them from candidates and associations.
        engine.set_emoji_candidates(false);
        for ch in "ma".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        assert!(!engine.get_state().candidates.iter().any(|c| c == "🐎"));
        let ma_idx2 = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "马")
            .expect("missing 马");
        assert!(!engine
            .select_candidate(ma_idx2)
            .associations
            .iter()
            .any(|w| w == "🐎"));
        engine.set_emoji_candidates(true);
    }

    #[test]
    fn smart_memory_context_undo_app_isolation_cache_trigram_and_private() {
        let dict_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/dict/ime_dict.bin");
        let bytes = std::fs::read(&dict_path).expect("missing ime_dict.bin");
        let mut engine = ImeEngine::new();
        engine.load_binary_dict(&bytes).expect("failed to load dict");

        // 0. Default OFF: cursor context does nothing.
        engine.set_cursor_context("今天去公司写");
        assert!(engine.last_committed.is_none());

        // Enable experimental smart memory.
        engine.set_smart_memory(true);

        // 1. Cursor context extraction segments trailing clause.
        engine.set_cursor_context("你好，今天去公司写");
        assert_eq!(engine.last_committed.as_deref(), Some("写"));
        assert_eq!(engine.prev2_committed.as_deref(), Some("公司"));

        // 2. Backspace undo rollback + temporary suppression.
        engine.clear_composing();
        engine.set_session_context("com.app.chat", false);
        for ch in "ma".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        let ma_idx = engine
            .get_state()
            .candidates
            .iter()
            .position(|c| c == "马")
            .expect("missing 马");
        let sel = engine.select_candidate(ma_idx);
        assert_eq!(sel.committed_text.as_deref(), Some("马"));
        assert!(engine.export_memory_tsv().contains("\t马\t"));
        // Immediate backspace deletes '马' -> rolls back UserMemory cleanly & suppresses '马'.
        let bs = engine.backspace();
        assert!(bs.delete_before_cursor);
        assert!(
            !engine.export_memory_tsv().contains("U\t马\t"),
            "undo should roll back unigram: {}",
            engine.export_memory_tsv()
        );
        for ch in "ma".chars() {
            engine.input_exact_pinyin_letter(ch);
        }
        assert_ne!(engine.get_state().candidates.first().map(|s| s.as_str()), Some("马"));

        // 3. Per-app isolation: commit '代码' in work app vs '大米' in chat app.
        engine.clear_composing();
        engine.set_session_context("com.app.code", false);
        for _ in 0..3 {
            engine.record_committed_word("代码");
            engine.set_cursor_context("");
        }
        engine.set_session_context("com.app.chat", false);
        for _ in 0..3 {
            engine.record_committed_word("大米");
            engine.set_cursor_context("");
        }
        // In code app, 'daimi' -> check app boost exists distinctly in UserMemory.
        assert!(engine
            .memory
            .app_unigram_entry("com.app.code", "代码")
            .is_some());
        assert!(engine
            .memory
            .app_unigram_entry("com.app.chat", "大米")
            .is_some());
        assert!(engine
            .memory
            .app_unigram_entry("com.app.code", "大米")
            .is_none());

        // 4. Session cache boosts non-stopword rare word, ignores stopwords.
        engine.set_session_context("com.app.notes", false);
        engine.dict.push_session_cache_word("的");
        engine.dict.push_session_cache_word("量化");
        assert_eq!(engine.dict.cache_boost_for("的", 90_000), 0);
        assert!(engine.dict.cache_boost_for("量化", 70_000) > 0);

        // 5. Trigram disambiguation: "去 公司" -> "写" vs "在 家" -> "看".
        engine.set_cursor_context("去公司");
        engine.record_committed_word("写");
        engine.set_cursor_context("在家");
        engine.record_committed_word("看");
        engine.set_cursor_context("去公司");
        let assocs = engine.compute_associations("公司");
        assert_eq!(assocs.first().map(|s| s.as_str()), Some("写"));

        // 6. Private/incognito mode never records into UserMemory.
        engine.set_session_context("com.app.secret", true);
        engine.record_committed_word("绝密词");
        assert!(engine.memory.unigram_entry("绝密词").is_none());
        assert!(!engine.export_memory_tsv().contains("绝密词"));
    }

    #[test]
    fn long_t9_input_auto_commits_past_composing_cap() {
        let mut engine = ImeEngine::new();
        let mut flushed = String::new();
        for ch in "644269466493654684264886342662483426649436496426696828647446442694664936546".chars() {
            let st = engine.input_t9_digit(ch);
            if let Some(c) = st.committed_text {
                flushed.push_str(&c);
            }
            assert!(
                st.digits.len() <= MAX_COMPOSING_DIGITS,
                "digits exceeded cap: {}",
                st.digits.len()
            );
        }
        assert!(
            !flushed.is_empty(),
            "expected auto-commit flush after pushing 75 T9 digits"
        );
    }
}
