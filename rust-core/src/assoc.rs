use std::collections::HashMap;

const MAX_UNIGRAMS: usize = 2000;
const MAX_BIGRAM_PREVS: usize = 1500;
const MAX_BIGRAM_NEXTS_PER_PREV: usize = 16;
const MAX_TRIGRAM_KEYS: usize = 800;
const MAX_TRIGRAM_NEXTS: usize = 6;
const MAX_APPS: usize = 24;
const MAX_APP_WORDS: usize = 250;
const MAX_PHRASES: usize = 2000;

pub fn compute_dynamic_unigram_boost(count: u32, last_tick: u64, current_tick: u64) -> u32 {
    if count == 0 {
        return 0;
    }
    let age = current_tick.saturating_sub(last_tick) as f64;
    // Dual-timescale scoring (modern non-LLM adaptive frequency):
    // 1) Fast-start recency boost (half-life 25 commits): promotes a once-selected homophone immediately.
    // 2) Slow logarithmic habit term (half-life 800 commits): keeps genuinely frequent words ahead.
    let recency = 5_500.0 * 0.5_f64.powf(age / 25.0);
    let long_eff = (count as f64) * 0.5_f64.powf(age / 800.0);
    let habit = (4_200.0 * (1.0 + long_eff).ln()).min(18_000.0);
    ((recency + habit).round() as u32).min(24_000)
}

pub fn compute_dynamic_bigram_boost(count: u32, last_tick: u64, current_tick: u64) -> i64 {
    if count == 0 {
        return 0;
    }
    let age = current_tick.saturating_sub(last_tick) as f64;
    let recency = 5_500.0 * 0.5_f64.powf(age / 40.0);
    let long_eff = (count as f64) * 0.5_f64.powf(age / 1200.0);
    let habit = (5_200.0 * (1.0 + long_eff).ln()).min(14_000.0);
    ((recency + habit).round() as i64).min(18_500)
}

pub fn compute_dynamic_trigram_boost(count: u32, last_tick: u64, current_tick: u64) -> i64 {
    if count == 0 {
        return 0;
    }
    let age = current_tick.saturating_sub(last_tick) as f64;
    let eff = (count as f64) * 0.5_f64.powf(age / 800.0);
    ((4_500.0 + 3_500.0 * (1.0 + eff).ln()).round() as i64).min(12_000)
}

pub fn compute_app_unigram_boost(count: u32, last_tick: u64, current_tick: u64) -> u32 {
    if count == 0 {
        return 0;
    }
    let age = current_tick.saturating_sub(last_tick) as f64;
    let recency = 2_800.0 * 0.5_f64.powf(age / 35.0);
    let long_eff = (count as f64) * 0.5_f64.powf(age / 600.0);
    let habit = (2_400.0 * (1.0 + long_eff).ln()).min(7_000.0);
    ((recency + habit).round() as u32).min(9_500)
}

pub fn is_cache_stopword(word: &str) -> bool {
    matches!(
        word,
        "的" | "了" | "是" | "在" | "我" | "你" | "他" | "她" | "它" | "这" | "那" | "有"
            | "和" | "就" | "都" | "也" | "不" | "吗" | "呢" | "啊" | "吧" | "呀" | "嗯"
            | "哦" | "一" | "个" | "人" | "大" | "小" | "上" | "下" | "中" | "来" | "去"
            | "说" | "看" | "要" | "会" | "能" | "好" | "很" | "把" | "被" | "给" | "让"
            | "从" | "到" | "对" | "为" | "与" | "而" | "但" | "可" | "以" | "之" | "么"
            | "着" | "过"
    )
}

/// Exact pre-commit state for clean undo/revert rollback (anti-poisoning).
#[derive(Debug, Clone)]
pub struct CommitSnapshot {
    pub word: String,
    pub prev_word: Option<String>,
    pub prev2_word: Option<String>,
    pub app_id: Option<String>,
    pub prev_unigram: Option<(u32, u64)>,
    pub prev_bigram: Option<(u32, u64)>,
    pub prev_trigram: Option<(u32, u64)>,
    pub prev_app_unigram: Option<(u32, u64)>,
}

/// Persistent offline unigram + bigram + trigram + per-app + learned phrase user memory
/// (no LLM / no network).
#[derive(Debug, Default, Clone)]
pub struct UserMemory {
    tick: u64,
    unigrams: HashMap<String, (u32, u64)>,
    bigrams: HashMap<String, HashMap<String, (u32, u64)>>,
    trigrams: HashMap<(String, String), HashMap<String, (u32, u64)>>,
    app_unigrams: HashMap<String, HashMap<String, (u32, u64)>>,
    phrases: HashMap<(String, String), (u32, u64)>,
}

impl UserMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_commit(&mut self, prev_word: Option<&str>, word: &str) {
        let _ = self.record_commit_rich(None, prev_word, word, None);
    }

    pub fn record_commit_rich(
        &mut self,
        prev2_word: Option<&str>,
        prev_word: Option<&str>,
        word: &str,
        app_id: Option<&str>,
    ) -> Option<CommitSnapshot> {
        let w = sanitize_field(word.trim());
        if w.is_empty() || is_punctuation_only(&w) {
            return None;
        }

        let prev_clean = prev_word
            .map(|s| sanitize_field(s.trim()))
            .filter(|s| !s.is_empty() && !is_punctuation_only(s));
        let prev2_clean = prev2_word
            .map(|s| sanitize_field(s.trim()))
            .filter(|s| !s.is_empty() && !is_punctuation_only(s));
        let app_clean = app_id
            .map(|s| sanitize_field(s.trim()))
            .filter(|s| !s.is_empty());

        let prev_unigram = self.unigrams.get(&w).copied();
        let prev_bigram = prev_clean
            .as_deref()
            .and_then(|p| self.bigrams.get(p).and_then(|m| m.get(&w).copied()));
        let prev_trigram = prev2_clean
            .as_deref()
            .zip(prev_clean.as_deref())
            .and_then(|(p2, p1)| {
                self.trigrams
                    .get(&(p2.to_string(), p1.to_string()))
                    .and_then(|m| m.get(&w).copied())
            });
        let prev_app_unigram = app_clean
            .as_deref()
            .and_then(|a| self.app_unigrams.get(a).and_then(|m| m.get(&w).copied()));

        self.tick = self.tick.saturating_add(1);
        let cur_tick = self.tick;
        let u = self.unigrams.entry(w.clone()).or_insert((0, cur_tick));
        u.0 = u.0.saturating_add(1).min(100_000);
        u.1 = cur_tick;
        if self.unigrams.len() > MAX_UNIGRAMS {
            self.prune_unigrams();
        }

        if let Some(prev) = prev_clean.as_deref() {
            let next_map = self.bigrams.entry(prev.to_string()).or_default();
            let entry = next_map.entry(w.clone()).or_insert((0, cur_tick));
            entry.0 = entry.0.saturating_add(1).min(50_000);
            entry.1 = cur_tick;

            if next_map.len() > MAX_BIGRAM_NEXTS_PER_PREV {
                if let Some(min_key) = next_map
                    .iter()
                    .min_by_key(|(_, &(cnt, lt))| compute_dynamic_bigram_boost(cnt, lt, cur_tick))
                    .map(|(k, _)| k.clone())
                {
                    next_map.remove(&min_key);
                }
            }
            if self.bigrams.len() > MAX_BIGRAM_PREVS {
                self.prune_bigrams();
            }

            if let Some(prev2) = prev2_clean.as_deref() {
                let tri_key = (prev2.to_string(), prev.to_string());
                let tri_map = self.trigrams.entry(tri_key).or_default();
                let tentry = tri_map.entry(w.clone()).or_insert((0, cur_tick));
                tentry.0 = tentry.0.saturating_add(1).min(50_000);
                tentry.1 = cur_tick;
                if tri_map.len() > MAX_TRIGRAM_NEXTS {
                    if let Some(min_key) = tri_map
                        .iter()
                        .min_by_key(|(_, &(cnt, lt))| {
                            compute_dynamic_trigram_boost(cnt, lt, cur_tick)
                        })
                        .map(|(k, _)| k.clone())
                    {
                        tri_map.remove(&min_key);
                    }
                }
                if self.trigrams.len() > MAX_TRIGRAM_KEYS {
                    self.prune_trigrams();
                }
            }
        }

        if let Some(app) = app_clean.as_deref() {
            let app_map = self.app_unigrams.entry(app.to_string()).or_default();
            let aentry = app_map.entry(w.clone()).or_insert((0, cur_tick));
            aentry.0 = aentry.0.saturating_add(1).min(50_000);
            aentry.1 = cur_tick;
            if app_map.len() > MAX_APP_WORDS {
                let mut items: Vec<(String, (u32, u64))> = app_map.drain().collect();
                items.sort_by_key(|item| {
                    std::cmp::Reverse(compute_app_unigram_boost(item.1 .0, item.1 .1, cur_tick))
                });
                items.truncate(MAX_APP_WORDS - 30);
                *app_map = items.into_iter().collect();
            }
            if self.app_unigrams.len() > MAX_APPS {
                self.prune_app_unigrams();
            }
        }

        Some(CommitSnapshot {
            word: w,
            prev_word: prev_clean,
            prev2_word: prev2_clean,
            app_id: app_clean,
            prev_unigram,
            prev_bigram,
            prev_trigram,
            prev_app_unigram,
        })
    }

    pub fn revert_commit(&mut self, snap: &CommitSnapshot) {
        match snap.prev_unigram {
            Some(prev) => {
                self.unigrams.insert(snap.word.clone(), prev);
            }
            None => {
                self.unigrams.remove(&snap.word);
            }
        }
        if let Some(prev_w) = snap.prev_word.as_deref() {
            match snap.prev_bigram {
                Some(prev) => {
                    self.bigrams
                        .entry(prev_w.to_string())
                        .or_default()
                        .insert(snap.word.clone(), prev);
                }
                None => {
                    let remove_outer = if let Some(m) = self.bigrams.get_mut(prev_w) {
                        m.remove(&snap.word);
                        m.is_empty()
                    } else {
                        false
                    };
                    if remove_outer {
                        self.bigrams.remove(prev_w);
                    }
                }
            }
            if let Some(prev2_w) = snap.prev2_word.as_deref() {
                let key = (prev2_w.to_string(), prev_w.to_string());
                match snap.prev_trigram {
                    Some(prev) => {
                        self.trigrams
                            .entry(key)
                            .or_default()
                            .insert(snap.word.clone(), prev);
                    }
                    None => {
                        let remove_outer = if let Some(m) = self.trigrams.get_mut(&key) {
                            m.remove(&snap.word);
                            m.is_empty()
                        } else {
                            false
                        };
                        if remove_outer {
                            self.trigrams.remove(&key);
                        }
                    }
                }
            }
        }
        if let Some(app) = snap.app_id.as_deref() {
            match snap.prev_app_unigram {
                Some(prev) => {
                    self.app_unigrams
                        .entry(app.to_string())
                        .or_default()
                        .insert(snap.word.clone(), prev);
                }
                None => {
                    let remove_outer = if let Some(m) = self.app_unigrams.get_mut(app) {
                        m.remove(&snap.word);
                        m.is_empty()
                    } else {
                        false
                    };
                    if remove_outer {
                        self.app_unigrams.remove(app);
                    }
                }
            }
        }
    }

    pub fn current_tick(&self) -> u64 {
        self.tick
    }

    pub fn unigram_entry(&self, word: &str) -> Option<(u32, u64)> {
        self.unigrams.get(word).copied()
    }

    pub fn bigram_entry(&self, prev: &str, next: &str) -> Option<(u32, u64)> {
        self.bigrams.get(prev).and_then(|m| m.get(next).copied())
    }

    pub fn trigram_entry(&self, prev2: &str, prev1: &str, next: &str) -> Option<(u32, u64)> {
        self.trigrams
            .get(&(prev2.to_string(), prev1.to_string()))
            .and_then(|m| m.get(next).copied())
    }

    pub fn app_unigram_entry(&self, app: &str, word: &str) -> Option<(u32, u64)> {
        self.app_unigrams
            .get(app)
            .and_then(|m| m.get(word).copied())
    }

    pub fn unigram_boost(&self, word: &str) -> u32 {
        match self.unigrams.get(word).copied() {
            Some((cnt, last_tick)) => compute_dynamic_unigram_boost(cnt, last_tick, self.tick),
            None => 0,
        }
    }

    pub fn unigrams(&self) -> &HashMap<String, (u32, u64)> {
        &self.unigrams
    }

    pub fn bigrams(&self) -> &HashMap<String, HashMap<String, (u32, u64)>> {
        &self.bigrams
    }

    pub fn trigrams(&self) -> &HashMap<(String, String), HashMap<String, (u32, u64)>> {
        &self.trigrams
    }

    pub fn app_unigrams(&self) -> &HashMap<String, HashMap<String, (u32, u64)>> {
        &self.app_unigrams
    }

    pub fn phrases(&self) -> &HashMap<(String, String), (u32, u64)> {
        &self.phrases
    }

    pub fn record_phrase(&mut self, word: &str, pinyin: &str) -> (u32, u64) {
        let w = word.trim();
        let py = pinyin.trim();
        let char_cnt = w.chars().count();
        if !(2..=6).contains(&char_cnt) || py.is_empty() || is_punctuation_only(w) {
            return (0, 0);
        }
        let syl_cnt = py.split(' ').filter(|s| !s.is_empty()).count();
        if syl_cnt != char_cnt {
            return (0, 0);
        }
        let clean_w = sanitize_field(w);
        let clean_py = sanitize_field(py);
        if clean_w.is_empty() || clean_py.is_empty() {
            return (0, 0);
        }
        let cur_tick = self.tick.max(1);
        self.tick = cur_tick;
        let entry = self
            .phrases
            .entry((clean_w, clean_py))
            .or_insert((0, cur_tick));
        entry.0 = entry.0.saturating_add(1).min(50_000);
        entry.1 = cur_tick;
        let out = *entry;
        if self.phrases.len() > MAX_PHRASES {
            self.prune_phrases();
        }
        out
    }

    pub fn user_bigrams_for(&self, prev_word: &str) -> Vec<(String, u32)> {
        let Some(next_map) = self.bigrams.get(prev_word) else {
            return Vec::new();
        };
        let cur_tick = self.tick;
        let mut items: Vec<(String, u32, i64)> = next_map
            .iter()
            .map(|(k, &(cnt, lt))| (k.clone(), cnt, compute_dynamic_bigram_boost(cnt, lt, cur_tick)))
            .collect();
        items.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.cmp(&a.1)).then_with(|| a.0.cmp(&b.0)));
        items.into_iter().map(|(k, cnt, _)| (k, cnt)).collect()
    }

    pub fn user_trigrams_for(&self, prev2: &str, prev1: &str) -> Vec<(String, u32)> {
        let Some(next_map) = self.trigrams.get(&(prev2.to_string(), prev1.to_string())) else {
            return Vec::new();
        };
        let cur_tick = self.tick;
        let mut items: Vec<(String, u32, i64)> = next_map
            .iter()
            .map(|(k, &(cnt, lt))| {
                (
                    k.clone(),
                    cnt,
                    compute_dynamic_trigram_boost(cnt, lt, cur_tick),
                )
            })
            .collect();
        items.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| b.1.cmp(&a.1)).then_with(|| a.0.cmp(&b.0)));
        items.into_iter().map(|(k, cnt, _)| (k, cnt)).collect()
    }

    pub fn export_tsv(&self) -> String {
        let mut out = format!("T\t{}\n", self.tick);
        let cur_tick = self.tick;
        let mut uni: Vec<(&String, &(u32, u64))> = self.unigrams.iter().collect();
        uni.sort_by(|a, b| {
            let ba = compute_dynamic_unigram_boost(a.1 .0, a.1 .1, cur_tick);
            let bb = compute_dynamic_unigram_boost(b.1 .0, b.1 .1, cur_tick);
            bb.cmp(&ba).then_with(|| a.0.cmp(b.0))
        });
        for (word, &(count, last_tick)) in uni {
            let safe = sanitize_field(word);
            if !safe.is_empty() {
                out.push_str(&format!("U\t{}\t{}\t{}\n", safe, count, last_tick));
            }
        }

        let mut prevs: Vec<(&String, &HashMap<String, (u32, u64)>)> = self.bigrams.iter().collect();
        prevs.sort_by(|a, b| a.0.cmp(b.0));
        for (prev, next_map) in prevs {
            let safe_prev = sanitize_field(prev);
            if safe_prev.is_empty() {
                continue;
            }
            let mut nexts: Vec<(&String, &(u32, u64))> = next_map.iter().collect();
            nexts.sort_by(|a, b| b.1 .0.cmp(&a.1 .0).then_with(|| a.0.cmp(b.0)));
            for (next, &(count, last_tick)) in nexts {
                let safe_next = sanitize_field(next);
                if !safe_next.is_empty() {
                    out.push_str(&format!(
                        "B\t{}\t{}\t{}\t{}\n",
                        safe_prev, safe_next, count, last_tick
                    ));
                }
            }
        }

        let mut tris: Vec<(&(String, String), &HashMap<String, (u32, u64)>)> =
            self.trigrams.iter().collect();
        tris.sort_by(|a, b| a.0.cmp(b.0));
        for ((p2, p1), next_map) in tris {
            let sp2 = sanitize_field(p2);
            let sp1 = sanitize_field(p1);
            if sp2.is_empty() || sp1.is_empty() {
                continue;
            }
            let mut nexts: Vec<(&String, &(u32, u64))> = next_map.iter().collect();
            nexts.sort_by(|a, b| b.1 .0.cmp(&a.1 .0).then_with(|| a.0.cmp(b.0)));
            for (next, &(count, last_tick)) in nexts {
                let sn = sanitize_field(next);
                if !sn.is_empty() {
                    out.push_str(&format!("G\t{}\t{}\t{}\t{}\t{}\n", sp2, sp1, sn, count, last_tick));
                }
            }
        }

        let mut apps: Vec<(&String, &HashMap<String, (u32, u64)>)> =
            self.app_unigrams.iter().collect();
        apps.sort_by(|a, b| a.0.cmp(b.0));
        for (app, word_map) in apps {
            let sa = sanitize_field(app);
            if sa.is_empty() {
                continue;
            }
            let mut words: Vec<(&String, &(u32, u64))> = word_map.iter().collect();
            words.sort_by(|a, b| {
                let ba = compute_app_unigram_boost(a.1 .0, a.1 .1, cur_tick);
                let bb = compute_app_unigram_boost(b.1 .0, b.1 .1, cur_tick);
                bb.cmp(&ba).then_with(|| a.0.cmp(b.0))
            });
            for (word, &(count, last_tick)) in words {
                let sw = sanitize_field(word);
                if !sw.is_empty() {
                    out.push_str(&format!("A\t{}\t{}\t{}\t{}\n", sa, sw, count, last_tick));
                }
            }
        }

        let mut ph: Vec<(&(String, String), &(u32, u64))> = self.phrases.iter().collect();
        ph.sort_by(|a, b| {
            let ba = compute_dynamic_unigram_boost(a.1 .0, a.1 .1, cur_tick);
            let bb = compute_dynamic_unigram_boost(b.1 .0, b.1 .1, cur_tick);
            bb.cmp(&ba).then_with(|| a.0.cmp(b.0))
        });
        for ((word, py), &(count, last_tick)) in ph {
            let sw = sanitize_field(word);
            let spy = sanitize_field(py);
            if !sw.is_empty() && !spy.is_empty() {
                out.push_str(&format!("P\t{}\t{}\t{}\t{}\n", sw, spy, count, last_tick));
            }
        }
        out
    }

    pub fn import_tsv(&mut self, content: &str) {
        for raw_line in content.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            match cols.as_slice() {
                ["T", tick_str] => {
                    if let Ok(t) = tick_str.parse::<u64>() {
                        self.tick = self.tick.max(t);
                    }
                }
                ["U", word, count_str] => {
                    if let Ok(count) = count_str.parse::<u32>() {
                        if !word.is_empty() && count > 0 {
                            let default_tick = self.tick;
                            let entry = self
                                .unigrams
                                .entry((*word).to_string())
                                .or_insert((0, default_tick));
                            entry.0 = entry.0.max(count).min(100_000);
                            self.tick = self.tick.max(entry.1);
                        }
                    }
                }
                ["U", word, count_str, last_tick_str] => {
                    if let (Ok(count), Ok(last_tick)) =
                        (count_str.parse::<u32>(), last_tick_str.parse::<u64>())
                    {
                        if !word.is_empty() && count > 0 {
                            let entry = self
                                .unigrams
                                .entry((*word).to_string())
                                .or_insert((0, last_tick));
                            if count > entry.0 {
                                entry.0 = count.min(100_000);
                            }
                            entry.1 = entry.1.max(last_tick);
                            self.tick = self.tick.max(last_tick);
                        }
                    }
                }
                ["B", prev, next, count_str] => {
                    if let Ok(count) = count_str.parse::<u32>() {
                        if !prev.is_empty() && !next.is_empty() && count > 0 {
                            let default_tick = self.tick;
                            let map = self.bigrams.entry((*prev).to_string()).or_default();
                            let entry = map.entry((*next).to_string()).or_insert((0, default_tick));
                            entry.0 = entry.0.max(count).min(50_000);
                            self.tick = self.tick.max(entry.1);
                        }
                    }
                }
                ["B", prev, next, count_str, last_tick_str] => {
                    if let (Ok(count), Ok(last_tick)) =
                        (count_str.parse::<u32>(), last_tick_str.parse::<u64>())
                    {
                        if !prev.is_empty() && !next.is_empty() && count > 0 {
                            let map = self.bigrams.entry((*prev).to_string()).or_default();
                            let entry = map.entry((*next).to_string()).or_insert((0, last_tick));
                            if count > entry.0 {
                                entry.0 = count.min(50_000);
                            }
                            entry.1 = entry.1.max(last_tick);
                            self.tick = self.tick.max(last_tick);
                        }
                    }
                }
                ["G", p2, p1, next, count_str, last_tick_str] => {
                    if let (Ok(count), Ok(last_tick)) =
                        (count_str.parse::<u32>(), last_tick_str.parse::<u64>())
                    {
                        if !p2.is_empty() && !p1.is_empty() && !next.is_empty() && count > 0 {
                            let key = ((*p2).to_string(), (*p1).to_string());
                            let map = self.trigrams.entry(key).or_default();
                            let entry = map.entry((*next).to_string()).or_insert((0, last_tick));
                            if count > entry.0 {
                                entry.0 = count.min(50_000);
                            }
                            entry.1 = entry.1.max(last_tick);
                            self.tick = self.tick.max(last_tick);
                        }
                    }
                }
                ["A", app, word, count_str, last_tick_str] => {
                    if let (Ok(count), Ok(last_tick)) =
                        (count_str.parse::<u32>(), last_tick_str.parse::<u64>())
                    {
                        if !app.is_empty() && !word.is_empty() && count > 0 {
                            let map = self.app_unigrams.entry((*app).to_string()).or_default();
                            let entry = map.entry((*word).to_string()).or_insert((0, last_tick));
                            if count > entry.0 {
                                entry.0 = count.min(50_000);
                            }
                            entry.1 = entry.1.max(last_tick);
                            self.tick = self.tick.max(last_tick);
                        }
                    }
                }
                ["P", word, py, count_str] => {
                    if let Ok(count) = count_str.parse::<u32>() {
                        if !word.is_empty() && !py.is_empty() && count > 0 {
                            let default_tick = self.tick;
                            let key = ((*word).to_string(), (*py).to_string());
                            let entry = self.phrases.entry(key).or_insert((0, default_tick));
                            entry.0 = entry.0.max(count).min(50_000);
                            self.tick = self.tick.max(entry.1);
                        }
                    }
                }
                ["P", word, py, count_str, last_tick_str] => {
                    if let (Ok(count), Ok(last_tick)) =
                        (count_str.parse::<u32>(), last_tick_str.parse::<u64>())
                    {
                        if !word.is_empty() && !py.is_empty() && count > 0 {
                            let key = ((*word).to_string(), (*py).to_string());
                            let entry = self.phrases.entry(key).or_insert((0, last_tick));
                            if count > entry.0 {
                                entry.0 = count.min(50_000);
                            }
                            entry.1 = entry.1.max(last_tick);
                            self.tick = self.tick.max(last_tick);
                        }
                    }
                }
                _ => {}
            }
        }
        if self.unigrams.len() > MAX_UNIGRAMS {
            self.prune_unigrams();
        }
        if self.bigrams.len() > MAX_BIGRAM_PREVS {
            self.prune_bigrams();
        }
        if self.trigrams.len() > MAX_TRIGRAM_KEYS {
            self.prune_trigrams();
        }
        if self.app_unigrams.len() > MAX_APPS {
            self.prune_app_unigrams();
        }
        if self.phrases.len() > MAX_PHRASES {
            self.prune_phrases();
        }
    }

    /// Removes all learned unigram, bigram, and multi-step phrase entries for `word`.
    pub fn forget_word(&mut self, word: &str) -> bool {
        if word.is_empty() {
            return false;
        }
        let mut removed = self.unigrams.remove(word).is_some();
        if self.bigrams.remove(word).is_some() {
            removed = true;
        }
        self.bigrams.retain(|_, nexts| {
            if nexts.remove(word).is_some() {
                removed = true;
            }
            !nexts.is_empty()
        });
        self.trigrams.retain(|(p2, p1), nexts| {
            if p2 == word || p1 == word {
                removed = true;
                return false;
            }
            if nexts.remove(word).is_some() {
                removed = true;
            }
            !nexts.is_empty()
        });
        self.app_unigrams.retain(|_, words| {
            if words.remove(word).is_some() {
                removed = true;
            }
            !words.is_empty()
        });
        let before = self.phrases.len();
        self.phrases.retain(|(w, _), _| w != word);
        if self.phrases.len() != before {
            removed = true;
        }
        removed
    }

    fn prune_unigrams(&mut self) {
        let cur_tick = self.tick;
        let mut items: Vec<(String, (u32, u64))> = self.unigrams.drain().collect();
        items.sort_by(|a, b| {
            let ba = compute_dynamic_unigram_boost(a.1 .0, a.1 .1, cur_tick);
            let bb = compute_dynamic_unigram_boost(b.1 .0, b.1 .1, cur_tick);
            bb.cmp(&ba)
        });
        items.truncate(MAX_UNIGRAMS - 200);
        self.unigrams = items.into_iter().collect();
    }

    fn prune_phrases(&mut self) {
        let cur_tick = self.tick;
        let mut items: Vec<((String, String), (u32, u64))> = self.phrases.drain().collect();
        items.sort_by(|a, b| {
            let ba = compute_dynamic_unigram_boost(a.1 .0, a.1 .1, cur_tick);
            let bb = compute_dynamic_unigram_boost(b.1 .0, b.1 .1, cur_tick);
            bb.cmp(&ba)
        });
        items.truncate(MAX_PHRASES - 200);
        self.phrases = items.into_iter().collect();
    }

    fn prune_bigrams(&mut self) {
        let cur_tick = self.tick;
        let mut items: Vec<(String, HashMap<String, (u32, u64)>, i64)> = self
            .bigrams
            .drain()
            .map(|(k, v)| {
                let total: i64 = v
                    .values()
                    .map(|&(cnt, lt)| compute_dynamic_bigram_boost(cnt, lt, cur_tick))
                    .sum();
                (k, v, total)
            })
            .collect();
        items.sort_by(|a, b| b.2.cmp(&a.2));
        items.truncate(MAX_BIGRAM_PREVS - 150);
        self.bigrams = items.into_iter().map(|(k, v, _)| (k, v)).collect();
    }

    fn prune_trigrams(&mut self) {
        let cur_tick = self.tick;
        let mut items: Vec<((String, String), HashMap<String, (u32, u64)>, i64)> = self
            .trigrams
            .drain()
            .map(|(k, v)| {
                let total: i64 = v
                    .values()
                    .map(|&(cnt, lt)| compute_dynamic_trigram_boost(cnt, lt, cur_tick))
                    .sum();
                (k, v, total)
            })
            .collect();
        items.sort_by(|a, b| b.2.cmp(&a.2));
        items.truncate(MAX_TRIGRAM_KEYS - 80);
        self.trigrams = items.into_iter().map(|(k, v, _)| (k, v)).collect();
    }

    fn prune_app_unigrams(&mut self) {
        let mut items: Vec<(String, HashMap<String, (u32, u64)>, u64)> = self
            .app_unigrams
            .drain()
            .map(|(k, v)| {
                let latest = v.values().map(|&(_, lt)| lt).max().unwrap_or(0);
                (k, v, latest)
            })
            .collect();
        items.sort_by(|a, b| b.2.cmp(&a.2));
        items.truncate(MAX_APPS - 4);
        self.app_unigrams = items.into_iter().map(|(k, v, _)| (k, v)).collect();
    }
}

fn sanitize_field(s: &str) -> String {
    s.chars()
        .filter(|&c| c != '\t' && c != '\n' && c != '\r')
        .collect()
}

pub fn is_punctuation_only(s: &str) -> bool {
    s.chars().all(|c| {
        matches!(
            c,
            '，' | '。' | '？' | '！' | '：' | '；' | '、' | '～' | '—' | '…' | '“' | '”'
                | '‘' | '’' | '（' | '）' | '【' | '】' | '《' | '》' | '「' | '」' | ',' | '.'
                | '?' | '!' | ':' | ';' | '-' | '_' | '/' | '\\' | '~' | '@' | '#' | '$' | '%'
                | '^' | '&' | '*' | '(' | ')' | '[' | ']' | '{' | '}' | '+' | '=' | '<' | '>'
                | '"' | '\'' | ' '
        )
    })
}

/// Traditional static Chinese bigram continuations (zero AI/LLM).
pub fn static_bigrams_for(prev_word: &str) -> &'static [&'static str] {
    match prev_word {
        "你好" => &["啊", "吗", "呀", "请问"],
        "我们" => &["一起", "现在", "可以", "都", "去", "今天"],
        "你们" => &["好", "现在", "可以", "都", "怎么"],
        "他们" => &["都", "现在", "已经", "说", "在"],
        "今天" => &["天气", "晚上", "下午", "早上", "周末", "怎么样"],
        "天气" => &["真好", "不错", "怎么样", "预报", "很热", "很冷"],
        "明天" => &["早上", "下午", "晚上", "去", "见", "休息"],
        "昨天" => &["晚上", "下午", "去", "已经", "刚"],
        "现在" => &["可以", "开始", "已经", "就", "去", "怎么样"],
        "没有" => &["问题", "时间", "关系", "办法", "了", "人"],
        "可以" => &["的", "吗", "了", "直接", "试试", "先"],
        "什么" => &["时候", "意思", "情况", "问题", "东西", "方法"],
        "怎么" => &["样", "办", "了", "这么", "回事"],
        "为什么" => &["呢", "会", "不", "要", "这样"],
        "谢谢" => &["你", "大家", "啦", "老板"],
        "非常" => &["感谢", "好", "方便", "开心", "不错", "重要"],
        "特别" => &["好", "喜欢", "感谢", "方便", "重要"],
        "觉得" => &["怎么样", "不错", "挺好", "可以", "有问题"],
        "知道" => &["吗", "了", "怎么", "这个", "为什么"],
        "已经" => &["完成", "好了", "开始", "可以", "习惯"],
        "应该" => &["可以", "没问题", "不会", "先", "是"],
        "必须" => &["要", "先", "解决", "注意", "保证"],
        "如果" => &["可以", "没有", "需要", "有", "不"],
        "因为" => &["我", "现在", "这个", "时间", "工作"],
        "所以" => &["我", "现在", "就", "必须", "才"],
        "但是" => &["我", "现在", "还是", "没", "也"],
        "虽然" => &["但是", "有点", "还是", "这样"],
        "微信" => &["消息", "群", "支付", "朋友圈", "发你", "说"],
        "手机" => &["号", "充电", "没电", "屏幕", "输入法", "内存"],
        "电脑" => &["上", "屏幕", "内存", "硬盘", "虚拟机"],
        "不是" => &["吧", "啊", "吗", "我", "你", "说"],
        "等" => &["一下", "会", "你", "我", "着", "到"],
        "别" => &["急", "忘了", "说了", "闹", "怕", "客气"],
        "吃饭" => &["了没", "了吗", "去", "吧", "啊"],
        "睡觉" => &["了", "吧", "去", "前"],
        "回家" => &["了", "路上", "吃饭", "休息", "吧"],
        "上班" => &["了", "族", "路上", "去"],
        "下班" => &["了", "后", "回家", "去", "吧"],
        "真的" => &["假的", "吗", "很", "好", "不错"],
        "感觉" => &["不错", "还可以", "有点", "很", "不对"],
        "吃" => &["什么", "了没", "饭", "完了", "点"],
        "想" => &["什么", "去", "你", "吃", "睡", "一下"],
        "输入法" => &["不错", "好用", "真快", "设置", "切换"],
        "虚拟机" => &["里", "启动", "测试", "运行", "内存"],
        "工作" => &["顺利", "时间", "安排", "完成", "内容"],
        "学习" => &["一下", "方法", "经验", "内容"],
        "问题" => &["不大", "解决了", "在哪", "有点"],
        "时间" => &["不够", "到了", "安排", "有点"],
        "这个" => &["问题", "东西", "地方", "软件", "方案", "时候"],
        "那个" => &["东西", "地方", "时候", "人"],
        "大家" => &["好", "一起", "都", "辛苦了"],
        "不好" => &["意思", "说", "看", "办"],
        "对不" => &["起"],
        "没关" => &["系"],
        "不客" => &["气"],
        "很" => &["好", "多", "开心", "方便", "不错", "重要"],
        "太" => &["好了", "棒了", "厉害", "麻烦"],
        "我" => &["们", "觉得", "想", "要", "是", "在", "去", "先"],
        "你" => &["好", "们", "觉得", "要", "在", "看", "去", "说"],
        "他" => &["们", "说", "是", "在", "去"],
        "她" => &["们", "说", "是", "在", "去"],
        "在" => &["哪里", "这里", "家", "公司", "手机", "工作"],
        "是" => &["的", "不是", "什么", "吗", "啊"],
        "不" => &["是", "知道", "行", "会", "要", "客气", "错", "用"],
        "有" => &["没有", "点", "时间", "问题", "意思", "空"],
        "一" => &["起", "下", "定", "个", "点", "直", "样"],
        "真" => &["的", "不错", "好看", "厉害", "好"],
        "好" => &["的", "了", "玩", "吃", "看", "像"],
        "去" => &["哪里", "上班", "吃饭", "休息", "看看"],
        "看" => &["一下", "看", "到了", "起来", "不见"],
        "找" => &["一下", "到了", "不到", "人"],
        "写" => &["代码", "完了", "一下", "出来"],
        "发" => &["给我", "消息", "微信", "现"],
        "打" => &["开", "字", "电话", "算"],
        "帮" => &["我", "你", "忙", "一下"],
        "请" => &["问", "稍等", "看", "注意"],
        _ => &[],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_records_and_roundtrips_tsv() {
        let mut mem = UserMemory::new();
        mem.record_commit(None, "安卓");
        mem.record_commit(Some("安卓"), "虚拟机");
        mem.record_commit(Some("安卓"), "虚拟机");
        mem.record_commit(Some("安卓"), "手机");

        let bigrams = mem.user_bigrams_for("安卓");
        assert_eq!(bigrams.first().map(|(w, _)| w.as_str()), Some("虚拟机"));

        let tsv = mem.export_tsv();
        let mut loaded = UserMemory::new();
        loaded.import_tsv(&tsv);
        assert_eq!(loaded.user_bigrams_for("安卓"), bigrams);
        assert!(loaded.unigram_boost("安卓") > 0);
        assert!(loaded.unigram_boost("虚拟机") > 0);
    }

    #[test]
    fn memory_rich_commit_revert_trigram_app_and_legacy_tsv() {
        let mut mem = UserMemory::new();
        let s1 = mem
            .record_commit_rich(Some("去"), Some("公司"), "写", Some("com.work.notes"))
            .unwrap();
        assert_eq!(mem.user_trigrams_for("去", "公司")[0].0, "写");
        assert!(mem.app_unigram_entry("com.work.notes", "写").is_some());

        // Second commit + revert restores exact pre-commit state cleanly.
        let s2 = mem
            .record_commit_rich(Some("去"), Some("公司"), "误触", Some("com.work.notes"))
            .unwrap();
        assert!(mem.unigram_entry("误触").is_some());
        mem.revert_commit(&s2);
        assert!(mem.unigram_entry("误触").is_none());
        assert!(mem.bigram_entry("公司", "误触").is_none());
        assert!(mem.trigram_entry("去", "公司", "误触").is_none());
        assert!(mem.app_unigram_entry("com.work.notes", "误触").is_none());

        // Roundtrip v2 TSV and revert s1.
        let tsv = mem.export_tsv();
        let mut loaded = UserMemory::new();
        loaded.import_tsv(&tsv);
        assert_eq!(loaded.user_trigrams_for("去", "公司")[0].0, "写");
        assert!(loaded.app_unigram_entry("com.work.notes", "写").is_some());
        mem.revert_commit(&s1);
        assert!(mem.unigram_entry("写").is_none());

        // Legacy 4-column B line remains compatible.
        let mut legacy = UserMemory::new();
        legacy.import_tsv("T\t10\nB\t今天\t测试\t3\n");
        assert_eq!(legacy.bigram_entry("今天", "测试"), Some((3, 10)));

        // Decayed boosts strictly decrease with age.
        assert!(
            compute_dynamic_bigram_boost(2, 100, 100)
                > compute_dynamic_bigram_boost(2, 100, 400)
        );
        assert!(
            compute_dynamic_trigram_boost(2, 100, 100)
                > compute_dynamic_trigram_boost(2, 100, 1200)
        );
        assert!(
            compute_app_unigram_boost(2, 100, 100) > compute_app_unigram_boost(2, 100, 300)
        );
        assert!(is_cache_stopword("的"));
        assert!(!is_cache_stopword("量化"));
    }
}
