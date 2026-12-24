//! Compact 26-way lowercase English lexicon trie and lexicon-constrained CTC beam search.

use std::collections::HashMap;
use std::fs;

use crate::ops::log_softmax_rows;
use crate::seq_ops::{log_add, NEG_INF};

#[derive(Debug, Clone)]
pub struct TrieNode {
    pub children: [i32; 26],
    pub word_id: i32,
    pub word_log_prob: f32,
}

impl Default for TrieNode {
    fn default() -> Self {
        Self {
            children: [-1; 26],
            word_id: -1,
            word_log_prob: NEG_INF,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LexiconTrie {
    pub nodes: Vec<TrieNode>,
    pub words: Vec<String>,
    pub word_log_probs: Vec<f32>,
}

impl Default for LexiconTrie {
    fn default() -> Self {
        Self::new()
    }
}

impl LexiconTrie {
    pub fn new() -> Self {
        Self {
            nodes: vec![TrieNode::default()],
            words: Vec::new(),
            word_log_probs: Vec::new(),
        }
    }

    pub fn insert(&mut self, word: &str, log_prob: f32) {
        let w = word.trim().to_ascii_lowercase();
        if w.is_empty() || !w.bytes().all(|b| b.is_ascii_lowercase()) {
            return;
        }
        let mut cur = 0usize;
        for b in w.bytes() {
            let idx = (b - b'a') as usize;
            let nxt = self.nodes[cur].children[idx];
            if nxt < 0 {
                let nid = self.nodes.len() as i32;
                self.nodes[cur].children[idx] = nid;
                self.nodes.push(TrieNode::default());
                cur = nid as usize;
            } else {
                cur = nxt as usize;
            }
        }
        let node = &mut self.nodes[cur];
        if node.word_id < 0 {
            let wid = self.words.len() as i32;
            node.word_id = wid;
            node.word_log_prob = log_prob;
            self.words.push(w);
            self.word_log_probs.push(log_prob);
        } else if log_prob > node.word_log_prob {
            let wid = node.word_id as usize;
            node.word_log_prob = log_prob;
            self.word_log_probs[wid] = log_prob;
        }
    }

    pub fn from_tsv_str(text: &str, max_words: Option<usize>) -> Self {
        let mut entries: Vec<(String, f64)> = Vec::new();
        let mut total = 0.0f64;
        for line in text.lines() {
            let mut it = line.split('\t');
            let (Some(raw_w), Some(raw_c)) = (it.next(), it.next()) else {
                continue;
            };
            let w = raw_w.trim().to_ascii_lowercase();
            if w.is_empty() || !w.bytes().all(|b| b.is_ascii_lowercase()) {
                continue;
            }
            let Ok(cnt) = raw_c.trim().parse::<f64>() else {
                continue;
            };
            if cnt <= 0.0 || !cnt.is_finite() {
                continue;
            }
            entries.push((w, cnt));
            total += cnt;
            if let Some(lim) = max_words {
                if entries.len() >= lim {
                    break;
                }
            }
        }
        let denom = total.max(1.0);
        let mut trie = Self::new();
        for (w, cnt) in entries {
            trie.insert(&w, (cnt / denom).ln() as f32);
        }
        trie
    }

    pub fn load_tsv(path: &str, max_words: Option<usize>) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("read lexicon {path}: {e}"))?;
        Ok(Self::from_tsv_str(&text, max_words))
    }

    pub fn len(&self) -> usize {
        self.words.len()
    }

    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
}

/// Lexicon-trie-constrained CTC beam search returning top-K `(word, score)`.
pub fn ctc_lexicon_beam_search(
    logits_t_v: &[f32],
    t: usize,
    v: usize,
    trie: &LexiconTrie,
    beam_width: usize,
    lm_weight: f32,
    topk: usize,
    blank: usize,
) -> Vec<(String, f32)> {
    if trie.is_empty() || v < 27 {
        return Vec::new();
    }
    let log_p = log_softmax_rows(logits_t_v, t, v);
    let nodes = &trie.nodes;

    // Key: (node_idx, last_char_0_to_25_or_neg1) -> (pb, pnb)
    let mut beams: HashMap<(usize, i8), (f32, f32)> = HashMap::new();
    beams.insert((0, -1), (0.0, NEG_INF));

    for ti in 0..t {
        let row = &log_p[ti * v..(ti + 1) * v];
        let lb = row[blank];
        let mut next_beams: HashMap<(usize, i8), (f32, f32)> = HashMap::new();

        for (&(node_idx, last_c), &(pb, pnb)) in &beams {
            let p_tot = log_add(pb, pnb);

            let e_blank = next_beams.entry((node_idx, last_c)).or_insert((NEG_INF, NEG_INF));
            e_blank.0 = log_add(e_blank.0, p_tot + lb);

            if last_c >= 0 {
                let lc = row[(last_c as usize) + 1];
                let e_rep = next_beams.entry((node_idx, last_c)).or_insert((NEG_INF, NEG_INF));
                e_rep.1 = log_add(e_rep.1, pnb + lc);
            }

            let children = &nodes[node_idx].children;
            for c_idx in 0..26 {
                let nxt = children[c_idx];
                if nxt < 0 {
                    continue;
                }
                let lc = row[c_idx + 1];
                let add_p = if c_idx as i8 == last_c {
                    pb + lc
                } else {
                    p_tot + lc
                };
                let e_nxt = next_beams
                    .entry((nxt as usize, c_idx as i8))
                    .or_insert((NEG_INF, NEG_INF));
                e_nxt.1 = log_add(e_nxt.1, add_p);
            }
        }

        let mut scored: Vec<((usize, i8), (f32, f32), f32)> = next_beams
            .into_iter()
            .map(|(k, val)| {
                let s = log_add(val.0, val.1);
                (k, val, s)
            })
            .collect();
        scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(beam_width.max(1));
        beams = scored.into_iter().map(|(k, val, _)| (k, val)).collect();
    }

    let mut word_scores: HashMap<usize, f32> = HashMap::new();
    for ((node_idx, _), (pb, pnb)) in beams {
        let node = &nodes[node_idx];
        if node.word_id < 0 {
            continue;
        }
        let wid = node.word_id as usize;
        let s = log_add(pb, pnb);
        let e = word_scores.entry(wid).or_insert(NEG_INF);
        *e = log_add(*e, s);
    }

    let mut results: Vec<(String, f32)> = word_scores
        .into_iter()
        .map(|(wid, ctc_s)| (trie.words[wid].clone(), ctc_s + lm_weight * trie.word_log_probs[wid]))
        .collect();
    results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    results.truncate(topk.max(1));
    results
}
