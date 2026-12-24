//! Offline pure-Rust English 26-key Swype CTC decoder (`MiniSwypeLNN` + `LexiconTrie`).

use std::sync::{OnceLock, RwLock};

use swype_infer::{
    ctc_lexicon_beam_search, ctc_prefix_beam_search, KeyLayout, LexiconTrie, RawPoint, SwypeModel,
};

struct SwypeEngine {
    model: SwypeModel,
    trie: LexiconTrie,
}

static GLOBAL_SWYPE: OnceLock<RwLock<Option<SwypeEngine>>> = OnceLock::new();
static GLOBAL_ZH_TRIE: OnceLock<RwLock<Option<LexiconTrie>>> = OnceLock::new();

fn global_slot() -> &'static RwLock<Option<SwypeEngine>> {
    GLOBAL_SWYPE.get_or_init(|| RwLock::new(None))
}

fn global_zh_trie_slot() -> &'static RwLock<Option<LexiconTrie>> {
    GLOBAL_ZH_TRIE.get_or_init(|| RwLock::new(None))
}

fn build_zh_trie(entries: &[(String, f32)]) -> LexiconTrie {
    let mut trie = LexiconTrie::new();
    for (word, lp) in entries {
        trie.insert(word, *lp);
    }
    trie
}

pub fn set_global_zh_lexicon(entries: &[(String, f32)]) {
    if entries.is_empty() {
        return;
    }
    let trie = build_zh_trie(entries);
    let mut guard = global_zh_trie_slot()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some(trie);
}

pub fn decode_global_zh_swype_pinyins(
    points: &[RawPoint],
    key_centers: Option<[[f32; 2]; 26]>,
    top_k: usize,
) -> Vec<(String, f32)> {
    if points.len() < 2 || top_k == 0 {
        return Vec::new();
    }
    let engine_guard = global_slot()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(engine) = engine_guard.as_ref() else {
        return Vec::new();
    };
    let zh_guard = global_zh_trie_slot()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(zh_trie) = zh_guard.as_ref() else {
        return Vec::new();
    };
    let k = top_k.clamp(1, 12);
    let layout = key_centers
        .map(KeyLayout::from_centers)
        .unwrap_or_else(KeyLayout::default_qwerty);
    let Ok(out) = engine.model.predict_raw(points, &layout) else {
        return Vec::new();
    };
    ctc_lexicon_beam_search(&out.logits, out.t, out.v, zh_trie, 24, 0.25, k, 0)
}

fn build_trie(lexicon_tsv: &str) -> LexiconTrie {
    let mut trie = LexiconTrie::from_tsv_str(lexicon_tsv, None);
    // Supplement with EN_WORDS so tech/dev vocabulary (rust, github, wifi, android, etc.)
    // is swipeable without overwriting FUTO corpus frequencies.
    for &(word, weight) in crate::en_dict::EN_WORDS {
        if word.len() >= 2 && word.bytes().all(|b| b.is_ascii_lowercase()) {
            let fallback_lp = if weight >= 22_000 { -10.5f32 } else { -11.5f32 };
            trie.insert(word, fallback_lp);
        }
    }
    trie
}

fn decode_with_engine(
    engine: &SwypeEngine,
    points: &[RawPoint],
    key_centers: Option<[[f32; 2]; 26]>,
    top_k: usize,
) -> Vec<String> {
    if points.len() < 2 || top_k == 0 {
        return Vec::new();
    }
    let k = top_k.clamp(1, 16);
    let layout = key_centers
        .map(KeyLayout::from_centers)
        .unwrap_or_else(KeyLayout::default_qwerty);
    let Ok(out) = engine.model.predict_raw(points, &layout) else {
        return Vec::new();
    };

    let mut results: Vec<String> =
        ctc_lexicon_beam_search(&out.logits, out.t, out.v, &engine.trie, 24, 0.25, k, 0)
            .into_iter()
            .map(|(w, _)| w)
            .collect();

    if results.is_empty() {
        for (w, _) in ctc_prefix_beam_search(&out.logits, out.t, out.v, 12, 0, k) {
            if !w.is_empty() && !results.contains(&w) {
                results.push(w);
            }
        }
        if results.is_empty() && !out.text.is_empty() {
            results.push(out.text);
        }
    } else if results.len() < k && out.text.len() >= 3 && !results.contains(&out.text) {
        results.push(out.text);
    }

    results
}

pub fn init_global_swype(
    cfg_bytes: &[u8],
    weights_bytes: Vec<u8>,
    lexicon_tsv: &str,
) -> Result<(), String> {
    let model = SwypeModel::from_bytes(cfg_bytes, weights_bytes)?;
    let trie = build_trie(lexicon_tsv);
    let mut guard = global_slot()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    *guard = Some(SwypeEngine { model, trie });
    Ok(())
}

pub fn decode_global_swype(
    points: &[RawPoint],
    key_centers: Option<[[f32; 2]; 26]>,
    top_k: usize,
) -> Vec<String> {
    if points.len() < 2 || top_k == 0 {
        return Vec::new();
    }
    let guard = global_slot()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(engine) = guard.as_ref() else {
        return Vec::new();
    };
    decode_with_engine(engine, points, key_centers, top_k)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn load_test_engine() -> SwypeEngine {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../android/app/src/main/assets/swype");
        let cfg = std::fs::read(dir.join("config.bin")).expect("missing swype config.bin");
        let weights =
            std::fs::read(dir.join("model.safetensors")).expect("missing swype model.safetensors");
        let lex =
            std::fs::read_to_string(dir.join("lexicon.tsv")).expect("missing swype lexicon.tsv");
        let model = SwypeModel::from_bytes(&cfg, weights).expect("failed to load swype model");
        let trie = build_trie(&lex);
        SwypeEngine { model, trie }
    }

    fn synth_swipe(word: &str, layout: &KeyLayout) -> Vec<RawPoint> {
        let chars: Vec<char> = word.chars().collect();
        let mut pts = Vec::new();
        let mut t = 0.0f32;
        for pair in chars.windows(2) {
            let a = layout.centers[(pair[0] as u8 - b'a') as usize];
            let b = layout.centers[(pair[1] as u8 - b'a') as usize];
            let steps = 8usize;
            let start = if pts.is_empty() { 0 } else { 1 };
            for s in start..=steps {
                let f = (s as f32) / (steps as f32);
                let (x, y) = if pair[0] == pair[1] {
                    // Simulate a tiny thumb wiggle on double letters so arc-length resampling
                    // preserves the repeated key visit (like real human swipes on "nn"/"ll"/"pp").
                    let ang = f * std::f32::consts::TAU;
                    (a[0] + 0.015 * ang.sin(), a[1] + 0.015 * (1.0 - ang.cos()))
                } else {
                    (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
                };
                pts.push(RawPoint {
                    x,
                    y,
                    t_ms: t + f * 50.0,
                });
            }
            t += 50.0;
        }
        pts
    }

    #[test]
    fn swype_decodes_common_words_from_synthetic_trajectories() {
        let engine = load_test_engine();
        let layout = KeyLayout::default_qwerty();

        for word in ["happy", "hello", "world"] {
            let pts = synth_swipe(word, &layout);
            let cands = decode_with_engine(&engine, &pts, None, 5);
            let pos = cands.iter().position(|c| c == word);
            assert!(
                matches!(pos, Some(0 | 1)),
                "Expected '{word}' in top-2, got pos {pos:?}, cands: {cands:?}"
            );
        }

        let the_pts = synth_swipe("the", &layout);
        let the_cands = decode_with_engine(&engine, &the_pts, None, 5);
        assert!(
            the_cands.iter().take(3).any(|c| c == "the"),
            "Expected 'the' in top-3, got: {the_cands:?}"
        );
    }

    #[test]
    fn swype_handles_degenerate_inputs_safely() {
        let engine = load_test_engine();
        assert!(decode_with_engine(&engine, &[], None, 5).is_empty());
        let one = [RawPoint {
            x: 0.5,
            y: 0.5,
            t_ms: 0.0,
        }];
        assert!(decode_with_engine(&engine, &one, None, 5).is_empty());
        assert!(decode_with_engine(&engine, &one, None, 0).is_empty());
    }

    #[test]
    fn zh_swype_decodes_pinyin_and_ranks_hanzi_from_ime_dict() {
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../android/app/src/main/assets");
        let dict_bytes =
            std::fs::read(base.join("dict/ime_dict.bin")).expect("missing ime_dict.bin");
        let dict = crate::dict::ImeDict::from_binary(&dict_bytes).expect("failed to load dict");
        let zh_entries = dict.export_pinyin_swype_lexicon();
        assert!(
            zh_entries.len() > 60_000,
            "expected >60k pinyin lexicon entries, got {}",
            zh_entries.len()
        );
        let zh_trie = build_zh_trie(&zh_entries);

        let swype_dir = base.join("swype");
        let cfg = std::fs::read(swype_dir.join("config.bin")).expect("missing config.bin");
        let weights =
            std::fs::read(swype_dir.join("model.safetensors")).expect("missing model.safetensors");
        let model = SwypeModel::from_bytes(&cfg, weights).expect("failed to load swype model");
        assert_eq!(
            model.w.n_params(),
            153_419,
            "expected bilingual q8 model (153,419 params)"
        );
        let layout = KeyLayout::default_qwerty();

        let cases = [
            ("jintian", "今天", false),
            ("meiyou", "没有", false),
            ("shenme", "什么", false),
            ("pengyou", "朋友", false),
            ("wenti", "问题", false),
            ("diannao", "电脑", false),
            ("woaini", "我爱你", false),
            ("xiexie", "谢谢", true),
            ("xihuan", "喜欢", true),
            ("xuexi", "学习", true),
            ("shurufa", "输入法", true),
        ];
        let mut top1_hits = 0usize;
        let mut report = Vec::new();
        let mut failures = Vec::new();
        for (py, expected, must_top3) in cases {
            let pts = synth_swipe(py, &layout);
            let out = model.predict_raw(&pts, &layout).expect("predict failed");
            let hyps = ctc_lexicon_beam_search(&out.logits, out.t, out.v, &zh_trie, 24, 0.25, 8, 0);
            let cands = dict.rank_zh_swype_hypotheses(&hyps, None, 12);
            let pos = cands.iter().position(|c| c == expected);
            report.push(format!(
                "{py}->{expected}: pos={pos:?} hyps={:?} top5={:?}",
                hyps.iter().take(4).collect::<Vec<_>>(),
                cands.iter().take(5).collect::<Vec<_>>()
            ));
            if pos == Some(0) {
                top1_hits += 1;
            }
            if !matches!(pos, Some(0..=4)) {
                failures.push(format!("{expected} ({py}) not in top-5: pos={pos:?}"));
            } else if must_top3 && !matches!(pos, Some(0..=2)) {
                failures.push(format!(
                    "{expected} ({py}) expected in top-3 (formerly EN-accented): pos={pos:?}"
                ));
            }
        }
        assert!(
            failures.is_empty() && top1_hits >= 8,
            "ZH Swype check failed (top1={top1_hits}/11): {failures:?}\n{}",
            report.join("\n")
        );
    }
}
