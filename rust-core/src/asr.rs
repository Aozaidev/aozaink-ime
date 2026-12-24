//! Lazy-loaded pure-Rust offline Chinese+English ASR wrapper (`rustasr-infer`)
//! with DC removal, peak normalization, noise-floor-adaptive VAD, pure acoustic
//! CTC Prefix Beam Search, and length-neutral `ime_dict.bin` top-K reranking.

use std::sync::{Mutex, OnceLock};

use rustasr_infer::{ctc_greedy_decode, ctc_prefix_beam_search, RustASRModel};

use crate::dict::ImeDict;

const SAMPLE_RATE: usize = 16_000;
const MIN_SAMPLES: usize = 1_600; // 0.10s
const MIN_PEAK: f32 = 0.0005; // -66 dBFS after DC removal (muted/dead mic only)
const TARGET_PEAK: f32 = 0.50;
const MAX_GAIN: f32 = 40.0; // +32 dB cap
const MIN_TRIMMED_SAMPLES: usize = 4_800; // 0.30s
const MIN_FRAMES: usize = 8;

const BEAM_WIDTH: usize = 8;
const BEAM_TOPK: usize = 8;
const PRUNE_TOPK: usize = 10;
const RERANK_ACOUSTIC_WINDOW: f32 = 2.2;
const RERANK_LM_WEIGHT: f32 = 0.35;

static GLOBAL_ASR: OnceLock<Mutex<Option<RustASRModel>>> = OnceLock::new();

fn global_slot() -> &'static Mutex<Option<RustASRModel>> {
    GLOBAL_ASR.get_or_init(|| Mutex::new(None))
}

pub fn init_global_asr(
    cfg_bytes: &[u8],
    st_bytes: Vec<u8>,
    vocab_json: &str,
) -> Result<usize, String> {
    let model = RustASRModel::from_bytes(cfg_bytes, st_bytes, Some(vocab_json))?;
    let vocab_size = model.cfg.vocab_size;
    let mut guard = global_slot().lock().unwrap_or_else(|p| p.into_inner());
    *guard = Some(model);
    Ok(vocab_size)
}

pub fn unload_global_asr() {
    let mut guard = global_slot().lock().unwrap_or_else(|p| p.into_inner());
    *guard = None;
}

pub fn is_global_asr_loaded() -> bool {
    let guard = global_slot().lock().unwrap_or_else(|p| p.into_inner());
    guard.is_some()
}

/// Noise-floor-adaptive gentle VAD: trims only clear outer silence with generous padding.
fn adaptive_trim_silence(pcm: &[f32]) -> Vec<f32> {
    if pcm.len() <= SAMPLE_RATE {
        return pcm.to_vec();
    }
    let frame_len = SAMPLE_RATE * 20 / 1000; // 20ms = 320 samples
    let n_frames = pcm.len() / frame_len;
    if n_frames < 10 {
        return pcm.to_vec();
    }

    let mut rms = Vec::with_capacity(n_frames);
    for i in 0..n_frames {
        let seg = &pcm[i * frame_len..(i + 1) * frame_len];
        let sq: f64 = seg.iter().map(|&v| (v as f64) * (v as f64)).sum();
        rms.push((sq / frame_len as f64).sqrt() as f32);
    }

    let mut sorted = rms.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let noise_floor = sorted[n_frames * 15 / 100];
    let max_rms = sorted[n_frames - 1];

    // Only trim if there is clear speech-vs-silence contrast.
    if max_rms <= noise_floor * 2.5 {
        return pcm.to_vec();
    }

    let thresh = noise_floor + (max_rms - noise_floor) * 0.04;
    let Some(first) = rms.iter().position(|&r| r >= thresh) else {
        return pcm.to_vec();
    };
    let Some(last) = rms.iter().rposition(|&r| r >= thresh) else {
        return pcm.to_vec();
    };

    let pad_frames = 13usize; // 260ms padding on both sides
    let start_f = first.saturating_sub(pad_frames);
    let end_f = (last + 1 + pad_frames).min(n_frames);
    let start_s = start_f * frame_len;
    let end_s = (end_f * frame_len).min(pcm.len());
    if end_s.saturating_sub(start_s) < MIN_TRIMMED_SAMPLES {
        pcm.to_vec()
    } else {
        pcm[start_s..end_s].to_vec()
    }
}

/// Remove DC offset, reject only dead/muted mic, normalize quiet speech into training range,
/// and apply gentle noise-floor-adaptive outer silence trimming.
pub(crate) fn preprocess_pcm(pcm: &[f32]) -> Option<Vec<f32>> {
    if pcm.len() < MIN_SAMPLES {
        return None;
    }
    let sum: f64 = pcm.iter().map(|&v| v as f64).sum();
    let mean = (sum / pcm.len() as f64) as f32;

    let mut centered = Vec::with_capacity(pcm.len());
    let mut peak = 0.0f32;
    for &v in pcm {
        let c = v - mean;
        let a = c.abs();
        if a > peak {
            peak = a;
        }
        centered.push(c);
    }
    if !peak.is_finite() || peak < MIN_PEAK {
        return None;
    }

    let gain = (TARGET_PEAK / peak).min(MAX_GAIN);
    for v in &mut centered {
        *v = (*v * gain).clamp(-1.0, 1.0);
    }

    Some(adaptive_trim_silence(&centered))
}

/// Stage 1 (lock-safe: does NOT hold `ImeEngine` mutex):
/// DC removal -> peak normalize -> gentle adaptive VAD -> Fbank -> neural forward pass.
pub fn forward_global_asr_pcm(pcm: &[f32]) -> Result<Option<(Vec<f32>, usize, usize)>, String> {
    let Some(processed) = preprocess_pcm(pcm) else {
        return Ok(None);
    };
    let guard = global_slot().lock().unwrap_or_else(|p| p.into_inner());
    let Some(model) = guard.as_ref() else {
        return Err("ASR model not loaded".into());
    };
    let (feats, t_in) = model.fbank.compute(&processed);
    if t_in < MIN_FRAMES {
        return Ok(None);
    }
    let (logits, t_out) = model.forward_features(&feats, t_in)?;
    if t_out == 0 {
        return Ok(None);
    }
    Ok(Some((logits, t_out, model.cfg.vocab_size)))
}

/// Stage 2: pure acoustic CTC Prefix Beam Search (zero LM insertion bias)
/// followed by length-neutral `ImeDict` top-K homophone reranking.
pub fn decode_global_asr_logits(
    logits: &[f32],
    t_out: usize,
    vocab_size: usize,
    dict: Option<&ImeDict>,
) -> String {
    let guard = global_slot().lock().unwrap_or_else(|p| p.into_inner());
    let Some(model) = guard.as_ref() else {
        return String::new();
    };
    let Some(vocab) = model.vocab.as_ref() else {
        return String::new();
    };

    if let Some(d) = dict {
        let res = ctc_prefix_beam_search(
            logits,
            t_out,
            vocab_size,
            BEAM_WIDTH,
            0,
            BEAM_TOPK,
            PRUNE_TOPK,
            None,
            0.0,
        );
        let hyps: Vec<(String, f32)> = res
            .into_iter()
            .map(|(ids, sc)| (vocab.decode(&ids).trim().to_string(), sc))
            .filter(|(t, _)| !t.is_empty())
            .collect();
        if hyps.is_empty() {
            String::new()
        } else if hyps.len() == 1 {
            hyps[0].0.clone()
        } else {
            rerank_hypotheses(&hyps, d)
        }
    } else {
        let ids = ctc_greedy_decode(logits, t_out, vocab_size, 0);
        vocab.decode(&ids).trim().to_string()
    }
}

#[inline]
fn is_cjk(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}')
}

#[inline]
fn normalize_word_score(score: u32, is_log_prob_scale: bool) -> f32 {
    if is_log_prob_scale {
        (((score as f32 / 10_000.0) - 4.0).clamp(0.0, 6.0)) / 6.0
    } else {
        (((score as f32 + 1.0).ln()) / 12.0).clamp(0.0, 1.0)
    }
}

#[inline]
fn normalize_bigram_score(log10_p: f64) -> f32 {
    (((log10_p as f32 + 6.0) / 5.5).clamp(0.0, 1.0)) * 1.5
}

/// Returns `(transition_sum, transition_count)` for Chinese word/Bigram coherence
/// so `rerank_hypotheses` can compare same-length ties by raw sum (sentence-length invariant)
/// and differing-length hypotheses by mean (zero insertion bias).
fn score_chinese_coherence(text: &str, dict: &ImeDict) -> (f32, usize) {
    let chars: Vec<char> = text.chars().filter(|&c| is_cjk(c)).collect();
    if chars.len() < 2 {
        return (0.0, 0);
    }
    let log_scale = dict.is_log_prob_scale();
    let mut sum = 0.0f32;
    let mut word_buf = String::with_capacity(16);
    let mut p2 = String::with_capacity(8);
    let mut cur2 = String::with_capacity(8);
    let mut pp2 = String::with_capacity(8);
    let mut next_utf8 = [0u8; 4];
    let mut p1_utf8 = [0u8; 4];
    let mut pp1_utf8 = [0u8; 4];

    for i in 1..chars.len() {
        let cur_ch = chars[i];
        let mut word_bonus = 0.0f32;
        for word_len in 2..=4 {
            if i + 1 < word_len {
                break;
            }
            let start = i + 1 - word_len;
            word_buf.clear();
            for &c in &chars[start..=i] {
                word_buf.push(c);
            }
            if let Some(sc) = dict.word_score_for_lm(&word_buf) {
                let weight = match word_len {
                    2 => 1.0,
                    3 => 1.25,
                    _ => 1.45,
                };
                let b = (normalize_word_score(sc, log_scale) * weight).min(1.5);
                if b > word_bonus {
                    word_bonus = b;
                }
            }
        }

        let mut bigram_bonus = 0.0f32;
        let cur_s = cur_ch.encode_utf8(&mut next_utf8);
        let prev1_s = chars[i - 1].encode_utf8(&mut p1_utf8);
        if let Some(lp) = dict.bigram_log10_by_words(prev1_s, cur_s) {
            bigram_bonus = bigram_bonus.max(normalize_bigram_score(lp));
        }

        if i >= 2 {
            p2.clear();
            p2.push(chars[i - 2]);
            p2.push(chars[i - 1]);
            if let Some(lp) = dict.bigram_log10_by_words(&p2, cur_s) {
                bigram_bonus = bigram_bonus.max(normalize_bigram_score(lp));
            }

            cur2.clear();
            cur2.push(chars[i - 1]);
            cur2.push(cur_ch);
            if dict.word_score_for_lm(&cur2).is_some() {
                let pp1_s = chars[i - 2].encode_utf8(&mut pp1_utf8);
                if let Some(lp) = dict.bigram_log10_by_words(pp1_s, &cur2) {
                    bigram_bonus = bigram_bonus.max(normalize_bigram_score(lp));
                }
                if i >= 3 {
                    pp2.clear();
                    pp2.push(chars[i - 3]);
                    pp2.push(chars[i - 2]);
                    if let Some(lp) = dict.bigram_log10_by_words(&pp2, &cur2) {
                        bigram_bonus = bigram_bonus.max(normalize_bigram_score(lp));
                    }
                }
            }
        }

        sum += (word_bonus + bigram_bonus).min(2.8);
    }

    (sum, chars.len() - 1)
}

/// Rescores pure-acoustic top-K hypotheses within `RERANK_ACOUSTIC_WINDOW` of top-1:
/// - Same CJK transition count: compares clamped `(sum - base_sum)` so single-word homophone
///   corrections never decay on longer sentences.
/// - Different transition count: compares clamped `(avg - base_avg)` so longer strings never
///   gain spurious insertion advantage.
pub(crate) fn rerank_hypotheses(hyps: &[(String, f32)], dict: &ImeDict) -> String {
    let Some(first) = hyps.first() else {
        return String::new();
    };
    let best_ac = first.1;
    let (base_sum, base_n) = score_chinese_coherence(&first.0, dict);
    let base_avg = if base_n > 0 {
        base_sum / (base_n as f32)
    } else {
        0.0
    };

    let mut best_text = first.0.as_str();
    let mut best_total = f32::NEG_INFINITY;

    for (text, ac) in hyps {
        if *ac < best_ac - RERANK_ACOUSTIC_WINDOW {
            continue;
        }
        let (sum, n) = score_chinese_coherence(text, dict);
        let avg = if n > 0 { sum / (n as f32) } else { 0.0 };
        let lm_delta = if n == base_n {
            (sum - base_sum).clamp(-2.5, 2.5)
        } else {
            (avg - base_avg).clamp(-1.0, 1.0)
        };
        let total = *ac + RERANK_LM_WEIGHT * lm_delta;
        if total > best_total {
            best_total = total;
            best_text = text.as_str();
        }
    }
    best_text.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    fn assets_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("android")
            .join("app")
            .join("src")
            .join("main")
            .join("assets")
    }

    #[test]
    fn asr_loads_small_q4mix_asset_and_handles_silence() {
        let dir = assets_dir().join("asr");
        let vocab = fs::read_to_string(dir.join("vocab.json")).expect("read asr vocab.json");

        // Verify both bundled tiers load cleanly (base default + small_spd lightweight).
        let base_cfg = fs::read(dir.join("base").join("config.bin")).expect("read base config.bin");
        let base_weights = fs::read(dir.join("base").join("model.safetensors"))
            .expect("read base model.safetensors");
        let vocab_size =
            init_global_asr(&base_cfg, base_weights, &vocab).expect("init base asr failed");
        assert!(vocab_size > 4000, "unexpected vocab_size: {vocab_size}");
        assert!(is_global_asr_loaded());

        let small_cfg =
            fs::read(dir.join("small_spd").join("config.bin")).expect("read small_spd config.bin");
        let small_weights = fs::read(dir.join("small_spd").join("model.safetensors"))
            .expect("read small_spd model.safetensors");
        let small_vocab =
            init_global_asr(&small_cfg, small_weights, &vocab).expect("init small_spd asr failed");
        assert_eq!(small_vocab, vocab_size);
        assert!(is_global_asr_loaded());

        // 0.5s silence returns empty cleanly without panic.
        let silence = vec![0.0f32; SAMPLE_RATE / 2];
        let res = forward_global_asr_pcm(&silence).expect("forward silence");
        assert!(res.is_none(), "expected None for silence");

        // 0.8s 440Hz sine wave runs end-to-end with finite logits.
        let n = (SAMPLE_RATE as f32 * 0.8) as usize;
        let sine: Vec<f32> = (0..n)
            .map(|i| 0.05 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / SAMPLE_RATE as f32).sin())
            .collect();
        let fwd = forward_global_asr_pcm(&sine).expect("forward sine");
        if let Some((logits, t_out, v)) = fwd {
            assert_eq!(v, vocab_size);
            assert!(t_out > 0);
            assert!(logits.iter().all(|x| x.is_finite()));
            let _ = decode_global_asr_logits(&logits, t_out, v, None);
        }

        unload_global_asr();
        assert!(!is_global_asr_loaded());
    }

    #[test]
    fn asr_preprocess_normalizes_quiet_speech_and_preserves_signal() {
        // Muted / dead mic returns None.
        let muted = vec![0.0001f32; SAMPLE_RATE];
        assert!(preprocess_pcm(&muted).is_none());

        // Quiet 2.0s signal (peak 0.0025, DC offset +0.005) flanked by silence.
        let total = SAMPLE_RATE * 2;
        let mut pcm = vec![0.005f32; total];
        let start = SAMPLE_RATE / 2;
        let end = SAMPLE_RATE * 3 / 2;
        for (idx, slot) in pcm[start..end].iter_mut().enumerate() {
            let phase = 2.0 * std::f32::consts::PI * 300.0 * (idx as f32) / (SAMPLE_RATE as f32);
            *slot = 0.005 + 0.0025 * phase.sin();
        }

        let processed = preprocess_pcm(&pcm).expect("quiet speech should NOT be dropped");
        let mean = processed.iter().copied().sum::<f32>() / (processed.len() as f32);
        let peak = processed.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(mean.abs() < 0.01, "DC offset not removed: mean={mean}");
        assert!(
            peak >= 0.08 && peak <= 0.12,
            "expected peak boosted by 40x cap (~0.10), got {peak}"
        );
        assert!(
            processed.len() >= SAMPLE_RATE,
            "active 1.0s speech should be preserved, got {} samples",
            processed.len()
        );
    }

    #[test]
    fn asr_dict_lm_scorer_prefers_wuxu_over_wuxi() {
        let dict_bytes = fs::read(assets_dir().join("dict").join("ime_dict.bin"))
            .expect("read ime_dict.bin");
        let dict = ImeDict::from_binary(&dict_bytes).expect("parse ime_dict.bin");

        // 1. Close acoustic tie: modern spoken LM flips homophone 迟饭 -> 吃饭.
        let (sum_good, n_good) = score_chinese_coherence("你今天去吃饭了吗", &dict);
        let (sum_bad, n_bad) = score_chinese_coherence("你今天去迟饭了吗", &dict);
        assert_eq!(n_good, n_bad);
        let tie = vec![
            ("你今天去迟饭了吗".to_string(), -10.0),
            ("你今天去吃饭了吗".to_string(), -10.1),
        ];
        assert_eq!(
            rerank_hypotheses(&tie, &dict),
            "你今天去吃饭了吗",
            "sum good={sum_good:.4}, bad={sum_bad:.4}, diff={:.4}, weighted={:.4}",
            sum_good - sum_bad,
            (sum_good - sum_bad) * RERANK_LM_WEIGHT
        );

        // 2. Confident acoustic winner (gap > 2.2): LM never overrides.
        let clear = vec![
            ("你今天去迟饭了吗".to_string(), -10.0),
            ("你今天去吃饭了吗".to_string(), -12.8),
        ];
        assert_eq!(rerank_hypotheses(&clear, &dict), "你今天去迟饭了吗");

        // 3. Spurious longer insertion at worse acoustic score cannot beat clean shorter hypothesis.
        let insertion = vec![
            ("你今天去吃饭了吗".to_string(), -10.0),
            ("你今天去吃饭了吗吗的".to_string(), -10.4),
        ];
        assert_eq!(rerank_hypotheses(&insertion, &dict), "你今天去吃饭了吗");
    }
}
