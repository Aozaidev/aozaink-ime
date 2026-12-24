//! Pure-Rust offline handwriting recognition backed by `olsingle_infer::MixSingle4Model`,
//! exact 10-channel DirectMap rasterization, and incremental stroke-level DP decoding for
//! zero-pause continuous overlap handwriting.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::f32::consts::PI;
use std::sync::{Mutex, OnceLock, RwLock};

use olsingle_infer::MixSingle4Model;
use serde::Serialize;

use crate::assoc::static_bigrams_for;
use crate::dict::ImeDict;

pub const DIRECTMAP_CHANNELS: usize = 10;
pub const DEFAULT_IMAGE_SIZE: usize = 64;

const MAX_CHAR_STROKES: usize = 16;
const BEAM_WIDTH: usize = 4;
const SPLIT_PENALTY: f32 = 0.55;
const ROLLING_COMMIT_MIN_TAIL_STROKES: usize = 4;

/// Trait reserved for offline handwriting recognition backends.
pub trait HandwritingBackend: Send + Sync {
    /// Recognizes a sequence of pen/finger strokes (`[(x, y), ...]`) and returns
    /// up to `top_k` `(text, confidence)` candidates.
    fn recognize_strokes(&self, strokes: &[Vec<(f32, f32)>], top_k: usize) -> Vec<(String, f32)>;
}

/// Spatial arc-length resampling matching `mixsingle4/features.py::_resample_stroke_spatial`.
fn resample_stroke_spatial(
    stroke: &[(f32, f32)],
    step: f32,
    min_pts: usize,
    max_pts: usize,
) -> Vec<(f32, f32)> {
    let n = stroke.len();
    if n <= 1 {
        return stroke.to_vec();
    }
    let mut arc = Vec::with_capacity(n);
    arc.push(0.0f32);
    let mut total = 0.0f32;
    for i in 0..n - 1 {
        let dx = stroke[i + 1].0 - stroke[i].0;
        let dy = stroke[i + 1].1 - stroke[i].1;
        total += dx.hypot(dy);
        arc.push(total);
    }
    if total < 1e-6 || step <= 1e-6 {
        return vec![stroke[0]];
    }
    let n_out = ((total / step).round() as usize + 1).clamp(min_pts, max_pts);
    let mut out = Vec::with_capacity(n_out);
    let denom = (n_out.saturating_sub(1)).max(1) as f32;
    let mut seg = 0usize;
    for k in 0..n_out {
        let t = if n_out <= 1 {
            0.0
        } else {
            total * (k as f32) / denom
        };
        while seg + 1 < n && arc[seg + 1] < t {
            seg += 1;
        }
        if seg + 1 >= n {
            out.push(stroke[n - 1]);
        } else {
            let dt = arc[seg + 1] - arc[seg];
            let frac = if dt > 1e-9 {
                ((t - arc[seg]) / dt).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let x = stroke[seg].0 + (stroke[seg + 1].0 - stroke[seg].0) * frac;
            let y = stroke[seg].1 + (stroke[seg + 1].1 - stroke[seg].1) * frac;
            out.push((x, y));
        }
    }
    out
}

fn auto_resample_dense(valid: Vec<Vec<(f32, f32)>>, ref_h: f32) -> Vec<Vec<(f32, f32)>> {
    let mut seg_sum = 0.0f32;
    let mut seg_cnt = 0usize;
    for st in &valid {
        if st.len() >= 2 {
            for i in 0..st.len() - 1 {
                seg_sum += (st[i + 1].0 - st[i].0).hypot(st[i + 1].1 - st[i].1);
                seg_cnt += 1;
            }
        }
    }
    if seg_cnt > 0 {
        let mean_step_h = (seg_sum / (seg_cnt as f32)) / ref_h.max(1e-3);
        if mean_step_h < 0.045 {
            let step = ref_h * 0.07;
            return valid
                .into_iter()
                .map(|st| resample_stroke_spatial(&st, step, 2, 96))
                .collect();
        }
    }
    valid
}

#[inline]
fn splat_bilinear(plane: &mut [f32], h: usize, w: usize, x: f32, y: f32, weight: f32) {
    let x_clamped = x.clamp(0.0, (w - 1) as f32);
    let y_clamped = y.clamp(0.0, (h - 1) as f32);
    let x0 = (x_clamped.floor() as usize).min(w - 1);
    let y0 = (y_clamped.floor() as usize).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = x_clamped - (x0 as f32);
    let wy = y_clamped - (y0 as f32);
    let omx = 1.0 - wx;
    let omy = 1.0 - wy;
    plane[y0 * w + x0] += weight * omx * omy;
    plane[y0 * w + x1] += weight * wx * omy;
    plane[y1 * w + x0] += weight * omx * wy;
    plane[y1 * w + x1] += weight * wx * wy;
}

/// Converts online character strokes into a `[10, img_size, img_size]` DirectMap tensor
/// (channels 0..7 = 8-direction orientation, channel 8 = ink density, channel 9 = endpoints),
/// matching `mixsingle4/features.py::extract_single_directmap_10ch`.
pub fn extract_single_directmap_10ch(strokes: &[Vec<(f32, f32)>], img_size: usize) -> Vec<f32> {
    let hw = img_size * img_size;
    let mut fmap = vec![0.0f32; DIRECTMAP_CHANNELS * hw];
    if img_size < 2 {
        return fmap;
    }

    let valid_raw: Vec<Vec<(f32, f32)>> = strokes
        .iter()
        .filter(|st| !st.is_empty())
        .cloned()
        .collect();
    if valid_raw.is_empty() {
        return fmap;
    }

    let mut xmin = f32::INFINITY;
    let mut ymin = f32::INFINITY;
    let mut xmax = f32::NEG_INFINITY;
    let mut ymax = f32::NEG_INFINITY;
    for st in &valid_raw {
        for &(x, y) in st {
            if x.is_finite() && y.is_finite() {
                if x < xmin {
                    xmin = x;
                }
                if y < ymin {
                    ymin = y;
                }
                if x > xmax {
                    xmax = x;
                }
                if y > ymax {
                    ymax = y;
                }
            }
        }
    }
    if !xmin.is_finite() {
        return fmap;
    }

    let span = (xmax - xmin).max(ymax - ymin).max(1.0);
    let cx = 0.5 * (xmin + xmax);
    let cy = 0.5 * (ymin + ymax);
    let resampled = auto_resample_dense(valid_raw, span);

    let max_coord = (img_size - 1) as f32;
    let base_scale = 0.70 * max_coord;
    let mid = 0.5 * max_coord;

    let px_strokes: Vec<Vec<(f32, f32)>> = resampled
        .into_iter()
        .filter(|st| !st.is_empty())
        .map(|st| {
            st.into_iter()
                .map(|(x, y)| {
                    let px = (((x - cx) / span) * base_scale + mid).clamp(0.0, max_coord);
                    let py = (((y - cy) / span) * base_scale + mid).clamp(0.0, max_coord);
                    (px, py)
                })
                .collect()
        })
        .collect();

    if px_strokes.is_empty() {
        return fmap;
    }

    // Channel 9: stroke start (weight 1.0) and stroke end (weight 0.65).
    for st in &px_strokes {
        let ep_plane = &mut fmap[9 * hw..10 * hw];
        splat_bilinear(ep_plane, img_size, img_size, st[0].0, st[0].1, 1.0);
        let last = st[st.len() - 1];
        splat_bilinear(ep_plane, img_size, img_size, last.0, last.1, 0.65);
    }

    // Channel 8 (ink density) + Channels 0..7 (8-direction orientation).
    for st in &px_strokes {
        for &(px, py) in st {
            splat_bilinear(&mut fmap[8 * hw..9 * hw], img_size, img_size, px, py, 0.55);
        }
        if st.len() < 2 {
            continue;
        }
        for i in 0..st.len() - 1 {
            let (xa, ya) = st[i];
            let (xb, yb) = st[i + 1];
            let dx = xb - xa;
            let dy = yb - ya;
            let slen = dx.hypot(dy);
            let n_sub = ((slen / 0.85).ceil() as usize).clamp(1, 96);
            let sub_len = slen / (n_sub as f32);
            let ink_w = (sub_len * 0.95).clamp(0.35, 1.35);

            let has_dir = slen > 1e-4;
            let (b0, b1, w0, w1) = if has_dir {
                let ang = dy.atan2(dx).rem_euclid(2.0 * PI);
                let bin_f = ang * (8.0 / (2.0 * PI));
                let floor_f = bin_f.floor();
                let b0 = (floor_f as usize) % 8;
                let b1 = (b0 + 1) % 8;
                let frac = bin_f - floor_f;
                let mag = (sub_len * 1.15).clamp(0.40, 1.45);
                (b0, b1, (1.0 - frac) * mag, frac * mag)
            } else {
                (0, 0, 0.0, 0.0)
            };

            for k in 0..n_sub {
                let t_mid = (k as f32 + 0.5) / (n_sub as f32);
                let mx = (xa + dx * t_mid).clamp(0.0, max_coord);
                let my = (ya + dy * t_mid).clamp(0.0, max_coord);
                splat_bilinear(&mut fmap[8 * hw..9 * hw], img_size, img_size, mx, my, ink_w);
                if has_dir {
                    splat_bilinear(
                        &mut fmap[b0 * hw..(b0 + 1) * hw],
                        img_size,
                        img_size,
                        mx,
                        my,
                        w0,
                    );
                    splat_bilinear(
                        &mut fmap[b1 * hw..(b1 + 1) * hw],
                        img_size,
                        img_size,
                        mx,
                        my,
                        w1,
                    );
                }
            }
        }
    }

    // Separable 3-tap binomial smoothing followed by tanh(1.6 * x).
    let mut tmp = fmap.clone();
    for c in 0..DIRECTMAP_CHANNELS {
        let off = c * hw;
        for y in 0..img_size {
            let row = off + y * img_size;
            for x in 1..img_size - 1 {
                tmp[row + x] =
                    0.5 * fmap[row + x] + 0.25 * (fmap[row + x - 1] + fmap[row + x + 1]);
            }
        }
        for y in 1..img_size - 1 {
            let row = off + y * img_size;
            let prev = off + (y - 1) * img_size;
            let next = off + (y + 1) * img_size;
            for x in 0..img_size {
                fmap[row + x] = 0.5 * tmp[row + x] + 0.25 * (tmp[prev + x] + tmp[next + x]);
            }
        }
    }
    for v in &mut fmap {
        *v = (*v * 1.6).tanh();
    }
    fmap
}

/// Pure-Rust single-character handwriting recognition engine backed by `MixSingle4Model`.
pub struct MixSingle4Backend {
    model: MixSingle4Model,
    vocab: Vec<String>,
}

impl MixSingle4Backend {
    pub fn from_bytes(
        cfg_bytes: &[u8],
        weights_bytes: Vec<u8>,
        vocab_json: &str,
    ) -> Result<Self, String> {
        let model = MixSingle4Model::from_bytes(cfg_bytes, weights_bytes)?;
        let vocab: Vec<String> =
            serde_json::from_str(vocab_json).map_err(|e| format!("parse vocab.json: {e}"))?;
        if vocab.len() < model.cfg.num_glyphs {
            return Err(format!(
                "vocab len {} < model num_glyphs {}",
                vocab.len(),
                model.cfg.num_glyphs
            ));
        }
        Ok(Self { model, vocab })
    }

    /// Returns up to `top_k` `(glyph, cosine, logit_margin_over_tail)` results.
    pub fn recognize_strokes_detailed(
        &self,
        strokes: &[Vec<(f32, f32)>],
        top_k: usize,
    ) -> Vec<(String, f32, f32)> {
        if top_k == 0 || strokes.iter().all(|s| s.is_empty()) {
            return Vec::new();
        }
        let img_size = self.model.cfg.image_size.max(DEFAULT_IMAGE_SIZE);
        let fmap = extract_single_directmap_10ch(strokes, img_size);
        let Ok((logits, cosine)) = self
            .model
            .forward_with_cosine(&fmap, img_size, img_size, "online")
        else {
            return Vec::new();
        };

        let n = logits.len().min(self.vocab.len());
        if n == 0 {
            return Vec::new();
        }
        let k = top_k.min(n);
        let mut indices: Vec<usize> = (0..n).collect();
        let cmp_desc = |&a: &usize, &b: &usize| -> Ordering {
            logits[b].total_cmp(&logits[a]).then_with(|| a.cmp(&b))
        };
        if k < n {
            indices.select_nth_unstable_by(k - 1, cmp_desc);
        }
        indices[..k].sort_by(cmp_desc);

        let tail_logit = logits[indices[k - 1]];
        indices[..k]
            .iter()
            .filter_map(|&id| {
                let text = self.vocab.get(id)?;
                if text.is_empty() {
                    None
                } else {
                    let margin = (logits[id] - tail_logit).max(0.0);
                    Some((text.clone(), cosine[id], margin))
                }
            })
            .collect()
    }
}

impl HandwritingBackend for MixSingle4Backend {
    fn recognize_strokes(&self, strokes: &[Vec<(f32, f32)>], top_k: usize) -> Vec<(String, f32)> {
        self.recognize_strokes_detailed(strokes, top_k)
            .into_iter()
            .map(|(text, cos, _)| (text, cos))
            .collect()
    }
}

static GLOBAL_HW: Mutex<Option<MixSingle4Backend>> = Mutex::new(None);
static HW_EMBEDDED_DICT: OnceLock<ImeDict> = OnceLock::new();
static HW_BIN_DICT: RwLock<Option<ImeDict>> = RwLock::new(None);

pub fn hw_static_dict() -> &'static ImeDict {
    HW_EMBEDDED_DICT.get_or_init(ImeDict::new_embedded)
}

pub fn set_hw_binary_dict(data: &[u8]) -> Result<(), String> {
    let dict = ImeDict::from_binary(data)?;
    let mut guard = HW_BIN_DICT.write().unwrap_or_else(|e| e.into_inner());
    *guard = Some(dict);
    Ok(())
}

fn with_hw_dict<R>(f: impl FnOnce(&ImeDict) -> R) -> R {
    let guard = HW_BIN_DICT.read().unwrap_or_else(|e| e.into_inner());
    if let Some(dict) = guard.as_ref() {
        f(dict)
    } else {
        drop(guard);
        f(hw_static_dict())
    }
}

pub fn unload_global_handwriting() {
    {
        let mut guard = GLOBAL_HW.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }
    hw_reset(true);
}

pub fn init_global_handwriting(
    cfg_bytes: &[u8],
    weights_bytes: Vec<u8>,
    vocab_json: &str,
) -> Result<(), String> {
    let backend = MixSingle4Backend::from_bytes(cfg_bytes, weights_bytes, vocab_json)?;
    let mut guard = GLOBAL_HW.lock().unwrap_or_else(|e| e.into_inner());
    *guard = Some(backend);
    Ok(())
}

pub fn is_global_handwriting_ready() -> bool {
    let guard = GLOBAL_HW.lock().unwrap_or_else(|e| e.into_inner());
    guard.is_some()
}

pub fn recognize_global_strokes(strokes: &[Vec<(f32, f32)>], top_k: usize) -> Vec<(String, f32)> {
    let guard = GLOBAL_HW.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_ref() {
        Some(backend) => backend.recognize_strokes(strokes, top_k),
        None => Vec::new(),
    }
}

pub fn recognize_global_strokes_detailed(
    strokes: &[Vec<(f32, f32)>],
    top_k: usize,
) -> Vec<(String, f32, f32)> {
    let guard = GLOBAL_HW.lock().unwrap_or_else(|e| e.into_inner());
    match guard.as_ref() {
        Some(backend) => backend.recognize_strokes_detailed(strokes, top_k),
        None => Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Incremental Beam-Pruned Stroke-Level DP Continuous Overlap Decoder
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TimedStroke {
    pub points: Vec<(f32, f32)>,
    pub start_ms: u64,
    pub end_ms: u64,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct HwDecodeState {
    pub best_text: String,
    pub candidates: Vec<String>,
    pub rolling_commit: Option<String>,
    pub committed_stroke_count: usize,
    pub active_stroke_count: usize,
}

#[derive(Clone)]
struct SpanEval {
    /// `(glyph, cosine, margin_over_tail)` sorted descending by confidence.
    top: Vec<(String, f32, f32)>,
}

#[derive(Clone)]
struct DpPath {
    /// `(end_stroke_exclusive, text_glyph)`
    segments: Vec<(usize, String)>,
    score: f32,
}

pub struct ContinuousOverlapDecoder {
    strokes: Vec<TimedStroke>,
    span_cache: HashMap<(usize, usize), SpanEval>,
    prev_committed_char: Option<String>,
    last_top_char_boundary: Option<(usize, String)>,
}

impl Default for ContinuousOverlapDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl ContinuousOverlapDecoder {
    pub fn new() -> Self {
        Self {
            strokes: Vec::new(),
            span_cache: HashMap::new(),
            prev_committed_char: None,
            last_top_char_boundary: None,
        }
    }

    pub fn push_stroke(&mut self, stroke: TimedStroke, dict: Option<&ImeDict>) -> HwDecodeState {
        if stroke.points.is_empty() {
            return self.recompute_internal(dict, false);
        }
        self.strokes.push(stroke);
        self.recompute_internal(dict, true)
    }

    pub fn undo_stroke(&mut self, dict: Option<&ImeDict>) -> HwDecodeState {
        if self.strokes.is_empty() {
            return self.empty_state(None, 0);
        }
        self.strokes.pop();
        let new_len = self.strokes.len();
        self.span_cache.retain(|&(_, end), _| end <= new_len);
        self.last_top_char_boundary = None;
        self.recompute_internal(dict, false)
    }

    pub fn reset(&mut self, clear_context: bool) {
        self.strokes.clear();
        self.span_cache.clear();
        self.last_top_char_boundary = None;
        if clear_context {
            self.prev_committed_char = None;
        }
    }

    fn empty_state(&self, rolling_commit: Option<String>, committed_cnt: usize) -> HwDecodeState {
        HwDecodeState {
            best_text: String::new(),
            candidates: Vec::new(),
            rolling_commit,
            committed_stroke_count: committed_cnt,
            active_stroke_count: self.strokes.len(),
        }
    }

    fn recompute_internal(
        &mut self,
        dict: Option<&ImeDict>,
        allow_rolling_commit: bool,
    ) -> HwDecodeState {
        if self.strokes.is_empty() {
            return self.empty_state(None, 0);
        }

        let mut beam_ends = self.run_dp(dict);
        let n = self.strokes.len();
        let Some(best) = beam_ends.get(n).and_then(|v| v.first()).cloned() else {
            return self.empty_state(None, 0);
        };

        // Check if the leading character of a >= 2-char sequence is stable enough for rolling commit.
        let mut rolling_commit: Option<String> = None;
        let mut committed_strokes = 0usize;
        if allow_rolling_commit && best.segments.len() >= 2 {
            let (boundary, ref first_ch) = best.segments[0];
            if n.saturating_sub(boundary) >= ROLLING_COMMIT_MIN_TAIL_STROKES {
                let candidate_key = (boundary, first_ch.clone());
                if self.last_top_char_boundary.as_ref() == Some(&candidate_key) {
                    rolling_commit = Some(first_ch.clone());
                    committed_strokes = boundary;
                    self.prev_committed_char = Some(first_ch.clone());
                    self.strokes.drain(..boundary);

                    let mut shifted = HashMap::new();
                    for ((s, e), val) in self.span_cache.drain() {
                        if s >= boundary {
                            shifted.insert((s - boundary, e - boundary), val);
                        }
                    }
                    self.span_cache = shifted;
                    self.last_top_char_boundary = None;
                    beam_ends = self.run_dp(dict);
                } else {
                    self.last_top_char_boundary = Some(candidate_key);
                }
            } else {
                self.last_top_char_boundary = None;
            }
        } else {
            self.last_top_char_boundary = None;
        }

        let cur_n = self.strokes.len();
        let Some(cur_beam) = beam_ends.get(cur_n) else {
            return self.empty_state(rolling_commit, committed_strokes);
        };
        let Some(cur_best) = cur_beam.first() else {
            return self.empty_state(rolling_commit, committed_strokes);
        };

        let best_text = join_segments(&cur_best.segments);
        let candidates = self.build_candidates(cur_beam, cur_n);

        HwDecodeState {
            best_text,
            candidates,
            rolling_commit,
            committed_stroke_count: committed_strokes,
            active_stroke_count: cur_n,
        }
    }

    fn run_dp(&mut self, dict: Option<&ImeDict>) -> Vec<Vec<DpPath>> {
        let n = self.strokes.len();
        let mut dp: Vec<Vec<DpPath>> = vec![Vec::new(); n + 1];
        dp[0].push(DpPath {
            segments: Vec::new(),
            score: 0.0,
        });

        for end in 1..=n {
            let min_start = end.saturating_sub(MAX_CHAR_STROKES);
            let mut starts: Vec<usize> = Vec::new();
            let mut seen_starts: HashSet<usize> = HashSet::new();

            // 1. Single new stroke char boundary (end - 1)
            if end - 1 >= min_start && !dp[end - 1].is_empty() && seen_starts.insert(end - 1) {
                starts.push(end - 1);
            }
            // 2. Full window from stroke 0 (if within max char strokes)
            if min_start == 0 && seen_starts.insert(0) {
                starts.push(0);
            }
            // 3. Top-3 best-scoring reachable DP boundaries inside window
            let mut middle: Vec<(usize, f32)> = (min_start..end)
                .filter(|i| !seen_starts.contains(i) && !dp[*i].is_empty())
                .map(|i| (i, dp[i][0].score))
                .collect();
            middle.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (i, _) in middle.into_iter().take(3) {
                if seen_starts.insert(i) {
                    starts.push(i);
                }
            }

            let mut next_paths: Vec<DpPath> = Vec::new();
            for start in starts {
                let eval = self.eval_span(start, end);
                if eval.top.is_empty() {
                    continue;
                }
                let span_len = (end - start) as f32;
                let boundary_bonus = if start > 0 {
                    let prev_end = &dp[start][0];
                    let prev_start = if prev_end.segments.len() >= 2 {
                        prev_end.segments[prev_end.segments.len() - 2].0
                    } else {
                        0
                    };
                    compute_boundary_bonus(&self.strokes, prev_start, start, end)
                } else {
                    0.0
                };

                let prev_beam = dp[start].clone();
                for (ch, cos, margin) in eval.top.iter().take(4) {
                    let freq_prior = if dict.and_then(|d| d.word_freq(ch)).is_some() {
                        0.02
                    } else {
                        0.0
                    };
                    let cjk_prior = if is_common_cjk(ch, dict) { 0.06 } else { -0.02 };
                    let visual_score = span_len
                        * (*cos + 0.01 * margin.clamp(0.0, 2.0) + cjk_prior + freq_prior);
                    for prev_path in &prev_beam {
                        let prev_ch = prev_path
                            .segments
                            .last()
                            .map(|(_, s)| s.as_str())
                            .or(self.prev_committed_char.as_deref());
                        let lm_bonus = prev_ch
                            .map(|p| bigram_bonus(p, ch, dict))
                            .unwrap_or(0.0);
                        let split_cost = if start > 0 { SPLIT_PENALTY } else { 0.0 };
                        let total =
                            prev_path.score + visual_score - split_cost + boundary_bonus + lm_bonus;

                        let mut segs = prev_path.segments.clone();
                        segs.push((end, ch.clone()));
                        next_paths.push(DpPath {
                            segments: segs,
                            score: total,
                        });
                    }
                }
            }

            next_paths.sort_by(|a, b| b.score.total_cmp(&a.score));
            let mut dedup: Vec<DpPath> = Vec::with_capacity(BEAM_WIDTH);
            let mut seen_text: HashSet<String> = HashSet::new();
            for p in next_paths {
                let key = join_segments(&p.segments);
                if seen_text.insert(key) {
                    dedup.push(p);
                    if dedup.len() >= BEAM_WIDTH {
                        break;
                    }
                }
            }
            dp[end] = dedup;
        }
        dp
    }

    fn eval_span(&mut self, start: usize, end: usize) -> SpanEval {
        if let Some(cached) = self.span_cache.get(&(start, end)) {
            return cached.clone();
        }
        let slice: Vec<Vec<(f32, f32)>> = self.strokes[start..end]
            .iter()
            .map(|st| st.points.clone())
            .collect();
        let top = recognize_global_strokes_detailed(&slice, 8);
        let eval = SpanEval { top };
        self.span_cache.insert((start, end), eval.clone());
        eval
    }

    fn build_candidates(&self, cur_beam: &[DpPath], cur_n: usize) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let Some(best) = cur_beam.first() else {
            return out;
        };

        if best.segments.len() == 1 {
            // Single character active: show best_text plus all top-8 span alternatives first.
            let best_text = join_segments(&best.segments);
            if seen.insert(best_text.clone()) {
                out.push(best_text);
            }
            if let Some(eval) = self.span_cache.get(&(0, cur_n)) {
                for (glyph, _, _) in &eval.top {
                    if seen.insert(glyph.clone()) {
                        out.push(glyph.clone());
                    }
                }
            }
            for p in cur_beam.iter().skip(1) {
                let txt = join_segments(&p.segments);
                if seen.insert(txt.clone()) {
                    out.push(txt);
                }
            }
        } else {
            // Multi-char overlap active: full sequence candidates + tail alternatives.
            for p in cur_beam {
                let txt = join_segments(&p.segments);
                if seen.insert(txt.clone()) {
                    out.push(txt);
                }
            }
            let tail_start = best.segments[best.segments.len() - 2].0;
            let prefix: String = best.segments[..best.segments.len() - 1]
                .iter()
                .map(|(_, s)| s.as_str())
                .collect();
            if let Some(eval) = self.span_cache.get(&(tail_start, cur_n)) {
                for (glyph, _, _) in &eval.top {
                    let cand = format!("{prefix}{glyph}");
                    if seen.insert(cand.clone()) {
                        out.push(cand);
                        if out.len() >= 12 {
                            break;
                        }
                    }
                }
            }
        }
        out.truncate(12);
        out
    }
}

fn join_segments(segments: &[(usize, String)]) -> String {
    segments.iter().map(|(_, s)| s.as_str()).collect()
}

fn is_common_cjk(glyph: &str, dict: Option<&ImeDict>) -> bool {
    if dict.and_then(|d| d.word_freq(glyph)).is_some() {
        return true;
    }
    glyph
        .chars()
        .next()
        .map(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        .unwrap_or(false)
}

fn bigram_bonus(prev: &str, next: &str, dict: Option<&ImeDict>) -> f32 {
    if let Some(d) = dict {
        let pair = format!("{prev}{next}");
        if d.word_freq(&pair).is_some() {
            return 0.40;
        }
    }
    if static_bigrams_for(prev).contains(&next) {
        return 0.36;
    }
    0.0
}

fn compute_boundary_bonus(
    strokes: &[TimedStroke],
    prev_start: usize,
    split: usize,
    end: usize,
) -> f32 {
    if split == 0 || split >= strokes.len() || prev_start >= split || split >= end {
        return 0.0;
    }
    let gap_ms = strokes[split]
        .start_ms
        .saturating_sub(strokes[split - 1].end_ms);
    let time_bonus = if gap_ms >= 220 {
        ((gap_ms - 220) as f32 / 500.0).clamp(0.0, 0.35)
    } else {
        0.0
    };

    // Only compute spatial overlap IoU when prior group has >= 2 strokes so a single thin
    // crossbar like '一' in '十'/'大' is not mistaken for a finished character box.
    let overlap_bonus = if split - prev_start >= 2 {
        let b1 = strokes_bbox(&strokes[prev_start..split], 10.0);
        let b2 = strokes_bbox(&strokes[split..end], 10.0);
        let iou = bbox_iou(b1, b2);
        if iou > 0.32 {
            ((iou - 0.32) * 0.45).clamp(0.0, 0.28)
        } else {
            0.0
        }
    } else {
        0.0
    };

    time_bonus + overlap_bonus
}

fn strokes_bbox(slice: &[TimedStroke], pad: f32) -> (f32, f32, f32, f32) {
    let mut xmin = f32::INFINITY;
    let mut ymin = f32::INFINITY;
    let mut xmax = f32::NEG_INFINITY;
    let mut ymax = f32::NEG_INFINITY;
    for st in slice {
        for &(x, y) in &st.points {
            if x < xmin {
                xmin = x;
            }
            if y < ymin {
                ymin = y;
            }
            if x > xmax {
                xmax = x;
            }
            if y > ymax {
                ymax = y;
            }
        }
    }
    if !xmin.is_finite() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    (xmin - pad, ymin - pad, xmax + pad, ymax + pad)
}

fn bbox_iou(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
    let ix0 = a.0.max(b.0);
    let iy0 = a.1.max(b.1);
    let ix1 = a.2.min(b.2);
    let iy1 = a.3.min(b.3);
    if ix1 <= ix0 || iy1 <= iy0 {
        return 0.0;
    }
    let inter = (ix1 - ix0) * (iy1 - iy0);
    let area_a = (a.2 - a.0).max(0.0) * (a.3 - a.1).max(0.0);
    let area_b = (b.2 - b.0).max(0.0) * (b.3 - b.1).max(0.0);
    let union = (area_a + area_b - inter).max(1.0);
    inter / union
}

static GLOBAL_HW_DECODER: Mutex<Option<ContinuousOverlapDecoder>> = Mutex::new(None);

fn with_decoder<R>(f: impl FnOnce(&mut ContinuousOverlapDecoder) -> R) -> R {
    let mut guard = GLOBAL_HW_DECODER.lock().unwrap_or_else(|e| e.into_inner());
    let dec = guard.get_or_insert_with(ContinuousOverlapDecoder::new);
    f(dec)
}

pub fn hw_push_stroke(stroke: TimedStroke) -> HwDecodeState {
    with_hw_dict(|dict| with_decoder(|dec| dec.push_stroke(stroke, Some(dict))))
}

pub fn hw_undo_stroke() -> HwDecodeState {
    with_hw_dict(|dict| with_decoder(|dec| dec.undo_stroke(Some(dict))))
}

pub fn hw_reset(clear_context: bool) {
    with_decoder(|dec| dec.reset(clear_context));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::Once;

    static INIT_ONCE: Once = Once::new();

    fn ensure_test_model() {
        INIT_ONCE.call_once(|| {
            let model_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../android/app/src/main/assets/mixsingle4");
            assert!(
                model_dir.join("model.safetensors").is_file(),
                "Expected model weights at {:?}",
                model_dir
            );
            let cfg = std::fs::read(model_dir.join("config.bin")).unwrap();
            let wt = std::fs::read(model_dir.join("model.safetensors")).unwrap();
            let vocab = std::fs::read_to_string(model_dir.join("vocab.json")).unwrap();
            init_global_handwriting(&cfg, wt, &vocab).unwrap();
        });
    }

    #[test]
    fn directmap_empty_and_single_stroke_shape() {
        let empty = extract_single_directmap_10ch(&[], 64);
        assert_eq!(empty.len(), 10 * 64 * 64);
        assert!(empty.iter().all(|&v| v == 0.0));

        let stroke = vec![vec![(10.0, 50.0), (110.0, 52.0)]];
        let fmap = extract_single_directmap_10ch(&stroke, 64);
        assert_eq!(fmap.len(), 10 * 64 * 64);
        assert!(fmap.iter().any(|&v| v > 0.1));
        assert!(fmap.iter().all(|&v| v.is_finite() && (-1.0..=1.0).contains(&v)));
    }

    #[test]
    fn mixsingle4_fp16_recognizes_basic_chinese_chars() {
        ensure_test_model();

        // Stroke 1: horizontal line -> "一"
        let yi_strokes = vec![vec![(20.0, 100.0), (180.0, 100.0)]];
        let yi_res = recognize_global_strokes(&yi_strokes, 5);
        assert!(
            yi_res.iter().take(3).any(|(ch, _)| ch == "一"),
            "Expected '一' in top-3 for horizontal stroke, got: {:?}",
            yi_res
        );

        // Stroke 1+2: cross -> "十"
        let shi_strokes = vec![
            vec![(20.0, 100.0), (180.0, 100.0)],
            vec![(100.0, 20.0), (100.0, 180.0)],
        ];
        let shi_res = recognize_global_strokes(&shi_strokes, 5);
        assert!(
            shi_res.iter().take(3).any(|(ch, _)| ch == "十"),
            "Expected '十' in top-3 for cross strokes, got: {:?}",
            shi_res
        );
    }

    #[test]
    fn dp_keeps_compound_char_shi_unified() {
        ensure_test_model();
        let dict = hw_static_dict();
        let mut dec = ContinuousOverlapDecoder::new();

        dec.push_stroke(
            TimedStroke {
                points: vec![(25.0, 82.0), (175.0, 82.0)],
                start_ms: 0,
                end_ms: 80,
            },
            Some(dict),
        );
        // 120ms later (normal inter-stroke gap) -> vertical stroke completes '十'
        let state = dec.push_stroke(
            TimedStroke {
                points: vec![(100.0, 20.0), (100.0, 190.0)],
                start_ms: 200,
                end_ms: 280,
            },
            Some(dict),
        );
        assert_eq!(
            state.best_text.chars().count(),
            1,
            "Compound character '十' must stay unified (not split into '一丨'), got: {:?}",
            state
        );
        assert!(
            state.candidates.iter().take(2).any(|c| c == "十"),
            "Expected '十' in top-2 unified candidates, got: {:?}",
            state
        );
    }

    #[test]
    fn dp_segments_zero_pause_overlapped_two_chars() {
        ensure_test_model();
        let dict = hw_static_dict();
        let mut dec = ContinuousOverlapDecoder::new();

        // Char 1: '大' (3 strokes centered in [20..180] x [20..180])
        let da_strokes = vec![
            TimedStroke {
                points: vec![(35.0, 72.0), (165.0, 72.0)],
                start_ms: 0,
                end_ms: 70,
            },
            TimedStroke {
                points: vec![(100.0, 25.0), (96.0, 95.0), (72.0, 138.0), (35.0, 175.0)],
                start_ms: 140,
                end_ms: 230,
            },
            TimedStroke {
                points: vec![(102.0, 88.0), (132.0, 134.0), (170.0, 174.0)],
                start_ms: 300,
                end_ms: 380,
            },
        ];
        let mut last = dec.empty_state(None, 0);
        for st in da_strokes {
            last = dec.push_stroke(st, Some(dict));
        }
        assert_eq!(last.best_text, "大", "Expected '大', got {:?}", last);

        // Char 2: '小' written directly overlapping [20..180] x [20..180] with only 120ms gap
        let xiao_strokes = vec![
            TimedStroke {
                points: vec![(100.0, 24.0), (100.0, 174.0), (80.0, 154.0)],
                start_ms: 500,
                end_ms: 600,
            },
            TimedStroke {
                points: vec![(60.0, 76.0), (42.0, 118.0), (26.0, 146.0)],
                start_ms: 680,
                end_ms: 760,
            },
            TimedStroke {
                points: vec![(138.0, 76.0), (156.0, 116.0), (174.0, 146.0)],
                start_ms: 830,
                end_ms: 910,
            },
        ];
        for st in xiao_strokes {
            last = dec.push_stroke(st, Some(dict));
        }
        assert_eq!(
            last.best_text, "大小",
            "Expected zero-pause overlapped '大'+'小' to segment as '大小', got {:?}",
            last
        );

        // Undo last stroke returns cleanly without panicking
        let undone = dec.undo_stroke(Some(dict));
        assert_eq!(undone.active_stroke_count, 5);
    }
}
