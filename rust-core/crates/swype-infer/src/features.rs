//! Normalized [0, 1] x [0, 1] QWERTY geometry and 38-dim trajectory feature extractor.
//!
//! Matches `swype/keyboard.py` and `swype/features.py` bit-for-bit in f32 arithmetic.

pub const IN_DIM: usize = 38;
pub const DEFAULT_RESAMPLE_LEN: usize = 64;
const SYNTH_DURATION_MS: f32 = 500.0;

#[derive(Debug, Clone, Copy)]
pub struct RawPoint {
    pub x: f32,
    pub y: f32,
    pub t_ms: f32,
}

/// 26 key centers for `'a'..'z'` normalized to `[0, 1] x [0, 1]`.
#[derive(Debug, Clone)]
pub struct KeyLayout {
    pub centers: [[f32; 2]; 26],
}

impl KeyLayout {
    /// Canonical QWERTY layout matching `futo-org/swipe.futo.org` (`qwerty.json`).
    pub fn default_qwerty() -> Self {
        let mut centers = [[0f32; 2]; 26];
        let rows: [(&[u8], f32, f32); 3] = [
            (b"qwertyuiop", 0.05, 1.0 / 6.0),
            (b"asdfghjkl", 0.10, 0.5),
            (b"zxcvbnm", 0.20, 5.0 / 6.0),
        ];
        for (letters, start_x, cy) in rows {
            for (i, &ch) in letters.iter().enumerate() {
                let idx = (ch - b'a') as usize;
                centers[idx] = [start_x + 0.10 * (i as f32), cy];
            }
        }
        Self { centers }
    }

    pub fn from_centers(centers: [[f32; 2]; 26]) -> Self {
        Self { centers }
    }
}

/// Normalize raw pixel coordinate `(px, py)` into `[0, 1] x [0, 1]` given keyboard letter bbox.
#[inline]
pub fn normalize_bbox(px: f32, py: f32, x0: f32, y0: f32, w: f32, h: f32) -> (f32, f32) {
    let inv_w = 1.0 / w.max(1e-6);
    let inv_h = 1.0 / h.max(1e-6);
    ((px - x0) * inv_w, (py - y0) * inv_h)
}

#[inline]
fn clamp_f32(v: f32, lo: f32, hi: f32) -> f32 {
    if v < lo {
        lo
    } else if v > hi {
        hi
    } else {
        v
    }
}

/// Arc-length uniform resampling with index and synthetic-time fallbacks.
pub fn resample_trajectory(points: &[RawPoint], resample_len: usize) -> Result<Vec<RawPoint>, String> {
    let n = points.len();
    if n == 0 {
        return Err("trajectory must contain at least 1 point".into());
    }
    if resample_len == 0 {
        return Err("resample_len must be positive".into());
    }

    // Sanitize timestamps to monotonic relative milliseconds
    let mut use_synth = true;
    let mut t_rel = vec![0f32; n];
    if n >= 2 && points.iter().all(|p| p.t_ms.is_finite()) {
        let t0 = points[0].t_ms;
        t_rel[0] = 0.0;
        for i in 1..n {
            let rel = points[i].t_ms - t0;
            t_rel[i] = if rel < t_rel[i - 1] { t_rel[i - 1] } else { rel };
        }
        if t_rel[n - 1] > 0.0 {
            use_synth = false;
        }
    }
    if use_synth {
        if n == 1 {
            t_rel[0] = 0.0;
        } else {
            let denom = (n - 1) as f32;
            for i in 0..n {
                t_rel[i] = SYNTH_DURATION_MS * (i as f32) / denom;
            }
        }
    }

    if n == 1 {
        let mut out = Vec::with_capacity(resample_len);
        let denom = (resample_len.saturating_sub(1)).max(1) as f32;
        for i in 0..resample_len {
            let t = if resample_len == 1 {
                0.0
            } else {
                SYNTH_DURATION_MS * (i as f32) / denom
            };
            out.push(RawPoint {
                x: points[0].x,
                y: points[0].y,
                t_ms: t,
            });
        }
        return Ok(out);
    }

    if resample_len == 1 {
        return Ok(vec![RawPoint {
            x: points[0].x,
            y: points[0].y,
            t_ms: t_rel[0],
        }]);
    }

    let mut cum = vec![0f32; n];
    for i in 1..n {
        let dx = (points[i].x - points[i - 1].x) as f64;
        let dy = (points[i].y - points[i - 1].y) as f64;
        cum[i] = ((cum[i - 1] as f64) + (dx * dx + dy * dy).sqrt()) as f32;
    }
    let total_len = cum[n - 1];
    let mut out = Vec::with_capacity(resample_len);

    if total_len < 1e-6 {
        let scale = ((n - 1) as f64) / ((resample_len - 1) as f64);
        for i in 0..resample_len {
            let pos = (i as f64) * scale;
            let mut j0 = pos.floor() as usize;
            let (j1, frac) = if j0 >= n - 1 {
                j0 = n - 1;
                (n - 1, 0.0f64)
            } else {
                (j0 + 1, pos - (j0 as f64))
            };
            out.push(RawPoint {
                x: ((points[j0].x as f64) * (1.0 - frac) + (points[j1].x as f64) * frac) as f32,
                y: ((points[j0].y as f64) * (1.0 - frac) + (points[j1].y as f64) * frac) as f32,
                t_ms: ((t_rel[j0] as f64) * (1.0 - frac) + (t_rel[j1] as f64) * frac) as f32,
            });
        }
    } else {
        let mut j = 0usize;
        let inv_tm1 = 1.0f64 / ((resample_len - 1) as f64);
        let total_f64 = total_len as f64;
        for i in 0..resample_len {
            if i == 0 {
                out.push(RawPoint {
                    x: points[0].x,
                    y: points[0].y,
                    t_ms: t_rel[0],
                });
                continue;
            }
            if i == resample_len - 1 {
                out.push(RawPoint {
                    x: points[n - 1].x,
                    y: points[n - 1].y,
                    t_ms: t_rel[n - 1],
                });
                continue;
            }
            let target = total_f64 * ((i as f64) * inv_tm1);
            while j < n - 2 && (cum[j + 1] as f64) < target {
                j += 1;
            }
            let d0 = cum[j] as f64;
            let d1 = cum[j + 1] as f64;
            let span = d1 - d0;
            // Match Python float64 interpolation then cast to f32 bit-for-bit
            let frac = if span < 1e-12 {
                0.0f64
            } else {
                ((target - d0) / span).clamp(0.0, 1.0)
            };
            out.push(RawPoint {
                x: ((points[j].x as f64) * (1.0 - frac) + (points[j + 1].x as f64) * frac) as f32,
                y: ((points[j].y as f64) * (1.0 - frac) + (points[j + 1].y as f64) * frac) as f32,
                t_ms: ((t_rel[j] as f64) * (1.0 - frac) + (t_rel[j + 1] as f64) * frac) as f32,
            });
        }
    }
    Ok(out)
}

/// Extract flattened `[resample_len * 38]` f32 features matching `swype/features.py`.
pub fn extract_features(
    points: &[RawPoint],
    resample_len: usize,
    layout: &KeyLayout,
    sigma_x: f32,
    sigma_y: f32,
) -> Result<Vec<f32>, String> {
    let rpts = resample_trajectory(points, resample_len)?;
    let t = rpts.len();
    let mut feats = vec![0f32; t * IN_DIM];

    for i in 0..t {
        let base = i * IN_DIM;
        feats[base] = rpts[i].x;
        feats[base + 1] = rpts[i].y;
        feats[base + 9] = 1.0; // default cos_turn
        feats[base + 10] = 0.0; // default sin_turn
    }

    if t > 1 {
        for i in 1..t {
            let base = i * IN_DIM;
            let prev = (i - 1) * IN_DIM;
            let dx = feats[base] - feats[prev];
            let dy = feats[base + 1] - feats[prev + 1];
            feats[base + 2] = dx;
            feats[base + 3] = dy;
            feats[base + 4] = dx - feats[prev + 2];
            feats[base + 5] = dy - feats[prev + 3];
            feats[base + 6] = (dx * dx + dy * dy).sqrt();
        }
    }

    let mut total_dur_sec = if t > 1 {
        ((rpts[t - 1].t_ms - rpts[0].t_ms) * 0.001).max(0.0)
    } else {
        0.0
    };
    if total_dur_sec <= 0.0 {
        total_dur_sec = 0.5;
    }
    let mean_dt_sec = (total_dur_sec / ((t.saturating_sub(1)).max(1) as f32)).max(1e-4);

    feats[7] = 0.0;
    feats[8] = 1.0;
    if t > 1 {
        for i in 1..t {
            let base = i * IN_DIM;
            let dt_sec = ((rpts[i].t_ms - rpts[i - 1].t_ms) * 0.001).max(0.0);
            let spd = feats[base + 6] / dt_sec.max(1e-3);
            feats[base + 7] = spd.ln_1p().min(10.0);
            feats[base + 8] = clamp_f32(dt_sec / mean_dt_sec, 0.1, 8.0);
        }
    }

    if t > 2 {
        for i in 2..t {
            let base = i * IN_DIM;
            let prev = (i - 1) * IN_DIM;
            let n_prev = feats[prev + 6];
            let n_curr = feats[base + 6];
            if n_prev >= 1e-6 && n_curr >= 1e-6 {
                let dx_prev = feats[prev + 2];
                let dy_prev = feats[prev + 3];
                let dx_curr = feats[base + 2];
                let dy_curr = feats[base + 3];
                let denom = n_prev * n_curr;
                let dot = dx_prev * dx_curr + dy_prev * dy_curr;
                let cross = dx_prev * dy_curr - dy_prev * dx_curr;
                feats[base + 9] = clamp_f32(dot / denom, -1.0, 1.0);
                feats[base + 10] = clamp_f32(cross / denom, -1.0, 1.0);
            }
        }
    }

    let inv_sx = 1.0 / sigma_x.max(1e-5);
    let inv_sy = 1.0 / sigma_y.max(1e-5);
    let denom_prog = if t > 1 { (t - 1) as f32 } else { 1.0 };

    for i in 0..t {
        let base = i * IN_DIM;
        feats[base + 11] = if t > 1 { (i as f32) / denom_prog } else { 0.0 };
        let x = feats[base];
        let y = feats[base + 1];
        for c in 0..26 {
            let dx = (x - layout.centers[c][0]) * inv_sx;
            let dy = (y - layout.centers[c][1]) * inv_sy;
            feats[base + 12 + c] = (-0.5 * (dx * dx + dy * dy)).exp();
        }
    }
    Ok(feats)
}
