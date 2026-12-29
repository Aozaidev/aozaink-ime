//! Pure-Rust inference engine for T9SpatialNet v2 (layout-aware 32-dim T9 tap decoder).
//!
//! Architecture (matches `tap2text/model.py` v2, ~70.6K params, 141 KB FP16):
//! - `in_proj`: Linear(32 -> H) + LayerNorm(H) + GELU
//! - `tcn`: 3x DepthwiseTemporalBlock(H, k=3, dilation in [1, 2, 4])
//! - `posture_film`: Mean+Std session pooling (2H) -> Linear(2H->H) -> GELU -> Linear(H->2H) -> FiLM
//! - `gru`: 1-layer BiGRU(H -> H, output 2H)
//! - `head`: LayerNorm(2H) -> Linear(2H -> H) -> GELU -> Linear(H -> 9)
//! - Geometric residual skip: `geom_skip_down * ln(max(down_prox, 1e-4)) + geom_skip_up * ln(max(up_prox, 1e-4))`
//! - LogSoftmax over 9 keys ('1'..'9')
//!
//! Also implements the recommended Hybrid Core Guardrail:
//! lock physical key if both `down` and `up` land inside the same key's inner core
//! (`0.25` for keys `2..9`, `0.28` for key `1`); otherwise use model argmax.

use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

pub const NUM_FEATURES: usize = 32;
pub const NUM_CLASSES: usize = 9;
// Normalized Chebyshev distance r in [0, 1] from key center (r=0 center, r=1 key edge):
// - r <= R_CORE: 100% hard-lock physical key
// - R_CORE < r < R_EDGE: smooth cosine^2 physical prior bias decaying from PHYS_BIAS_MAX -> 0
// - r >= R_EDGE (or down/up in different keys): 100% model argmax
pub const R_CORE_2_TO_9: f32 = 0.45;
pub const R_CORE_KEY_1: f32 = 0.56;
pub const R_EDGE_BLEND: f32 = 0.85;
pub const PHYS_BIAS_MAX: f32 = 2.0;
pub const CTX_BLEND_TAU: f32 = 4.0;

#[derive(Debug, Clone, Copy)]
pub struct RawT9Tap {
    pub down_x: f32,
    pub down_y: f32,
    pub up_x: f32,
    pub up_y: f32,
    pub major_norm: f32,
    pub minor_norm: f32,
    pub has_area: bool,
    pub dur_ms: f32,
    pub iki_ms: f32,
}

struct LinearLayer {
    out_dim: usize,
    in_dim: usize,
    weight: Vec<f32>, // [out_dim, in_dim]
    bias: Vec<f32>,   // [out_dim]
}

impl LinearLayer {
    #[inline]
    fn forward_vec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias[o];
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
    }
}

struct LayerNormLayer {
    dim: usize,
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl LayerNormLayer {
    #[inline]
    fn forward_inplace(&self, x: &mut [f32]) {
        debug_assert_eq!(x.len(), self.dim);
        let n = self.dim as f32;
        let mut mean = 0.0f32;
        for &v in x.iter() {
            mean += v;
        }
        mean /= n;
        let mut var = 0.0f32;
        for &v in x.iter() {
            let d = v - mean;
            var += d * d;
        }
        let inv_std = 1.0f32 / (var / n + 1e-5f32).sqrt();
        for i in 0..self.dim {
            x[i] = (x[i] - mean) * inv_std * self.weight[i] + self.bias[i];
        }
    }
}

struct TcnBlock {
    dilation: usize,
    dw_weight: Vec<f32>, // [H, 3]
    dw_bias: Vec<f32>,   // [H]
    pw_weight: Vec<f32>, // [H, H]
    pw_bias: Vec<f32>,   // [H]
    norm: LayerNormLayer,
}

struct GruDirection {
    in_dim: usize,
    hidden: usize,
    w_ih: Vec<f32>, // [3*H, in_dim]
    w_hh: Vec<f32>, // [3*H, H]
    b_ih: Vec<f32>, // [3*H]
    b_hh: Vec<f32>, // [3*H]
}

impl GruDirection {
    fn step(&self, x: &[f32], h_prev: &[f32], h_out: &mut [f32]) {
        let h = self.hidden;
        let in_d = self.in_dim;
        let mut gi = [0.0f32; 256]; // supports hidden <= 85
        let mut gh = [0.0f32; 256];
        let g3 = 3 * h;
        for g in 0..g3 {
            let row_i = &self.w_ih[g * in_d..(g + 1) * in_d];
            let mut si = self.b_ih[g];
            for k in 0..in_d {
                si += row_i[k] * x[k];
            }
            gi[g] = si;

            let row_h = &self.w_hh[g * h..(g + 1) * h];
            let mut sh = self.b_hh[g];
            for k in 0..h {
                sh += row_h[k] * h_prev[k];
            }
            gh[g] = sh;
        }
        for i in 0..h {
            let r = sigmoid(gi[i] + gh[i]);
            let z = sigmoid(gi[h + i] + gh[h + i]);
            let n = (gi[2 * h + i] + r * gh[2 * h + i]).tanh();
            h_out[i] = (1.0 - z) * n + z * h_prev[i];
        }
    }
}

pub struct T9SpatialModel {
    hidden: usize,
    gru_hidden: usize,
    in_proj_lin: LinearLayer,
    in_proj_ln: LayerNormLayer,
    tcn: Vec<TcnBlock>,
    film_lin1: LinearLayer,
    film_lin2: LinearLayer,
    gru_fwd: GruDirection,
    gru_bwd: GruDirection,
    head_ln: LayerNormLayer,
    head_lin1: LinearLayer,
    head_lin2: LinearLayer,
    geom_skip_down: f32,
    geom_skip_up: f32,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Exact erf approximation (Abramowitz & Stegun 7.1.26, max error < 1.5e-7).
#[inline]
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[inline]
fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_approx(x * std::f32::consts::FRAC_1_SQRT_2))
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

struct SafeTensorEntry {
    shape: Vec<usize>,
    data: Vec<f32>,
}

fn parse_safetensors(bytes: &[u8]) -> Result<HashMap<String, SafeTensorEntry>, String> {
    if bytes.len() < 8 {
        return Err("safetensors too short".into());
    }
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    if 8 + header_len > bytes.len() {
        return Err("safetensors header exceeds file length".into());
    }
    let header_str = std::str::from_utf8(&bytes[8..8 + header_len])
        .map_err(|e| format!("header utf8: {e}"))?;
    let header_val: serde_json::Value =
        serde_json::from_str(header_str).map_err(|e| format!("header json: {e}"))?;
    let obj = header_val
        .as_object()
        .ok_or_else(|| "header not a json object".to_string())?;
    let data_base = 8 + header_len;
    let mut out = HashMap::with_capacity(obj.len());

    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = meta
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("missing dtype for {name}"))?;
        let shape: Vec<usize> = meta
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("missing shape for {name}"))?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let offsets = meta
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("missing data_offsets for {name}"))?;
        if offsets.len() != 2 {
            return Err(format!("bad data_offsets for {name}"));
        }
        let s = data_base + offsets[0].as_u64().unwrap_or(0) as usize;
        let e = data_base + offsets[1].as_u64().unwrap_or(0) as usize;
        if e > bytes.len() || s > e {
            return Err(format!("out-of-bounds tensor {name}"));
        }
        let raw = &bytes[s..e];
        let data = match dtype {
            "F16" => {
                if raw.len() % 2 != 0 {
                    return Err(format!("odd f16 byte length for {name}"));
                }
                let n = raw.len() / 2;
                let mut v = Vec::with_capacity(n);
                for i in 0..n {
                    let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                    v.push(f16_to_f32(bits));
                }
                v
            }
            "F32" => {
                if raw.len() % 4 != 0 {
                    return Err(format!("bad f32 byte length for {name}"));
                }
                let n = raw.len() / 4;
                let mut v = Vec::with_capacity(n);
                for i in 0..n {
                    v.push(f32::from_le_bytes([
                        raw[4 * i],
                        raw[4 * i + 1],
                        raw[4 * i + 2],
                        raw[4 * i + 3],
                    ]));
                }
                v
            }
            other => return Err(format!("unsupported dtype {other} for {name}")),
        };
        out.insert(name.clone(), SafeTensorEntry { shape, data });
    }
    Ok(out)
}

fn take_tensor(
    map: &mut HashMap<String, SafeTensorEntry>,
    name: &str,
) -> Result<SafeTensorEntry, String> {
    map.remove(name)
        .ok_or_else(|| format!("missing tensor: {name}"))
}

impl T9SpatialModel {
    pub fn from_safetensors(bytes: &[u8]) -> Result<Self, String> {
        let mut t = parse_safetensors(bytes)?;

        let in_w = take_tensor(&mut t, "in_proj.0.weight")?;
        let in_b = take_tensor(&mut t, "in_proj.0.bias")?;
        if in_w.shape.len() != 2 || in_w.shape[1] != NUM_FEATURES {
            return Err(format!("unexpected in_proj.0.weight shape {:?}", in_w.shape));
        }
        let hidden = in_w.shape[0];
        let in_proj_lin = LinearLayer {
            out_dim: hidden,
            in_dim: NUM_FEATURES,
            weight: in_w.data,
            bias: in_b.data,
        };
        let in_proj_ln = LayerNormLayer {
            dim: hidden,
            weight: take_tensor(&mut t, "in_proj.1.weight")?.data,
            bias: take_tensor(&mut t, "in_proj.1.bias")?.data,
        };

        let dilations = [1usize, 2, 4];
        let mut tcn = Vec::with_capacity(dilations.len());
        for (idx, &dil) in dilations.iter().enumerate() {
            let pfx = format!("tcn.{idx}");
            let dw_w = take_tensor(&mut t, &format!("{pfx}.dw.weight"))?;
            let dw_b = take_tensor(&mut t, &format!("{pfx}.dw.bias"))?;
            let pw_w = take_tensor(&mut t, &format!("{pfx}.pw.weight"))?;
            let pw_b = take_tensor(&mut t, &format!("{pfx}.pw.bias"))?;
            let ln_w = take_tensor(&mut t, &format!("{pfx}.norm.weight"))?;
            let ln_b = take_tensor(&mut t, &format!("{pfx}.norm.bias"))?;
            tcn.push(TcnBlock {
                dilation: dil,
                dw_weight: dw_w.data,
                dw_bias: dw_b.data,
                pw_weight: pw_w.data,
                pw_bias: pw_b.data,
                norm: LayerNormLayer {
                    dim: hidden,
                    weight: ln_w.data,
                    bias: ln_b.data,
                },
            });
        }

        let f1_w = take_tensor(&mut t, "posture_film.0.weight")?;
        let f1_b = take_tensor(&mut t, "posture_film.0.bias")?;
        let film_lin1 = LinearLayer {
            out_dim: hidden,
            in_dim: hidden * 2,
            weight: f1_w.data,
            bias: f1_b.data,
        };
        let f2_w = take_tensor(&mut t, "posture_film.2.weight")?;
        let f2_b = take_tensor(&mut t, "posture_film.2.bias")?;
        let film_lin2 = LinearLayer {
            out_dim: hidden * 2,
            in_dim: hidden,
            weight: f2_w.data,
            bias: f2_b.data,
        };

        let gru_w_ih = take_tensor(&mut t, "gru.weight_ih_l0")?;
        let gru_hidden = gru_w_ih.shape[0] / 3;
        if gru_hidden > 85 {
            return Err(format!("gru_hidden {gru_hidden} exceeds stack scratch"));
        }
        let gru_fwd = GruDirection {
            in_dim: hidden,
            hidden: gru_hidden,
            w_ih: gru_w_ih.data,
            w_hh: take_tensor(&mut t, "gru.weight_hh_l0")?.data,
            b_ih: take_tensor(&mut t, "gru.bias_ih_l0")?.data,
            b_hh: take_tensor(&mut t, "gru.bias_hh_l0")?.data,
        };
        let gru_bwd = GruDirection {
            in_dim: hidden,
            hidden: gru_hidden,
            w_ih: take_tensor(&mut t, "gru.weight_ih_l0_reverse")?.data,
            w_hh: take_tensor(&mut t, "gru.weight_hh_l0_reverse")?.data,
            b_ih: take_tensor(&mut t, "gru.bias_ih_l0_reverse")?.data,
            b_hh: take_tensor(&mut t, "gru.bias_hh_l0_reverse")?.data,
        };

        let rnn_out = gru_hidden * 2;
        let head_ln = LayerNormLayer {
            dim: rnn_out,
            weight: take_tensor(&mut t, "head.0.weight")?.data,
            bias: take_tensor(&mut t, "head.0.bias")?.data,
        };
        let head_lin1 = LinearLayer {
            out_dim: hidden,
            in_dim: rnn_out,
            weight: take_tensor(&mut t, "head.1.weight")?.data,
            bias: take_tensor(&mut t, "head.1.bias")?.data,
        };
        let head_lin2 = LinearLayer {
            out_dim: NUM_CLASSES,
            in_dim: hidden,
            weight: take_tensor(&mut t, "head.3.weight")?.data,
            bias: take_tensor(&mut t, "head.3.bias")?.data,
        };

        let geom_skip_down = take_tensor(&mut t, "geom_skip_down")?
            .data
            .first()
            .copied()
            .unwrap_or(0.55);
        let geom_skip_up = take_tensor(&mut t, "geom_skip_up")?
            .data
            .first()
            .copied()
            .unwrap_or(0.20);

        Ok(Self {
            hidden,
            gru_hidden,
            in_proj_lin,
            in_proj_ln,
            tcn,
            film_lin1,
            film_lin2,
            gru_fwd,
            gru_bwd,
            head_ln,
            head_lin1,
            head_lin2,
            geom_skip_down,
            geom_skip_up,
        })
    }

    /// Forward pass: `features` has shape `[T, 32]`, returns calibrated `log_probs [T, 9]`.
    pub fn forward(&self, features: &[[f32; NUM_FEATURES]]) -> Vec<[f32; NUM_CLASSES]> {
        self.forward_with_ctx(features, None).0
    }

    /// Forward pass with optional cross-sentence posture memory `prev_ctx` (`[2 * hidden]`).
    /// Returns `(log_probs [T, 9], blended_sess_ctx [2 * hidden])`.
    pub fn forward_with_ctx(
        &self,
        features: &[[f32; NUM_FEATURES]],
        prev_ctx: Option<&[f32]>,
    ) -> (Vec<[f32; NUM_CLASSES]>, Vec<f32>) {
        let seq_len = features.len();
        if seq_len == 0 {
            return (Vec::new(), Vec::new());
        }
        let h_dim = self.hidden;
        let g_dim = self.gru_hidden;

        // 1. in_proj: Linear(32 -> H) + LayerNorm(H) + GELU
        let mut h = vec![0.0f32; seq_len * h_dim];
        for t in 0..seq_len {
            let slice = &mut h[t * h_dim..(t + 1) * h_dim];
            self.in_proj_lin.forward_vec(&features[t], slice);
            self.in_proj_ln.forward_inplace(slice);
            for v in slice.iter_mut() {
                *v = gelu(*v);
            }
        }

        // 2. Depthwise-separable TCN blocks (dilations = 1, 2, 4)
        let mut dw_buf = vec![0.0f32; seq_len * h_dim];
        let mut next_h = vec![0.0f32; seq_len * h_dim];
        for blk in &self.tcn {
            let dil = blk.dilation as isize;
            for t in 0..seq_len {
                let dst = &mut dw_buf[t * h_dim..(t + 1) * h_dim];
                let t0 = t as isize - dil;
                let t1 = t as isize;
                let t2 = t as isize + dil;
                for c in 0..h_dim {
                    let w = &blk.dw_weight[c * 3..(c + 1) * 3];
                    let mut acc = blk.dw_bias[c];
                    if t0 >= 0 {
                        acc += w[0] * h[t0 as usize * h_dim + c];
                    }
                    acc += w[1] * h[t1 as usize * h_dim + c];
                    if (t2 as usize) < seq_len {
                        acc += w[2] * h[t2 as usize * h_dim + c];
                    }
                    dst[c] = gelu(acc);
                }
            }
            for t in 0..seq_len {
                let src = &dw_buf[t * h_dim..(t + 1) * h_dim];
                let res = &h[t * h_dim..(t + 1) * h_dim];
                let dst = &mut next_h[t * h_dim..(t + 1) * h_dim];
                for o in 0..h_dim {
                    let row = &blk.pw_weight[o * h_dim..(o + 1) * h_dim];
                    let mut acc = blk.pw_bias[o];
                    for c in 0..h_dim {
                        acc += row[c] * src[c];
                    }
                    dst[o] = res[o] + acc;
                }
                blk.norm.forward_inplace(dst);
            }
            std::mem::swap(&mut h, &mut next_h);
        }

        // 3. Mean + Std Session Posture FiLM conditioner
        let mut sess = vec![0.0f32; h_dim * 2];
        let inv_t = 1.0 / (seq_len as f32);
        for c in 0..h_dim {
            let mut mean = 0.0f32;
            for t in 0..seq_len {
                mean += h[t * h_dim + c];
            }
            mean *= inv_t;
            let mut var = 0.0f32;
            for t in 0..seq_len {
                let d = h[t * h_dim + c] - mean;
                var += d * d;
            }
            sess[c] = mean;
            sess[h_dim + c] = (var * inv_t + 1e-5f32).sqrt();
        }
        if let Some(prev) = prev_ctx {
            if prev.len() == sess.len() {
                let t_f = seq_len as f32;
                let w_cur = t_f / (t_f + CTX_BLEND_TAU);
                let w_prev = 1.0 - w_cur;
                for i in 0..sess.len() {
                    sess[i] = w_cur * sess[i] + w_prev * prev[i];
                }
            }
        }
        let mut film_mid = vec![0.0f32; h_dim];
        self.film_lin1.forward_vec(&sess, &mut film_mid);
        for v in film_mid.iter_mut() {
            *v = gelu(*v);
        }
        let mut film_gb = vec![0.0f32; h_dim * 2];
        self.film_lin2.forward_vec(&film_mid, &mut film_gb);
        for t in 0..seq_len {
            let row = &mut h[t * h_dim..(t + 1) * h_dim];
            for c in 0..h_dim {
                let gamma = film_gb[c];
                let beta = film_gb[h_dim + c];
                row[c] = row[c] * (1.0 + 0.30 * gamma.tanh()) + 0.30 * beta;
            }
        }

        // 4. 1-layer BiGRU
        let rnn_out = g_dim * 2;
        let mut gru_out = vec![0.0f32; seq_len * rnn_out];
        let mut h_prev = vec![0.0f32; g_dim];
        let mut h_cur = vec![0.0f32; g_dim];
        for t in 0..seq_len {
            self.gru_fwd
                .step(&h[t * h_dim..(t + 1) * h_dim], &h_prev, &mut h_cur);
            gru_out[t * rnn_out..t * rnn_out + g_dim].copy_from_slice(&h_cur);
            std::mem::swap(&mut h_prev, &mut h_cur);
        }
        h_prev.fill(0.0);
        for t in (0..seq_len).rev() {
            self.gru_bwd
                .step(&h[t * h_dim..(t + 1) * h_dim], &h_prev, &mut h_cur);
            gru_out[t * rnn_out + g_dim..(t + 1) * rnn_out].copy_from_slice(&h_cur);
            std::mem::swap(&mut h_prev, &mut h_cur);
        }

        // 5. Head + Geometric Residual Skip + LogSoftmax
        let mut head_mid = vec![0.0f32; h_dim];
        let mut out_lp = vec![[0.0f32; NUM_CLASSES]; seq_len];
        for t in 0..seq_len {
            let rnn_slice = &mut gru_out[t * rnn_out..(t + 1) * rnn_out];
            self.head_ln.forward_inplace(rnn_slice);
            self.head_lin1.forward_vec(rnn_slice, &mut head_mid);
            for v in head_mid.iter_mut() {
                *v = gelu(*v);
            }
            let mut logits = [0.0f32; NUM_CLASSES];
            self.head_lin2.forward_vec(&head_mid, &mut logits);

            // Geometric residual skip from features[t][14..23] (down) and [23..32] (up)
            let mut max_l = f32::NEG_INFINITY;
            for k in 0..NUM_CLASSES {
                let log_down = features[t][14 + k].max(1e-4f32).ln();
                let log_up = features[t][23 + k].max(1e-4f32).ln();
                logits[k] += self.geom_skip_down * log_down + self.geom_skip_up * log_up;
                if logits[k] > max_l {
                    max_l = logits[k];
                }
            }
            let mut sum_exp = 0.0f32;
            for k in 0..NUM_CLASSES {
                sum_exp += (logits[k] - max_l).exp();
            }
            let lse = max_l + sum_exp.ln();
            for k in 0..NUM_CLASSES {
                out_lp[t][k] = logits[k] - lse;
            }
        }
        (out_lp, sess)
    }

    /// Decode a sequence of raw T9 taps into digits `'1'..'9'` using the 3-zone
    /// normalized Chebyshev smooth-core blending (cold start).
    pub fn decode_digits_hybrid(
        &self,
        taps: &[RawT9Tap],
        key_rects_norm: &[[f32; 4]; 9],
        aspect: f32,
    ) -> String {
        self.decode_digits_hybrid_with_ctx(taps, key_rects_norm, aspect, None)
            .0
    }

    /// Decode a sequence of raw T9 taps into digits `'1'..'9'` using optional
    /// cross-sentence posture context `prev_ctx`, returning `(decoded_digits, blended_sess_ctx)`.
    pub fn decode_digits_hybrid_with_ctx(
        &self,
        taps: &[RawT9Tap],
        key_rects_norm: &[[f32; 4]; 9],
        aspect: f32,
        prev_ctx: Option<&[f32]>,
    ) -> (String, Vec<f32>) {
        if taps.is_empty() {
            return (String::new(), Vec::new());
        }
        let features = extract_features(taps, key_rects_norm, aspect);
        let (log_probs, blended_ctx) = self.forward_with_ctx(&features, prev_ctx);
        let mut out = String::with_capacity(taps.len());

        for (i, tap) in taps.iter().enumerate() {
            let raw_down_idx = nearest_key_idx(tap.down_x, tap.down_y, key_rects_norm, aspect);
            let raw_up_idx = nearest_key_idx(tap.up_x, tap.up_y, key_rects_norm, aspect);
            let r_core = if raw_up_idx == 0 {
                R_CORE_KEY_1
            } else {
                R_CORE_2_TO_9
            };
            let chosen_idx = if raw_down_idx == raw_up_idx {
                let rect = key_rects_norm[raw_up_idx];
                let r = chebyshev_norm(tap.down_x, tap.down_y, rect)
                    .max(chebyshev_norm(tap.up_x, tap.up_y, rect));
                if r <= r_core {
                    raw_up_idx
                } else {
                    let phys_bias = if r < R_EDGE_BLEND {
                        let u = (r - r_core) / (R_EDGE_BLEND - r_core);
                        let c = (std::f32::consts::FRAC_PI_2 * u).cos();
                        PHYS_BIAS_MAX * c * c
                    } else {
                        0.0
                    };
                    let mut best_k = 0usize;
                    let mut best_v = f32::NEG_INFINITY;
                    for k in 0..NUM_CLASSES {
                        let v = log_probs[i][k] + if k == raw_up_idx { phys_bias } else { 0.0 };
                        if v > best_v {
                            best_v = v;
                            best_k = k;
                        }
                    }
                    best_k
                }
            } else {
                let mut best_k = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for k in 0..NUM_CLASSES {
                    if log_probs[i][k] > best_v {
                        best_v = log_probs[i][k];
                        best_k = k;
                    }
                }
                best_k
            };
            out.push((b'1' + chosen_idx as u8) as char);
        }
        (out, blended_ctx)
    }
}

#[inline]
fn rect_center_size(r: [f32; 4]) -> (f32, f32, f32, f32) {
    let cx = (r[0] + r[2]) * 0.5;
    let cy = (r[1] + r[3]) * 0.5;
    let kw = (r[2] - r[0]).max(1e-4);
    let kh = (r[3] - r[1]).max(1e-4);
    (cx, cy, kw, kh)
}

#[inline]
fn chebyshev_norm(x: f32, y: f32, r: [f32; 4]) -> f32 {
    let (cx, cy, kw, kh) = rect_center_size(r);
    let rx = (x - cx).abs() / (kw * 0.5);
    let ry = (y - cy).abs() / (kh * 0.5);
    rx.max(ry)
}

#[inline]
pub fn nearest_key_idx(x: f32, y: f32, rects: &[[f32; 4]; 9], aspect: f32) -> usize {
    for (i, r) in rects.iter().enumerate() {
        if x >= r[0] && x <= r[2] && y >= r[1] && y <= r[3] {
            return i;
        }
    }
    let ax = aspect.max(0.5);
    let mut best_i = 4usize;
    let mut best_d = f32::INFINITY;
    for (i, &r) in rects.iter().enumerate() {
        let (cx, cy, _, _) = rect_center_size(r);
        let dx = (x - cx) * ax;
        let dy = y - cy;
        let d = dx * dx + dy * dy;
        if d < best_d {
            best_d = d;
            best_i = i;
        }
    }
    best_i
}

pub fn extract_features(
    taps: &[RawT9Tap],
    key_rects_norm: &[[f32; 4]; 9],
    aspect: f32,
) -> Vec<[f32; NUM_FEATURES]> {
    let aspect_norm = aspect - 1.7f32;
    let mut out = Vec::with_capacity(taps.len());
    let mut prev_x: Option<f32> = None;
    let mut prev_y: Option<f32> = None;

    for t in taps {
        let dx = prev_x.map(|px| t.down_x - px).unwrap_or(0.0);
        let dy = prev_y.map(|py| t.down_y - py).unwrap_or(0.0);
        let mut row = [0.0f32; NUM_FEATURES];
        row[0] = t.down_x;
        row[1] = t.down_y;
        row[2] = t.up_x;
        row[3] = t.up_y;
        row[4] = t.up_x - t.down_x;
        row[5] = t.up_y - t.down_y;
        row[6] = dx;
        row[7] = dy;
        row[8] = (t.iki_ms.max(0.0) / 100.0).ln_1p();
        row[9] = (t.dur_ms.max(0.0) / 50.0).ln_1p();
        if t.has_area {
            row[10] = t.major_norm;
            row[11] = t.minor_norm;
            row[12] = 1.0;
        }
        row[13] = aspect_norm;

        for k in 0..NUM_CLASSES {
            let (cx, cy, kw, kh) = rect_center_size(key_rects_norm[k]);
            let ddx = (t.down_x - cx) / kw;
            let ddy = (t.down_y - cy) / kh;
            row[14 + k] = (-2.0 * (ddx * ddx + ddy * ddy).min(12.0)).exp();

            let udx = (t.up_x - cx) / kw;
            let udy = (t.up_y - cy) / kh;
            row[23 + k] = (-2.0 * (udx * udx + udy * udy).min(12.0)).exp();
        }

        out.push(row);
        prev_x = Some(t.down_x);
        prev_y = Some(t.down_y);
    }
    out
}

static GLOBAL_T9_SPATIAL: OnceLock<RwLock<Option<T9SpatialModel>>> = OnceLock::new();

fn global_slot() -> &'static RwLock<Option<T9SpatialModel>> {
    GLOBAL_T9_SPATIAL.get_or_init(|| RwLock::new(None))
}

pub fn init_global_t9_spatial(weights_bytes: &[u8]) -> Result<(), String> {
    let model = T9SpatialModel::from_safetensors(weights_bytes)?;
    let mut guard = global_slot()
        .write()
        .map_err(|_| "t9_spatial lock poisoned".to_string())?;
    *guard = Some(model);
    Ok(())
}

pub fn is_global_t9_spatial_ready() -> bool {
    global_slot()
        .read()
        .ok()
        .and_then(|g| g.as_ref().map(|_| true))
        .unwrap_or(false)
}

pub fn decode_with_global_t9_spatial(
    taps: &[RawT9Tap],
    key_rects_norm: &[[f32; 4]; 9],
    aspect: f32,
) -> Option<String> {
    decode_with_global_t9_spatial_ctx(taps, key_rects_norm, aspect, None).map(|(s, _)| s)
}

pub fn decode_with_global_t9_spatial_ctx(
    taps: &[RawT9Tap],
    key_rects_norm: &[[f32; 4]; 9],
    aspect: f32,
    prev_ctx: Option<&[f32]>,
) -> Option<(String, Vec<f32>)> {
    let guard = global_slot().read().ok()?;
    let model = guard.as_ref()?;
    Some(model.decode_digits_hybrid_with_ctx(taps, key_rects_norm, aspect, prev_ctx))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn test_t9_spatial_v3_pytorch_parity() {
        let fp16_path = Path::new(
            r"..\android\app\src\main\assets\t9_spatial\t9_spatial_v3_fp16.safetensors",
        );
        let cfg_path = Path::new(
            r"E:\project6\tap2text\runs\t9_v3_debiased\export\model_config.json",
        );
        if !fp16_path.is_file() || !cfg_path.is_file() {
            return;
        }
        let weights = std::fs::read(fp16_path).expect("read fp16 weights");
        let model = T9SpatialModel::from_safetensors(&weights).expect("load fp16 model");
        let cfg_str = std::fs::read_to_string(cfg_path).expect("read model_config.json");
        let cfg: serde_json::Value = serde_json::from_str(&cfg_str).expect("parse json");
        let vectors = cfg["parity_test_vectors"].as_array().expect("parity vectors");
        assert_eq!(vectors.len(), 5);

        let mut max_lp_err = 0.0f32;
        let mut max_ctx_err = 0.0f32;
        for (case_idx, vec_case) in vectors.iter().enumerate() {
            let feats_arr = vec_case["input_features"].as_array().unwrap();
            let exp_arr = vec_case["expected_log_probs"].as_array().unwrap();
            let prev_ctx: Option<Vec<f32>> = vec_case
                .get("prev_sess_ctx")
                .and_then(|v| v.as_array())
                .map(|arr| arr.iter().map(|x| x.as_f64().unwrap() as f32).collect());
            let exp_ctx_arr = vec_case
                .get("expected_blended_sess_ctx")
                .or_else(|| vec_case.get("expected_sess_ctx"))
                .and_then(|v| v.as_array())
                .expect("expected sess ctx");
            let feats: Vec<[f32; NUM_FEATURES]> = feats_arr
                .iter()
                .map(|row| {
                    let mut a = [0.0f32; NUM_FEATURES];
                    for (i, v) in row.as_array().unwrap().iter().enumerate() {
                        a[i] = v.as_f64().unwrap() as f32;
                    }
                    a
                })
                .collect();
            let (got_lp, got_ctx) = model.forward_with_ctx(&feats, prev_ctx.as_deref());
            assert_eq!(got_lp.len(), exp_arr.len());
            assert_eq!(got_ctx.len(), exp_ctx_arr.len());
            for (i, ev) in exp_ctx_arr.iter().enumerate() {
                let diff = (got_ctx[i] - ev.as_f64().unwrap() as f32).abs();
                if diff > max_ctx_err {
                    max_ctx_err = diff;
                }
            }
            for (t, exp_row) in exp_arr.iter().enumerate() {
                let mut best_got = 0usize;
                let mut best_exp = 0usize;
                let mut max_g = f32::NEG_INFINITY;
                let mut max_e = f32::NEG_INFINITY;
                for (k, ev) in exp_row.as_array().unwrap().iter().enumerate() {
                    let e = ev.as_f64().unwrap() as f32;
                    let g = got_lp[t][k];
                    let diff = (g - e).abs();
                    if diff > max_lp_err {
                        max_lp_err = diff;
                    }
                    if g > max_g {
                        max_g = g;
                        best_got = k;
                    }
                    if e > max_e {
                        max_e = e;
                        best_exp = k;
                    }
                }
                assert_eq!(best_got, best_exp, "argmax mismatch at case={case_idx} t={t}");
            }
        }
        eprintln!(
            "T9SpatialNet v3 FP16 parity (5 cases incl. warm ctx): max_lp_err={max_lp_err:.6}, max_ctx_err={max_ctx_err:.6}"
        );
        assert!(
            max_lp_err < 2e-2 && max_ctx_err < 2e-2,
            "FP16 parity error too high: lp={max_lp_err}, ctx={max_ctx_err}"
        );
    }
}
