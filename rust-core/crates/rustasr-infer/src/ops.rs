//! Core f32 tensor operators for RustASRModel:
//! SGEMM linear, RMSNorm, GroupNorm2d, Conv2d, DWConv2d, PWConv2d, SE2d,
//! RoPE, Multi-Head Self-Attention, L2 row normalization, softmax, log_softmax.

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Batched linear over rows: x [rows, n_in] -> y [rows, n_out] via matrixmultiply SGEMM.
pub fn linear_rows(
    x: &[f32],
    rows: usize,
    w: &[f32],
    b: Option<&[f32]>,
    n_in: usize,
    n_out: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; rows * n_out];
    if rows * n_in * n_out >= 1024 {
        unsafe {
            matrixmultiply::sgemm(
                rows,
                n_in,
                n_out,
                1.0f32,
                x.as_ptr(),
                n_in as isize,
                1,
                w.as_ptr(),
                1,
                n_in as isize,
                0.0f32,
                out.as_mut_ptr(),
                n_out as isize,
                1,
            );
        }
        if let Some(bb) = b {
            for r in 0..rows {
                let row = &mut out[r * n_out..(r + 1) * n_out];
                for (dst, &bv) in row.iter_mut().zip(bb.iter()) {
                    *dst += bv;
                }
            }
        }
        return out;
    }
    for r in 0..rows {
        let xr = &x[r * n_in..(r + 1) * n_in];
        let or = &mut out[r * n_out..(r + 1) * n_out];
        for o in 0..n_out {
            let wr = &w[o * n_in..(o + 1) * n_in];
            let mut acc = b.map(|bb| bb[o]).unwrap_or(0.0);
            for i in 0..n_in {
                acc += wr[i] * xr[i];
            }
            or[o] = acc;
        }
    }
    out
}

/// Matrix multiply: A [m, k] @ B [k, n] -> C [m, n] (both row-major).
pub fn matmul_nn(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            1.0f32,
            a.as_ptr(),
            k as isize,
            1,
            b.as_ptr(),
            n as isize,
            1,
            0.0f32,
            out.as_mut_ptr(),
            n as isize,
            1,
        );
    }
    out
}

/// RMSNorm over last dimension: x [rows, dim] in-place.
pub fn rms_norm_rows(x: &mut [f32], rows: usize, dim: usize, weight: &[f32], eps: f32) {
    let inv_dim = 1.0 / (dim as f32);
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut sq = 0f32;
        for &v in row.iter() {
            sq += v * v;
        }
        let inv_rms = 1.0 / (sq * inv_dim + eps).sqrt();
        for i in 0..dim {
            row[i] = row[i] * inv_rms * weight[i];
        }
    }
}

/// L2-normalize each row of [rows, dim] with eps=1e-6.
pub fn l2_normalize_rows(x: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let mut sq = 0f32;
        for &v in src {
            sq += v * v;
        }
        let inv = 1.0 / sq.sqrt().max(eps);
        for i in 0..dim {
            dst[i] = src[i] * inv;
        }
    }
    out
}

/// Standard Conv2d (NCHW with N=1): x [c_in, h, w], weight [c_out, c_in, kh, kw], bias [c_out].
#[allow(clippy::too_many_arguments)]
pub fn conv2d(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
) -> (Vec<f32>, usize, usize) {
    let h_out = (h + 2 * pad - kh) / stride + 1;
    let w_out = (w + 2 * pad - kw) / stride + 1;
    let mut out = vec![0f32; c_out * h_out * w_out];
    let hw_in = h * w;
    let hw_out = h_out * w_out;

    for co in 0..c_out {
        let bv = bias.map(|b| b[co]).unwrap_or(0.0);
        let ob = &mut out[co * hw_out..(co + 1) * hw_out];
        for v in ob.iter_mut() {
            *v = bv;
        }
        for ci in 0..c_in {
            let xb = &x[ci * hw_in..(ci + 1) * hw_in];
            let wb = &weight[(co * c_in + ci) * kh * kw..(co * c_in + ci + 1) * kh * kw];
            for oh in 0..h_out {
                let ih0 = (oh * stride) as isize - pad as isize;
                for ow in 0..w_out {
                    let iw0 = (ow * stride) as isize - pad as isize;
                    let mut acc = 0.0f32;
                    for dy in 0..kh {
                        let ih = ih0 + dy as isize;
                        if ih < 0 || (ih as usize) >= h {
                            continue;
                        }
                        let row_in = (ih as usize) * w;
                        let row_w = dy * kw;
                        for dx in 0..kw {
                            let iw = iw0 + dx as isize;
                            if iw >= 0 && (iw as usize) < w {
                                acc += xb[row_in + iw as usize] * wb[row_w + dx];
                            }
                        }
                    }
                    ob[oh * w_out + ow] += acc;
                }
            }
        }
    }
    (out, h_out, w_out)
}

/// Depthwise Conv2d (groups = c): x [c, h, w], weight [c, 1, kh, kw], bias [c].
#[allow(clippy::too_many_arguments)]
pub fn dw_conv2d(
    x: &[f32],
    c: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    kh: usize,
    kw: usize,
    stride: usize,
    pad: usize,
) -> (Vec<f32>, usize, usize) {
    let h_out = (h + 2 * pad - kh) / stride + 1;
    let w_out = (w + 2 * pad - kw) / stride + 1;
    let mut out = vec![0f32; c * h_out * w_out];
    let hw_in = h * w;
    let hw_out = h_out * w_out;

    for ch in 0..c {
        let bv = bias.map(|b| b[ch]).unwrap_or(0.0);
        let xb = &x[ch * hw_in..(ch + 1) * hw_in];
        let wb = &weight[ch * kh * kw..(ch + 1) * kh * kw];
        let ob = &mut out[ch * hw_out..(ch + 1) * hw_out];
        for oh in 0..h_out {
            let ih0 = (oh * stride) as isize - pad as isize;
            for ow in 0..w_out {
                let iw0 = (ow * stride) as isize - pad as isize;
                let mut acc = bv;
                for dy in 0..kh {
                    let ih = ih0 + dy as isize;
                    if ih < 0 || (ih as usize) >= h {
                        continue;
                    }
                    let row_in = (ih as usize) * w;
                    let row_w = dy * kw;
                    for dx in 0..kw {
                        let iw = iw0 + dx as isize;
                        if iw >= 0 && (iw as usize) < w {
                            acc += xb[row_in + iw as usize] * wb[row_w + dx];
                        }
                    }
                }
                ob[oh * w_out + ow] = acc;
            }
        }
    }
    (out, h_out, w_out)
}

/// Pointwise 1x1 Conv2d via SGEMM: x [c_in, hw], weight [c_out, c_in], bias [c_out] -> [c_out, hw].
pub fn pw_conv2d(
    x: &[f32],
    c_in: usize,
    hw: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; c_out * hw];
    unsafe {
        matrixmultiply::sgemm(
            c_out,
            c_in,
            hw,
            1.0f32,
            weight.as_ptr(),
            c_in as isize,
            1,
            x.as_ptr(),
            hw as isize,
            1,
            0.0f32,
            out.as_mut_ptr(),
            hw as isize,
            1,
        );
    }
    if let Some(b) = bias {
        for co in 0..c_out {
            let bv = b[co];
            let row = &mut out[co * hw..(co + 1) * hw];
            for v in row.iter_mut() {
                *v += bv;
            }
        }
    }
    out
}

/// GroupNorm over [c, hw] in-place.
pub fn group_norm_2d(
    x: &mut [f32],
    c: usize,
    hw: usize,
    num_groups: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) {
    let c_per_g = c / num_groups;
    let group_size = c_per_g * hw;
    let inv_n = 1.0 / (group_size as f64);
    for g in 0..num_groups {
        let c0 = g * c_per_g;
        let c1 = c0 + c_per_g;
        let slice = &x[c0 * hw..c1 * hw];
        let mut mean = 0.0f64;
        for &v in slice {
            mean += v as f64;
        }
        mean *= inv_n;
        let mut var = 0.0f64;
        for &v in slice {
            let d = v as f64 - mean;
            var += d * d;
        }
        let inv_std = (1.0 / ((var * inv_n) as f32 + eps).sqrt()) as f32;
        let mu = mean as f32;
        for ch in c0..c1 {
            let w = weight[ch];
            let b = bias[ch];
            let row = &mut x[ch * hw..(ch + 1) * hw];
            for v in row.iter_mut() {
                *v = (*v - mu) * inv_std * w + b;
            }
        }
    }
}

/// SE2d in-place over [c, hw].
#[allow(clippy::too_many_arguments)]
pub fn se2d_inplace(
    x: &mut [f32],
    c: usize,
    hw: usize,
    w1: &[f32],
    b1: &[f32],
    hidden: usize,
    w2: &[f32],
    b2: &[f32],
) {
    let inv_hw = 1.0 / (hw.max(1) as f32);
    let mut avg = vec![0f32; c];
    for ch in 0..c {
        let row = &x[ch * hw..(ch + 1) * hw];
        let mut s = 0f32;
        for &v in row {
            s += v;
        }
        avg[ch] = s * inv_hw;
    }
    let mut h = vec![0f32; hidden];
    for i in 0..hidden {
        let wr = &w1[i * c..(i + 1) * c];
        let mut acc = b1[i];
        for j in 0..c {
            acc += wr[j] * avg[j];
        }
        h[i] = silu(acc);
    }
    for ch in 0..c {
        let wr = &w2[ch * hidden..(ch + 1) * hidden];
        let mut acc = b2[ch];
        for j in 0..hidden {
            acc += wr[j] * h[j];
        }
        let sc = sigmoid(acc);
        let row = &mut x[ch * hw..(ch + 1) * hw];
        for v in row.iter_mut() {
            *v *= sc;
        }
    }
}

/// Apply Rotary Position Embeddings in-place to `q` and `k` of layout [T, H * Dh].
pub fn apply_rope_inplace(q: &mut [f32], k: &mut [f32], t: usize, n_heads: usize, head_dim: usize, base: f32) {
    let half = head_dim / 2;
    let d = n_heads * head_dim;
    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let exp = (2 * i) as f32 / (head_dim as f32);
        inv_freq.push(1.0 / base.powf(exp));
    }
    for pos in 0..t {
        let p = pos as f32;
        for i in 0..half {
            let ang = p * inv_freq[i];
            let c = ang.cos();
            let s = ang.sin();
            for h in 0..n_heads {
                let off = pos * d + h * head_dim;
                let q1 = q[off + i];
                let q2 = q[off + half + i];
                q[off + i] = q1 * c - q2 * s;
                q[off + half + i] = q1 * s + q2 * c;

                let k1 = k[off + i];
                let k2 = k[off + half + i];
                k[off + i] = k1 * c - k2 * s;
                k[off + half + i] = k1 * s + k2 * c;
            }
        }
    }
}

/// Multi-Head Self-Attention with RoPE: input `u` [T, D] (already RMSNorm'd) -> [T, D].
#[allow(clippy::too_many_arguments)]
pub fn rope_mhsa(
    u: &[f32],
    t: usize,
    d: usize,
    n_heads: usize,
    rope_base: f32,
    weights: &crate::safetensors::Weights,
    wq_name: &str,
    wk_name: &str,
    wv_name: &str,
    wo_name: &str,
) -> Result<Vec<f32>, String> {
    let head_dim = d / n_heads;
    let mut q = weights.with_f32(wq_name, |wq| linear_rows(u, t, wq, None, d, d))?;
    let mut k = weights.with_f32(wk_name, |wk| linear_rows(u, t, wk, None, d, d))?;
    let v = weights.with_f32(wv_name, |wv| linear_rows(u, t, wv, None, d, d))?;
    apply_rope_inplace(&mut q, &mut k, t, n_heads, head_dim, rope_base);

    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut ctx = vec![0f32; t * d];
    let mut scores = vec![0f32; t * t];

    for h in 0..n_heads {
        // Extract contiguous [T, head_dim] slices for head h to use SGEMM
        let mut qh = vec![0f32; t * head_dim];
        let mut kh = vec![0f32; t * head_dim];
        let mut vh = vec![0f32; t * head_dim];
        for ti in 0..t {
            let src = ti * d + h * head_dim;
            let dst = ti * head_dim;
            qh[dst..dst + head_dim].copy_from_slice(&q[src..src + head_dim]);
            kh[dst..dst + head_dim].copy_from_slice(&k[src..src + head_dim]);
            vh[dst..dst + head_dim].copy_from_slice(&v[src..src + head_dim]);
        }

        // scores [T, T] = (qh @ kh^T) * scale
        unsafe {
            matrixmultiply::sgemm(
                t,
                head_dim,
                t,
                scale,
                qh.as_ptr(),
                head_dim as isize,
                1,
                kh.as_ptr(),
                1,
                head_dim as isize,
                0.0f32,
                scores.as_mut_ptr(),
                t as isize,
                1,
            );
        }

        // Softmax row-wise
        for ti in 0..t {
            softmax_inplace(&mut scores[ti * t..(ti + 1) * t]);
        }

        // out_h [T, head_dim] = scores @ vh
        let out_h = matmul_nn(&scores, &vh, t, t, head_dim);
        for ti in 0..t {
            let dst = ti * d + h * head_dim;
            let src = ti * head_dim;
            ctx[dst..dst + head_dim].copy_from_slice(&out_h[src..src + head_dim]);
        }
    }

    Ok(weights.with_f32(wo_name, |wo| linear_rows(&ctx, t, wo, None, d, d))?)
}

pub fn softmax_inplace(a: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    for &v in a.iter() {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0f32;
    for v in a.iter_mut() {
        *v = (*v - mx).exp();
        sum += *v;
    }
    let inv = 1.0 / sum;
    for v in a.iter_mut() {
        *v *= inv;
    }
}

pub fn softmax_rows(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = x.to_vec();
    for r in 0..rows {
        softmax_inplace(&mut out[r * cols..(r + 1) * cols]);
    }
    out
}

pub fn log_softmax_rows(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        let src = &x[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        let mut mx = f32::NEG_INFINITY;
        for &v in src {
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0f32;
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            let e = (s - mx).exp();
            *d = s - mx;
            sum += e;
        }
        let lse = sum.ln();
        for d in dst.iter_mut() {
            *d -= lse;
        }
    }
    out
}
