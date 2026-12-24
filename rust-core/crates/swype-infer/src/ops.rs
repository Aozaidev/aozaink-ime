//! Core f32 tensor operators (upgraded with `rms_norm_rows`, `softplus`, `log_softmax_rows`).

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn tanh(x: f32) -> f32 {
    x.tanh()
}

/// Numerically stable softplus(x) = log(1 + exp(x)).
#[inline]
pub fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// Single-vector linear: y = W x + b, W shape [n_out, n_in].
pub fn linear(x: &[f32], w: &[f32], b: Option<&[f32]>, n_in: usize, n_out: usize) -> Vec<f32> {
    let mut y = vec![0f32; n_out];
    for o in 0..n_out {
        let row = &w[o * n_in..(o + 1) * n_in];
        let mut acc = 0f32;
        for i in 0..n_in {
            acc += row[i] * x[i];
        }
        if let Some(bb) = b {
            acc += bb[o];
        }
        y[o] = acc;
    }
    y
}

/// Batched linear over rows: x [rows, n_in] -> y [rows, n_out] using SGEMM when large enough.
pub fn linear_rows(
    x: &[f32],
    rows: usize,
    w: &[f32],
    b: Option<&[f32]>,
    n_in: usize,
    n_out: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; rows * n_out];
    if rows * n_in * n_out >= 4096 {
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
        let o = linear(&x[r * n_in..(r + 1) * n_in], w, b, n_in, n_out);
        out[r * n_out..(r + 1) * n_out].copy_from_slice(&o);
    }
    out
}

/// Root Mean Square Layer Normalization over the last dimension (NEW operator).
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

/// LayerNorm over the last dimension, row-by-row.
pub fn layer_norm_rows(x: &mut [f32], rows: usize, dim: usize, g: &[f32], b: &[f32], eps: f32) {
    let inv_dim = 1.0 / (dim as f32);
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut mean = 0f32;
        for &v in row.iter() {
            mean += v;
        }
        mean *= inv_dim;
        let mut var = 0f32;
        for &v in row.iter() {
            let d = v - mean;
            var += d * d;
        }
        let inv = 1.0 / (var * inv_dim + eps).sqrt();
        for i in 0..dim {
            row[i] = (row[i] - mean) * inv * g[i] + b[i];
        }
    }
}

pub fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s;
    }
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

/// Numerically stable log_softmax over each row of [rows, cols] (NEW operator).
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
