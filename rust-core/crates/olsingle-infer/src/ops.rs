//! 前向算子（batch=1 专用，全部 f32）。
//!
//! 布局约定：
//!   1D 特征图 [C, T]    -> idx = c * T + t
//!   2D 特征图 [C, H*W]  -> idx = c * (H*W) + h * W + w
//!   [rows, C]           -> idx = r * C + c   （fusion / spatial_proj 这类）
//!
//! 与 PyTorch 的对应关系写在每个函数上，方便逐一核对。

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn tanh(x: f32) -> f32 {
    x.tanh()
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// ncps 的 LeCun 激活：1.7159 * tanh(0.666 * x)
#[inline]
pub fn lecun_tanh(x: f32) -> f32 {
    1.7159 * (0.666 * x).tanh()
}

#[inline]
pub fn relu(x: f32) -> f32 {
    if x > 0.0 {
        x
    } else {
        0.0
    }
}

/// y = W x + b，W 形状 [n_out, n_in]（与 nn.Linear 一致）。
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

/// 原地：dst[i] += src[i]
/// 批量线性：x 视为 rows 行、每行 n_in 维，输出 rows 行 n_out 维。
/// 与 `linear` 的区别是逐个时间步施加同一组权重（序列模型必需）。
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

pub fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s;
    }
}

/// 原地：dst[i] *= src[i]
pub fn mul_inplace(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d *= *s;
    }
}

/// LayerNorm（对最后一维，逐 row）。对应 nn.LayerNorm(dim)。
pub fn layer_norm_rows(x: &mut [f32], rows: usize, dim: usize, g: &[f32], b: &[f32], eps: f32) {
    for r in 0..rows {
        let row = &mut x[r * dim..(r + 1) * dim];
        let mut mean = 0f32;
        for v in row.iter() {
            mean += *v;
        }
        mean /= dim as f32;
        let mut var = 0f32;
        for v in row.iter() {
            let d = *v - mean;
            var += d * d;
        }
        var /= dim as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..dim {
            row[i] = (row[i] - mean) * inv * g[i] + b[i];
        }
    }
}

/// BatchNorm1d 的 eval 行为，layout [rows, C]（对应 nn.BatchNorm1d(C) 接 [N, C]）。
#[allow(clippy::too_many_arguments)]
pub fn bn_last(
    x: &mut [f32],
    rows: usize,
    c: usize,
    g: &[f32],
    b: &[f32],
    mean: &[f32],
    var: &[f32],
    eps: f32,
) {
    for r in 0..rows {
        let base = r * c;
        for ch in 0..c {
            let inv = 1.0 / (var[ch] + eps).sqrt();
            x[base + ch] = (x[base + ch] - mean[ch]) * inv * g[ch] + b[ch];
        }
    }
}

/// BatchNorm2d 的 eval 行为，layout [C, H*W]。
#[allow(clippy::too_many_arguments)]
pub fn bn_channels(
    x: &mut [f32],
    c: usize,
    len: usize,
    g: &[f32],
    b: &[f32],
    mean: &[f32],
    var: &[f32],
    eps: f32,
) {
    for ch in 0..c {
        let inv = 1.0 / (var[ch] + eps).sqrt();
        let base = ch * len;
        for i in 0..len {
            x[base + i] = (x[base + i] - mean[ch]) * inv * g[ch] + b[ch];
        }
    }
}

/// 3x3 / 1x1 卷积（stride 1 或 2，padding = k/2），输入输出均为 [C, H*W]。
/// weight 形状 [c_out, c_in, k, k]。
///
/// 计算量大的时候按输出通道切分到多个线程（max 模型 stage1 约 2.5 亿 MAC，
/// 单线程要 120ms，多线程后可压到 20ms 以内）。
#[allow(clippy::too_many_arguments)]
pub fn conv2d(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
    bias: Option<&[f32]>,
) -> (Vec<f32>, usize, usize) {
    conv2d_hw(x, c_in, h, w, weight, c_out, k, stride, stride, pad, bias)
}

/// 2D 卷积（支持各向异性步长 stride_h, stride_w，如整行模型的 (2, 1)），输入输出均为 [C, H*W]。
#[allow(clippy::too_many_arguments)]
pub fn conv2d_hw(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    c_out: usize,
    k: usize,
    stride_h: usize,
    stride_w: usize,
    pad: usize,
    bias: Option<&[f32]>,
) -> (Vec<f32>, usize, usize) {
    let h_out = (h + 2 * pad - k) / stride_h + 1;
    let w_out = (w + 2 * pad - k) / stride_w + 1;
    let per = h_out * w_out;
    let mut y = vec![0f32; c_out * per];

    let work = c_out * c_in * k * k * per;

    if work > 200_000 {
        let kk = c_in * k * k;
        let mut col = vec![0f32; kk * per];
        for ci in 0..c_in {
            for kh in 0..k {
                for kw in 0..k {
                    let row = (ci * k + kh) * k + kw;
                    let obase = row * per;
                    for oh in 0..h_out {
                        let ih = oh * stride_h + kh;
                        if ih < pad || ih >= h + pad {
                            continue;
                        }
                        let ih = ih - pad;
                        let xrow = ci * h * w + ih * w;
                        for ow in 0..w_out {
                            let iw = ow * stride_w + kw;
                            if iw < pad || iw >= w + pad {
                                continue;
                            }
                            col[obase + oh * w_out + ow] = x[xrow + iw - pad];
                        }
                    }
                }
            }
        }
        unsafe {
            matrixmultiply::sgemm(
                c_out, kk, per,
                1.0f32,
                weight.as_ptr(), kk as isize, 1,
                col.as_ptr(), per as isize, 1,
                0.0f32,
                y.as_mut_ptr(), per as isize, 1,
            );
        }
        if let Some(b) = bias {
            for co in 0..c_out {
                let base = co * per;
                let bv = b[co];
                for i in 0..per {
                    y[base + i] += bv;
                }
            }
        }
        return (y, h_out, w_out);
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let nthreads = std::thread::available_parallelism()
            .map(|v| v.get())
            .unwrap_or(1)
            .min(c_out.max(1));
        if work > 2_000_000 && nthreads > 1 && c_out >= 4 {
            let chunk = c_out.div_ceil(nthreads);
            std::thread::scope(|sc| {
                for (ti, out_chunk) in y.chunks_mut(chunk * per).enumerate() {
                    let co_start = ti * chunk;
                    let nco = out_chunk.len() / per;
                    sc.spawn(move || {
                        conv_range(out_chunk, co_start, nco, x, c_in, h, w, weight,
                                   k, stride_h, stride_w, pad, per, h_out, w_out, bias);
                    });
                }
            });
            return (y, h_out, w_out);
        }
    }

    conv_range(&mut y, 0, c_out, x, c_in, h, w, weight, k, stride_h, stride_w, pad,
               per, h_out, w_out, bias);
    (y, h_out, w_out)
}

/// 计算 [co_start, co_start+nco) 这段输出通道，写入 out（按该段的相对下标）。
#[allow(clippy::too_many_arguments)]
fn conv_range(
    out: &mut [f32],
    co_start: usize,
    nco: usize,
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    weight: &[f32],
    k: usize,
    stride_h: usize,
    stride_w: usize,
    pad: usize,
    per: usize,
    h_out: usize,
    w_out: usize,
    bias: Option<&[f32]>,
) {
    for li in 0..nco {
        let co = co_start + li;
        let obase = li * per;
        let wbase = co * c_in * k * k;
        for oh in 0..h_out {
            for ow in 0..w_out {
                let mut acc = 0f32;
                for ci in 0..c_in {
                    let xbase = ci * h * w;
                    let kbase = wbase + ci * k * k;
                    for kh in 0..k {
                        let ih = oh * stride_h + kh;
                        if ih < pad || ih >= h + pad {
                            continue;
                        }
                        let ih = ih - pad;
                        let xrow = xbase + ih * w;
                        for kw in 0..k {
                            let iw = ow * stride_w + kw;
                            if iw < pad || iw >= w + pad {
                                continue;
                            }
                            acc += weight[kbase + kh * k + kw] * x[xrow + iw - pad];
                        }
                    }
                }
                if let Some(b) = bias {
                    acc += b[co];
                }
                out[obase + oh * w_out + ow] = acc;
            }
        }
    }
}

/// 原地 softmax（数值稳定版）。
pub fn softmax_inplace(a: &mut [f32]) {
    let mut mx = f32::NEG_INFINITY;
    for v in a.iter() {
        if *v > mx {
            mx = *v;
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

/// L2 归一化（对应 F.normalize(dim=-1)）。
pub fn l2_normalize(a: &mut [f32], eps: f32) {
    let mut n = 0f32;
    for v in a.iter() {
        n += *v * *v;
    }
    let inv = 1.0 / n.sqrt().max(eps);
    for v in a.iter_mut() {
        *v *= inv;
    }
}

/// GeMPool1d：x.clamp(min=eps).pow(p) 后按 mask 求均值，再 pow(1/p)。
/// 对应 GeMPool1d.forward(x, mask)。
#[allow(clippy::needless_range_loop)]
pub fn gem_pool_1d(x: &[f32], c: usize, t: usize, mask: &[f32], p: f32, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; c];
    let mut msum = 0f32;
    for i in 0..t {
        msum += mask[i];
    }
    let msum = msum.max(1.0);
    for ch in 0..c {
        let base = ch * t;
        let mut acc = 0f32;
        for i in 0..t {
            let v = x[base + i].max(eps).powf(p);
            acc += v * mask[i];
        }
        out[ch] = (acc / msum).powf(1.0 / p);
    }
    out
}

/// GeMPool2d：对 H,W 求均值（无 mask）。
#[allow(clippy::needless_range_loop)]
pub fn gem_pool_2d(x: &[f32], c: usize, hw: usize, p: f32, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; c];
    for ch in 0..c {
        let base = ch * hw;
        let mut acc = 0f32;
        for i in 0..hw {
            acc += x[base + i].max(eps).powf(p);
        }
        out[ch] = (acc / hw as f32).powf(1.0 / p);
    }
    out
}

/// 矩阵向量乘：protos [n, e] 的每一行与 vec[e] 做点积 -> [n]。
pub fn matvec(protos: &[f32], vec: &[f32], n: usize, e: usize) -> Vec<f32> {
    let mut out = vec![0f32; n];
    for r in 0..n {
        let row = &protos[r * e..(r + 1) * e];
        let mut acc = 0f32;
        for i in 0..e {
            acc += row[i] * vec[i];
        }
        out[r] = acc;
    }
    out
}

/// 加权求和：attn[n] · protos[n, e] -> [e]（对应 matmul(proto_attn, protos)）。
#[allow(clippy::needless_range_loop)]
pub fn weighted_rows(attn: &[f32], protos: &[f32], n: usize, e: usize) -> Vec<f32> {
    let mut out = vec![0f32; e];
    for r in 0..n {
        let a = attn[r];
        if a == 0.0 {
            continue;
        }
        let row = &protos[r * e..(r + 1) * e];
        for i in 0..e {
            out[i] += a * row[i];
        }
    }
    out
}

/// 原地逐通道缩放（SparseChannelGate）。
#[allow(clippy::needless_range_loop)]
pub fn channel_gate(x: &mut [f32], scale: &[f32], c: usize, len: usize) {
    for ch in 0..c {
        let base = ch * len;
        let s = scale[ch];
        for i in 0..len {
            x[base + i] *= s;
        }
    }
}

/// SE 模块的 channel 缩放（输入是 [C] 的 avg-pooled 向量）。
#[allow(clippy::needless_range_loop)]
pub fn se_scale(avg: &[f32], c: usize, hidden: usize, w1: &[f32], w2: &[f32]) -> Vec<f32> {
    let mut h = vec![0f32; hidden];
    for i in 0..hidden {
        let row = &w1[i * c..(i + 1) * c];
        let mut acc = 0f32;
        for j in 0..c {
            acc += row[j] * avg[j];
        }
        h[i] = silu(acc);
    }
    let mut s = vec![0f32; c];
    for i in 0..c {
        let row = &w2[i * hidden..(i + 1) * hidden];
        let mut acc = 0f32;
        for j in 0..hidden {
            acc += row[j] * h[j];
        }
        s[i] = sigmoid(acc);
    }
    s
}
