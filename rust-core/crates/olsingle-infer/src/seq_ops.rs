//! 1D 序列算子：conv1d(depthwise/dilation)、GLU、线性插值。
//!
//! 布局统一为 channel-major: x[c * t + i]，与 ops.rs 的 2D 约定一致。

/// 深度可分离 Conv1d（groups == channels, bias=False）。
/// weight 形状 [c, 1, k]；输出 [c, t_out]。
#[allow(clippy::too_many_arguments)]
pub fn conv1d_depthwise(
    x: &[f32],
    c: usize,
    t: usize,
    weight: &[f32],
    k: usize,
    pad: usize,
    dilation: usize,
) -> (Vec<f32>, usize) {
    let t_out = t + 2 * pad;
    let t_out = t_out.saturating_sub(dilation * (k - 1));
    let mut out = vec![0f32; c * t_out];
    for ch in 0..c {
        let xb = &x[ch * t..(ch + 1) * t];
        let wb = &weight[ch * k..(ch + 1) * k];
        let ob = &mut out[ch * t_out..(ch + 1) * t_out];
        for ti in 0..t_out {
            let mut acc = 0f32;
            for j in 0..k {
                let src = ti as isize + j as isize * dilation as isize - pad as isize;
                if src >= 0 && (src as usize) < t {
                    acc += xb[src as usize] * wb[j];
                }
            }
            ob[ti] = acc;
        }
    }
    (out, t_out)
}

/// 1x1 Conv1d（等价于按时间步的线性变换）。weight 形状 [c_out, c_in, 1]。
pub fn conv1d_pointwise(
    x: &[f32],
    c_in: usize,
    t: usize,
    weight: &[f32],
    c_out: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; c_out * t];
    for o in 0..c_out {
        let wb = &weight[o * c_in..(o + 1) * c_in];
        let ob = &mut out[o * t..(o + 1) * t];
        for (ci, w) in wb.iter().enumerate() {
            if *w == 0.0 {
                continue;
            }
            let xb = &x[ci * t..(ci + 1) * t];
            for ti in 0..t {
                ob[ti] += w * xb[ti];
            }
        }
    }
    out
}

/// GLU(dim=1)：前一半乘以后一半的 sigmoid。输入 [2c, t] -> 输出 [c, t]。
pub fn glu(x: &[f32], c2: usize, t: usize) -> (Vec<f32>, usize) {
    let c = c2 / 2;
    let mut out = vec![0f32; c * t];
    for ch in 0..c {
        let a = &x[ch * t..(ch + 1) * t];
        let b = &x[(ch + c) * t..(ch + c + 1) * t];
        let ob = &mut out[ch * t..(ch + 1) * t];
        for ti in 0..t {
            ob[ti] = a[ti] / (1.0 + (-b[ti]).exp());
        }
    }
    (out, c)
}

/// F.interpolate(mode="linear", align_corners=False) 沿时间轴重采样。
/// src 形状 [c, t_in] -> [c, t_out]。
pub fn linear_interp(x: &[f32], c: usize, t_in: usize, t_out: usize) -> Vec<f32> {
    if t_in == t_out {
        return x.to_vec();
    }
    let scale = t_in as f32 / t_out as f32;
    let mut pos = Vec::with_capacity(t_out);
    for d in 0..t_out {
        let src = (d as f32 + 0.5) * scale - 0.5;
        let s = src.max(0.0).min((t_in as f32) - 1.0);
        pos.push(s);
    }
    let mut out = vec![0f32; c * t_out];
    for ch in 0..c {
        let xb = &x[ch * t_in..(ch + 1) * t_in];
        let ob = &mut out[ch * t_out..(ch + 1) * t_out];
        for (d, s) in pos.iter().enumerate() {
            let i0 = s.floor() as usize;
            let i1 = (i0 + 1).min(t_in - 1);
            let frac = s - i0 as f32;
            ob[d] = xb[i0] * (1.0 - frac) + xb[i1] * frac;
        }
    }
    out
}

/// 沿高度维求均值：[c, h, w] -> [c, w]
pub fn mean_over_height(x: &[f32], c: usize, h: usize, w: usize) -> Vec<f32> {
    let mut out = vec![0f32; c * w];
    let inv = 1.0 / h as f32;
    for ch in 0..c {
        let base = ch * h * w;
        let ob = &mut out[ch * w..(ch + 1) * w];
        for hi in 0..h {
            let row = &x[base + hi * w..base + (hi + 1) * w];
            for wi in 0..w {
                ob[wi] += row[wi];
            }
        }
        for v in ob.iter_mut() {
            *v *= inv;
        }
    }
    out
}

/// CTC 贪心解码：逐帧 argmax，合并相邻重复，去掉 blank(0)。
pub fn ctc_greedy_decode(logits_t_v: &[f32], t: usize, v: usize, blank: usize) -> Vec<u32> {
    let mut out = Vec::new();
    let mut prev: isize = -1;
    for ti in 0..t {
        let row = &logits_t_v[ti * v..(ti + 1) * v];
        let mut best = 0usize;
        let mut bv = row[0];
        for (i, val) in row.iter().enumerate().skip(1) {
            if *val > bv {
                bv = *val;
                best = i;
            }
        }
        if best != prev as usize && best != blank {
            out.push(best as u32);
        }
        prev = best as isize;
    }
    out
}
