//! 双向 GRU 前向，严格对齐 PyTorch `nn.GRU(batch_first=True, bidirectional=True)`。
//!
//! PyTorch 权重布局（gate 顺序 r, z, n）:
//!   weight_ih_l0 [3H, input]   weight_hh_l0 [3H, H]
//!   bias_ih_l0   [3H]          bias_hh_l0   [3H]
//! 反向层后缀 `_reverse`。
//!
//! 单元:
//!   gi = W_ih x + b_ih ;  gh = W_hh h + b_hh
//!   r = sigmoid(gi[0:H]  + gh[0:H])
//!   z = sigmoid(gi[H:2H] + gh[H:2H])
//!   n = tanh(gi[2H:3H] + r * gh[2H:3H])
//!   h = (1-z)*n + z*h

#[inline]
fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// 单个方向。x 形状 [t, input]，输出 [t, hidden]。
#[allow(clippy::too_many_arguments)]
pub fn gru_direction(
    x: &[f32],
    t: usize,
    input: usize,
    hidden: usize,
    w_ih: &[f32],
    w_hh: &[f32],
    b_ih: &[f32],
    b_hh: &[f32],
    reverse: bool,
) -> Vec<f32> {
    let g3 = 3 * hidden;
    let mut out = vec![0f32; t * hidden];
    let mut h = vec![0f32; hidden];
    let mut gh = vec![0f32; g3];

    // 一次性用 SGEMM 计算全部时间步的输入投影 gi_all[t, 3H] = x[t, input] @ w_ih[3H, input]^T
    let mut gi_all = vec![0f32; t * g3];
    if t > 0 {
        unsafe {
            matrixmultiply::sgemm(
                t,
                input,
                g3,
                1.0f32,
                x.as_ptr(),
                input as isize,
                1,
                w_ih.as_ptr(),
                1,
                input as isize,
                0.0f32,
                gi_all.as_mut_ptr(),
                g3 as isize,
                1,
            );
        }
    }

    for step in 0..t {
        let ti = if reverse { t - 1 - step } else { step };
        let gi = &gi_all[ti * g3..(ti + 1) * g3];
        // gh = W_hh @ h + b_hh (1 x H @ H x 3H via sgemm for AVX/FMA)
        unsafe {
            matrixmultiply::sgemm(
                1,
                hidden,
                g3,
                1.0f32,
                h.as_ptr(),
                hidden as isize,
                1,
                w_hh.as_ptr(),
                1,
                hidden as isize,
                0.0f32,
                gh.as_mut_ptr(),
                g3 as isize,
                1,
            );
        }
        // 逐元素更新
        for j in 0..hidden {
            let r = sigmoid(gi[j] + b_ih[j] + gh[j] + b_hh[j]);
            let z = sigmoid(gi[hidden + j] + b_ih[hidden + j] + gh[hidden + j] + b_hh[hidden + j]);
            let n = (gi[2 * hidden + j] + b_ih[2 * hidden + j] + r * (gh[2 * hidden + j] + b_hh[2 * hidden + j])).tanh();
            out[ti * hidden + j] = (1.0 - z) * n + z * h[j];
        }
        h.copy_from_slice(&out[ti * hidden..(ti + 1) * hidden]);
    }
    out
}

/// 双向：输出 [t, 2*hidden]，时间对齐为 concat(fwd_t, bwd_t)。
#[allow(clippy::too_many_arguments)]
pub fn gru_bidirectional(
    x: &[f32],
    t: usize,
    input: usize,
    hidden: usize,
    w_ih: &[f32],
    w_hh: &[f32],
    b_ih: &[f32],
    b_hh: &[f32],
    w_ih_rev: &[f32],
    w_hh_rev: &[f32],
    b_ih_rev: &[f32],
    b_hh_rev: &[f32],
) -> Vec<f32> {
    let fwd = gru_direction(x, t, input, hidden, w_ih, w_hh, b_ih, b_hh, false);
    let bwd = gru_direction(
        x, t, input, hidden, w_ih_rev, w_hh_rev, b_ih_rev, b_hh_rev, true,
    );
    let h2 = 2 * hidden;
    let mut out = vec![0f32; t * h2];
    for ti in 0..t {
        out[ti * h2..ti * h2 + hidden].copy_from_slice(&fwd[ti * hidden..(ti + 1) * hidden]);
        out[ti * h2 + hidden..(ti + 1) * h2].copy_from_slice(&bwd[ti * hidden..(ti + 1) * hidden]);
    }
    out
}
