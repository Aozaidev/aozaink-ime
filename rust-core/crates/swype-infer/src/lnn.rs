//! Time-aware continuous-time Liquid Neural Network (`Bi-LiquidCfC`) operator (NEW module).
//!
//! Strictly mirrors `swype/model.py::LiquidCfCCell`:
//!   xp[t]   = x_proj(x[t])                      (batched via SGEMM across all T)
//!   bb      = silu(xp[t] + h_proj(h))
//!   gates   = head(bb)                          (size 5 * hidden: f1, f2, ta, tb, raw_rate)
//!   ti_gate = sigmoid(ta * dt[t] + tb)
//!   target  = tanh(f1) * (1 - ti_gate) + ti_gate * tanh(f2)
//!   decay   = exp(-softplus(raw_rate) * dt[t])
//!   h       = decay * h + (1 - decay) * target

use crate::ops::{linear_rows, sigmoid, silu, softplus};

/// Single-direction LiquidCfC over sequence `x` [t, d_in] with per-step `dt` [t].
/// Returns [t, hidden].
#[allow(clippy::too_many_arguments)]
pub fn liquid_cfc_direction(
    x: &[f32],
    dt: &[f32],
    t: usize,
    d_in: usize,
    hidden: usize,
    bb_dim: usize,
    x_proj_w: &[f32],
    x_proj_b: &[f32],
    h_proj_w: &[f32],
    head_w: &[f32],
    head_b: &[f32],
    reverse: bool,
) -> Vec<f32> {
    let xp_all = linear_rows(x, t, x_proj_w, Some(x_proj_b), d_in, bb_dim);
    let g5 = 5 * hidden;
    let mut out = vec![0f32; t * hidden];
    let mut h = vec![0f32; hidden];
    let mut bb = vec![0f32; bb_dim];
    let mut gates = vec![0f32; g5];

    for step in 0..t {
        let ti = if reverse { t - 1 - step } else { step };
        let xp = &xp_all[ti * bb_dim..(ti + 1) * bb_dim];

        // bb = silu(xp[t] + h_proj @ h)
        for i in 0..bb_dim {
            let wr = &h_proj_w[i * hidden..(i + 1) * hidden];
            let mut acc = xp[i];
            for j in 0..hidden {
                acc += wr[j] * h[j];
            }
            bb[i] = silu(acc);
        }

        // gates = head_w @ bb + head_b
        for i in 0..g5 {
            let wr = &head_w[i * bb_dim..(i + 1) * bb_dim];
            let mut acc = head_b[i];
            for j in 0..bb_dim {
                acc += wr[j] * bb[j];
            }
            gates[i] = acc;
        }

        let dt_t = dt[ti];
        let out_row = &mut out[ti * hidden..(ti + 1) * hidden];
        for j in 0..hidden {
            let f1 = gates[j];
            let f2 = gates[hidden + j];
            let ta = gates[2 * hidden + j];
            let tb = gates[3 * hidden + j];
            let raw_rate = gates[4 * hidden + j];
            let ti_gate = sigmoid(ta * dt_t + tb);
            let target = f1.tanh() * (1.0 - ti_gate) + ti_gate * f2.tanh();
            let decay = (-softplus(raw_rate) * dt_t).exp();
            let hj = decay * h[j] + (1.0 - decay) * target;
            h[j] = hj;
            out_row[j] = hj;
        }
    }
    out
}

/// Bidirectional LiquidCfC: returns concatenated `[t, 2 * hidden]` aligned by timestep.
#[allow(clippy::too_many_arguments)]
pub fn liquid_cfc_bidirectional(
    x: &[f32],
    dt: &[f32],
    t: usize,
    d_in: usize,
    hidden: usize,
    bb_dim: usize,
    fwd_xp_w: &[f32],
    fwd_xp_b: &[f32],
    fwd_hp_w: &[f32],
    fwd_head_w: &[f32],
    fwd_head_b: &[f32],
    bwd_xp_w: &[f32],
    bwd_xp_b: &[f32],
    bwd_hp_w: &[f32],
    bwd_head_w: &[f32],
    bwd_head_b: &[f32],
) -> Vec<f32> {
    let fwd = liquid_cfc_direction(
        x, dt, t, d_in, hidden, bb_dim, fwd_xp_w, fwd_xp_b, fwd_hp_w, fwd_head_w, fwd_head_b,
        false,
    );
    let bwd = liquid_cfc_direction(
        x, dt, t, d_in, hidden, bb_dim, bwd_xp_w, bwd_xp_b, bwd_hp_w, bwd_head_w, bwd_head_b,
        true,
    );
    let h2 = 2 * hidden;
    let mut out = vec![0f32; t * h2];
    for ti in 0..t {
        out[ti * h2..ti * h2 + hidden].copy_from_slice(&fwd[ti * hidden..(ti + 1) * hidden]);
        out[ti * h2 + hidden..(ti + 1) * h2].copy_from_slice(&bwd[ti * hidden..(ti + 1) * hidden]);
    }
    out
}
