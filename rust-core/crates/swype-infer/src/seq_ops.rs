//! 1D sequence operators: dilated depthwise Conv1d w/ bias, SGEMM pointwise Conv1d w/ bias,
//! GLU, biased SE1d, CTC greedy decode, and lexicon-free CTC prefix beam search.

use std::collections::HashMap;

use crate::ops::{log_softmax_rows, sigmoid, silu};

pub const NEG_INF: f32 = -1e30;

#[inline]
pub fn log_add(a: f32, b: f32) -> f32 {
    if a <= NEG_INF * 0.5 {
        return b;
    }
    if b <= NEG_INF * 0.5 {
        return a;
    }
    if a > b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// Depthwise dilated Conv1d with optional bias (upgraded operator).
/// Layout: `x` [c, t], `weight` [c, k], `bias` [c] -> output [c, t_out].
#[allow(clippy::too_many_arguments)]
pub fn conv1d_depthwise_dilated(
    x: &[f32],
    c: usize,
    t: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    k: usize,
    pad: usize,
    dilation: usize,
) -> (Vec<f32>, usize) {
    let t_out = (t + 2 * pad).saturating_sub(dilation * (k - 1));
    let mut out = vec![0f32; c * t_out];
    for ch in 0..c {
        let xb = &x[ch * t..(ch + 1) * t];
        let wb = &weight[ch * k..(ch + 1) * k];
        let ob = &mut out[ch * t_out..(ch + 1) * t_out];
        let bv = bias.map(|b| b[ch]).unwrap_or(0.0);
        for ti in 0..t_out {
            let mut acc = bv;
            for j in 0..k {
                let src = ti as isize + (j * dilation) as isize - pad as isize;
                if src >= 0 && (src as usize) < t {
                    acc += xb[src as usize] * wb[j];
                }
            }
            ob[ti] = acc;
        }
    }
    (out, t_out)
}

/// Pointwise 1x1 Conv1d via SGEMM with optional bias (upgraded operator).
/// Layout: `x` [c_in, t], `weight` [c_out, c_in], `bias` [c_out] -> output [c_out, t].
pub fn conv1d_pointwise_sgemm(
    x: &[f32],
    c_in: usize,
    t: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    c_out: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; c_out * t];
    if c_out * c_in * t >= 4096 {
        unsafe {
            matrixmultiply::sgemm(
                c_out,
                c_in,
                t,
                1.0f32,
                weight.as_ptr(),
                c_in as isize,
                1,
                x.as_ptr(),
                t as isize,
                1,
                0.0f32,
                out.as_mut_ptr(),
                t as isize,
                1,
            );
        }
        if let Some(b) = bias {
            for co in 0..c_out {
                let bv = b[co];
                let row = &mut out[co * t..(co + 1) * t];
                for v in row.iter_mut() {
                    *v += bv;
                }
            }
        }
        return out;
    }
    for co in 0..c_out {
        let wb = &weight[co * c_in..(co + 1) * c_in];
        let ob = &mut out[co * t..(co + 1) * t];
        if let Some(b) = bias {
            let bv = b[co];
            for v in ob.iter_mut() {
                *v = bv;
            }
        }
        for (ci, &w) in wb.iter().enumerate() {
            let xb = &x[ci * t..(ci + 1) * t];
            for ti in 0..t {
                ob[ti] += w * xb[ti];
            }
        }
    }
    out
}

/// GLU(dim=1): splits [2*c, t] into halves (a, b) and computes a * sigmoid(b).
pub fn glu(x: &[f32], c2: usize, t: usize) -> (Vec<f32>, usize) {
    let c = c2 / 2;
    let mut out = vec![0f32; c * t];
    for ch in 0..c {
        let a = &x[ch * t..(ch + 1) * t];
        let b = &x[(ch + c) * t..(ch + c + 1) * t];
        let ob = &mut out[ch * t..(ch + 1) * t];
        for ti in 0..t {
            ob[ti] = a[ti] * sigmoid(b[ti]);
        }
    }
    (out, c)
}

/// Biased Squeeze-and-Excitation 1D (in-place scaling of [c, t]).
#[allow(clippy::too_many_arguments)]
pub fn se1d_biased(
    x: &mut [f32],
    c: usize,
    t: usize,
    w1: &[f32],
    b1: &[f32],
    hidden: usize,
    w2: &[f32],
    b2: &[f32],
) {
    let inv_t = 1.0 / (t.max(1) as f32);
    let mut avg = vec![0f32; c];
    for ch in 0..c {
        let row = &x[ch * t..(ch + 1) * t];
        let mut s = 0f32;
        for &v in row {
            s += v;
        }
        avg[ch] = s * inv_t;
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
        let row = &mut x[ch * t..(ch + 1) * t];
        for v in row.iter_mut() {
            *v *= sc;
        }
    }
}

/// Convert token IDs (1..26 -> 'a'..'z') to lowercase ASCII String.
pub fn ids_to_word(ids: &[u32]) -> String {
    let mut s = String::with_capacity(ids.len());
    for &id in ids {
        if (1..=26).contains(&id) {
            s.push((b'a' + (id as u8) - 1) as char);
        }
    }
    s
}

/// CTC greedy decode: per-frame argmax, collapse consecutive repeats, drop blank.
pub fn ctc_greedy_decode(logits_t_v: &[f32], t: usize, v: usize, blank: usize) -> Vec<u32> {
    let mut out = Vec::new();
    let mut prev: isize = -1;
    for ti in 0..t {
        let row = &logits_t_v[ti * v..(ti + 1) * v];
        let mut best = 0usize;
        let mut bv = row[0];
        for (i, &val) in row.iter().enumerate().skip(1) {
            if val > bv {
                bv = val;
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

/// Lexicon-free CTC prefix beam search returning top-K `(word, log_prob)` (NEW operator).
pub fn ctc_prefix_beam_search(
    logits_t_v: &[f32],
    t: usize,
    v: usize,
    beam_width: usize,
    blank: usize,
    topk: usize,
) -> Vec<(String, f32)> {
    let log_p = log_softmax_rows(logits_t_v, t, v);
    let mut beams: HashMap<Vec<u32>, (f32, f32)> = HashMap::new();
    beams.insert(Vec::new(), (0.0, NEG_INF));

    let k_prune = v.min(8);
    let mut order: Vec<usize> = (0..v).collect();

    for ti in 0..t {
        let row = &log_p[ti * v..(ti + 1) * v];
        order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal));
        let mut top_c: Vec<usize> = order[..k_prune].to_vec();
        if !top_c.contains(&blank) {
            top_c.push(blank);
        }

        let mut next_beams: HashMap<Vec<u32>, (f32, f32)> = HashMap::new();
        for (prefix, &(pb, pnb)) in &beams {
            let p_tot = log_add(pb, pnb);

            let lb = row[blank];
            let entry = next_beams.entry(prefix.clone()).or_insert((NEG_INF, NEG_INF));
            entry.0 = log_add(entry.0, p_tot + lb);

            let last = prefix.last().copied();
            for &c in &top_c {
                if c == blank {
                    continue;
                }
                let lc = row[c];
                let cu = c as u32;
                if last == Some(cu) {
                    let e_same = next_beams.entry(prefix.clone()).or_insert((NEG_INF, NEG_INF));
                    e_same.1 = log_add(e_same.1, pnb + lc);

                    let mut n_pref = prefix.clone();
                    n_pref.push(cu);
                    let e_ext = next_beams.entry(n_pref).or_insert((NEG_INF, NEG_INF));
                    e_ext.1 = log_add(e_ext.1, pb + lc);
                } else {
                    let mut n_pref = prefix.clone();
                    n_pref.push(cu);
                    let e_ext = next_beams.entry(n_pref).or_insert((NEG_INF, NEG_INF));
                    e_ext.1 = log_add(e_ext.1, p_tot + lc);
                }
            }
        }

        let mut scored: Vec<(Vec<u32>, (f32, f32), f32)> = next_beams
            .into_iter()
            .map(|(p, val)| {
                let s = log_add(val.0, val.1);
                (p, val, s)
            })
            .collect();
        scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(beam_width.max(1));
        beams = scored.into_iter().map(|(p, val, _)| (p, val)).collect();
    }

    let mut out: Vec<(String, f32)> = beams
        .into_iter()
        .map(|(p, (pb, pnb))| (ids_to_word(&p), log_add(pb, pnb)))
        .collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out.truncate(topk.max(1));
    out
}
