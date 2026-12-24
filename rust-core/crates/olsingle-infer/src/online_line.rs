//! olline1 在线手写多字/整行轨迹 CTC 模型（arch = 3）。
//!
//! 严格对应 `olline1/model.py::OllineCTCRecognizer(backbone='bigru')`：
//!   feats [T, in_dim=9]
//!   -> input_proj: Linear(in_dim->c1) + LayerNorm(c1) + SiLU
//!   -> transpose [c1, T]
//!   -> frontend: 4 × ResBlock1d (strides = [2, 1, 2, 1], kernel=5, pad=2, SE w/ bias)
//!   -> transpose [T', c2]
//!   -> gru: rnn_layers × BiGRU(hidden=rnn_hidden) + LayerNorm(2*rnn_hidden)
//!   -> head_proj: Linear(2*rnn_hidden->embed_dim) + LayerNorm + L2Normalize
//!   -> logits [T', V] = clamp(logit_scale, 5, 45) * (emb @ protos^T) + class_bias
//!   -> CTC greedy decode (blank = 0)

use crate::config::Config;
use crate::ops::*;
use crate::safetensors::Weights;
use crate::seq_ops::ctc_greedy_decode;
use crate::sequence::gru_bidirectional;

const NORM_EPS: f32 = 1e-12;
const BN_EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-5;

pub struct OnlineLineModel {
    pub cfg: Config,
    pub w: Weights,
}

pub struct OnlineLineOutput {
    pub t: usize,
    pub v: usize,
    /// [T', V] 行主序原始 logits（如需 log_probs 可在调用端做 log_softmax）
    pub logits: Vec<f32>,
    /// CTC 贪心解码后的类别 id 列表（已去 blank=0 并合并连续重复）
    pub ctc_path: Vec<u32>,
}

/// 1D 卷积（im2col + matrixmultiply::sgemm），布局 [c_in, t] -> [c_out, t_out]。
/// weight 形状 [c_out, c_in, k]，无 bias。
fn conv1d_sgemm(
    x: &[f32],
    c_in: usize,
    t: usize,
    weight: &[f32],
    c_out: usize,
    k: usize,
    stride: usize,
    pad: usize,
) -> (Vec<f32>, usize) {
    let t_out = (t + 2 * pad - k) / stride + 1;
    let kk = c_in * k;
    let mut col = vec![0f32; kk * t_out];
    for ci in 0..c_in {
        let xrow = &x[ci * t..(ci + 1) * t];
        for ki in 0..k {
            let crow = &mut col[(ci * k + ki) * t_out..(ci * k + ki + 1) * t_out];
            for to in 0..t_out {
                let src = (to * stride + ki) as isize - pad as isize;
                if src >= 0 && (src as usize) < t {
                    crow[to] = xrow[src as usize];
                }
            }
        }
    }
    let mut y = vec![0f32; c_out * t_out];
    unsafe {
        matrixmultiply::sgemm(
            c_out,
            kk,
            t_out,
            1.0f32,
            weight.as_ptr(),
            kk as isize,
            1,
            col.as_ptr(),
            t_out as isize,
            1,
            0.0f32,
            y.as_mut_ptr(),
            t_out as isize,
            1,
        );
    }
    (y, t_out)
}

/// 带 bias 的 SE1d（对应 olline1 ResBlock1d.se：AvgPool1d -> Conv1d(c,h,1,bias=True) -> SiLU -> Conv1d(h,c,1,bias=True) -> Sigmoid）。
fn apply_se1d_biased(
    x: &mut [f32],
    c: usize,
    t: usize,
    prefix: &str,
    wt: &Weights,
) -> Result<(), String> {
    let w1 = wt.f32(&format!("{prefix}.1.weight"))?;
    let b1 = wt.f32(&format!("{prefix}.1.bias"))?;
    let hidden = wt.shape(&format!("{prefix}.1.weight"))?[0];
    let w2 = wt.f32(&format!("{prefix}.3.weight"))?;
    let b2 = wt.f32(&format!("{prefix}.3.bias"))?;

    let mut avg = vec![0f32; c];
    let inv_t = 1.0 / (t.max(1) as f32);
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
    Ok(())
}

impl OnlineLineModel {
    pub fn load(dir: &str) -> Result<Self, String> {
        let cfg = Config::load(&format!("{dir}/config.bin"))?;
        let mut w = Weights::load(&format!("{dir}/model.safetensors"))?;
        if cfg.arch != 3 {
            return Err(format!("arch={} 不是在线轨迹行模型（应为 3）", cfg.arch));
        }
        let n = cfg.num_glyphs;
        let e = cfg.embed_dim;
        let protos = w.f32_mut("prototypes")?;
        for r in 0..n {
            l2_normalize(&mut protos[r * e..(r + 1) * e], NORM_EPS);
        }
        Ok(OnlineLineModel { cfg, w })
    }

    #[inline]
    fn g(&self, name: &str) -> Result<&[f32], String> {
        self.w.f32(name)
    }

    fn res_block_1d(
        &self,
        x: &[f32],
        c_in: usize,
        t: usize,
        c_out: usize,
        stride: usize,
        prefix: &str,
    ) -> Result<(Vec<f32>, usize), String> {
        let (mut y, t1) = conv1d_sgemm(
            x,
            c_in,
            t,
            self.g(&format!("{prefix}.conv1.weight"))?,
            c_out,
            5,
            stride,
            2,
        );
        bn_channels(
            &mut y,
            c_out,
            t1,
            self.g(&format!("{prefix}.bn1.weight"))?,
            self.g(&format!("{prefix}.bn1.bias"))?,
            self.g(&format!("{prefix}.bn1.running_mean"))?,
            self.g(&format!("{prefix}.bn1.running_var"))?,
            BN_EPS,
        );
        for v in y.iter_mut() {
            *v = silu(*v);
        }

        let (mut y2, t2) = conv1d_sgemm(
            &y,
            c_out,
            t1,
            self.g(&format!("{prefix}.conv2.weight"))?,
            c_out,
            5,
            1,
            2,
        );
        bn_channels(
            &mut y2,
            c_out,
            t2,
            self.g(&format!("{prefix}.bn2.weight"))?,
            self.g(&format!("{prefix}.bn2.bias"))?,
            self.g(&format!("{prefix}.bn2.running_mean"))?,
            self.g(&format!("{prefix}.bn2.running_var"))?,
            BN_EPS,
        );
        apply_se1d_biased(&mut y2, c_out, t2, &format!("{prefix}.se"), &self.w)?;

        let sc_w_name = format!("{prefix}.shortcut.0.weight");
        let sc = if self.w.has(&sc_w_name) {
            let (mut s, ts) = conv1d_sgemm(x, c_in, t, self.g(&sc_w_name)?, c_out, 1, stride, 0);
            bn_channels(
                &mut s,
                c_out,
                ts,
                self.g(&format!("{prefix}.shortcut.1.weight"))?,
                self.g(&format!("{prefix}.shortcut.1.bias"))?,
                self.g(&format!("{prefix}.shortcut.1.running_mean"))?,
                self.g(&format!("{prefix}.shortcut.1.running_var"))?,
                BN_EPS,
            );
            s
        } else {
            x.to_vec()
        };

        add_inplace(&mut y2, &sc);
        for v in y2.iter_mut() {
            *v = silu(*v);
        }
        Ok((y2, t2))
    }

    /// 前向推理：feats 为展平的 [t * in_dim] 行主序轨迹特征。
    pub fn forward(&self, feats: &[f32], t: usize) -> Result<OnlineLineOutput, String> {
        let in_dim = self.cfg.in_dim;
        if t == 0 || feats.len() != t * in_dim {
            return Err(format!(
                "feats.len()={} != t({}) * in_dim({})",
                feats.len(),
                t,
                in_dim
            ));
        }

        let c1 = self.cfg.c1;
        let c2 = self.cfg.c2;
        let h = self.cfg.rnn_hidden;
        let e = self.cfg.embed_dim;
        let v = self.cfg.num_glyphs;

        // 1. input_proj: [t, in_dim] -> [t, c1]
        let mut proj = linear_rows(
            feats,
            t,
            self.g("input_proj.0.weight")?,
            Some(self.g("input_proj.0.bias")?),
            in_dim,
            c1,
        );
        layer_norm_rows(
            &mut proj,
            t,
            c1,
            self.g("input_proj.1.weight")?,
            self.g("input_proj.1.bias")?,
            LN_EPS,
        );
        for val in proj.iter_mut() {
            *val = silu(*val);
        }

        // transpose [t, c1] -> [c1, t]
        let mut cur = vec![0f32; c1 * t];
        for ti in 0..t {
            for ch in 0..c1 {
                cur[ch * t + ti] = proj[ti * c1 + ch];
            }
        }

        // 2. frontend: 4 × ResBlock1d (strides 2, 1, 2, 1)
        let strides = [2usize, 1, 2, 1];
        let out_chs = [c1, c2, c2, c2];
        let mut cur_c = c1;
        let mut cur_t = t;
        let n_blocks = self.cfg.depth1.max(4);
        for bi in 0..n_blocks {
            let st = if bi < strides.len() { strides[bi] } else { 1 };
            let oc = if bi < out_chs.len() { out_chs[bi] } else { c2 };
            let (nx, nt) = self.res_block_1d(&cur, cur_c, cur_t, oc, st, &format!("frontend.{bi}"))?;
            cur = nx;
            cur_c = oc;
            cur_t = nt;
        }

        // transpose [c2, t'] -> [t', c2]
        let mut seq = vec![0f32; cur_t * cur_c];
        for ch in 0..cur_c {
            let row = &cur[ch * cur_t..(ch + 1) * cur_t];
            for ti in 0..cur_t {
                seq[ti * cur_c + ch] = row[ti];
            }
        }

        // 3. Multi-layer BiGRU + LayerNorm
        let mut rnn_in_dim = cur_c;
        for li in 0..self.cfg.rnn_layers {
            seq = gru_bidirectional(
                &seq,
                cur_t,
                rnn_in_dim,
                h,
                self.g(&format!("gru.weight_ih_l{li}"))?,
                self.g(&format!("gru.weight_hh_l{li}"))?,
                self.g(&format!("gru.bias_ih_l{li}"))?,
                self.g(&format!("gru.bias_hh_l{li}"))?,
                self.g(&format!("gru.weight_ih_l{li}_reverse"))?,
                self.g(&format!("gru.weight_hh_l{li}_reverse"))?,
                self.g(&format!("gru.bias_ih_l{li}_reverse"))?,
                self.g(&format!("gru.bias_hh_l{li}_reverse"))?,
            );
            rnn_in_dim = h * 2;
        }
        layer_norm_rows(
            &mut seq,
            cur_t,
            rnn_in_dim,
            self.g("seq_norm.weight")?,
            self.g("seq_norm.bias")?,
            LN_EPS,
        );

        // 4. head_proj: [t', 2*h] -> [t', e] + LayerNorm + L2Normalize
        let mut emb = linear_rows(
            &seq,
            cur_t,
            self.g("head_proj.0.weight")?,
            Some(self.g("head_proj.0.bias")?),
            rnn_in_dim,
            e,
        );
        layer_norm_rows(
            &mut emb,
            cur_t,
            e,
            self.g("head_proj.1.weight")?,
            self.g("head_proj.1.bias")?,
            LN_EPS,
        );
        for ti in 0..cur_t {
            l2_normalize(&mut emb[ti * e..(ti + 1) * e], NORM_EPS);
        }

        // 5. Cosine Prototype CTC Head via SGEMM:
        //    logits[cur_t, v] = scale * (emb[cur_t, e] @ protos[v, e]^T) + class_bias[v]
        let protos = self.g("prototypes")?;
        let bias = self.g("class_bias")?;
        let scale = self.cfg.classifier_scale.clamp(5.0, 45.0);
        let mut logits = vec![0f32; cur_t * v];
        unsafe {
            matrixmultiply::sgemm(
                cur_t,
                e,
                v,
                scale,
                emb.as_ptr(),
                e as isize,
                1,
                protos.as_ptr(),
                1,
                e as isize,
                0.0f32,
                logits.as_mut_ptr(),
                v as isize,
                1,
            );
        }
        for ti in 0..cur_t {
            let row = &mut logits[ti * v..(ti + 1) * v];
            for (dst, &b) in row.iter_mut().zip(bias.iter()) {
                *dst += b;
            }
        }

        let ctc_path = ctc_greedy_decode(&logits, cur_t, v, 0);
        Ok(OnlineLineOutput {
            t: cur_t,
            v,
            logits,
            ctc_path,
        })
    }
}
