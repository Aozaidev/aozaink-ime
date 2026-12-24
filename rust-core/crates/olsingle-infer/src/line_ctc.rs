//! line4_segctc 行识别模型：2D CNN 宽度序列 + 时序卷积 + BiGRU + CTC。
//!
//! 严格对应 port-bundle/model/line4_segctc.py 的 Line4SegCTC 推理路径：
//!   Single3DenseLineEncoder → temporal → rnn(BiGRU) → post_proj
//!   → center_head / classifier_logits → context_gate → engram → classifier_logits
//!   → CTC 贪心解码
//!
//! 与单字模型的关键差异：
//!   * encoder 不做 attention pool，而是**沿高度维取均值**保留宽度轴作为 CTC 时间步
//!   * global 分支宽度只有 local 的 1/4，需要线性插值上采样
//!   * 分类头带 `logit_bias`（blank 位有正偏置）
//!   * e n g r a m mix 只由 `engram_mix_logit` 决定，**没有**置信度调制
//!   * 输出是 [T, V] 序列 + CTC 路径，不是单个向量

use crate::cnn::{bn1d, bn2d, forward_stages};
use crate::config::Config;
use crate::ops::*;
use crate::safetensors::Weights;
use crate::seq_ops::*;
use crate::sequence::gru_bidirectional;

const NORM_EPS: f32 = 1e-12;
const BN_EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-5;

pub struct LineCtcModel {
    pub cfg: Config,
    pub w: Weights,
}

pub struct LineOutput {
    /// CTC 时间步数
    pub t: usize,
    /// 词表大小（含 blank=0）
    pub v: usize,
    /// fused 后的字符 logits，[T, V] 时间主序
    pub char_logits: Vec<f32>,
    /// context_gate 之前视觉分支的 logits，[T, V]
    pub visual_logits: Vec<f32>,
    /// 中心度 aux 输出，[T]
    pub center_logits: Vec<f32>,
    /// CTC 贪心解码结果（已去 blank、合并重复）
    pub ctc_path: Vec<u32>,
}

impl LineCtcModel {
    pub fn load(dir: &str) -> Result<Self, String> {
        let cfg = Config::load(&format!("{dir}/config.bin"))?;
        let w = Weights::load(&format!("{dir}/model.safetensors"))?;
        Self::from_parts(cfg, w)
    }

    pub fn from_bytes(cfg_bytes: &[u8], weights_bytes: Vec<u8>) -> Result<Self, String> {
        let cfg = Config::from_bytes(cfg_bytes)?;
        let w = Weights::from_bytes(weights_bytes)?;
        Self::from_parts(cfg, w)
    }

    fn from_parts(cfg: Config, mut w: Weights) -> Result<Self, String> {
        if cfg.arch != 2 {
            return Err(format!("arch={} 不是行识别模型（应为 2）", cfg.arch));
        }
        {
            let n = cfg.num_glyphs;
            let e = cfg.embed_dim;
            let protos = w.f32_mut("shared_weight")?;
            for r in 0..n {
                l2_normalize(&mut protos[r * e..(r + 1) * e], NORM_EPS);
            }
        }
        Ok(LineCtcModel { cfg, w })
    }

    #[inline]
    fn g(&self, name: &str) -> Result<&[f32], String> {
        self.w.f32(name)
    }

    #[inline]
    fn gf(&self, name: &str) -> Result<f32, String> {
        Ok(self.w.f32(name)?[0])
    }

    /// TemporalDepthwiseBlock: x + block(x)，x 形状 [c, t]（通道主序）。
    fn temporal_block(
        &self,
        x: &[f32],
        c: usize,
        t: usize,
        prefix: &str,
        k: usize,
        dil: usize,
    ) -> Result<Vec<f32>, String> {
        let pad = (k / 2) * dil;
        let (mut y, ty) =
            conv1d_depthwise(x, c, t, self.g(&format!("{prefix}.0.weight"))?, k, pad, dil);
        if ty != t {
            return Err(format!("conv1d 时间维 {ty} != {t}"));
        }
        bn_channels(
            &mut y,
            c,
            ty,
            self.g(&format!("{prefix}.1.weight"))?,
            self.g(&format!("{prefix}.1.bias"))?,
            self.g(&format!("{prefix}.1.running_mean"))?,
            self.g(&format!("{prefix}.1.running_var"))?,
            BN_EPS,
        );
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        let w3 = self.g(&format!("{prefix}.3.weight"))?;
        let c2 = self.w.shape(&format!("{prefix}.3.weight"))?[0];
        let y1 = conv1d_pointwise(&y, c, ty, w3, c2);
        let (mut y2, cc) = glu(&y1, c2, ty);
        bn_channels(
            &mut y2,
            cc,
            ty,
            self.g(&format!("{prefix}.5.weight"))?,
            self.g(&format!("{prefix}.5.bias"))?,
            self.g(&format!("{prefix}.5.running_mean"))?,
            self.g(&format!("{prefix}.5.running_var"))?,
            BN_EPS,
        );
        let mut out = x.to_vec();
        add_inplace(&mut out, &y2);
        Ok(out)
    }

    /// 一组 TemporalDepthwiseBlock 串联。dils 给出各层膨胀率。
    fn temporal_stack(
        &self,
        x: &[f32],
        c: usize,
        t: usize,
        prefix: &str,
        dils: &[usize],
        k: usize,
    ) -> Result<Vec<f32>, String> {
        let mut cur = x.to_vec();
        for (i, d) in dils.iter().enumerate() {
            cur = self.temporal_block(&cur, c, t, &format!("{prefix}.{i}.block"), k, *d)?;
        }
        Ok(cur)
    }

    /// classifier_logits: 逐时间步 normalize → protosᵀ * scale + logit_bias。
    fn classify(&self, q: &[f32], t: usize) -> Result<Vec<f32>, String> {
        let e = self.cfg.embed_dim;
        let n = self.cfg.num_glyphs;
        let protos = self.g("shared_weight")?;
        let scale = self.gf("classifier_scale")?.max(1.0);
        let bias = self.g("logit_bias")?;
        let mut out = vec![0f32; t * n];
        for ti in 0..t {
            let mut row = q[ti * e..(ti + 1) * e].to_vec();
            l2_normalize(&mut row, NORM_EPS);
            let mut lg = matvec(protos, &row, n, e);
            for (j, v) in lg.iter_mut().enumerate() {
                *v = *v * scale + bias[j];
            }
            out[ti * n..(ti + 1) * n].copy_from_slice(&lg);
        }
        Ok(out)
    }

    /// CenterHead: LayerNorm → Linear(e,e,no bias) → SiLU → Linear(e,1)
    fn center_head(&self, q: &[f32], t: usize) -> Result<Vec<f32>, String> {
        let e = self.cfg.embed_dim;
        let p = "center_head.net";
        let mut x = q.to_vec();
        layer_norm_rows(
            &mut x,
            t,
            e,
            self.g(&format!("{p}.0.weight"))?,
            self.g(&format!("{p}.0.bias"))?,
            LN_EPS,
        );
        let mut y = linear_rows(&x, t, self.g(&format!("{p}.1.weight"))?, None, e, e);
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        let out = linear_rows(
            &y,
            t,
            self.g(&format!("{p}.4.weight"))?,
            Some(self.g(&format!("{p}.4.bias"))?),
            e,
            1,
        );
        y.clear();
        Ok(out)
    }

    /// ContextPriorGate：用视觉 token 概率读字符嵌入表，弱门控注入视觉嵌入。
    fn context_gate(&self, q: &[f32], visual_logits: &[f32], t: usize) -> Result<Vec<f32>, String> {
        let e = self.cfg.embed_dim;
        let n = self.cfg.num_glyphs;
        let cd = self.cfg.context_dim;
        let p = "context_gate";
        let char_emb = self.g(&format!("{p}.char_embedding"))?;

        // probs[t] = softmax(visual_logits[t]) ; soft_tokens[t] = probs[t] @ char_emb
        let mut soft = vec![0f32; t * cd];
        let mut probs = vec![0f32; n];
        for ti in 0..t {
            probs.copy_from_slice(&visual_logits[ti * n..(ti + 1) * n]);
            softmax_inplace(&mut probs);
            let mut acc = vec![0f32; cd];
            for (j, pv) in probs.iter().enumerate() {
                if *pv == 0.0 {
                    continue;
                }
                let row = &char_emb[j * cd..(j + 1) * cd];
                for (k, rv) in row.iter().enumerate() {
                    acc[k] += pv * rv;
                }
            }
            soft[ti * cd..(ti + 1) * cd].copy_from_slice(&acc);
        }

        // context = visual_to_context(q) + soft_tokens
        let v2c = linear_rows(
            q,
            t,
            self.g(&format!("{p}.visual_to_context.weight"))?,
            None,
            e,
            cd,
        );
        let mut context = vec![0f32; t * cd];
        for i in 0..t * cd {
            context[i] = v2c[i] + soft[i];
        }
        soft.clear();

        // 转到通道主序做时序卷积，再转回
        let mut ctx_cm = vec![0f32; cd * t];
        for ti in 0..t {
            for k in 0..cd {
                ctx_cm[k * t + ti] = context[ti * cd + k];
            }
        }
        let ctx_cm = self.temporal_stack(&ctx_cm, cd, t, &format!("{p}.temporal"), &[1, 2], 3)?;
        let mut context = vec![0f32; t * cd];
        for ti in 0..t {
            for k in 0..cd {
                context[ti * cd + k] = ctx_cm[k * t + ti];
            }
        }

        // context_to_visual: Linear(cd→e, no bias) → LayerNorm(e)
        let mut cv = linear_rows(
            &context,
            t,
            self.g(&format!("{p}.context_to_visual.0.weight"))?,
            None,
            cd,
            e,
        );
        context.clear();
        layer_norm_rows(
            &mut cv,
            t,
            e,
            self.g(&format!("{p}.context_to_visual.1.weight"))?,
            self.g(&format!("{p}.context_to_visual.1.bias"))?,
            LN_EPS,
        );

        // gate = max_gate * sigmoid(Linear(2e→1)(cat[q, cv]))
        let gw = self.g(&format!("{p}.gate.weight"))?;
        let gb = self.g(&format!("{p}.gate.bias"))?[0];
        let max_gate = self.cfg.context_max_gate;
        let mut out = vec![0f32; t * e];
        for ti in 0..t {
            let mut acc = gb;
            for k in 0..e {
                acc += gw[k] * q[ti * e + k];
            }
            for k in 0..e {
                acc += gw[e + k] * cv[ti * e + k];
            }
            let gate = max_gate * sigmoid(acc);
            for k in 0..e {
                out[ti * e + k] = q[ti * e + k] + gate * cv[ti * e + k];
            }
            l2_normalize(&mut out[ti * e..(ti + 1) * e], NORM_EPS);
        }
        Ok(out)
    }

    /// VerticalPositionPool（olline5 专用）：
    /// mean_over_height(x) + res_scale * proj(sum_h(softmax(attn_conv(x + vpos)) * (x + vpos)))
    fn vertical_position_pool(
        &self,
        feat_2d: &[f32],
        c: usize,
        h: usize,
        w: usize,
        prefix: &str,
    ) -> Result<Vec<f32>, String> {
        let mut mean_seq = mean_over_height(feat_2d, c, h, w);
        let vpos = self.g(&format!("{prefix}.vpos"))?;
        let vpos_h = self.w.shape(&format!("{prefix}.vpos"))?[2];
        if vpos_h != h {
            return Err(format!("{prefix}.vpos height {vpos_h} != {h}"));
        }

        let hw = h * w;
        let mut x_pos = feat_2d.to_vec();
        for ch in 0..c {
            for r in 0..h {
                let vp = vpos[ch * h + r];
                let row_off = ch * hw + r * w;
                for col in 0..w {
                    x_pos[row_off + col] += vp;
                }
            }
        }

        // attn_conv: 1x1 Conv2d(c -> 1, bias=True), softmax over h for each col
        let (mut attn, ah, aw) = conv2d(
            &x_pos,
            c,
            h,
            w,
            self.g(&format!("{prefix}.attn_conv.weight"))?,
            1,
            1,
            1,
            0,
            Some(self.g(&format!("{prefix}.attn_conv.bias"))?),
        );
        if ah != h || aw != w {
            return Err(format!("{prefix}.attn_conv shape mismatch"));
        }
        let mut col_buf = vec![0f32; h];
        for col in 0..w {
            for r in 0..h {
                col_buf[r] = attn[r * w + col];
            }
            softmax_inplace(&mut col_buf);
            for r in 0..h {
                attn[r * w + col] = col_buf[r];
            }
        }

        // v_seq[ch, col] = sum_r(x_pos[ch, r, col] * attn[r, col])
        let mut v_seq = vec![0f32; c * w];
        for ch in 0..c {
            let c_off = ch * hw;
            for r in 0..h {
                let r_off = c_off + r * w;
                let a_off = r * w;
                for col in 0..w {
                    v_seq[ch * w + col] += x_pos[r_off + col] * attn[a_off + col];
                }
            }
        }

        // proj: 1x1 Conv1d(c -> c, bias=False)
        let proj = conv1d_pointwise(&v_seq, c, w, self.g(&format!("{prefix}.proj.weight"))?, c);
        let res_scale = self.g(&format!("{prefix}.res_scale"))?;
        for ch in 0..c {
            let rs = res_scale[ch];
            for col in 0..w {
                mean_seq[ch * w + col] += rs * proj[ch * w + col];
            }
        }
        Ok(mean_seq)
    }

    /// 完整前向。image 形状 [in_chans, h, w]，w 为图像实际宽度（决定 CTC 时间步）。
    pub fn forward(&self, image: &[f32], h: usize, w: usize) -> Result<LineOutput, String> {
        let cfg = &self.cfg;
        let e = cfg.embed_dim;
        let n = cfg.num_glyphs;

        // ── encoder: 2D CNN → 宽度序列 ──
        let st = forward_stages(image, h, w, cfg, &self.w, "encoder")?;
        let (c2, c4) = (cfg.c2, cfg.c4);
        let local_ch = cfg.local_ch;

        let (mut lm, lh, lw) = conv2d(
            &st.local_map,
            c2,
            st.local_h,
            st.local_w,
            self.g("encoder.local_proj.0.weight")?,
            local_ch,
            1,
            1,
            0,
            None,
        );
        bn2d(&mut lm, local_ch, lh * lw, "encoder.local_proj.1", &self.w)?;
        for v in lm.iter_mut() {
            *v = silu(*v);
        }
        channel_gate(
            &mut lm,
            self.g("encoder.local_gate.scale")?,
            local_ch,
            lh * lw,
        );
        let local_seq = if cfg.has_vpool {
            self.vertical_position_pool(&lm, local_ch, lh, lw, "encoder.local_vpool")?
        } else {
            mean_over_height(&lm, local_ch, lh, lw)
        };
        lm.clear();

        let mut gm = st.global_map;
        let (gh, gw) = (st.global_h, st.global_w);
        channel_gate(&mut gm, self.g("encoder.global_gate.scale")?, c4, gh * gw);
        let global_seq = if cfg.has_vpool {
            self.vertical_position_pool(&gm, c4, gh, gw, "encoder.global_vpool")?
        } else {
            mean_over_height(&gm, c4, gh, gw)
        };
        gm.clear();

        let time_steps = lw;
        let global_seq = linear_interp(&global_seq, c4, gw, time_steps);

        // 逐时间步拼接 → fusion（对每个时间步施加同一个 MLP）
        let ch_in = local_ch + c4;
        let mut rows = vec![0f32; time_steps * ch_in];
        for ti in 0..time_steps {
            for k in 0..local_ch {
                rows[ti * ch_in + k] = local_seq[k * time_steps + ti];
            }
            for k in 0..c4 {
                rows[ti * ch_in + local_ch + k] = global_seq[k * time_steps + ti];
            }
        }

        let fch = cfg.fusion_ch;
        let mut y = linear_rows(
            &rows,
            time_steps,
            self.g("encoder.fusion.0.weight")?,
            None,
            ch_in,
            fch,
        );
        bn1d(&mut y, time_steps, fch, "encoder.fusion.1", &self.w)?;
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        let mut y = linear_rows(
            &y,
            time_steps,
            self.g("encoder.fusion.4.weight")?,
            None,
            fch,
            e,
        );
        bn1d(&mut y, time_steps, e, "encoder.fusion.5", &self.w)?;
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        let fgate = self.g("encoder.fusion_gate.scale")?;
        for ti in 0..time_steps {
            for k in 0..e {
                y[ti * e + k] *= fgate[k];
            }
        }
        rows.clear();

        // 保存编码器 L2 归一化残差（olline4/olline5 的 BiGRU 残差直通）
        let mut seq_res = if cfg.use_rnn_residual {
            let mut sr = y.clone();
            for ti in 0..time_steps {
                l2_normalize(&mut sr[ti * e..(ti + 1) * e], NORM_EPS);
            }
            Some(sr)
        } else {
            None
        };

        // ── temporal: 时序深度可分离卷积（通道主序）──
        let all_d = [
            cfg.temporal_d0,
            cfg.temporal_d1,
            cfg.temporal_d2,
            cfg.temporal_d3,
        ];
        let dils: Vec<usize> = all_d[..cfg.temporal_n.min(4)].to_vec();
        let mut cm = vec![0f32; e * time_steps];
        for ti in 0..time_steps {
            for k in 0..e {
                cm[k * time_steps + ti] = y[ti * e + k];
            }
        }
        let cm = self.temporal_stack(&cm, e, time_steps, "temporal", &dils, 5)?;
        let mut seq = vec![0f32; time_steps * e];
        for ti in 0..time_steps {
            for k in 0..e {
                seq[ti * e + k] = cm[k * time_steps + ti];
            }
        }

        // ── rnn: 多层双向 GRU（支持 1 层 line4/olline4 与 2 层 olline5） ──
        let hh = cfg.rnn_hidden;
        let n_layers = cfg.rnn_layers.max(1);
        let mut cur_dim = e;
        for layer in 0..n_layers {
            seq = gru_bidirectional(
                &seq,
                time_steps,
                cur_dim,
                hh,
                self.g(&format!("rnn.weight_ih_l{layer}"))?,
                self.g(&format!("rnn.weight_hh_l{layer}"))?,
                self.g(&format!("rnn.bias_ih_l{layer}"))?,
                self.g(&format!("rnn.bias_hh_l{layer}"))?,
                self.g(&format!("rnn.weight_ih_l{layer}_reverse"))?,
                self.g(&format!("rnn.weight_hh_l{layer}_reverse"))?,
                self.g(&format!("rnn.bias_ih_l{layer}_reverse"))?,
                self.g(&format!("rnn.bias_hh_l{layer}_reverse"))?,
            );
            cur_dim = hh * 2;
        }

        // ── post_proj: Linear(2H→e) → LayerNorm(e) (+ 可选 seq_res 残差) ──
        let mut query = linear_rows(
            &seq,
            time_steps,
            self.g("post_proj.0.weight")?,
            None,
            hh * 2,
            e,
        );
        layer_norm_rows(
            &mut query,
            time_steps,
            e,
            self.g("post_proj.1.weight")?,
            self.g("post_proj.1.bias")?,
            LN_EPS,
        );
        if let Some(sr) = seq_res.take() {
            add_inplace(&mut query, &sr);
        }
        for ti in 0..time_steps {
            l2_normalize(&mut query[ti * e..(ti + 1) * e], NORM_EPS);
        }

        // ── 头部分支 ──
        let center_logits = self.center_head(&query, time_steps)?;
        let visual_logits = self.classify(&query, time_steps)?;

        let (context_query, fused) = if cfg.context_enabled {
            let cq = self.context_gate(&query, &visual_logits, time_steps)?;
            // engram 读出
            let protos = self.g("shared_weight")?;
            let escale = self.gf("engram_scale")?.max(1.0);
            let mix = sigmoid(self.gf("engram_mix_logit")?);
            let mut readout = vec![0f32; time_steps * e];
            for ti in 0..time_steps {
                let mut q = cq[ti * e..(ti + 1) * e].to_vec();
                l2_normalize(&mut q, NORM_EPS);
                let mut pl = matvec(protos, &q, n, e);
                for v in pl.iter_mut() {
                    *v *= escale;
                }
                softmax_inplace(&mut pl);
                let mut ro = weighted_rows(&pl, protos, n, e);
                l2_normalize(&mut ro, NORM_EPS);
                readout[ti * e..(ti + 1) * e].copy_from_slice(&ro);
            }
            let mut fu = vec![0f32; time_steps * e];
            for i in 0..time_steps * e {
                fu[i] = (1.0 - mix) * cq[i] + mix * readout[i];
            }
            for ti in 0..time_steps {
                l2_normalize(&mut fu[ti * e..(ti + 1) * e], NORM_EPS);
            }
            (cq, fu)
        } else {
            // 无 context prior：context_query = query，engram 直接用 query
            let protos = self.g("shared_weight")?;
            let escale = self.gf("engram_scale")?.max(1.0);
            let mix = sigmoid(self.gf("engram_mix_logit")?);
            let mut readout = vec![0f32; time_steps * e];
            for ti in 0..time_steps {
                let mut q = query[ti * e..(ti + 1) * e].to_vec();
                l2_normalize(&mut q, NORM_EPS);
                let mut pl = matvec(protos, &q, n, e);
                for v in pl.iter_mut() {
                    *v *= escale;
                }
                softmax_inplace(&mut pl);
                let mut ro = weighted_rows(&pl, protos, n, e);
                l2_normalize(&mut ro, NORM_EPS);
                readout[ti * e..(ti + 1) * e].copy_from_slice(&ro);
            }
            let mut fu = vec![0f32; time_steps * e];
            for i in 0..time_steps * e {
                fu[i] = (1.0 - mix) * query[i] + mix * readout[i];
            }
            for ti in 0..time_steps {
                l2_normalize(&mut fu[ti * e..(ti + 1) * e], NORM_EPS);
            }
            (query.clone(), fu)
        };
        let _ = context_query;

        let char_logits = self.classify(&fused, time_steps)?;
        let ctc_path = ctc_greedy_decode(&char_logits, time_steps, n, 0);

        Ok(LineOutput {
            t: time_steps,
            v: n,
            char_logits,
            visual_logits,
            center_logits,
            ctc_path,
        })
    }
}
