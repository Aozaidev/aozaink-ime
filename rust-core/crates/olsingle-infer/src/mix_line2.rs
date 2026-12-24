//! mixline2 双模态整行识别模型：双输入干 + 全链路 2D/1D Dual-Domain BN +
//! VerticalPositionPool + 2 层残差 BiGRU + ContextPriorGate + dynamic_candidate_engram。

use crate::cnn::{bn1d_dual, bn2d_dual, forward_stages_dual};
use crate::config::Config;
use crate::line_ctc::LineOutput;
use crate::ops::*;
use crate::safetensors::Weights;
use crate::seq_ops::*;
use crate::sequence::gru_bidirectional;

const NORM_EPS: f32 = 1e-12;
const BN_EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-5;

pub struct MixLine2Model {
    pub cfg: Config,
    pub w: Weights,
}

pub struct CandidateLineOutput {
    pub t: usize,
    pub k_plus_1: usize,
    pub cand_logits: Vec<f32>,
    pub cand_cosine: Vec<f32>,
    /// 已映射回原词表 ID（1..num_glyphs）的 CTC 贪心路径
    pub ctc_path: Vec<u32>,
}

impl MixLine2Model {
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
        if cfg.arch != 5 {
            return Err(format!("arch={} 不是 mixline2 模型（应为 5）", cfg.arch));
        }
        {
            let n = cfg.num_glyphs;
            let e = cfg.embed_dim;
            let protos = w.f32_mut("shared_weight")?;
            for r in 0..n {
                l2_normalize(&mut protos[r * e..(r + 1) * e], NORM_EPS);
            }
        }
        Ok(MixLine2Model { cfg, w })
    }

    #[inline]
    fn g(&self, name: &str) -> Result<&[f32], String> {
        self.w.f32(name)
    }

    #[inline]
    fn gf(&self, name: &str) -> Result<f32, String> {
        Ok(self.w.f32(name)?[0])
    }

    pub fn validate_modality(&self, modality: &str) -> Result<(&'static str, usize), String> {
        if modality.eq_ignore_ascii_case("online") {
            Ok(("online", self.cfg.in_chans))
        } else if modality.eq_ignore_ascii_case("offline") {
            Ok(("offline", self.cfg.offline_in_chans))
        } else {
            Err(format!("modality 必须是 'online' 或 'offline'，收到: {modality:?}"))
        }
    }

    fn temporal_block_dual(
        &self,
        x: &[f32],
        c: usize,
        t: usize,
        prefix: &str,
        modality: &str,
        k: usize,
        dil: usize,
    ) -> Result<Vec<f32>, String> {
        let pad = (k / 2) * dil;
        let (mut y, ty) = conv1d_depthwise(x, c, t, self.g(&format!("{prefix}.dw.weight"))?, k, pad, dil);
        if ty != t {
            return Err(format!("conv1d 时间维 {ty} != {t}"));
        }
        bn_channels(
            &mut y,
            c,
            ty,
            self.g(&format!("{prefix}.bn1.bn_{modality}.weight"))?,
            self.g(&format!("{prefix}.bn1.bn_{modality}.bias"))?,
            self.g(&format!("{prefix}.bn1.bn_{modality}.running_mean"))?,
            self.g(&format!("{prefix}.bn1.bn_{modality}.running_var"))?,
            BN_EPS,
        );
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        let w_pw = self.g(&format!("{prefix}.pw.weight"))?;
        let c2 = self.w.shape(&format!("{prefix}.pw.weight"))?[0];
        let y1 = conv1d_pointwise(&y, c, ty, w_pw, c2);
        let (mut y2, cc) = glu(&y1, c2, ty);
        bn_channels(
            &mut y2,
            cc,
            ty,
            self.g(&format!("{prefix}.bn2.bn_{modality}.weight"))?,
            self.g(&format!("{prefix}.bn2.bn_{modality}.bias"))?,
            self.g(&format!("{prefix}.bn2.bn_{modality}.running_mean"))?,
            self.g(&format!("{prefix}.bn2.bn_{modality}.running_var"))?,
            BN_EPS,
        );
        let mut out = x.to_vec();
        add_inplace(&mut out, &y2);
        Ok(out)
    }

    fn temporal_stack_dual(
        &self,
        x: &[f32],
        c: usize,
        t: usize,
        prefix: &str,
        modality: &str,
        dils: &[usize],
        k: usize,
    ) -> Result<Vec<f32>, String> {
        let mut cur = x.to_vec();
        for (i, d) in dils.iter().enumerate() {
            cur = self.temporal_block_dual(&cur, c, t, &format!("{prefix}.{i}"), modality, k, *d)?;
        }
        Ok(cur)
    }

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

    fn classify(&self, q: &[f32], t: usize) -> Result<Vec<f32>, String> {
        let e = self.cfg.embed_dim;
        let n = self.cfg.num_glyphs;
        let protos = self.g("shared_weight")?;
        let scale = self.gf("classifier_scale")?.clamp(1.0, 45.0);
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

    fn context_gate_dual(
        &self,
        q: &[f32],
        visual_logits: &[f32],
        t: usize,
        modality: &str,
    ) -> Result<Vec<f32>, String> {
        let e = self.cfg.embed_dim;
        let n = self.cfg.num_glyphs;
        let cd = self.cfg.context_dim;
        let p = "context_gate";
        let char_emb = self.g(&format!("{p}.char_embedding"))?;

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

        let v2c = linear_rows(q, t, self.g(&format!("{p}.visual_to_context.weight"))?, None, e, cd);
        let mut context = vec![0f32; t * cd];
        for i in 0..t * cd {
            context[i] = v2c[i] + soft[i];
        }
        soft.clear();

        let mut ctx_cm = vec![0f32; cd * t];
        for ti in 0..t {
            for k in 0..cd {
                ctx_cm[k * t + ti] = context[ti * cd + k];
            }
        }
        let ctx_cm = self.temporal_stack_dual(&ctx_cm, cd, t, &format!("{p}.temporal"), modality, &[1, 2], 3)?;
        let mut context = vec![0f32; t * cd];
        for ti in 0..t {
            for k in 0..cd {
                context[ti * cd + k] = ctx_cm[k * t + ti];
            }
        }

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

    /// 共享编码主干：encoder (DualBN + VPool) -> temporal (DualBN) -> 2层 BiGRU -> post_proj + seq_res -> [T, E]。
    pub fn encode_query(
        &self,
        image: &[f32],
        h: usize,
        w: usize,
        modality: &str,
    ) -> Result<(Vec<f32>, usize, &'static str), String> {
        let (mod_str, need_ch) = self.validate_modality(modality)?;
        if image.len() != need_ch * h * w {
            return Err(format!(
                "image len {} != {mod_str} expected {need_ch}x{h}x{w}",
                image.len()
            ));
        }
        let cfg = &self.cfg;
        let e = cfg.embed_dim;

        let st = forward_stages_dual(image, need_ch, h, w, cfg, &self.w, "encoder", mod_str, 1)?;
        let (c2, c4) = (cfg.c2, cfg.c4);
        let local_ch = cfg.local_ch;

        let (mut lm, lh, lw) = conv2d(
            &st.local_map,
            c2,
            st.local_h,
            st.local_w,
            self.g("encoder.local_proj_conv.weight")?,
            local_ch,
            1,
            1,
            0,
            None,
        );
        bn2d_dual(&mut lm, local_ch, lh * lw, "encoder.local_proj_bn", mod_str, &self.w)?;
        for v in lm.iter_mut() {
            *v = silu(*v);
        }
        channel_gate(&mut lm, self.g("encoder.local_gate.scale")?, local_ch, lh * lw);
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
        let mut y = linear_rows(&rows, time_steps, self.g("encoder.fusion_fc1.weight")?, None, ch_in, fch);
        bn1d_dual(&mut y, time_steps, fch, "encoder.fusion_bn1", mod_str, &self.w)?;
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        let mut y = linear_rows(&y, time_steps, self.g("encoder.fusion_fc2.weight")?, None, fch, e);
        bn1d_dual(&mut y, time_steps, e, "encoder.fusion_bn2", mod_str, &self.w)?;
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

        let mut seq_res = y.clone();
        for ti in 0..time_steps {
            l2_normalize(&mut seq_res[ti * e..(ti + 1) * e], NORM_EPS);
        }

        let all_d = [cfg.temporal_d0, cfg.temporal_d1, cfg.temporal_d2, cfg.temporal_d3];
        let dils: Vec<usize> = all_d[..cfg.temporal_n.min(4)].to_vec();
        let mut cm = vec![0f32; e * time_steps];
        for ti in 0..time_steps {
            for k in 0..e {
                cm[k * time_steps + ti] = y[ti * e + k];
            }
        }
        let cm = self.temporal_stack_dual(&cm, e, time_steps, "temporal", mod_str, &dils, 5)?;
        let mut seq = vec![0f32; time_steps * e];
        for ti in 0..time_steps {
            for k in 0..e {
                seq[ti * e + k] = cm[k * time_steps + ti];
            }
        }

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

        let mut query = linear_rows(&seq, time_steps, self.g("post_proj.0.weight")?, None, hh * 2, e);
        layer_norm_rows(
            &mut query,
            time_steps,
            e,
            self.g("post_proj.1.weight")?,
            self.g("post_proj.1.bias")?,
            LN_EPS,
        );
        add_inplace(&mut query, &seq_res);
        for ti in 0..time_steps {
            l2_normalize(&mut query[ti * e..(ti + 1) * e], NORM_EPS);
        }
        Ok((query, time_steps, mod_str))
    }

    pub fn forward(&self, image: &[f32], h: usize, w: usize, modality: &str) -> Result<LineOutput, String> {
        let (query, time_steps, mod_str) = self.encode_query(image, h, w, modality)?;
        let e = self.cfg.embed_dim;
        let n = self.cfg.num_glyphs;

        let center_logits = self.center_head(&query, time_steps)?;
        let visual_logits = self.classify(&query, time_steps)?;

        let cq = if self.cfg.context_enabled {
            self.context_gate_dual(&query, &visual_logits, time_steps, mod_str)?
        } else {
            query.clone()
        };

        let protos = self.g("shared_weight")?;
        let escale = self.gf("engram_scale")?.clamp(1.0, 40.0);
        let mix = sigmoid(self.gf("engram_mix_logit")?);
        let mut fused = vec![0f32; time_steps * e];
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
            let dst = &mut fused[ti * e..(ti + 1) * e];
            for k in 0..e {
                dst[k] = (1.0 - mix) * q[k] + mix * ro[k];
            }
            l2_normalize(dst, NORM_EPS);
        }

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

    fn read_candidates_seq(
        &self,
        seq: &[f32],
        time_steps: usize,
        candidate_ids: &[usize],
    ) -> Result<CandidateLineOutput, String> {
        if candidate_ids.is_empty() {
            return Err("candidate_ids must not be empty".into());
        }
        let cfg = &self.cfg;
        let e = cfg.embed_dim;
        let n = cfg.num_glyphs;
        let protos = self.g("shared_weight")?;
        let bias = self.g("logit_bias")?;

        let k_cand = candidate_ids.len();
        let k_plus_1 = k_cand + 1;
        let mut full_ids: Vec<usize> = Vec::with_capacity(k_plus_1);
        full_ids.push(0);
        for &cid in candidate_ids {
            if cid >= n {
                return Err(format!("candidate id {cid} >= num_glyphs {n}"));
            }
            full_ids.push(cid);
        }

        let nb_per = cfg.candidate_neighbors;
        let has_nb = nb_per > 0 && self.w.has("candidate_neighbor_ids");
        let nb_table = if has_nb {
            Some(self.w.i32("candidate_neighbor_ids")?)
        } else {
            None
        };

        let mut mem_ids: Vec<usize> = Vec::with_capacity(k_plus_1 + k_cand * if has_nb { nb_per } else { 0 });
        mem_ids.extend_from_slice(&full_ids);
        if let Some(tbl) = nb_table {
            for &cid in candidate_ids {
                let row = &tbl[cid * nb_per..(cid + 1) * nb_per];
                for &nid in row {
                    mem_ids.push((nid as usize).min(n - 1));
                }
            }
        }

        let m_len = mem_ids.len();
        let escale = self.gf("engram_scale")?.clamp(1.0, 40.0);
        let cscale = self.gf("classifier_scale")?.clamp(1.0, 45.0);
        let mix = sigmoid(self.gf("engram_mix_logit")?) * sigmoid(cfg.candidate_mix_scale_logit);
        let bg_bias = cfg.candidate_background_bias;

        let mut cand_logits = vec![0f32; time_steps * k_plus_1];
        let mut cand_cosine = vec![0f32; time_steps * k_plus_1];
        let mut scores = vec![0f32; m_len + 1];
        let mut q = vec![0f32; e];
        let mut ro = vec![0f32; e];
        let mut fused = vec![0f32; e];

        for ti in 0..time_steps {
            q.copy_from_slice(&seq[ti * e..(ti + 1) * e]);
            l2_normalize(&mut q, NORM_EPS);

            let mut max_s = f32::NEG_INFINITY;
            for (idx, &mid) in mem_ids.iter().enumerate() {
                let p = &protos[mid * e..(mid + 1) * e];
                let mut dot = 0f32;
                for k in 0..e {
                    dot += q[k] * p[k];
                }
                let s = dot * escale;
                if s > max_s {
                    max_s = s;
                }
                scores[idx] = s;
            }
            let mut lse_sum = 0f32;
            for &s in &scores[..m_len] {
                lse_sum += (s - max_s).exp();
            }
            scores[m_len] = max_s + lse_sum.ln() + bg_bias;
            softmax_inplace(&mut scores);

            let bg_w = scores[m_len];
            for k in 0..e {
                ro[k] = bg_w * q[k];
            }
            for (idx, &mid) in mem_ids.iter().enumerate() {
                let aw = scores[idx];
                let p = &protos[mid * e..(mid + 1) * e];
                for k in 0..e {
                    ro[k] += aw * p[k];
                }
            }
            l2_normalize(&mut ro, NORM_EPS);

            for k in 0..e {
                fused[k] = (1.0 - mix) * q[k] + mix * ro[k];
            }
            l2_normalize(&mut fused, NORM_EPS);

            let out_row_c = &mut cand_cosine[ti * k_plus_1..(ti + 1) * k_plus_1];
            let out_row_l = &mut cand_logits[ti * k_plus_1..(ti + 1) * k_plus_1];
            for (j, &fid) in full_ids.iter().enumerate() {
                let p = &protos[fid * e..(fid + 1) * e];
                let mut dot = 0f32;
                for k in 0..e {
                    dot += fused[k] * p[k];
                }
                out_row_c[j] = dot;
                out_row_l[j] = dot * cscale + bias[fid];
            }
        }

        let local_path = ctc_greedy_decode(&cand_logits, time_steps, k_plus_1, 0);
        let ctc_path: Vec<u32> = local_path
            .into_iter()
            .filter_map(|loc| full_ids.get(loc as usize).map(|&id| id as u32))
            .collect();

        Ok(CandidateLineOutput {
            t: time_steps,
            k_plus_1,
            cand_logits,
            cand_cosine,
            ctc_path,
        })
    }

    /// 整行动态候选 Engram（candidate_only=true 跳过 7,367 全词表分支；false 则经过 context_gate）。
    pub fn forward_candidates(
        &self,
        image: &[f32],
        h: usize,
        w: usize,
        modality: &str,
        candidate_ids: &[usize],
        candidate_only: bool,
    ) -> Result<CandidateLineOutput, String> {
        let (query, time_steps, mod_str) = self.encode_query(image, h, w, modality)?;
        if candidate_only || !self.cfg.context_enabled {
            return self.read_candidates_seq(&query, time_steps, candidate_ids);
        }
        let visual_logits = self.classify(&query, time_steps)?;
        let cq = self.context_gate_dual(&query, &visual_logits, time_steps, mod_str)?;
        self.read_candidates_seq(&cq, time_steps, candidate_ids)
    }
}
