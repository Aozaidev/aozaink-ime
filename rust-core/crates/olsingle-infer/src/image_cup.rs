//! aozaink/v2 离线单字模型：HanziResBackbone + SharedEngram 头。
//!
//! 对应 port-bundle/model/engram_v2_cup.py 的 SharedEngramCupModel 推理路径。
//! CNN 骨架逻辑在 cnn.rs，与行识别模型共用；这里只保留单字特有的
//! attention pool + GeM pool + fusion 三段。

use crate::cnn::{bn1d, bn2d, forward_stages};
use crate::config::Config;
use crate::head::engram_head;
use crate::ops::*;
use crate::safetensors::Weights;

pub struct ImageCupModel {
    pub cfg: Config,
    pub w: Weights,
}

impl ImageCupModel {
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
        if cfg.arch != 1 {
            return Err(format!("arch={} 不是图像单字模型（应为 1）", cfg.arch));
        }
        {
            let n = cfg.num_glyphs;
            let e = cfg.embed_dim;
            let protos = w.f32_mut("shared_weight")?;
            for r in 0..n {
                l2_normalize(&mut protos[r * e..(r + 1) * e], 1e-12);
            }
        }
        Ok(ImageCupModel { cfg, w })
    }

    #[inline]
    fn g(&self, name: &str) -> Result<&[f32], String> {
        self.w.f32(name)
    }

    /// AttentionPool2d：score=Conv1x1->BN->SiLU->Conv1x1，softmax over H*W，再按通道加权求和。
    fn attn_pool_2d(
        &self,
        x: &[f32],
        c: usize,
        h: usize,
        w: usize,
        prefix: &str,
    ) -> Result<Vec<f32>, String> {
        let w0 = self.g(&format!("{prefix}.0.weight"))?;
        let hid = self.w.shape(&format!("{prefix}.0.weight"))?[0];
        let (mut s, hh, ww) = conv2d(x, c, h, w, w0, hid, 1, 1, 0, None);
        bn2d(&mut s, hid, hh * ww, &format!("{prefix}.1"), &self.w)?;
        for v in s.iter_mut() {
            *v = silu(*v);
        }
        let (mut s, hh, ww) = conv2d(
            &s,
            hid,
            hh,
            ww,
            self.g(&format!("{prefix}.3.weight"))?,
            1,
            1,
            1,
            0,
            Some(self.g(&format!("{prefix}.3.bias"))?),
        );
        let hw = hh * ww;
        softmax_inplace(&mut s[..hw]);
        let mut out = vec![0f32; c];
        for ch in 0..c {
            let mut acc = 0f32;
            for i in 0..hw {
                acc += x[ch * hw + i] * s[i];
            }
            out[ch] = acc;
        }
        Ok(out)
    }

    /// 提取 L2 归一化前的骨干特征向量 [embed_dim]（支持 in_chans=1 离线或 in_chans=10 olsingle26）。
    pub fn forward_embedding(&self, image: &[f32], h: usize, w: usize) -> Result<Vec<f32>, String> {
        let cfg = &self.cfg;
        let st = forward_stages(image, h, w, cfg, &self.w, "backbone")?;
        let (c2, c4, e) = (cfg.c2, cfg.c4, cfg.embed_dim);
        let local_ch = cfg.local_ch;

        let (mut lm, lh, lw) = conv2d(
            &st.local_map,
            c2,
            st.local_h,
            st.local_w,
            self.g("backbone.local_proj.0.weight")?,
            local_ch,
            1,
            1,
            0,
            None,
        );
        bn2d(&mut lm, local_ch, lh * lw, "backbone.local_proj.1", &self.w)?;
        for v in lm.iter_mut() {
            *v = silu(*v);
        }
        channel_gate(
            &mut lm,
            self.g("backbone.local_gate.scale")?,
            local_ch,
            lh * lw,
        );
        let mut feat = self.attn_pool_2d(&lm, local_ch, lh, lw, "backbone.local_pool.score")?;

        let mut gb = st.global_map;
        channel_gate(
            &mut gb,
            self.g("backbone.global_gate.scale")?,
            c4,
            st.global_h * st.global_w,
        );
        let gp = self.g("backbone.global_pool.p")?[0].clamp(1.0, 6.0);
        let global_feat = gem_pool_2d(&gb, c4, st.global_h * st.global_w, gp, 1e-6);
        gb.clear();
        feat.extend_from_slice(&global_feat);

        let fin = feat.len();
        let fch = cfg.fusion_ch;
        let mut y = linear(&feat, self.g("backbone.fusion.0.weight")?, None, fin, fch);
        bn1d(&mut y, 1, fch, "backbone.fusion.1", &self.w)?;
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        let mut y = linear(&y, self.g("backbone.fusion.4.weight")?, None, fch, e);
        bn1d(&mut y, 1, e, "backbone.fusion.5", &self.w)?;
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        channel_gate(&mut y, self.g("backbone.fusion_gate.scale")?, e, 1);
        Ok(y)
    }

    /// 完整前向：图像 [in_chans, H, W] -> logits[num_glyphs]
    pub fn forward(&self, image: &[f32], h: usize, w: usize) -> Result<Vec<f32>, String> {
        let (logits, _) = self.forward_with_cosine(image, h, w)?;
        Ok(logits)
    }

    /// 完整前向，同时返回 (logits, cosine)，cosine 不受 classifier_scale 放大影响。
    pub fn forward_with_cosine(
        &self,
        image: &[f32],
        h: usize,
        w: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let cfg = &self.cfg;
        let y = self.forward_embedding(image, h, w)?;
        let out = engram_head(
            self.g("shared_weight")?,
            cfg.num_glyphs,
            cfg.embed_dim,
            &y,
            cfg.classifier_scale,
            cfg.engram_scale,
            cfg.engram_mix_logit,
            cfg.mix_confidence_weight,
        );
        let inv_scale = 1.0 / cfg.classifier_scale.max(1.0);
        let cosine: Vec<f32> = out.logits.iter().map(|&v| v * inv_scale).collect();
        Ok((out.logits, cosine))
    }

    /// 动态候选 Engram 前向（对应 olsingle26::read_candidates）：
    /// 仅在 [candidate_ids, 形近邻字, background拒识槽] 内读取 Engram 并只对 candidate_ids 分类！
    /// 返回 (cand_logits, cand_cosine)，长度均等于 candidate_ids.len()。
    pub fn forward_candidates(
        &self,
        image: &[f32],
        h: usize,
        w: usize,
        candidate_ids: &[usize],
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        if candidate_ids.is_empty() {
            return Err("candidate_ids must not be empty".into());
        }
        let cfg = &self.cfg;
        let e = cfg.embed_dim;
        let n = cfg.num_glyphs;
        let protos = self.g("shared_weight")?;

        let mut query = self.forward_embedding(image, h, w)?;
        l2_normalize(&mut query, 1e-12);

        // 构造 memory = [candidate_protos, neighbor_protos]
        let k_cand = candidate_ids.len();
        let nb_per = cfg.candidate_neighbors;
        let has_nb = nb_per > 0 && self.w.has("candidate_neighbor_ids");
        let nb_table = if has_nb {
            Some(self.w.i32("candidate_neighbor_ids")?)
        } else {
            None
        };

        let mut mem_ids: Vec<usize> = Vec::with_capacity(k_cand * (1 + if has_nb { nb_per } else { 0 }));
        for &cid in candidate_ids {
            if cid >= n {
                return Err(format!("candidate id {cid} >= num_glyphs {n}"));
            }
            mem_ids.push(cid);
        }
        if let Some(tbl) = nb_table {
            for &cid in candidate_ids {
                let row = &tbl[cid * nb_per..(cid + 1) * nb_per];
                for &nid in row {
                    mem_ids.push((nid as usize).min(n - 1));
                }
            }
        }

        let m_len = mem_ids.len();
        let escale = cfg.engram_scale.max(1.0);
        let mut scores = Vec::with_capacity(m_len + 1);
        let mut max_s = f32::NEG_INFINITY;
        for &mid in &mem_ids {
            let p = &protos[mid * e..(mid + 1) * e];
            let mut dot = 0f32;
            for i in 0..e {
                dot += query[i] * p[i];
            }
            let s = dot * escale;
            if s > max_s {
                max_s = s;
            }
            scores.push(s);
        }
        // background = logsumexp(scores) + candidate_background_bias
        let mut lse_sum = 0f32;
        for &s in &scores {
            lse_sum += (s - max_s).exp();
        }
        let bg = max_s + lse_sum.ln() + cfg.candidate_background_bias;
        scores.push(bg);
        softmax_inplace(&mut scores);

        // readout = normalize(sum(attn[:-1] * memory) + attn[-1] * query)
        let bg_w = scores[m_len];
        let mut readout = vec![0f32; e];
        for i in 0..e {
            readout[i] = bg_w * query[i];
        }
        for (idx, &mid) in mem_ids.iter().enumerate() {
            let aw = scores[idx];
            let p = &protos[mid * e..(mid + 1) * e];
            for i in 0..e {
                readout[i] += aw * p[i];
            }
        }
        l2_normalize(&mut readout, 1e-12);

        let mut conf = 0f32;
        for &aw in &scores[..k_cand] {
            if aw > conf {
                conf = aw;
            }
        }
        let mix = sigmoid(cfg.engram_mix_logit + cfg.mix_confidence_weight * (conf - 0.15))
            * sigmoid(cfg.candidate_mix_scale_logit);
        let mut fused = vec![0f32; e];
        for i in 0..e {
            fused[i] = (1.0 - mix) * query[i] + mix * readout[i];
        }
        l2_normalize(&mut fused, 1e-12);

        let cscale = cfg.classifier_scale.max(1.0);
        let mut cand_cos = Vec::with_capacity(k_cand);
        let mut cand_logits = Vec::with_capacity(k_cand);
        for &cid in candidate_ids {
            let p = &protos[cid * e..(cid + 1) * e];
            let mut dot = 0f32;
            for i in 0..e {
                dot += fused[i] * p[i];
            }
            cand_cos.push(dot);
            cand_logits.push(dot * cscale);
        }
        Ok((cand_logits, cand_cos))
    }
}
