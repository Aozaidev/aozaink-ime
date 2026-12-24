//! olsingle25 模型前向（CfC 时序主干 + 空间网格分支 + SharedEngram 头）。
//!
//! 严格对应 olsingle25/model.py 的推理路径：
//!   CfCTrajBackbone.forward → SpatialGridBranch.forward → _embed
//!   → read_engram → fused → classifier_logits
//! 所有超参来自 config.bin，张量来自 model.safetensors，零硬编码。

use crate::config::Config;
use crate::ops::*;
use crate::safetensors::Weights;

const BN_EPS: f32 = 1e-5;
const LN_EPS: f32 = 1e-5;
const NORM_EPS: f32 = 1e-12;

pub struct Model {
    pub cfg: Config,
    pub w: Weights,
}

impl Model {
    pub fn load(dir: &str) -> Result<Self, String> {
        let cfg = Config::load(&format!("{dir}/config.bin"))?;
        let mut w = Weights::load(&format!("{dir}/model.safetensors"))?;
        if !cfg.backbone_is_cfc {
            return Err("only the cfc backbone is implemented so far".into());
        }
        // 原型表归一化只做一次（加载时），避免每次推理都拷贝整张表。
        // 这既省 1.4~4.7MB 的推理峰值内存，也省一次完整内存拷贝。
        {
            let n = cfg.num_glyphs;
            let e = cfg.embed_dim;
            let protos = w.f32_mut("shared_weight")?;
            for r in 0..n {
                l2_normalize(&mut protos[r * e..(r + 1) * e], NORM_EPS);
            }
        }
        Ok(Model { cfg, w })
    }

    #[inline]
    fn g(&self, name: &str) -> Result<&[f32], String> {
        self.w.f32(name)
    }

    /// 单条轨迹推理。traj 长度 = t_len * in_dim，mask 长度 = t_len。
    /// 返回未归一化的 logits[num_glyphs]。
    pub fn forward(&self, traj: &[f32], mask: &[f32], t_len: usize) -> Result<Vec<f32>, String> {
        let temporal = self.temporal(traj, mask, t_len)?;
        let spatial_emb = if std::env::var("OL25_SKIP_SPATIAL").is_ok() {
            vec![0f32; self.cfg.embed_dim]
        } else {
            self.spatial(traj, mask, t_len)?
        };
        let mut embedding: Vec<f32> = temporal
            .iter()
            .zip(spatial_emb.iter())
            .map(|(a, b)| a + b)
            .collect();
        l2_normalize(&mut embedding, NORM_EPS);
        self.head(&embedding)
    }

    // ---------------- temporal: CfC ----------------
    pub fn temporal(&self, traj: &[f32], mask: &[f32], t_len: usize) -> Result<Vec<f32>, String> {
        let u = self.cfg.lnn_units;
        let e = self.cfg.embed_dim;
        let t = t_len;

        // input_proj + LayerNorm（逐时间步）
        let w_in = self.g("backbone.input_proj.weight")?;
        let b_in = self.g("backbone.input_proj.bias")?;
        let mut x = vec![0f32; t * u];
        for i in 0..t {
            let src = &traj[i * self.cfg.in_dim..(i + 1) * self.cfg.in_dim];
            let y = linear(src, w_in, Some(b_in), self.cfg.in_dim, u);
            x[i * u..(i + 1) * u].copy_from_slice(&y);
        }
        layer_norm_rows(
            &mut x,
            t,
            u,
            self.g("backbone.input_norm.weight")?,
            self.g("backbone.input_norm.bias")?,
            LN_EPS,
        );

        // CfC 参数
        let lstm_wi = self.g("backbone.cfc.lstm.input_map.weight")?;
        let lstm_bi = self.g("backbone.cfc.lstm.input_map.bias")?;
        let lstm_wr = self.g("backbone.cfc.lstm.recurrent_map.weight")?;
        let cfc_bb_w = self.g("backbone.cfc.rnn_cell.backbone.0.weight")?;
        let cfc_bb_b = self.g("backbone.cfc.rnn_cell.backbone.0.bias")?;
        let bu = self.w.shape("backbone.cfc.rnn_cell.backbone.0.weight")?[0];
        let ff1_w = self.g("backbone.cfc.rnn_cell.ff1.weight")?;
        let ff1_b = self.g("backbone.cfc.rnn_cell.ff1.bias")?;
        let ff2_w = self.g("backbone.cfc.rnn_cell.ff2.weight")?;
        let ff2_b = self.g("backbone.cfc.rnn_cell.ff2.bias")?;
        let ta_w = self.g("backbone.cfc.rnn_cell.time_a.weight")?;
        let ta_b = self.g("backbone.cfc.rnn_cell.time_a.bias")?;
        let tb_w = self.g("backbone.cfc.rnn_cell.time_b.weight")?;
        let tb_b = self.g("backbone.cfc.rnn_cell.time_b.bias")?;

        if !self.cfg.lnn_mixed_memory {
            return Err("lnn_mixed_memory=false 暂未实现".into());
        }

        let mut h = vec![0f32; u];
        let mut c = vec![0f32; u];
        let mut hidden = vec![0f32; u * t]; // [U, T] 通道优先
        let mut cat = vec![0f32; 2 * u];

        for ti in 0..t {
            let xt = &x[ti * u..(ti + 1) * u];
            // --- mixed memory: LSTM cell ---
            let z_in = linear(xt, lstm_wi, Some(lstm_bi), u, 4 * u);
            let z_rec = linear(&h, lstm_wr, None, u, 4 * u);
            let mut new_c = vec![0f32; u];
            let mut h_lstm = vec![0f32; u];
            for k in 0..u {
                let i_a = tanh(z_in[k] + z_rec[k]);
                let i_g = sigmoid(z_in[u + k] + z_rec[u + k]);
                let f_g = sigmoid(z_in[2 * u + k] + z_rec[2 * u + k] + 1.0);
                let o_g = sigmoid(z_in[3 * u + k] + z_rec[3 * u + k]);
                let cc = c[k] * f_g + i_a * i_g;
                new_c[k] = cc;
                h_lstm[k] = tanh(cc) * o_g;
            }
            c = new_c;

            // --- CfC cell ---
            cat[..u].copy_from_slice(xt);
            cat[u..].copy_from_slice(&h_lstm);
            let mut bb = linear(&cat, cfc_bb_w, Some(cfc_bb_b), 2 * u, bu);
            for v in bb.iter_mut() {
                *v = lecun_tanh(*v);
            }
            let f1 = linear(&bb, ff1_w, Some(ff1_b), bu, u);
            let f2 = linear(&bb, ff2_w, Some(ff2_b), bu, u);
            let taa = linear(&bb, ta_w, Some(ta_b), bu, u);
            let tbb = linear(&bb, tb_w, Some(tb_b), bu, u);
            for k in 0..u {
                let ti_f = sigmoid(taa[k] + tbb[k]);
                let a = tanh(f1[k]);
                let b = tanh(f2[k]);
                h[k] = a * (1.0 - ti_f) + ti_f * b;
            }
            for ch in 0..u {
                hidden[ch * t + ti] = h[ch];
            }
        }

        if std::env::var("OL25_DUMP_HIDDEN").is_ok() {
            let mut bytes = Vec::with_capacity(hidden.len() * 4);
            for v in &hidden {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let _ = std::fs::write("/tmp/ol25_hidden.bin", bytes);
        }

        // --- pooling ---
        let mut local = hidden.clone();
        channel_gate(&mut local, self.g("backbone.local_gate.scale")?, u, t);
        let attn_out = self.attn_pool_1d(&local, mask, u, t)?;

        let mut global = hidden.clone();
        channel_gate(&mut global, self.g("backbone.global_gate.scale")?, u, t);
        let gem_p = self.g("backbone.gem_pool.p")?[0].clamp(1.0, 6.0);
        let gem_out = gem_pool_1d(&global, u, t, mask, gem_p, 1e-6);

        let mut feat = Vec::with_capacity(2 * u);
        feat.extend_from_slice(&attn_out);
        feat.extend_from_slice(&gem_out);

        // --- fusion: Linear -> BN -> SiLU -> Linear -> BN -> SiLU -> gate ---
        let fc = self.w.shape("backbone.fusion.0.weight")?[0];
        let mut y = linear(&feat, self.g("backbone.fusion.0.weight")?, None, 2 * u, fc);
        bn_last(
            &mut y,
            1,
            fc,
            self.g("backbone.fusion.1.weight")?,
            self.g("backbone.fusion.1.bias")?,
            self.g("backbone.fusion.1.running_mean")?,
            self.g("backbone.fusion.1.running_var")?,
            BN_EPS,
        );
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        let mut y = linear(&y, self.g("backbone.fusion.4.weight")?, None, fc, e);
        bn_last(
            &mut y,
            1,
            e,
            self.g("backbone.fusion.5.weight")?,
            self.g("backbone.fusion.5.bias")?,
            self.g("backbone.fusion.5.running_mean")?,
            self.g("backbone.fusion.5.running_var")?,
            BN_EPS,
        );
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        channel_gate(&mut y, self.g("backbone.fusion_gate.scale")?, e, 1);
        Ok(y)
    }

    /// AttentionPool1d：score MLP 后按 mask softmax，再对 [C,T] 加权求和。
    fn attn_pool_1d(
        &self,
        x: &[f32],
        mask: &[f32],
        c: usize,
        t: usize,
    ) -> Result<Vec<f32>, String> {
        let w0 = self.g("backbone.attn_pool.score.0.weight")?;
        let b0 = self.g("backbone.attn_pool.score.0.bias")?;
        let hid = self.w.shape("backbone.attn_pool.score.0.weight")?[0];
        let w2 = self.g("backbone.attn_pool.score.2.weight")?;
        let b2 = self.g("backbone.attn_pool.score.2.bias")?;
        let mut scores = vec![0f32; t];
        let mut row = vec![0f32; c];
        for ti in 0..t {
            for ch in 0..c {
                row[ch] = x[ch * t + ti];
            }
            let h = linear(&row, w0, Some(b0), c, hid);
            let mut s = 0f32;
            for k in 0..hid {
                s += w2[k] * silu(h[k]);
            }
            scores[ti] = s + b2[0];
            if mask[ti] <= 0.0 {
                scores[ti] = -1e4;
            }
        }
        softmax_inplace(&mut scores);
        let mut out = vec![0f32; c];
        for ch in 0..c {
            let mut acc = 0f32;
            for ti in 0..t {
                acc += scores[ti] * x[ch * t + ti];
            }
            out[ch] = acc;
        }
        Ok(out)
    }

    // ---------------- spatial 分支 ----------------
    pub fn spatial(&self, traj: &[f32], mask: &[f32], t_len: usize) -> Result<Vec<f32>, String> {
        let e = self.cfg.embed_dim;
        let g = self.cfg.grid_size;
        let sw = self.cfg.spatial_width;
        let grid = self.rasterize(traj, mask, t_len, g)?;

        // stem: Conv(8->sw,3x3) -> BN -> SiLU
        let (mut x, mut hh, mut ww) = conv2d(
            &grid,
            8,
            g,
            g,
            self.g("spatial.spatial_stem.0.weight")?,
            sw,
            3,
            1,
            1,
            None,
        );
        self.bn2d(&mut x, sw, hh * ww, "spatial.spatial_stem.1")?;
        for v in x.iter_mut() {
            *v = silu(*v);
        }

        // stage1: sw -> sw, 两个 block
        for bi in 0..2 {
            let (nx, nh, nw) = self.res_block(
                &x,
                sw,
                hh,
                ww,
                sw,
                1,
                &format!("spatial.spatial_stage1.{bi}"),
            )?;
            x = nx;
            hh = nh;
            ww = nw;
        }
        // stage2: sw -> 2sw(stride2)，再 2sw -> 2sw
        let (x2a, h2a, w2a) =
            self.res_block(&x, sw, hh, ww, 2 * sw, 2, "spatial.spatial_stage2.0")?;
        // local_map 必须是整个 stage2（两个 block）的输出，对应
        // PyTorch 的 `local_map = self.spatial_stage2(x)`
        let (local_map, lh, lw) = self.res_block(
            &x2a,
            2 * sw,
            h2a,
            w2a,
            2 * sw,
            1,
            "spatial.spatial_stage2.1",
        )?;
        let (nx, nh, nw) = (local_map.clone(), lh, lw);
        // stage3: 2sw -> 3sw(stride2)，再 3sw -> 3sw
        let (nx, nh, nw) =
            self.res_block(&nx, 2 * sw, nh, nw, 3 * sw, 2, "spatial.spatial_stage3.0")?;
        let (x3, h3, w3) =
            self.res_block(&nx, 3 * sw, nh, nw, 3 * sw, 1, "spatial.spatial_stage3.1")?;

        // local: gate -> attention pool 2d
        let mut lm = local_map.clone();
        channel_gate(
            &mut lm,
            self.g("spatial.local_gate.scale")?,
            2 * sw,
            lh * lw,
        );
        let local_feat = self.attn_pool_2d(&lm, 2 * sw, lh, lw)?;

        // global: gate -> GeM 2d
        let mut gb = x3.clone();
        channel_gate(
            &mut gb,
            self.g("spatial.global_gate.scale")?,
            3 * sw,
            h3 * w3,
        );
        let gp = self.g("spatial.global_pool.p")?[0].clamp(1.0, 6.0);
        let global_feat = gem_pool_2d(&gb, 3 * sw, h3 * w3, gp, 1e-6);

        let mut feat = local_feat;
        feat.extend_from_slice(&global_feat);

        // spatial_proj: Linear -> BN1d -> SiLU -> gate
        let dim = feat.len();
        let mut y = linear(&feat, self.g("spatial_proj.0.weight")?, None, dim, e);
        bn_last(
            &mut y,
            1,
            e,
            self.g("spatial_proj.1.weight")?,
            self.g("spatial_proj.1.bias")?,
            self.g("spatial_proj.1.running_mean")?,
            self.g("spatial_proj.1.running_var")?,
            BN_EPS,
        );
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        channel_gate(&mut y, self.g("spatial_gate.scale")?, e, 1);
        Ok(y)
    }

    fn bn2d(&self, x: &mut [f32], c: usize, len: usize, prefix: &str) -> Result<(), String> {
        bn_channels(
            x,
            c,
            len,
            self.g(&format!("{prefix}.weight"))?,
            self.g(&format!("{prefix}.bias"))?,
            self.g(&format!("{prefix}.running_mean"))?,
            self.g(&format!("{prefix}.running_var"))?,
            BN_EPS,
        );
        Ok(())
    }

    /// ResidualSpatialBlock：conv1(3x3,stride)->BN->SiLU, conv2(3x3)->BN->SE,
    /// shortcut = identity 或 conv1x1(stride)->BN，最后 SiLU(y + shortcut)。
    #[allow(clippy::too_many_arguments)]
    fn res_block(
        &self,
        x: &[f32],
        c_in: usize,
        h: usize,
        w: usize,
        c_out: usize,
        stride: usize,
        prefix: &str,
    ) -> Result<(Vec<f32>, usize, usize), String> {
        let (mut y, ho, wo) = conv2d(
            x,
            c_in,
            h,
            w,
            self.g(&format!("{prefix}.conv1.0.weight"))?,
            c_out,
            3,
            stride,
            1,
            None,
        );
        self.bn2d(&mut y, c_out, ho * wo, &format!("{prefix}.conv1.1"))?;
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        let (mut y, ho2, wo2) = conv2d(
            &y,
            c_out,
            ho,
            wo,
            self.g(&format!("{prefix}.conv2.0.weight"))?,
            c_out,
            3,
            1,
            1,
            None,
        );
        self.bn2d(&mut y, c_out, ho2 * wo2, &format!("{prefix}.conv2.1"))?;
        // SE2d
        let se_prefix = format!("{prefix}.conv2.2.fc");
        let w1 = self.g(&format!("{se_prefix}.0.weight"))?;
        let hidden = self.w.shape(&format!("{se_prefix}.0.weight"))?[0];
        let w2 = self.g(&format!("{se_prefix}.2.weight"))?;
        let mut avg = vec![0f32; c_out];
        for ch in 0..c_out {
            let mut acc = 0f32;
            for i in 0..ho2 * wo2 {
                acc += y[ch * ho2 * wo2 + i];
            }
            avg[ch] = acc / (ho2 * wo2) as f32;
        }
        let scale = se_scale(&avg, c_out, hidden, w1, w2);
        for ch in 0..c_out {
            for i in 0..ho2 * wo2 {
                y[ch * ho2 * wo2 + i] *= scale[ch];
            }
        }
        // shortcut
        let mut sc = if stride != 1 || c_in != c_out {
            let (mut s, _, _) = conv2d(
                x,
                c_in,
                h,
                w,
                self.g(&format!("{prefix}.shortcut.0.weight"))?,
                c_out,
                1,
                stride,
                0,
                None,
            );
            self.bn2d(&mut s, c_out, ho2 * wo2, &format!("{prefix}.shortcut.1"))?;
            s
        } else {
            x.to_vec()
        };
        add_inplace(&mut y, &sc);
        sc.clear();
        for v in y.iter_mut() {
            *v = silu(*v);
        }
        Ok((y, ho2, wo2))
    }

    fn attn_pool_2d(&self, x: &[f32], c: usize, h: usize, w: usize) -> Result<Vec<f32>, String> {
        // score: Conv1x1(c->hidden) -> BN2d -> SiLU -> Conv1x1(hidden->1)
        let w0 = self.g("spatial.local_pool.score.0.weight")?;
        let hid = self.w.shape("spatial.local_pool.score.0.weight")?[0];
        let (mut s, hh, ww) = conv2d(x, c, h, w, w0, hid, 1, 1, 0, None);
        self.bn2d(&mut s, hid, hh * ww, "spatial.local_pool.score.1")?;
        for v in s.iter_mut() {
            *v = silu(*v);
        }
        let (mut s, hh, ww) = conv2d(
            &s,
            hid,
            hh,
            ww,
            self.g("spatial.local_pool.score.3.weight")?,
            1,
            1,
            1,
            0,
            Some(self.g("spatial.local_pool.score.3.bias")?),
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

    /// 轨迹栅格化，严格复刻 SpatialGridBranch._trajectory_grid。
    pub fn rasterize(
        &self,
        traj: &[f32],
        mask: &[f32],
        t: usize,
        g: usize,
    ) -> Result<Vec<f32>, String> {
        let gc = 8usize;
        let gg = g * g;
        let mut flat = vec![0f32; gc * gg];
        let dim = self.cfg.in_dim;
        let clampf = |v: f32, lo: f32, hi: f32| v.max(lo).min(hi);
        let mut cxs = vec![0f32; t];
        let mut cys = vec![0f32; t];
        let mut pens = vec![0f32; t];
        for i in 0..t {
            cxs[i] = clampf(traj[i * dim + 3], -0.55, 0.55);
            cys[i] = clampf(traj[i * dim + 4], -0.55, 0.55);
            pens[i] = clampf(traj[i * dim + 2], 0.0, 1.0);
        }
        let cell_of = |v: f32| -> usize {
            let q = ((v + 0.55) / 1.10) * (g as f32);
            let k = q as i64;
            k.clamp(0, g as i64 - 1) as usize
        };
        for i in 0..t {
            let valid = mask[i] > 0.0;
            let ix = cell_of(cxs[i]);
            let iy = cell_of(cys[i]);
            let cell = if valid { iy * g + ix } else { 0 };
            let pen = pens[i];
            let vals = [
                1.0f32,
                pen,
                traj[i * dim],
                traj[i * dim + 1],
                traj[i * dim + 5],
                1.0 - pen,
                0.0,
                0.0,
            ];
            if valid {
                for ch in 0..gc {
                    flat[ch * gg + cell] += vals[ch];
                }
            }
        }
        // 线段插值：channels 6/7
        for i in 1..t {
            let seg = mask[i] > 0.0 && mask[i - 1] > 0.0 && pens[i] > 0.5 && pens[i - 1] > 0.5;
            if !seg {
                continue;
            }
            let x0 = cxs[i - 1];
            let y0 = cys[i - 1];
            let x1 = cxs[i];
            let y1 = cys[i];
            let dx = x1 - x0;
            let dy = y1 - y0;
            let len = (dx * dx + dy * dy + 1e-8).sqrt();
            for &alpha in &[0.25f32, 0.5, 0.75, 1.0] {
                let sx = x0 + dx * alpha;
                let sy = y0 + dy * alpha;
                let idx = cell_of(sy) * g + cell_of(sx);
                flat[6 * gg + idx] += 1.0;
                flat[7 * gg + idx] += len;
            }
        }
        // 归一化
        for cell in 0..gg {
            let count = flat[cell].max(1.0);
            for ch in 2..6 {
                flat[ch * gg + cell] /= count;
            }
            for ch in 0..2 {
                flat[ch * gg + cell] = flat[ch * gg + cell].min(8.0) / 8.0;
            }
            for ch in 6..8 {
                flat[ch * gg + cell] = flat[ch * gg + cell].min(4.0) / 4.0;
            }
        }
        Ok(flat)
    }

    // ---------------- Engram + classifier ----------------
    pub fn head(&self, embedding: &[f32]) -> Result<Vec<f32>, String> {
        Ok(self.head_dbg(embedding)?.0)
    }

    /// 返回 (logits, max_conf, mix, readout, fused)，便于逐项对齐。
    pub fn head_dbg(
        &self,
        embedding: &[f32],
    ) -> Result<(Vec<f32>, f32, f32, Vec<f32>, Vec<f32>), String> {
        let n = self.cfg.num_glyphs;
        let e = self.cfg.embed_dim;
        // 已在 Model::load 里就地归一化，这里零拷贝
        let protos = self.g("shared_weight")?;
        let h = crate::head::engram_head(
            protos,
            n,
            e,
            embedding,
            self.cfg.classifier_scale,
            self.cfg.engram_scale,
            self.cfg.engram_mix_logit,
            self.cfg.mix_confidence_weight,
        );
        Ok((h.logits, h.max_conf, h.mix, h.readout, h.fused))
    }
}
