//! `MiniSwypeLNN` forward engine (arch = 10):
//!   Input stem: Linear(in_dim->d_model) -> RMSNorm -> SiLU
//!   Frontend:   N x Pre-Norm Residual MSDSConv1dBlock (dilated depthwise + GLU + SE1d)
//!   Core:       M x Pre-Norm Residual BiLiquidCfCLayer (time-aware ODE dt = feats[:, 8])
//!   Head:       RMSNorm -> Linear(d_model->num_classes)

use crate::config::{Config, ARCH_SWYPE_LNN_CTC};
use crate::features::{extract_features, KeyLayout, RawPoint};
use crate::lexicon::{ctc_lexicon_beam_search, LexiconTrie};
use crate::lnn::liquid_cfc_bidirectional;
use crate::ops::{add_inplace, linear_rows, rms_norm_rows, silu};
use crate::safetensors::Weights;
use crate::seq_ops::{
    conv1d_depthwise_dilated, conv1d_pointwise_sgemm, ctc_greedy_decode, glu, ids_to_word,
    se1d_biased,
};

const RMS_EPS: f32 = 1e-5;

pub struct SwypeOutput {
    pub t: usize,
    pub v: usize,
    pub logits: Vec<f32>,
    pub ctc_path: Vec<u32>,
    pub text: String,
}

pub struct SwypeModel {
    pub cfg: Config,
    pub w: Weights,
}

impl SwypeModel {
    pub fn load(dir: &str) -> Result<Self, String> {
        let cfg = Config::load(&format!("{dir}/config.bin"))?;
        let w = Weights::load(&format!("{dir}/model.safetensors"))?;
        Self::validate(cfg, w)
    }

    pub fn from_bytes(cfg_bytes: &[u8], weights_bytes: Vec<u8>) -> Result<Self, String> {
        let cfg = Config::from_bytes(cfg_bytes)?;
        let w = Weights::from_bytes(weights_bytes)?;
        Self::validate(cfg, w)
    }

    fn validate(cfg: Config, w: Weights) -> Result<Self, String> {
        if cfg.arch != ARCH_SWYPE_LNN_CTC {
            return Err(format!(
                "unsupported arch={} (expected {ARCH_SWYPE_LNN_CTC})",
                cfg.arch
            ));
        }
        Ok(Self { cfg, w })
    }

    #[inline]
    fn g(&self, name: &str) -> Result<&[f32], String> {
        self.w.f32(name)
    }

    /// Run forward inference on precomputed flattened features `[t * in_dim]`.
    pub fn forward_features(&self, feats: &[f32], t: usize) -> Result<SwypeOutput, String> {
        let in_dim = self.cfg.in_dim;
        if t == 0 || feats.len() != t * in_dim {
            return Err(format!(
                "feats.len()={} != t({t}) * in_dim({in_dim})",
                feats.len()
            ));
        }
        let d = self.cfg.d_model;
        let k = self.cfg.conv_kernel;
        let h_lnn = self.cfg.lnn_hidden;
        let bb_dim = self.cfg.lnn_bb_dim;
        let v = self.cfg.num_classes;

        // Extract continuous-time step dt = feats[ti, 8]
        let mut dt = vec![1.0f32; t];
        if in_dim > 8 {
            for ti in 0..t {
                dt[ti] = feats[ti * in_dim + 8];
            }
        }

        // 1. Input stem: Linear -> RMSNorm -> SiLU
        let mut x = linear_rows(
            feats,
            t,
            self.g("stem_proj.weight")?,
            Some(self.g("stem_proj.bias")?),
            in_dim,
            d,
        );
        rms_norm_rows(&mut x, t, d, self.g("stem_norm.weight")?, RMS_EPS);
        for val in x.iter_mut() {
            *val = silu(*val);
        }

        // 2. MSDSConv1dBlocks (pre-norm residual)
        for bi in 0..self.cfg.conv_layers {
            let p = format!("conv_blocks.{bi}");
            let dil = self.cfg.conv_dilations[bi.min(3)];
            let pad = (k / 2) * dil;

            let mut norm_x = x.clone();
            rms_norm_rows(&mut norm_x, t, d, self.g(&format!("{p}.norm.weight"))?, RMS_EPS);

            // Transpose [t, d] -> [d, t]
            let mut ct = vec![0f32; d * t];
            for ti in 0..t {
                let row = &norm_x[ti * d..(ti + 1) * d];
                for ch in 0..d {
                    ct[ch * t + ti] = row[ch];
                }
            }

            let (dw, t1) = conv1d_depthwise_dilated(
                &ct,
                d,
                t,
                self.g(&format!("{p}.dw_conv.weight"))?,
                Some(self.g(&format!("{p}.dw_conv.bias"))?),
                k,
                pad,
                dil,
            );
            let pw_in = conv1d_pointwise_sgemm(
                &dw,
                d,
                t1,
                self.g(&format!("{p}.pw_in.weight"))?,
                Some(self.g(&format!("{p}.pw_in.bias"))?),
                2 * d,
            );
            let (mut g_out, c_half) = glu(&pw_in, 2 * d, t1);
            let se_h = self.w.shape(&format!("{p}.se.fc1.weight"))?[0];
            se1d_biased(
                &mut g_out,
                c_half,
                t1,
                self.g(&format!("{p}.se.fc1.weight"))?,
                self.g(&format!("{p}.se.fc1.bias"))?,
                se_h,
                self.g(&format!("{p}.se.fc2.weight"))?,
                self.g(&format!("{p}.se.fc2.bias"))?,
            );
            let pw_out = conv1d_pointwise_sgemm(
                &g_out,
                c_half,
                t1,
                self.g(&format!("{p}.pw_out.weight"))?,
                Some(self.g(&format!("{p}.pw_out.bias"))?),
                d,
            );

            // Transpose [d, t] -> [t, d] and residual add
            for ch in 0..d {
                let src_row = &pw_out[ch * t1..(ch + 1) * t1];
                for ti in 0..t {
                    x[ti * d + ch] += src_row[ti];
                }
            }
        }

        // 3. BiLiquidCfC layers (pre-norm residual)
        for li in 0..self.cfg.lnn_layers {
            let p = format!("lnn_layers.{li}");
            let mut norm_x = x.clone();
            rms_norm_rows(&mut norm_x, t, d, self.g(&format!("{p}.norm.weight"))?, RMS_EPS);

            let bi_out = liquid_cfc_bidirectional(
                &norm_x,
                &dt,
                t,
                d,
                h_lnn,
                bb_dim,
                self.g(&format!("{p}.fwd.x_proj.weight"))?,
                self.g(&format!("{p}.fwd.x_proj.bias"))?,
                self.g(&format!("{p}.fwd.h_proj.weight"))?,
                self.g(&format!("{p}.fwd.head.weight"))?,
                self.g(&format!("{p}.fwd.head.bias"))?,
                self.g(&format!("{p}.bwd.x_proj.weight"))?,
                self.g(&format!("{p}.bwd.x_proj.bias"))?,
                self.g(&format!("{p}.bwd.h_proj.weight"))?,
                self.g(&format!("{p}.bwd.head.weight"))?,
                self.g(&format!("{p}.bwd.head.bias"))?,
            );

            let proj = linear_rows(
                &bi_out,
                t,
                self.g(&format!("{p}.out_proj.weight"))?,
                Some(self.g(&format!("{p}.out_proj.bias"))?),
                2 * h_lnn,
                d,
            );
            add_inplace(&mut x, &proj);
        }

        // 4. Head: RMSNorm -> Linear(d->27)
        rms_norm_rows(&mut x, t, d, self.g("head_norm.weight")?, RMS_EPS);
        let logits = linear_rows(
            &x,
            t,
            self.g("head_proj.weight")?,
            Some(self.g("head_proj.bias")?),
            d,
            v,
        );
        let ctc_path = ctc_greedy_decode(&logits, t, v, 0);
        let text = ids_to_word(&ctc_path);
        Ok(SwypeOutput {
            t,
            v,
            logits,
            ctc_path,
            text,
        })
    }

    /// End-to-end prediction from normalized raw `[0, 1]^2` touch points.
    pub fn predict_raw(&self, points: &[RawPoint], layout: &KeyLayout) -> Result<SwypeOutput, String> {
        let feats = extract_features(
            points,
            self.cfg.resample_len,
            layout,
            self.cfg.sigma_x,
            self.cfg.sigma_y,
        )?;
        self.forward_features(&feats, self.cfg.resample_len)
    }

    /// End-to-end prediction returning top-K lexicon-trie beam search candidates.
    pub fn predict_raw_candidates(
        &self,
        points: &[RawPoint],
        layout: &KeyLayout,
        trie: &LexiconTrie,
        beam_width: usize,
        lm_weight: f32,
        topk: usize,
    ) -> Result<Vec<(String, f32)>, String> {
        let out = self.predict_raw(points, layout)?;
        Ok(ctc_lexicon_beam_search(
            &out.logits,
            out.t,
            out.v,
            trie,
            beam_width,
            lm_weight,
            topk,
            0,
        ))
    }
}
