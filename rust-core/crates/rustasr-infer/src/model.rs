//! Pure-Rust forward pass for RustASRModel (arch = 20):
//! 4x DW-Sep Stem + Hybrid Conformer-RoPE-MSDS-SE Blocks + Self-Cond InterCTC + L2 Proto Head.

use std::path::Path;

use crate::config::Config;
use crate::features::{trim_silence_vad, FbankConfig, FbankExtractor};
use crate::ops::{
    conv2d, dw_conv2d, group_norm_2d, l2_normalize_rows, linear_rows, matmul_nn, pw_conv2d,
    rms_norm_rows, rope_mhsa, se2d_inplace, sigmoid, silu, softmax_rows,
};
use crate::safetensors::Weights;
use crate::seq_ops::{
    conv1d_depthwise_dilated, conv1d_pointwise_sgemm, ctc_greedy_decode, ctc_prefix_beam_search,
    glu, se1d_biased, LmScorer, Vocab,
};
use crate::wav::load_wav_16k;

pub struct RustASRModel {
    pub cfg: Config,
    pub weights: Weights,
    pub vocab: Option<Vocab>,
    pub fbank: FbankExtractor,
    proto_norm: Vec<f32>, // pre-normalized [vocab_size, bottleneck_dim]
    logit_scale: f32,
}

impl RustASRModel {
    pub fn load_dir(dir: &str) -> Result<Self, String> {
        let p = Path::new(dir);
        let cfg = Config::load(p.join("config.bin").to_str().unwrap())?;
        let weights = Weights::load(p.join("model.safetensors").to_str().unwrap())?;
        let vocab_path = p.join("vocab.json");
        let vocab = if vocab_path.exists() {
            Some(Vocab::load(vocab_path.to_str().unwrap())?)
        } else {
            None
        };
        Self::new(cfg, weights, vocab)
    }

    pub fn from_bytes(cfg_bytes: &[u8], st_bytes: Vec<u8>, vocab_json: Option<&str>) -> Result<Self, String> {
        let cfg = Config::from_bytes(cfg_bytes)?;
        let weights = Weights::from_bytes(st_bytes)?;
        let vocab = match vocab_json {
            Some(s) => Some(Vocab::from_json_str(s)?),
            None => None,
        };
        Self::new(cfg, weights, vocab)
    }

    fn new(cfg: Config, weights: Weights, vocab: Option<Vocab>) -> Result<Self, String> {
        let proto_norm = {
            let proto = weights.dequant_to_vec("head.proto")?;
            l2_normalize_rows(&proto, cfg.vocab_size, cfg.bottleneck_dim, 1e-6)
        };
        let logit_scale = weights.with_f32("head.logit_scale", |s| s[0])?.clamp(1.0, 64.0);
        let fbank = FbankExtractor::new(FbankConfig {
            n_mels: cfg.in_mels,
            ..Default::default()
        });
        Ok(Self {
            cfg,
            weights,
            vocab,
            fbank,
            proto_norm,
            logit_scale,
        })
    }

    /// Run prototype classifier head on `h` [T, D] -> logits [T, V].
    fn run_head(&self, h: &[f32], t: usize) -> Result<Vec<f32>, String> {
        let w = &self.weights;
        let z = w.with_f32("head.bottleneck.weight", |bn_w| {
            w.with_f32("head.bottleneck.bias", |bn_b| {
                linear_rows(h, t, bn_w, Some(bn_b), self.cfg.d_model, self.cfg.bottleneck_dim)
            })
        })??;
        let z_norm = l2_normalize_rows(&z, t, self.cfg.bottleneck_dim, 1e-6);
        let mut logits = linear_rows(
            &z_norm,
            t,
            &self.proto_norm,
            None,
            self.cfg.bottleneck_dim,
            self.cfg.vocab_size,
        );
        let sc = self.logit_scale;
        let v = self.cfg.vocab_size;
        let bias = w.f32("head.bias")?;
        for ti in 0..t {
            let row = &mut logits[ti * v..(ti + 1) * v];
            for j in 0..v {
                row[j] = row[j] * sc + bias[j];
            }
        }
        Ok(logits)
    }

    fn run_swiglu(&self, x: &[f32], t: usize, prefix: &str) -> Result<Vec<f32>, String> {
        let w = &self.weights;
        let d = self.cfg.d_model;
        let ffn = self.cfg.ffn_dim;
        let mut u = x.to_vec();
        w.with_f32(&format!("{prefix}.norm.weight"), |nw| {
            rms_norm_rows(&mut u, t, d, nw, self.cfg.norm_eps)
        })?;
        let gate = w.with_f32(&format!("{prefix}.w_gate.weight"), |m| {
            linear_rows(&u, t, m, None, d, ffn)
        })?;
        let up = w.with_f32(&format!("{prefix}.w_up.weight"), |m| {
            linear_rows(&u, t, m, None, d, ffn)
        })?;
        let mut h = vec![0f32; t * ffn];
        for i in 0..h.len() {
            h[i] = silu(gate[i]) * up[i];
        }
        w.with_f32(&format!("{prefix}.w_down.weight"), |m| {
            linear_rows(&h, t, m, None, ffn, d)
        })
    }

    /// Forward pass from [T_in, in_mels] row-major Fbank -> (logits [T_out, V], T_out).
    pub fn forward_features(&self, feats: &[f32], t_in: usize) -> Result<(Vec<f32>, usize), String> {
        let c = &self.cfg;
        let w = &self.weights;

        // 1. 4x 2D Depthwise-Separable Conv Stem
        let (mut s1, t1, f1) = conv2d(
            feats,
            1,
            t_in,
            c.in_mels,
            w.f32("stem.conv1.weight")?,
            Some(w.f32("stem.conv1.bias")?),
            c.stem_ch,
            3,
            3,
            2,
            1,
        );
        group_norm_2d(
            &mut s1,
            c.stem_ch,
            t1 * f1,
            c.stem_groups,
            w.f32("stem.gn1.weight")?,
            w.f32("stem.gn1.bias")?,
            c.norm_eps,
        );
        for v in s1.iter_mut() {
            *v = silu(*v);
        }

        let (dw2, t2, f2) = dw_conv2d(
            &s1,
            c.stem_ch,
            t1,
            f1,
            w.f32("stem.dw2.weight")?,
            Some(w.f32("stem.dw2.bias")?),
            3,
            3,
            2,
            1,
        );
        let pw2_bias = w.f32("stem.pw2.bias")?;
        let mut s2 = w.with_f32("stem.pw2.weight", |m| {
            pw_conv2d(&dw2, c.stem_ch, t2 * f2, m, Some(pw2_bias), c.stem_ch)
        })?;
        group_norm_2d(
            &mut s2,
            c.stem_ch,
            t2 * f2,
            c.stem_groups,
            w.f32("stem.gn2.weight")?,
            w.f32("stem.gn2.bias")?,
            c.norm_eps,
        );
        for v in s2.iter_mut() {
            *v = silu(*v);
        }
        let stem_se_h = (c.se_hidden / 2).max(8);
        let (se1_b, se2_b) = (w.f32("stem.se.fc1.bias")?, w.f32("stem.se.fc2.bias")?);
        w.with_f32("stem.se.fc1.weight", |m1| {
            w.with_f32("stem.se.fc2.weight", |m2| {
                se2d_inplace(&mut s2, c.stem_ch, t2 * f2, m1, se1_b, stem_se_h, m2, se2_b);
            })
        })??;

        // Permute [C, T2, F2] -> [T2, C * F2]
        let flat_dim = c.stem_ch * f2;
        let mut flat = vec![0f32; t2 * flat_dim];
        for ch in 0..c.stem_ch {
            for ti in 0..t2 {
                let src = (ch * t2 + ti) * f2;
                let dst = ti * flat_dim + ch * f2;
                flat[dst..dst + f2].copy_from_slice(&s2[src..src + f2]);
            }
        }
        let out_proj_b = w.f32("stem.out_proj.bias")?;
        let mut h = w.with_f32("stem.out_proj.weight", |m| {
            linear_rows(&flat, t2, m, Some(out_proj_b), flat_dim, c.d_model)
        })?;
        rms_norm_rows(&mut h, t2, c.d_model, w.f32("stem.out_norm.weight")?, c.norm_eps);

        let anchor = h.clone();
        let d = c.d_model;
        let dilations = [1usize, 2, 4];

        // 2. Hybrid Encoder Blocks + Self-Conditioned InterCTC
        for l in 0..c.num_layers {
            let pfx = format!("blocks.{l}");

            // Half-step Macaron SwiGLU FFN 1
            let f1_out = self.run_swiglu(&h, t2, &format!("{pfx}.ffn1"))?;
            for i in 0..h.len() {
                h[i] += 0.5 * f1_out[i];
            }

            // RoPE Multi-Head Self-Attention
            let mut u_att = h.clone();
            rms_norm_rows(&mut u_att, t2, d, w.f32(&format!("{pfx}.mhsa.norm.weight"))?, c.norm_eps);
            let att_out = rope_mhsa(
                &u_att,
                t2,
                d,
                c.n_heads,
                c.rope_base,
                w,
                &format!("{pfx}.mhsa.w_q.weight"),
                &format!("{pfx}.mhsa.w_k.weight"),
                &format!("{pfx}.mhsa.w_v.weight"),
                &format!("{pfx}.mhsa.w_o.weight"),
            )?;
            for i in 0..h.len() {
                h[i] += att_out[i];
            }

            // Multi-scale Dilated DW-Conv1d + GLU + SE1d
            let mut u_cv = h.clone();
            rms_norm_rows(&mut u_cv, t2, d, w.f32(&format!("{pfx}.conv.norm.weight"))?, c.norm_eps);
            // Transpose [T2, D] -> [D, T2]
            let mut cv_dt = vec![0f32; d * t2];
            for ti in 0..t2 {
                for ch in 0..d {
                    cv_dt[ch * t2 + ti] = u_cv[ti * d + ch];
                }
            }
            let pw1_b = w.f32(&format!("{pfx}.conv.pw1.bias"))?;
            let pw1 = w.with_f32(&format!("{pfx}.conv.pw1.weight"), |m| {
                conv1d_pointwise_sgemm(&cv_dt, d, t2, m, Some(pw1_b), 2 * d)
            })?;
            let (glu_out, _) = glu(&pw1, 2 * d, t2);
            let dil = dilations[l % dilations.len()];
            let pad = dil * (c.conv_kernel - 1) / 2;
            let (dw_out, _) = conv1d_depthwise_dilated(
                &glu_out,
                d,
                t2,
                w.f32(&format!("{pfx}.conv.dw.weight"))?,
                Some(w.f32(&format!("{pfx}.conv.dw.bias"))?),
                c.conv_kernel,
                pad,
                dil,
            );
            // Transpose [D, T2] -> [T2, D] for RMSNorm + SiLU -> back to [D, T2]
            let mut dw_td = vec![0f32; t2 * d];
            for ti in 0..t2 {
                for ch in 0..d {
                    dw_td[ti * d + ch] = dw_out[ch * t2 + ti];
                }
            }
            rms_norm_rows(&mut dw_td, t2, d, w.f32(&format!("{pfx}.conv.dw_norm.weight"))?, c.norm_eps);
            let mut se_in = vec![0f32; d * t2];
            for ti in 0..t2 {
                for ch in 0..d {
                    se_in[ch * t2 + ti] = silu(dw_td[ti * d + ch]);
                }
            }
            let (se1_b, se2_b) = (
                w.f32(&format!("{pfx}.conv.se.fc1.bias"))?,
                w.f32(&format!("{pfx}.conv.se.fc2.bias"))?,
            );
            w.with_f32(&format!("{pfx}.conv.se.fc1.weight"), |m1| {
                w.with_f32(&format!("{pfx}.conv.se.fc2.weight"), |m2| {
                    se1d_biased(&mut se_in, d, t2, m1, se1_b, c.se_hidden, m2, se2_b);
                })
            })??;
            let pw2_b = w.f32(&format!("{pfx}.conv.pw2.bias"))?;
            let pw2 = w.with_f32(&format!("{pfx}.conv.pw2.weight"), |m| {
                conv1d_pointwise_sgemm(&se_in, d, t2, m, Some(pw2_b), d)
            })?;
            for ti in 0..t2 {
                for ch in 0..d {
                    h[ti * d + ch] += pw2[ch * t2 + ti];
                }
            }

            // Half-step Macaron SwiGLU FFN 2
            let f2_out = self.run_swiglu(&h, t2, &format!("{pfx}.ffn2"))?;
            for i in 0..h.len() {
                h[i] += 0.5 * f2_out[i];
            }

            // Cross-layer anchor gate
            let ag = w.f32(&format!("{pfx}.anchor_gate"))?;
            for ti in 0..t2 {
                let row = &mut h[ti * d..(ti + 1) * d];
                let arow = &anchor[ti * d..(ti + 1) * d];
                for ch in 0..d {
                    row[ch] += sigmoid(ag[ch]) * arow[ch];
                }
            }

            // Self-Conditioned InterCTC
            if c.has_inter_ctc(l) {
                let inter_logits = self.run_head(&h, t2)?;
                let probs = softmax_rows(&inter_logits, t2, c.vocab_size);
                let expected_emb = matmul_nn(&probs, &self.proto_norm, t2, c.vocab_size, c.bottleneck_dim);
                let back = w.with_f32(&format!("inter_projs.{l}.weight"), |m| {
                    linear_rows(&expected_emb, t2, m, None, c.bottleneck_dim, d)
                })?;
                for i in 0..h.len() {
                    h[i] += back[i];
                }
            }
        }

        // 3. Final RMSNorm + Low-Rank L2 Prototype Head
        rms_norm_rows(&mut h, t2, d, w.f32("final_norm.weight")?, c.norm_eps);
        let logits = self.run_head(&h, t2)?;
        Ok((logits, t2))
    }

    /// End-to-end transcription from 16kHz PCM f32 samples.
    pub fn transcribe_pcm(
        &self,
        pcm: &[f32],
        use_vad: bool,
        beam_width: usize,
        lm: Option<&dyn LmScorer>,
        lm_weight: f32,
    ) -> Result<(String, Vec<u32>), String> {
        let trimmed = if use_vad {
            trim_silence_vad(pcm, 16000, 20, 120, 0.06, 0.008)
        } else {
            pcm.to_vec()
        };
        let (feats, t_in) = self.fbank.compute(&trimmed);
        let (logits, t_out) = self.forward_features(&feats, t_in)?;
        let ids = if beam_width <= 1 {
            ctc_greedy_decode(&logits, t_out, self.cfg.vocab_size, 0)
        } else {
            let res = ctc_prefix_beam_search(
                &logits,
                t_out,
                self.cfg.vocab_size,
                beam_width,
                0,
                1,
                12,
                lm,
                lm_weight,
            );
            res.into_iter().next().map(|(p, _)| p).unwrap_or_default()
        };
        let text = match &self.vocab {
            Some(v) => v.decode(&ids),
            None => format!("{ids:?}"),
        };
        Ok((text, ids))
    }

    pub fn transcribe_wav(
        &self,
        wav_path: &str,
        use_vad: bool,
        beam_width: usize,
    ) -> Result<(String, Vec<u32>, f64), String> {
        let pcm = load_wav_16k(wav_path)?;
        let dur_sec = pcm.len() as f64 / 16000.0;
        let (text, ids) = self.transcribe_pcm(&pcm, use_vad, beam_width, None, 0.0)?;
        Ok((text, ids, dur_sec))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_weights_forward_bitwise_matches_f32_reference() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../android/app/src/main/assets/asr/small_spd");
        let cfg_bytes = std::fs::read(dir.join("config.bin")).expect("config");
        let st_bytes = std::fs::read(dir.join("model.safetensors")).expect("weights");
        let cfg = Config::from_bytes(&cfg_bytes).expect("parse cfg");

        let ref_w = Weights::from_bytes(st_bytes.clone()).expect("load ref w").build_f32_reference();
        let ref_model = RustASRModel::new(cfg.clone(), ref_w, None).expect("ref model");

        let packed_model = RustASRModel::from_bytes(&cfg_bytes, st_bytes, None).expect("packed model");
        let t_in = 48;
        let feats: Vec<f32> = (0..t_in * packed_model.cfg.in_mels)
            .map(|i| ((i * 37 % 101) as f32 / 50.0 - 1.0) * 0.5)
            .collect();
        let (l_ref, t_ref) = ref_model.forward_features(&feats, t_in).expect("ref forward");
        let (l_pk, t_pk) = packed_model.forward_features(&feats, t_in).expect("packed forward");
        assert_eq!((t_ref, l_ref), (t_pk, l_pk), "forward logits differ from F32 reference");
        assert!(packed_model.weights.scratch_pool_bytes() <= 4 * 1024 * 1024,
            "scratch pool too large: {}", packed_model.weights.scratch_pool_bytes());
    }
}
