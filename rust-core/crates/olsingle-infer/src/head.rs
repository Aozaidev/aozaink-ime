//! SharedEngram 头部（olsingle25 与 aozaink/v2 共用，两者数学完全一致）。
//!
//! 对应 PyTorch:
//!   embedding = F.normalize(backbone(x), dim=1)
//!   readout, _, proto_attn = read_engram(embedding)
//!   max_conf = proto_attn.max(dim=1)[0]
//!   mix = sigmoid(engram_mix_logit + w * (max_conf - 0.15))
//!   fused = F.normalize((1-mix)*embedding + mix*readout, dim=1)
//!   logits = F.linear(dropout(fused), normalize(shared_weight)) * scale
//!
//! 注意 `protos` 必须是**已按行 L2 归一化**的原型表（加载时就地归一化）。

use crate::ops::{l2_normalize, matvec, sigmoid, softmax_inplace, weighted_rows};

pub const NORM_EPS: f32 = 1e-12;

#[derive(Debug, Clone)]
pub struct HeadOutput {
    pub logits: Vec<f32>,
    pub max_conf: f32,
    pub mix: f32,
    pub readout: Vec<f32>,
    pub fused: Vec<f32>,
}

/// 前向头部。`protos` 形状 [n, e]，须已归一化。
#[allow(clippy::too_many_arguments)]
pub fn engram_head(
    protos: &[f32],
    n: usize,
    e: usize,
    embedding: &[f32],
    classifier_scale: f32,
    engram_scale: f32,
    engram_mix_logit: f32,
    mix_confidence_weight: f32,
) -> HeadOutput {
    // read_engram: proto_logits = normalize(query) · protos^T * engram_scale
    let mut query = embedding.to_vec();
    l2_normalize(&mut query, NORM_EPS);
    let scale_e = engram_scale.max(1.0);
    let mut proto_logits = matvec(protos, &query, n, e);
    for v in proto_logits.iter_mut() {
        *v *= scale_e;
    }
    let mut attn = proto_logits;
    softmax_inplace(&mut attn);
    let mut max_conf = 0f32;
    for v in attn.iter() {
        if *v > max_conf {
            max_conf = *v;
        }
    }
    let mut readout = weighted_rows(&attn, protos, n, e);
    l2_normalize(&mut readout, NORM_EPS);

    let mix = sigmoid(engram_mix_logit + mix_confidence_weight * (max_conf - 0.15));
    let mut fused = vec![0f32; e];
    for i in 0..e {
        fused[i] = (1.0 - mix) * query[i] + mix * readout[i];
    }
    l2_normalize(&mut fused, NORM_EPS);

    let scale = classifier_scale.max(1.0);
    let mut logits = matvec(protos, &fused, n, e);
    for v in logits.iter_mut() {
        *v *= scale;
    }
    HeadOutput {
        logits,
        max_conf,
        mix,
        readout,
        fused,
    }
}
