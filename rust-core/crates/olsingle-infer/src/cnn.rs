//! 共享 2D CNN 骨架：HanziResBackbone 的 stem + stage1..4。
//!
//! aozaink 单字模型（image_cup）与行识别模型（line_ctc）都是用同一套
//! HanziResBackbone 权重，只是后处理不同（attention pool vs 高度均值+序列化），
//! 因此骨架部分抽到这里，两边共用，避免两份实现漂移。

use crate::config::Config;
use crate::ops::*;
use crate::safetensors::Weights;

pub const BN_EPS: f32 = 1e-5;

pub fn bn2d(x: &mut [f32], c: usize, len: usize, prefix: &str, wt: &Weights) -> Result<(), String> {
    bn_channels(
        x,
        c,
        len,
        wt.f32(&format!("{prefix}.weight"))?,
        wt.f32(&format!("{prefix}.bias"))?,
        wt.f32(&format!("{prefix}.running_mean"))?,
        wt.f32(&format!("{prefix}.running_var"))?,
        BN_EPS,
    );
    Ok(())
}

pub fn bn1d(
    x: &mut [f32],
    rows: usize,
    c: usize,
    prefix: &str,
    wt: &Weights,
) -> Result<(), String> {
    bn_last(
        x,
        rows,
        c,
        wt.f32(&format!("{prefix}.weight"))?,
        wt.f32(&format!("{prefix}.bias"))?,
        wt.f32(&format!("{prefix}.running_mean"))?,
        wt.f32(&format!("{prefix}.running_var"))?,
        BN_EPS,
    );
    Ok(())
}

pub fn bn2d_dual(
    x: &mut [f32],
    c: usize,
    len: usize,
    prefix: &str,
    modality: &str,
    wt: &Weights,
) -> Result<(), String> {
    bn2d(x, c, len, &format!("{prefix}.bn_{modality}"), wt)
}

pub fn bn1d_dual(
    x: &mut [f32],
    rows: usize,
    c: usize,
    prefix: &str,
    modality: &str,
    wt: &Weights,
) -> Result<(), String> {
    bn1d(x, rows, c, &format!("{prefix}.bn_{modality}"), wt)
}

/// SEBlock: x *= sigmoid(Linear(hidden,c)( SiLU( Linear(c,hidden)(avg) ) ))
/// 返回 false 表示该 block 没有 SE（无对应权重）。
pub fn apply_se(
    x: &mut [f32],
    c: usize,
    len: usize,
    prefix: &str,
    wt: &Weights,
) -> Result<bool, String> {
    let p0 = format!("{prefix}.0.weight");
    if !wt.has(&p0) {
        return Ok(false);
    }
    let w1 = wt.f32(&p0)?;
    let hidden = wt.shape(&p0)?[0];
    let w2 = wt.f32(&format!("{prefix}.2.weight"))?;
    let mut avg = vec![0f32; c];
    for ch in 0..c {
        let mut acc = 0f32;
        for i in 0..len {
            acc += x[ch * len + i];
        }
        avg[ch] = acc / len as f32;
    }
    let scale = se_scale(&avg, c, hidden, w1, w2);
    for ch in 0..c {
        let s = scale[ch];
        for i in 0..len {
            x[ch * len + i] *= s;
        }
    }
    Ok(true)
}

/// ResidualBlock: conv1(3x3,stride)->BN->SiLU, conv2(3x3)->BN->SE, shortcut, SiLU。
#[allow(clippy::too_many_arguments)]
pub fn res_block(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    stride: usize,
    prefix: &str,
    wt: &Weights,
) -> Result<(Vec<f32>, usize, usize), String> {
    let (mut y, ho, wo) = conv2d(
        x,
        c_in,
        h,
        w,
        wt.f32(&format!("{prefix}.conv1.0.weight"))?,
        c_out,
        3,
        stride,
        1,
        None,
    );
    bn2d(&mut y, c_out, ho * wo, &format!("{prefix}.conv1.1"), wt)?;
    for v in y.iter_mut() {
        *v = silu(*v);
    }
    let (mut y, ho2, wo2) = conv2d(
        &y,
        c_out,
        ho,
        wo,
        wt.f32(&format!("{prefix}.conv2.0.weight"))?,
        c_out,
        3,
        1,
        1,
        None,
    );
    bn2d(&mut y, c_out, ho2 * wo2, &format!("{prefix}.conv2.1"), wt)?;
    apply_se(
        &mut y,
        c_out,
        ho2 * wo2,
        &format!("{prefix}.conv2.2.fc"),
        wt,
    )?;

    let mut sc = if stride != 1 || c_in != c_out {
        let (mut s, _, _) = conv2d(
            x,
            c_in,
            h,
            w,
            wt.f32(&format!("{prefix}.shortcut.0.weight"))?,
            c_out,
            1,
            stride,
            0,
            None,
        );
        bn2d(
            &mut s,
            c_out,
            ho2 * wo2,
            &format!("{prefix}.shortcut.1"),
            wt,
        )?;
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

/// stem + stage1..4 的输出。
pub struct StageOut {
    /// stage2 输出（local 分支来源），[local_c, local_h, local_w]
    pub local_map: Vec<f32>,
    pub local_c: usize,
    pub local_h: usize,
    pub local_w: usize,
    /// stage4 输出（global 分支来源），[global_c, global_h, global_w]
    pub global_map: Vec<f32>,
    pub global_c: usize,
    pub global_h: usize,
    pub global_w: usize,
}

/// HanziResBackbone.forward_maps：返回 stage2 与 stage4 两张特征图。
pub fn forward_stages(
    image: &[f32],
    h: usize,
    w: usize,
    cfg: &Config,
    wt: &Weights,
    prefix: &str,
) -> Result<StageOut, String> {
    let (c1, c2, c3, c4) = (cfg.c1, cfg.c2, cfg.c3, cfg.c4);
    let stem_ch = cfg.stem_ch;

    let (mut x, mut hh, mut ww) = conv2d(
        image,
        cfg.in_chans,
        h,
        w,
        wt.f32(&format!("{prefix}.stem.0.weight"))?,
        stem_ch,
        3,
        1,
        1,
        None,
    );
    bn2d(&mut x, stem_ch, hh * ww, &format!("{prefix}.stem.1"), wt)?;
    for v in x.iter_mut() {
        *v = silu(*v);
    }
    let (x2, hh2, ww2) = conv2d(
        &x,
        stem_ch,
        hh,
        ww,
        wt.f32(&format!("{prefix}.stem.3.weight"))?,
        c1,
        3,
        2,
        1,
        None,
    );
    x = x2;
    hh = hh2;
    ww = ww2;
    bn2d(&mut x, c1, hh * ww, &format!("{prefix}.stem.4"), wt)?;
    for v in x.iter_mut() {
        *v = silu(*v);
    }

    let stages: [(usize, usize, &str); 4] = [
        (c1, c1, "stage1"),
        (c1, c2, "stage2"),
        (c2, c3, "stage3"),
        (c3, c4, "stage4"),
    ];
    let depths = [cfg.depth1, cfg.depth2, cfg.depth3, cfg.depth4];
    let mut local: Option<(Vec<f32>, usize, usize)> = None;
    let mut c_in = c1;
    for (si, (_sc_in, sc_out, sname)) in stages.iter().enumerate() {
        let stage_stride = if si == 0 { 1 } else { 2 };
        for bi in 0..depths[si] {
            let stride = if bi == 0 { stage_stride } else { 1 };
            let in_ch = if bi == 0 { c_in } else { *sc_out };
            let bp = format!("{prefix}.{sname}.{bi}");
            let (nx, nh, nw) = res_block(&x, in_ch, hh, ww, *sc_out, stride, &bp, wt)?;
            x = nx;
            hh = nh;
            ww = nw;
        }
        c_in = *sc_out;
        if si == 1 {
            local = Some((x.clone(), hh, ww));
        }
    }
    let (local_map, local_h, local_w) = local.ok_or("stage2 not found")?;
    Ok(StageOut {
        local_map,
        local_c: c2,
        local_h,
        local_w,
        global_map: x,
        global_c: c4,
        global_h: hh,
        global_w: ww,
    })
}

/// Dual-Domain ResidualBlock（mixsingle4 / mixline2 专用）：
/// 权重键名：conv1.weight, bn1.bn_{modality}, conv2.weight, bn2.bn_{modality}, se.fc.{0,2}.weight,
/// optional shortcut_conv.weight + shortcut_bn.bn_{modality}。
#[allow(clippy::too_many_arguments)]
pub fn res_block_dual(
    x: &[f32],
    c_in: usize,
    h: usize,
    w: usize,
    c_out: usize,
    stride_h: usize,
    stride_w: usize,
    prefix: &str,
    modality: &str,
    wt: &Weights,
) -> Result<(Vec<f32>, usize, usize), String> {
    let (mut y, ho, wo) = conv2d_hw(
        x,
        c_in,
        h,
        w,
        wt.f32(&format!("{prefix}.conv1.weight"))?,
        c_out,
        3,
        stride_h,
        stride_w,
        1,
        None,
    );
    bn2d_dual(&mut y, c_out, ho * wo, &format!("{prefix}.bn1"), modality, wt)?;
    for v in y.iter_mut() {
        *v = silu(*v);
    }
    let (mut y, ho2, wo2) = conv2d_hw(
        &y,
        c_out,
        ho,
        wo,
        wt.f32(&format!("{prefix}.conv2.weight"))?,
        c_out,
        3,
        1,
        1,
        1,
        None,
    );
    bn2d_dual(&mut y, c_out, ho2 * wo2, &format!("{prefix}.bn2"), modality, wt)?;
    apply_se(&mut y, c_out, ho2 * wo2, &format!("{prefix}.se.fc"), wt)?;

    let mut sc = if stride_h != 1 || stride_w != 1 || c_in != c_out {
        let (mut s, _, _) = conv2d_hw(
            x,
            c_in,
            h,
            w,
            wt.f32(&format!("{prefix}.shortcut_conv.weight"))?,
            c_out,
            1,
            stride_h,
            stride_w,
            0,
            None,
        );
        bn2d_dual(
            &mut s,
            c_out,
            ho2 * wo2,
            &format!("{prefix}.shortcut_bn"),
            modality,
            wt,
        )?;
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

/// 双输入干 + 全链路 Dual-Domain BN 的 stem + stage1..4（mixsingle4: stride34_w=2, mixline2: stride34_w=1）。
#[allow(clippy::too_many_arguments)]
pub fn forward_stages_dual(
    image: &[f32],
    in_chans: usize,
    h: usize,
    w: usize,
    cfg: &Config,
    wt: &Weights,
    prefix: &str,
    modality: &str,
    stride34_w: usize,
) -> Result<StageOut, String> {
    let (c1, c2, c3, c4) = (cfg.c1, cfg.c2, cfg.c3, cfg.c4);
    let stem_ch = cfg.stem_ch;
    let stem_p = format!("{prefix}.{modality}_stem");

    let (mut x, mut hh, mut ww) = conv2d(
        image,
        in_chans,
        h,
        w,
        wt.f32(&format!("{stem_p}.0.weight"))?,
        stem_ch,
        3,
        1,
        1,
        None,
    );
    bn2d(&mut x, stem_ch, hh * ww, &format!("{stem_p}.1"), wt)?;
    for v in x.iter_mut() {
        *v = silu(*v);
    }
    let (x2, hh2, ww2) = conv2d(
        &x,
        stem_ch,
        hh,
        ww,
        wt.f32(&format!("{stem_p}.3.weight"))?,
        c1,
        3,
        2,
        1,
        None,
    );
    x = x2;
    hh = hh2;
    ww = ww2;
    bn2d(&mut x, c1, hh * ww, &format!("{stem_p}.4"), wt)?;
    for v in x.iter_mut() {
        *v = silu(*v);
    }

    let stages: [(usize, &str, usize, usize); 4] = [
        (c1, "stage1", 1, 1),
        (c2, "stage2", 2, 2),
        (c3, "stage3", 2, stride34_w),
        (c4, "stage4", 2, stride34_w),
    ];
    let depths = [cfg.depth1, cfg.depth2, cfg.depth3, cfg.depth4];
    let mut local: Option<(Vec<f32>, usize, usize)> = None;
    let mut c_in = c1;
    for (si, (sc_out, sname, st_h, st_w)) in stages.iter().enumerate() {
        for bi in 0..depths[si] {
            let (sh, sw) = if bi == 0 { (*st_h, *st_w) } else { (1, 1) };
            let in_ch = if bi == 0 { c_in } else { *sc_out };
            let bp = format!("{prefix}.{sname}.{bi}");
            let (nx, nh, nw) =
                res_block_dual(&x, in_ch, hh, ww, *sc_out, sh, sw, &bp, modality, wt)?;
            x = nx;
            hh = nh;
            ww = nw;
        }
        c_in = *sc_out;
        if si == 1 {
            local = Some((x.clone(), hh, ww));
        }
    }
    let (local_map, local_h, local_w) = local.ok_or("stage2 not found")?;
    Ok(StageOut {
        local_map,
        local_c: c2,
        local_h,
        local_w,
        global_map: x,
        global_c: c4,
        global_h: hh,
        global_w: ww,
    })
}
