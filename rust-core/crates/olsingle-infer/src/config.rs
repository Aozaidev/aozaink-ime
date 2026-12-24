//! config.bin 读取（v2 自描述 name-value 格式）。
//!
//! 格式 v2:
//!   magic "OL25"(4) | version u32 = 2 | n_entries u32
//!   n × { u16 name_len | name utf8 | u8 type(0=u32,1=f32) | 4 bytes value }
//!
//! **扩展方式：加一个新参数只需**
//!   1. Python 侧往 `CONFIG_U32_FIELDS` / `CONFIG_F32_FIELDS` 加名字（或直接往 dict 塞）
//!   2. Rust 侧 `Config` 里加一个字段 + 一行 `m.u32("新名字").unwrap_or(默认值)`
//! 格式本身不用动，老文件也不会失效（未知字段自动忽略，缺失字段走默认值）。
//!
//! v1（定长 10×u32 + 4×f32）仍然兼容，防止旧导出文件读不了。

use std::collections::HashMap;
use std::fs;

const MAGIC: &[u8; 4] = b"OL25";

#[derive(Debug, Clone, Copy)]
enum Entry {
    U32(u32),
    F32(f32),
}

/// v2 的 name-value 表，带类型化读取。
pub struct FieldMap {
    map: HashMap<String, Entry>,
}

impl FieldMap {
    pub fn u32(&self, name: &str) -> Option<u32> {
        match self.map.get(name) {
            Some(Entry::U32(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn f32(&self, name: &str) -> Option<f32> {
        match self.map.get(name) {
            Some(Entry::F32(v)) => Some(*v),
            Some(Entry::U32(v)) => Some(*v as f32),
            None => None,
        }
    }

    pub fn usz(&self, name: &str, default: usize) -> usize {
        self.u32(name).map(|v| v as usize).unwrap_or(default)
    }

    pub fn fval(&self, name: &str, default: f32) -> f32 {
        self.f32(name).unwrap_or(default)
    }

    pub fn keys(&self) -> Vec<&str> {
        self.map.keys().map(|s| s.as_str()).collect()
    }
}

#[derive(Debug, Clone)]
pub struct Config {
    pub num_glyphs: usize,
    pub in_dim: usize,
    pub embed_dim: usize,
    pub lnn_units: usize,
    pub spatial_width: usize,
    pub grid_size: usize,
    pub max_points: usize,
    pub backbone_is_cfc: bool,
    pub lnn_mixed_memory: bool,
    pub lnn_backbone_layers: usize,
    pub classifier_scale: f32,
    pub engram_scale: f32,
    pub engram_mix_logit: f32,
    pub mix_confidence_weight: f32,
    // ── 图像单字模型（aozaink/v2）专用；轨迹模型为 0/默认 ──
    pub arch: usize,
    pub image_size: usize,
    pub in_chans: usize,
    pub stem_ch: usize,
    pub c1: usize,
    pub c2: usize,
    pub c3: usize,
    pub c4: usize,
    pub depth1: usize,
    pub depth2: usize,
    pub depth3: usize,
    pub depth4: usize,
    pub local_ch: usize,
    pub fusion_ch: usize,
    pub has_se: bool,
    // ── 行识别模型（line4_segctc）专用 ──
    pub temporal_n: usize,
    pub temporal_d0: usize,
    pub temporal_d1: usize,
    pub temporal_d2: usize,
    pub temporal_d3: usize,
    pub rnn_hidden: usize,
    pub rnn_layers: usize,
    pub step_ratio: f32,
    pub context_dim: usize,
    pub context_max_gate: f32,
    pub context_enabled: bool,
    // ── olline5 & olsingle26 候选 Engram 扩展字段（旧文件默认 false/0） ──
    pub has_vpool: bool,
    pub use_rnn_residual: bool,
    pub candidate_neighbors: usize,
    pub candidate_mix_scale_logit: f32,
    pub candidate_background_bias: f32,
    // ── 双模态 mixsingle4 / mixline2 专用 ──
    pub offline_in_chans: usize,
}

fn parse_v2(b: &[u8]) -> Result<FieldMap, String> {
    let n = u32::from_le_bytes(
        b.get(8..12)
            .ok_or("v2: truncated entry count")?
            .try_into()
            .unwrap(),
    ) as usize;
    let mut map = HashMap::with_capacity(n);
    let mut i = 12usize;
    for k in 0..n {
        let nlen = u16::from_le_bytes(
            b.get(i..i + 2)
                .ok_or_else(|| format!("v2: truncated name_len @{k}"))?
                .try_into()
                .unwrap(),
        ) as usize;
        i += 2;
        let name = std::str::from_utf8(
            b.get(i..i + nlen)
                .ok_or_else(|| format!("v2: truncated name @{k}"))?,
        )
        .map_err(|e| format!("v2: bad utf8 name @{k}: {e}"))?
        .to_string();
        i += nlen;
        let ty = *b.get(i).ok_or_else(|| format!("v2: truncated type @{k}"))?;
        i += 1;
        let raw = b
            .get(i..i + 4)
            .ok_or_else(|| format!("v2: truncated value @{k}"))?;
        let arr: [u8; 4] = raw.try_into().unwrap();
        i += 4;
        let e = match ty {
            0 => Entry::U32(u32::from_le_bytes(arr)),
            1 => Entry::F32(f32::from_le_bytes(arr)),
            other => return Err(format!("v2: unknown type {other} for {name}")),
        };
        map.insert(name, e);
    }
    Ok(FieldMap { map })
}

fn parse_v1(b: &[u8]) -> Result<FieldMap, String> {
    // v1: 10 × u32 紧跟 4 × f32
    const U32_NAMES: [&str; 10] = [
        "num_glyphs",
        "in_dim",
        "embed_dim",
        "lnn_units",
        "spatial_width",
        "grid_size",
        "max_points",
        "backbone_is_cfc",
        "lnn_mixed_memory",
        "lnn_backbone_layers",
    ];
    const F32_NAMES: [&str; 4] = [
        "classifier_scale",
        "engram_scale",
        "engram_mix_logit",
        "mix_confidence_weight",
    ];
    let mut map = HashMap::new();
    for (k, name) in U32_NAMES.iter().enumerate() {
        let off = 8 + 4 * k;
        let v = u32::from_le_bytes(
            b.get(off..off + 4)
                .ok_or("v1: truncated")?
                .try_into()
                .unwrap(),
        );
        map.insert((*name).to_string(), Entry::U32(v));
    }
    let base = 8 + 4 * U32_NAMES.len();
    for (k, name) in F32_NAMES.iter().enumerate() {
        let off = base + 4 * k;
        let v = f32::from_le_bytes(
            b.get(off..off + 4)
                .ok_or("v1: truncated")?
                .try_into()
                .unwrap(),
        );
        map.insert((*name).to_string(), Entry::F32(v));
    }
    Ok(FieldMap { map })
}

impl Config {
    pub fn load(path: &str) -> Result<Self, String> {
        let b = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::from_bytes(&b).map_err(|e| format!("{path}: {e}"))
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 8 || &b[0..4] != MAGIC {
            return Err("bad magic (expected OL25)".into());
        }
        let version = u32::from_le_bytes(b[4..8].try_into().unwrap());
        let m = match version {
            2 => parse_v2(b)?,
            1 => parse_v1(b)?,
            other => return Err(format!("unsupported config version {other}")),
        };
        Ok(Config::from_map(&m))
    }

    /// 从 name-value 表构造。**加新参数就在这里加一行**，不用碰格式。
    pub fn from_map(m: &FieldMap) -> Self {
        Config {
            num_glyphs: m.usz("num_glyphs", 0),
            in_dim: m.usz("in_dim", 6),
            embed_dim: m.usz("embed_dim", 0),
            lnn_units: m.usz("lnn_units", 64),
            spatial_width: m.usz("spatial_width", 0),
            grid_size: m.usz("grid_size", 16),
            max_points: m.usz("max_points", 96),
            backbone_is_cfc: m.usz("backbone_is_cfc", 1) != 0,
            lnn_mixed_memory: m.usz("lnn_mixed_memory", 1) != 0,
            lnn_backbone_layers: m.usz("lnn_backbone_layers", 1),
            classifier_scale: m.fval("classifier_scale", 1.0),
            engram_scale: m.fval("engram_scale", 1.0),
            engram_mix_logit: m.fval("engram_mix_logit", 0.0),
            mix_confidence_weight: m.fval("mix_confidence_weight", 0.0),
            arch: m.usz("arch", 0),
            image_size: m.usz("image_size", 64),
            in_chans: m.usz("in_chans", 1),
            stem_ch: m.usz("stem_ch", 0),
            c1: m.usz("c1", 0),
            c2: m.usz("c2", 0),
            c3: m.usz("c3", 0),
            c4: m.usz("c4", 0),
            depth1: m.usz("depth1", 0),
            depth2: m.usz("depth2", 0),
            depth3: m.usz("depth3", 0),
            depth4: m.usz("depth4", 0),
            local_ch: m.usz("local_ch", 0),
            fusion_ch: m.usz("fusion_ch", 0),
            has_se: m.usz("has_se", 1) != 0,
            temporal_n: m.usz("temporal_n", 0),
            temporal_d0: m.usz("temporal_d0", 1),
            temporal_d1: m.usz("temporal_d1", 1),
            temporal_d2: m.usz("temporal_d2", 1),
            temporal_d3: m.usz("temporal_d3", 1),
            rnn_hidden: m.usz("rnn_hidden", 0),
            rnn_layers: m.usz("rnn_layers", 1),
            step_ratio: m.fval("step_ratio", 0.09),
            context_dim: m.usz("context_dim", 0),
            context_max_gate: m.fval("context_max_gate", 0.0),
            context_enabled: m.usz("context_enabled", 0) != 0,
            has_vpool: m.usz("has_vpool", 0) != 0,
            use_rnn_residual: m.usz("use_rnn_residual", 0) != 0,
            candidate_neighbors: m.usz("candidate_neighbors", 0),
            candidate_mix_scale_logit: m.fval("candidate_mix_scale_logit", -1.0986123),
            candidate_background_bias: m.fval("candidate_background_bias", 0.0),
            offline_in_chans: m.usz("offline_in_chans", 1),
        }
    }
}
