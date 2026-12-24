//! Self-describing OL25 v2 `config.bin` reader for RustASR CTC models (arch = 20).

use std::collections::HashMap;
use std::fs;

const MAGIC: &[u8; 4] = b"OL25";
pub const ARCH_RUSTASR_CTC: usize = 20;

#[derive(Debug, Clone, Copy)]
enum Entry {
    U32(u32),
    F32(f32),
}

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
}

#[derive(Debug, Clone)]
pub struct Config {
    pub arch: usize,
    pub vocab_size: usize,
    pub in_mels: usize,
    pub stem_ch: usize,
    pub stem_groups: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub n_heads: usize,
    pub ffn_dim: usize,
    pub conv_kernel: usize,
    pub se_hidden: usize,
    pub bottleneck_dim: usize,
    pub inter_ctc_mask: u32,
    pub rope_base: f32,
    pub norm_eps: f32,
}

impl Config {
    pub fn has_inter_ctc(&self, layer_idx: usize) -> bool {
        layer_idx < 32 && ((self.inter_ctc_mask >> layer_idx) & 1) != 0
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let b = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::from_bytes(&b).map_err(|e| format!("{path}: {e}"))
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        if b.len() < 8 || &b[0..4] != MAGIC {
            return Err("bad magic (expected OL25)".into());
        }
        let version = u32::from_le_bytes(b[4..8].try_into().unwrap());
        if version != 2 {
            return Err(format!("unsupported config version {version} (expected 2)"));
        }
        let m = parse_v2(b)?;
        Ok(Self::from_map(&m))
    }

    pub fn from_map(m: &FieldMap) -> Self {
        Config {
            arch: m.usz("arch", ARCH_RUSTASR_CTC),
            vocab_size: m.usz("vocab_size", 4537),
            in_mels: m.usz("in_mels", 80),
            stem_ch: m.usz("stem_ch", 32),
            stem_groups: m.usz("stem_groups", 8),
            d_model: m.usz("d_model", 160),
            num_layers: m.usz("num_layers", 6),
            n_heads: m.usz("n_heads", 4),
            ffn_dim: m.usz("ffn_dim", 320),
            conv_kernel: m.usz("conv_kernel", 9),
            se_hidden: m.usz("se_hidden", 32),
            bottleneck_dim: m.usz("bottleneck_dim", 128),
            inter_ctc_mask: m.u32("inter_ctc_mask").unwrap_or(0),
            rope_base: m.fval("rope_base", 10000.0),
            norm_eps: m.fval("norm_eps", 1e-5),
        }
    }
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
