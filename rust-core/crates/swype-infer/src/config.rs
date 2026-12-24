//! Self-describing OL25 v2 `config.bin` reader for Swype CTC models (arch = 10).

use std::collections::HashMap;
use std::fs;

const MAGIC: &[u8; 4] = b"OL25";
pub const ARCH_SWYPE_LNN_CTC: usize = 10;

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
    pub num_classes: usize,
    pub in_dim: usize,
    pub d_model: usize,
    pub conv_layers: usize,
    pub conv_kernel: usize,
    pub conv_dilations: [usize; 4],
    pub se_hidden: usize,
    pub lnn_layers: usize,
    pub lnn_hidden: usize,
    pub lnn_bb_dim: usize,
    pub resample_len: usize,
    pub sigma_x: f32,
    pub sigma_y: f32,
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
        if version != 2 {
            return Err(format!("unsupported config version {version} (expected 2)"));
        }
        let m = parse_v2(b)?;
        Ok(Self::from_map(&m))
    }

    pub fn from_map(m: &FieldMap) -> Self {
        Config {
            arch: m.usz("arch", ARCH_SWYPE_LNN_CTC),
            num_classes: m.usz("num_classes", 27),
            in_dim: m.usz("in_dim", 38),
            d_model: m.usz("d_model", 64),
            conv_layers: m.usz("conv_layers", 2),
            conv_kernel: m.usz("conv_kernel", 5),
            conv_dilations: [
                m.usz("conv_d0", 1),
                m.usz("conv_d1", 2),
                m.usz("conv_d2", 1),
                m.usz("conv_d3", 1),
            ],
            se_hidden: m.usz("se_hidden", 16),
            lnn_layers: m.usz("lnn_layers", 2),
            lnn_hidden: m.usz("lnn_hidden", 48),
            lnn_bb_dim: m.usz("lnn_bb_dim", 64),
            resample_len: m.usz("resample_len", 64),
            sigma_x: m.fval("sigma_x", 0.08),
            sigma_y: m.fval("sigma_y", 0.22),
        }
    }
}
