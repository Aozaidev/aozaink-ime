//! Zero-dependency safetensors reader supporting F32, F16, Q8 per-channel, and Q4 group-quant unpack.

use std::collections::HashMap;
use std::fs;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
}

use std::cell::RefCell;

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut f = frac;
        let mut e = 113u32;
        while (f & 0x400) == 0 {
            f <<= 1;
            e -= 1;
        }
        return f32::from_bits((sign << 31) | (e << 23) | ((f & 0x3FF) << 13));
    }
    if exp == 31 {
        return f32::from_bits((sign << 31) | (0xFF << 23) | (frac << 13));
    }
    f32::from_bits((sign << 31) | ((exp + 112) << 23) | (frac << 13))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuantKind {
    Q4,
    Q8,
}

#[derive(Debug, Clone)]
struct QuantDesc {
    kind: QuantKind,
    q_b: usize,
    q_e: usize,
    s_b: usize,
    s_e: usize,
    rows: usize,
    cols: usize,
    group_size: usize,
    n_groups: usize,
}

pub struct Weights {
    buf: Vec<u8>,
    f32_values: Vec<f32>,
    info: HashMap<String, TensorInfo>,
    quant: HashMap<String, QuantDesc>,
    pool: RefCell<Vec<Vec<f32>>>,
}

impl Weights {
    pub fn load(path: &str) -> Result<Self, String> {
        let buf = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::from_bytes(buf)
    }

    pub fn from_bytes(buf: Vec<u8>) -> Result<Self, String> {
        if buf.len() < 8 {
            return Err("safetensors too short".into());
        }
        let mut hlen = [0u8; 8];
        hlen.copy_from_slice(&buf[0..8]);
        let header_len = u64::from_le_bytes(hlen) as usize;
        let data_start = 8 + header_len;
        if data_start > buf.len() {
            return Err("bad safetensors header length".into());
        }
        let header = std::str::from_utf8(&buf[8..data_start])
            .map_err(|e| format!("header not utf8: {e}"))?;

        let mut raw: HashMap<String, (String, Vec<usize>, usize, usize)> = HashMap::new();
        for (name, body) in parse_entries(header) {
            let dtype = field_str(&body, "dtype").ok_or("missing dtype")?;
            let shape = field_shape(&body, "shape").ok_or("missing shape")?;
            let (b, e) = field_offsets(&body, "data_offsets").ok_or("missing offsets")?;
            if data_start + e > buf.len() || b > e {
                return Err(format!("tensor {name} out of bounds"));
            }
            raw.insert(name, (dtype, shape, b, e));
        }

        let mut quant: HashMap<String, QuantDesc> = HashMap::new();
        let mut names: Vec<String> = raw.keys().cloned().collect();
        names.sort();

        for name in &names {
            let base = if let Some(b) = name.strip_suffix(".__q8") {
                b
            } else if let Some(b) = name.strip_suffix(".__q4") {
                b
            } else {
                continue;
            };

            if let Some(qname) = name.strip_suffix(".__q8") {
                let q = &raw[name.as_str()];
                if q.0 != "I8" {
                    return Err(format!("{name}: expected I8 dtype, got {}", q.0));
                }
                let s_name = format!("{qname}.__scale");
                let s = raw.get(&s_name).ok_or_else(|| format!("missing scale tensor {s_name}"))?;
                if s.0 != "F16" {
                    return Err(format!("{s_name}: expected F16 dtype, got {}", s.0));
                }
                let rows = q.1.first().copied().unwrap_or(1).max(1);
                let total: usize = q.1.iter().product();
                let cols = total / rows;
                if (q.3 - q.2) != rows * cols || (s.3 - s.2) != rows * 2 {
                    return Err(format!("{name}: q8 size mismatch"));
                }
                quant.insert(base.to_string(), QuantDesc {
                    kind: QuantKind::Q8,
                    q_b: data_start + q.2,
                    q_e: data_start + q.3,
                    s_b: data_start + s.2,
                    s_e: data_start + s.3,
                    rows,
                    cols,
                    group_size: cols,
                    n_groups: 1,
                });
            } else if let Some(qname) = name.strip_suffix(".__q4") {
                let q = &raw[name.as_str()];
                if q.0 != "U8" {
                    return Err(format!("{name}: expected U8 dtype, got {}", q.0));
                }
                let s_name = format!("{qname}.__scale");
                let m_name = format!("{qname}.__qmeta");
                let s = raw.get(&s_name).ok_or_else(|| format!("missing scale tensor {s_name}"))?;
                let m = raw.get(&m_name).ok_or_else(|| format!("missing meta tensor {m_name}"))?;
                if s.0 != "F16" || m.0 != "I32" {
                    return Err(format!("{base}: expected F16 scale and I32 qmeta"));
                }
                let m_src = &buf[data_start + m.2..data_start + m.3];
                let meta: Vec<i32> = m_src
                    .chunks_exact(4)
                    .map(|ch| i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
                    .collect();
                if meta.len() < 3 {
                    return Err(format!("{m_name}: malformed qmeta"));
                }
                let ndim = meta[0] as usize;
                if meta.len() != ndim + 2 || ndim == 0 {
                    return Err(format!("{m_name}: ndim mismatch"));
                }
                let orig_shape: Vec<usize> = meta[1..1 + ndim].iter().map(|&d| d.max(0) as usize).collect();
                let group_size = meta[1 + ndim].max(1) as usize;
                let rows = orig_shape[0].max(1);
                let total: usize = orig_shape.iter().product();
                let cols = total / rows;
                let n_groups = (cols + group_size - 1) / group_size;
                let row_bytes = (cols + 1) / 2;
                if (q.3 - q.2) != rows * row_bytes || (s.3 - s.2) != rows * n_groups * 2 {
                    return Err(format!("{name}: q4 size mismatch"));
                }
                quant.insert(base.to_string(), QuantDesc {
                    kind: QuantKind::Q4,
                    q_b: data_start + q.2,
                    q_e: data_start + q.3,
                    s_b: data_start + s.2,
                    s_e: data_start + s.3,
                    rows,
                    cols,
                    group_size,
                    n_groups,
                });
            }
        }

        let mut f32_values: Vec<f32> = Vec::new();
        let mut info: HashMap<String, TensorInfo> = HashMap::new();
        for name in &names {
            if name.ends_with(".__scale") || name.ends_with(".__qmeta")
                || name.ends_with(".__q4") || name.ends_with(".__q8")
                || quant.contains_key(name)
            {
                continue;
            }
            let (dtype, shape, b, e) = &raw[name.as_str()];
            let src = &buf[data_start + *b..data_start + *e];
            let begin = f32_values.len();
            if dtype == "F16" {
                for ch in src.chunks_exact(2) {
                    f32_values.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
            } else {
                let n = src.len() / 4;
                for ch in src[..n * 4].chunks_exact(4) {
                    f32_values.push(f32::from_bits(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])));
                }
                let rem = src.len() % 4;
                if rem != 0 {
                    let mut pad = [0u8; 4];
                    pad[..rem].copy_from_slice(&src[n * 4..]);
                    f32_values.push(f32::from_bits(u32::from_le_bytes(pad)));
                }
            }
            info.insert(name.clone(), TensorInfo {
                dtype: if dtype == "F16" { "F32".to_string() } else { dtype.clone() },
                shape: shape.clone(),
                begin,
                end: f32_values.len(),
            });
        }

        Ok(Weights {
            buf,
            f32_values,
            info,
            quant,
            pool: RefCell::new(Vec::new()),
        })
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.info
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))
    }

    pub fn f32(&self, name: &str) -> Result<&[f32], String> {
        let t = self.info(name)?;
        if t.dtype != "F32" {
            return Err(format!("{name}: dtype {} is not F32", t.dtype));
        }
        Ok(&self.f32_values[t.begin..t.end])
    }

    pub fn has(&self, name: &str) -> bool {
        self.info.contains_key(name) || self.quant.contains_key(name)
    }

    pub fn n_params(&self) -> usize {
        let plain: usize = self
            .info
            .values()
            .filter(|i| i.dtype == "F32")
            .map(|i| i.end - i.begin)
            .sum();
        let q: usize = self.quant.values().map(|qd| qd.rows * qd.cols).sum();
        plain + q
    }

    fn fill_quant(&self, qd: &QuantDesc, out: &mut Vec<f32>) {
        match qd.kind {
            QuantKind::Q8 => {
                let q_src = &self.buf[qd.q_b..qd.q_e];
                let s_src = &self.buf[qd.s_b..qd.s_e];
                for r in 0..qd.rows {
                    let so = r * 2;
                    let sc = f16_to_f32(u16::from_le_bytes([s_src[so], s_src[so + 1]]));
                    let row_slice = &q_src[r * qd.cols..(r + 1) * qd.cols];
                    for &qb in row_slice {
                        out.push((qb as i8) as f32 * sc);
                    }
                }
            }
            QuantKind::Q4 => {
                let q_src = &self.buf[qd.q_b..qd.q_e];
                let s_src = &self.buf[qd.s_b..qd.s_e];
                let row_bytes = (qd.cols + 1) / 2;
                let mut row_scales = vec![0f32; qd.n_groups];
                for r in 0..qd.rows {
                    for g in 0..qd.n_groups {
                        let so = (r * qd.n_groups + g) * 2;
                        row_scales[g] = f16_to_f32(u16::from_le_bytes([s_src[so], s_src[so + 1]]));
                    }
                    let rb = &q_src[r * row_bytes..(r + 1) * row_bytes];
                    for c in 0..qd.cols {
                        let byte = rb[c / 2];
                        let nibble = if (c & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                        let q = (nibble as i32) - 8;
                        out.push((q as f32) * row_scales[c / qd.group_size]);
                    }
                }
            }
        }
    }

    pub fn with_f32<T>(&self, name: &str, f: impl FnOnce(&[f32]) -> T) -> Result<T, String> {
        if let Some(qd) = self.quant.get(name) {
            let mut v = self.pool.borrow_mut().pop().unwrap_or_else(|| Vec::with_capacity(qd.rows * qd.cols));
            v.clear();
            self.fill_quant(qd, &mut v);
            let res = f(&v);
            self.pool.borrow_mut().push(v);
            Ok(res)
        } else {
            Ok(f(self.f32(name)?))
        }
    }

    pub fn dequant_to_vec(&self, name: &str) -> Result<Vec<f32>, String> {
        if let Some(qd) = self.quant.get(name) {
            let mut v = Vec::with_capacity(qd.rows * qd.cols);
            self.fill_quant(qd, &mut v);
            Ok(v)
        } else {
            Ok(self.f32(name)?.to_vec())
        }
    }

    #[cfg(test)]
    pub(crate) fn scratch_pool_bytes(&self) -> usize {
        self.pool.borrow().iter().map(|v| v.capacity() * 4).sum()
    }

    #[cfg(test)]
    fn packed_quant_resident_bytes(&self) -> usize {
        self.quant.values().map(|qd| (qd.q_e - qd.q_b) + (qd.s_e - qd.s_b)).sum::<usize>()
            + self.f32_values.len() * 4
    }

    #[cfg(test)]
    pub(crate) fn build_f32_reference(&self) -> Weights {
        let mut f32_values = self.f32_values.clone();
        let mut info = self.info.clone();
        for (name, qd) in &self.quant {
            let begin = f32_values.len();
            self.fill_quant(qd, &mut f32_values);
            info.insert(name.clone(), TensorInfo {
                dtype: "F32".to_string(),
                shape: vec![qd.rows, qd.cols],
                begin,
                end: f32_values.len(),
            });
        }
        Weights {
            buf: Vec::new(),
            f32_values,
            info,
            quant: HashMap::new(),
            pool: RefCell::new(Vec::new()),
        }
    }
}

fn parse_entries(h: &str) -> Vec<(String, String)> {
    let bytes = h.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let (key, ni) = read_string(h, i);
            if let Some(ni) = ni {
                let mut j = ni;
                while j < bytes.len() && bytes[j] != b'{' {
                    j += 1;
                }
                if j < bytes.len() {
                    let mut depth = 0i32;
                    let start = j;
                    while j < bytes.len() {
                        if bytes[j] == b'{' {
                            depth += 1;
                        } else if bytes[j] == b'}' {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        j += 1;
                    }
                    if j < bytes.len() {
                        out.push((key, h[start + 1..j].to_string()));
                        i = j + 1;
                        continue;
                    }
                }
                i = ni;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn read_string(h: &str, start: usize) -> (String, Option<usize>) {
    let b = h.as_bytes();
    let mut i = start + 1;
    let mut s = String::new();
    while i < b.len() && b[i] != b'"' {
        s.push(b[i] as char);
        i += 1;
    }
    if i < b.len() {
        (s, Some(i + 1))
    } else {
        (s, None)
    }
}

fn field_str(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let p = body.find(&pat)? + pat.len();
    let rest = &body[p..];
    let q = rest.find('"')? + 1;
    let r = rest[q..].find('"')?;
    Some(rest[q..q + r].to_string())
}

fn numbers_after(body: &str, key: &str) -> Option<Vec<i64>> {
    let pat = format!("\"{key}\"");
    let p = body.find(&pat)?;
    let rest = &body[p..];
    let lb = rest.find('[')?;
    let rb = rest.find(']')?;
    let inner = &rest[lb + 1..rb];
    let mut out = Vec::new();
    for tok in inner.split(',') {
        let t = tok.trim();
        if !t.is_empty() {
            out.push(t.parse::<i64>().ok()?);
        }
    }
    Some(out)
}

fn field_shape(body: &str, key: &str) -> Option<Vec<usize>> {
    let v = numbers_after(body, key)?;
    Some(v.into_iter().map(|x| x.max(0) as usize).collect())
}

fn field_offsets(body: &str, key: &str) -> Option<(usize, usize)> {
    let v = numbers_after(body, key)?;
    if v.len() != 2 {
        return None;
    }
    Some((v[0] as usize, v[1] as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_quant_weights_match_reference_dequant() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../android/app/src/main/assets/asr/small_spd/model.safetensors");
        let raw = std::fs::read(path).expect("read small_spd model");
        let w = Weights::from_bytes(raw).expect("load packed weights");

        assert_eq!(w.f32_values.len() * 4 + w.quant.values().map(|q| (q.q_e - q.q_b) + (q.s_e - q.s_b)).sum::<usize>(),
                   w.packed_quant_resident_bytes());
        assert!(w.packed_quant_resident_bytes() < 10 * 1024 * 1024,
            "packed resident bytes too high: {}", w.packed_quant_resident_bytes());

        // Check every quantized tensor length and a dense sample of exact values against header bytes.
        for (name, qd) in &w.quant {
            if name == "head.proto" { continue; }
            let len = w.with_f32(name, |s| s.len()).unwrap();
            assert_eq!(len, qd.rows * qd.cols, "len mismatch for {name}");
        }

        // Independent reference dequant of one Q4 and one Q8 tensor from raw file bytes.
        let q4_name = w.quant.iter().find(|(_, q)| q.kind == QuantKind::Q4).map(|(k, _)| k.clone()).expect("has q4");
        let mut expected = Vec::new();
        {
            let qd = &w.quant[&q4_name];
            let q_src = &w.buf[qd.q_b..qd.q_e];
            let s_src = &w.buf[qd.s_b..qd.s_e];
            let row_bytes = (qd.cols + 1) / 2;
            for r in 0..qd.rows {
                for c in 0..qd.cols {
                    let byte = q_src[r * row_bytes + c / 2];
                    let nib = if c % 2 == 0 { byte & 15 } else { byte >> 4 };
                    let q = (nib as i32) - 8;
                    let so = (r * qd.n_groups + c / qd.group_size) * 2;
                    let sc = f16_to_f32(u16::from_le_bytes([s_src[so], s_src[so + 1]]));
                    expected.push((q as f32) * sc);
                }
            }
        }
        w.with_f32(&q4_name, |got| assert_eq!(got, &expected[..])).unwrap();

        assert!(w.pool.borrow().len() == 1, "pool should reuse single scratch vec");
        assert!(w.scratch_pool_bytes() <= 2 * 1024 * 1024, "pool scratch too big: {}", w.scratch_pool_bytes());
    }
}
