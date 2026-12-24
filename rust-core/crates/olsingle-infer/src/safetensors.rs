//! 手写 safetensors 读取器（零依赖）。
//!
//! 格式： [u64 LE header_len][header JSON][data]
//! header: {"name": {"dtype":"F32","shape":[..],"data_offsets":[b,e]}, ...}
//! 只需支持 F32 / I64，够我们的模型用。

use std::collections::HashMap;
use std::fs;

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub begin: usize,
    pub end: usize,
}

pub struct Weights {
    buf: Vec<u8>,
    data_start: usize,
    info: HashMap<String, TensorInfo>,
}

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
        let mut e = 113u32; // 127 - 14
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
            return Err("bad header length".into());
        }
        let header = std::str::from_utf8(&buf[8..data_start])
            .map_err(|e| format!("header not utf8: {e}"))?;
        let mut info = HashMap::new();
        let mut needs_unpack = (data_start % 4) != 0;
        for (name, body) in parse_entries(header) {
            let dtype = field_str(&body, "dtype").ok_or("missing dtype")?;
            let shape = field_shape(&body, "shape").ok_or("missing shape")?;
            let (b, e) = field_offsets(&body, "data_offsets").ok_or("missing offsets")?;
            if dtype == "F16"
                || name.ends_with(".__q8")
                || name.ends_with(".__q4")
                || name.ends_with(".__scale")
                || name.ends_with(".__qmeta")
                || ((b % 4) != 0 && (dtype == "F32" || dtype == "I32"))
            {
                needs_unpack = true;
            }
            info.insert(
                name,
                TensorInfo {
                    dtype,
                    shape,
                    begin: b,
                    end: e,
                },
            );
        }
        if !needs_unpack {
            return Ok(Weights {
                buf,
                data_start,
                info,
            });
        }

        // 将 F16 / Q8 / Q4 张量在加载时无损解包为 4 字节对齐的 F32（Web/端侧部署体积大幅缩减、推理 API 完全统一）
        let mut aligned_words: Vec<u32> = Vec::new();
        let mut new_info: HashMap<String, TensorInfo> = HashMap::with_capacity(info.len());
        let mut keys: Vec<String> = info.keys().cloned().collect();
        keys.sort();
        for name in keys {
            if name.ends_with(".__scale") || name.ends_with(".__qmeta") {
                continue;
            }
            if let Some(base) = name.strip_suffix(".__q8") {
                let q_info = &info[&name];
                if q_info.dtype != "I8" {
                    return Err(format!("{name}: expected I8 dtype, got {}", q_info.dtype));
                }
                let s_name = format!("{base}.__scale");
                let s_info = info
                    .get(&s_name)
                    .ok_or_else(|| format!("missing scale tensor {s_name}"))?;
                if s_info.dtype != "F16" {
                    return Err(format!("{s_name}: expected F16 dtype, got {}", s_info.dtype));
                }
                let q_src = buf
                    .get(data_start + q_info.begin..data_start + q_info.end)
                    .ok_or_else(|| format!("tensor {name} out of bounds"))?;
                let s_src = buf
                    .get(data_start + s_info.begin..data_start + s_info.end)
                    .ok_or_else(|| format!("tensor {s_name} out of bounds"))?;
                let rows = q_info.shape.first().copied().unwrap_or(1).max(1);
                let total = q_src.len();
                let cols = total / rows;
                let scales: Vec<f32> = s_src
                    .chunks_exact(2)
                    .map(|ch| f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])))
                    .collect();
                if scales.len() != rows {
                    return Err(format!("{s_name}: expected {rows} scales, got {}", scales.len()));
                }
                let begin_bytes = aligned_words.len() * 4;
                aligned_words.reserve(total);
                for r in 0..rows {
                    let sc = scales[r];
                    let row_slice = &q_src[r * cols..(r + 1) * cols];
                    for &qb in row_slice {
                        let val = (qb as i8) as f32 * sc;
                        aligned_words.push(val.to_bits());
                    }
                }
                let end_bytes = aligned_words.len() * 4;
                new_info.insert(
                    base.to_string(),
                    TensorInfo {
                        dtype: "F32".to_string(),
                        shape: q_info.shape.clone(),
                        begin: begin_bytes,
                        end: end_bytes,
                    },
                );
                continue;
            }
            if let Some(base) = name.strip_suffix(".__q4") {
                let q_info = &info[&name];
                if q_info.dtype != "U8" {
                    return Err(format!("{name}: expected U8 dtype, got {}", q_info.dtype));
                }
                let s_name = format!("{base}.__scale");
                let m_name = format!("{base}.__qmeta");
                let s_info = info
                    .get(&s_name)
                    .ok_or_else(|| format!("missing scale tensor {s_name}"))?;
                let m_info = info
                    .get(&m_name)
                    .ok_or_else(|| format!("missing meta tensor {m_name}"))?;
                if s_info.dtype != "F16" || m_info.dtype != "I32" {
                    return Err(format!("{base}: expected F16 scale and I32 qmeta"));
                }
                let q_src = buf
                    .get(data_start + q_info.begin..data_start + q_info.end)
                    .ok_or_else(|| format!("tensor {name} out of bounds"))?;
                let s_src = buf
                    .get(data_start + s_info.begin..data_start + s_info.end)
                    .ok_or_else(|| format!("tensor {s_name} out of bounds"))?;
                let m_src = buf
                    .get(data_start + m_info.begin..data_start + m_info.end)
                    .ok_or_else(|| format!("tensor {m_name} out of bounds"))?;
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
                let scales: Vec<f32> = s_src
                    .chunks_exact(2)
                    .map(|ch| f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])))
                    .collect();
                if scales.len() != rows * n_groups {
                    return Err(format!(
                        "{s_name}: expected {} scales, got {}",
                        rows * n_groups,
                        scales.len()
                    ));
                }
                if q_src.len() != rows * row_bytes {
                    return Err(format!(
                        "{name}: expected {} bytes, got {}",
                        rows * row_bytes,
                        q_src.len()
                    ));
                }
                let begin_bytes = aligned_words.len() * 4;
                aligned_words.reserve(total);
                for r in 0..rows {
                    let rb = &q_src[r * row_bytes..(r + 1) * row_bytes];
                    let sb = &scales[r * n_groups..(r + 1) * n_groups];
                    for c in 0..cols {
                        let byte = rb[c / 2];
                        let nibble = if (c & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                        let q = (nibble as i32) - 8;
                        let val = (q as f32) * sb[c / group_size];
                        aligned_words.push(val.to_bits());
                    }
                }
                let end_bytes = aligned_words.len() * 4;
                new_info.insert(
                    base.to_string(),
                    TensorInfo {
                        dtype: "F32".to_string(),
                        shape: orig_shape,
                        begin: begin_bytes,
                        end: end_bytes,
                    },
                );
                continue;
            }
            let t = &info[&name];
            let src = buf
                .get(data_start + t.begin..data_start + t.end)
                .ok_or_else(|| format!("tensor {name} out of bounds"))?;
            let begin_bytes = aligned_words.len() * 4;
            if t.dtype == "F16" {
                let n = src.len() / 2;
                aligned_words.reserve(n);
                for ch in src.chunks_exact(2) {
                    let bits = u16::from_le_bytes([ch[0], ch[1]]);
                    aligned_words.push(f16_to_f32(bits).to_bits());
                }
                let end_bytes = aligned_words.len() * 4;
                new_info.insert(
                    name,
                    TensorInfo {
                        dtype: "F32".to_string(),
                        shape: t.shape.clone(),
                        begin: begin_bytes,
                        end: end_bytes,
                    },
                );
            } else {
                let n = src.len() / 4;
                aligned_words.reserve(n);
                for ch in src.chunks_exact(4) {
                    aligned_words.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
                let rem = src.len() % 4;
                if rem != 0 {
                    let mut pad = [0u8; 4];
                    pad[..rem].copy_from_slice(&src[n * 4..]);
                    aligned_words.push(u32::from_le_bytes(pad));
                }
                let end_bytes = begin_bytes + src.len();
                new_info.insert(
                    name,
                    TensorInfo {
                        dtype: t.dtype.clone(),
                        shape: t.shape.clone(),
                        begin: begin_bytes,
                        end: end_bytes,
                    },
                );
            }
        }
        let mut out_bytes = Vec::with_capacity(aligned_words.len() * 4);
        for w in aligned_words {
            out_bytes.extend_from_slice(&w.to_le_bytes());
        }
        Ok(Weights {
            buf: out_bytes,
            data_start: 0,
            info: new_info,
        })
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo, String> {
        self.info
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))
    }

    pub fn shape(&self, name: &str) -> Result<&[usize], String> {
        Ok(&self.info(name)?.shape)
    }

    /// 取 f32 张量（要求 dtype=F32）。
    pub fn f32(&self, name: &str) -> Result<&[f32], String> {
        let t = self.info(name)?;
        if t.dtype != "F32" {
            return Err(format!("{name}: dtype {} not F32", t.dtype));
        }
        let bytes = &self.buf[self.data_start + t.begin..self.data_start + t.end];
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const f32, bytes.len() / 4) })
    }

    /// 取 i32 张量（要求 dtype=I32，用于 candidate_neighbor_ids）。
    pub fn i32(&self, name: &str) -> Result<&[i32], String> {
        let t = self.info(name)?;
        if t.dtype != "I32" {
            return Err(format!("{name}: dtype {} not I32", t.dtype));
        }
        let bytes = &self.buf[self.data_start + t.begin..self.data_start + t.end];
        Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const i32, bytes.len() / 4) })
    }

    /// 取可变的 f32 张量切片（用于加载时就地归一化，避免每次推理拷贝）。
    pub fn f32_mut(&mut self, name: &str) -> Result<&mut [f32], String> {
        let (begin, end, dt) = {
            let t = self.info(name)?;
            (t.begin, t.end, t.dtype.clone())
        };
        if dt != "F32" {
            return Err(format!("{name}: dtype {dt} not F32"));
        }
        let ds = self.data_start;
        let bytes = &mut self.buf[ds + begin..ds + end];
        Ok(unsafe {
            std::slice::from_raw_parts_mut(bytes.as_mut_ptr() as *mut f32, bytes.len() / 4)
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.info.contains_key(name)
    }

    /// 全部 F32 张量的元素总数，口径与导出脚本的 `parameters` 一致。
    pub fn n_params(&self) -> usize {
        self.info
            .values()
            .filter(|i| i.dtype == "F32")
            .map(|i| i.shape.iter().product::<usize>())
            .sum()
    }

    pub fn names(&self) -> Vec<&str> {
        self.info.keys().map(|s| s.as_str()).collect()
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
