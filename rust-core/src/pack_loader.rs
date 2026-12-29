use crate::pack_crypto::{aead_open, zeroize};

fn expected_item_count(kind: u8) -> Option<usize> {
    match kind {
        0 | 1 | 2 => Some(3),
        3 | 4 => Some(1),
        _ => None,
    }
}

pub fn parse_ranges(inner: &[u8], kind: u8) -> Option<Vec<(usize, usize)>> {
    let count = expected_item_count(kind)?;
    if inner.len() < 4 + count * 4 {
        return None;
    }
    let declared = u32::from_le_bytes([inner[0], inner[1], inner[2], inner[3]]) as usize;
    if declared != count {
        return None;
    }
    let mut lengths = Vec::with_capacity(count);
    for i in 0..count {
        let o = 4 + i * 4;
        lengths.push(u32::from_le_bytes([inner[o], inner[o + 1], inner[o + 2], inner[o + 3]]) as usize);
    }
    let mut pos = 4 + count * 4;
    let mut ranges = Vec::with_capacity(count);
    for len in lengths {
        let end = pos.checked_add(len)?;
        if end > inner.len() {
            return None;
        }
        ranges.push((pos, end));
        pos = end;
    }
    if pos != inner.len() {
        return None;
    }
    Some(ranges)
}

pub fn decrypt_payload_only(key: &[u8; 32], kind: u8, blob: &[u8]) -> Option<Vec<u8>> {
    if blob.len() < 12 + 16 {
        return None;
    }
    let mut nonce = [0u8; 12];
    nonce.copy_from_slice(&blob[..12]);
    let aad = [b'P', b'A', b'C', b'K', b'1', kind];
    aead_open(key, &nonce, &aad, &blob[12..])
}

#[cfg(target_os = "android")]
mod zlib_sys {
    use core::ffi::{c_int, c_ulong};

    #[link(name = "z")]
    extern "C" {
        fn uncompress(
            dest: *mut u8,
            dest_len: *mut c_ulong,
            source: *const u8,
            source_len: c_ulong,
        ) -> c_int;
    }

    pub fn inflate(input: &[u8], expected_len: usize) -> Option<Vec<u8>> {
        if expected_len == 0 || expected_len > 128 * 1024 * 1024 {
            return None;
        }
        let mut out = vec![0u8; expected_len];
        let mut out_len = expected_len as c_ulong;
        let rc = unsafe {
            uncompress(
                out.as_mut_ptr(),
                &mut out_len,
                input.as_ptr(),
                input.len() as c_ulong,
            )
        };
        if rc != 0 {
            crate::pack_crypto::zeroize(&mut out);
            return None;
        }
        out.truncate(out_len as usize);
        if out.len() != expected_len {
            crate::pack_crypto::zeroize(&mut out);
            return None;
        }
        Some(out)
    }
}

pub fn decrypt_and_unpack(
    cert_der: &[u8],
    kind: u8,
    blob: &[u8],
) -> Option<(Vec<u8>, Vec<(usize, usize)>)> {
    if !crate::pack_key::cert_sha256_allowed(cert_der) {
        return None;
    }
    let mut key = crate::pack_key::master_key();
    let plain_res = decrypt_payload_only(&key, kind, blob);
    zeroize(&mut key);
    let mut plain = plain_res?;
    if plain.len() < 4 {
        zeroize(&mut plain);
        return None;
    }
    let raw_len = u32::from_le_bytes([plain[0], plain[1], plain[2], plain[3]]) as usize;

    #[cfg(target_os = "android")]
    let inner_res = zlib_sys::inflate(&plain[4..], raw_len);
    #[cfg(not(target_os = "android"))]
    let inner_res: Option<Vec<u8>> = {
        let _ = raw_len;
        None
    };

    zeroize(&mut plain);
    let mut inner = inner_res?;
    match parse_ranges(&inner, kind) {
        Some(ranges) => Some((inner, ranges)),
        None => {
            zeroize(&mut inner);
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cert_sha256_rejects_unknown_cert() {
        assert!(!crate::pack_key::cert_sha256_allowed(&[0u8; 32]));
        assert!(!crate::pack_key::cert_sha256_allowed(&[]));
    }

    #[test]
    fn parse_ranges_validates_bounds_and_count() {
        let mut inner = Vec::new();
        inner.extend_from_slice(&2u32.to_le_bytes());
        inner.extend_from_slice(&3u32.to_le_bytes());
        inner.extend_from_slice(&2u32.to_le_bytes());
        inner.extend_from_slice(b"abcXY");
        // kind 3 expects 1 item so expect None on count 2
        assert!(parse_ranges(&inner, 3).is_none());

        let mut one = Vec::new();
        one.extend_from_slice(&1u32.to_le_bytes());
        one.extend_from_slice(&3u32.to_le_bytes());
        one.extend_from_slice(b"abc");
        assert_eq!(parse_ranges(&one, 3).unwrap(), vec![(8, 11)]);
        one.push(0);
        assert!(parse_ranges(&one, 3).is_none());
    }

    #[test]
    fn production_pack_decrypts_with_matching_key() {
        let p = concat!(env!("CARGO_MANIFEST_DIR"), "/../android/app/build/generated/enc_assets/m1.bin");
        let path = std::path::Path::new(p);
        if !path.exists() {
            return;
        }
        let blob = std::fs::read(path).unwrap();
        let mut key = crate::pack_key::master_key();
        let plain = decrypt_payload_only(&key, 1, &blob).expect("pack m1 must decrypt with master key");
        zeroize(&mut key);
        assert!(plain.len() > 4);
        let raw_len = u32::from_le_bytes([plain[0], plain[1], plain[2], plain[3]]) as usize;
        assert!(raw_len > 100_000);
        assert_eq!(plain[4] & 0x0f, 8);
    }
}
