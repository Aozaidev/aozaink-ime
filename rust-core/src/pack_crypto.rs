use std::sync::atomic::{compiler_fence, Ordering};

pub fn zeroize(buf: &mut [u8]) {
    compiler_fence(Ordering::SeqCst);
    for b in buf.iter_mut() {
        unsafe { std::ptr::write_volatile(b, 0) };
    }
    compiler_fence(Ordering::SeqCst);
}

fn rotl32(x: u32, n: u32) -> u32 {
    x.rotate_left(n)
}

fn chacha_quarter(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = rotl32(state[d], 16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = rotl32(state[b], 12);
    state[a] = state[a].wrapping_add(state[b]);
    state[d] ^= state[a];
    state[d] = rotl32(state[d], 8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] ^= state[c];
    state[b] = rotl32(state[b], 7);
}

fn chacha_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut init = [0u32; 16];
    init[0] = 0x6170_7865;
    init[1] = 0x3320_646e;
    init[2] = 0x7962_2d32;
    init[3] = 0x6b20_6574;
    for i in 0..8 {
        init[4 + i] = u32::from_le_bytes([
            key[4 * i],
            key[4 * i + 1],
            key[4 * i + 2],
            key[4 * i + 3],
        ]);
    }
    init[12] = counter;
    init[13] = u32::from_le_bytes([nonce[0], nonce[1], nonce[2], nonce[3]]);
    init[14] = u32::from_le_bytes([nonce[4], nonce[5], nonce[6], nonce[7]]);
    init[15] = u32::from_le_bytes([nonce[8], nonce[9], nonce[10], nonce[11]]);

    let mut s = init;
    for _ in 0..10 {
        chacha_quarter(&mut s, 0, 4, 8, 12);
        chacha_quarter(&mut s, 1, 5, 9, 13);
        chacha_quarter(&mut s, 2, 6, 10, 14);
        chacha_quarter(&mut s, 3, 7, 11, 15);
        chacha_quarter(&mut s, 0, 5, 10, 15);
        chacha_quarter(&mut s, 1, 6, 11, 12);
        chacha_quarter(&mut s, 2, 7, 8, 13);
        chacha_quarter(&mut s, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        let w = s[i].wrapping_add(init[i]).to_le_bytes();
        out[4 * i..4 * i + 4].copy_from_slice(&w);
    }
    out
}

fn chacha_xor_nonce(key: &[u8; 32], nonce: &[u8; 12], mut counter: u32, data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    for chunk in data.chunks(64) {
        let ks = chacha_block(key, counter, nonce);
        for (i, &b) in chunk.iter().enumerate() {
            out.push(b ^ ks[i]);
        }
        counter = counter.wrapping_add(1);
    }
    out
}

fn load32_le(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

fn poly1305_mac(key: &[u8; 32], msg: &[u8]) -> [u8; 16] {
    const MASK26: u64 = (1 << 26) - 1;
    let mut rbytes = [0u8; 16];
    rbytes.copy_from_slice(&key[..16]);
    rbytes[3] &= 15;
    rbytes[4] &= 252;
    rbytes[7] &= 15;
    rbytes[8] &= 252;
    rbytes[11] &= 15;
    rbytes[12] &= 252;
    rbytes[15] &= 15;

    let r0 = (load32_le(&rbytes[0..4]) as u64 & MASK26) as u128;
    let r1 = ((load32_le(&rbytes[3..7]) as u64 >> 2) & MASK26) as u128;
    let r2 = ((load32_le(&rbytes[6..10]) as u64 >> 4) & MASK26) as u128;
    let r3 = ((load32_le(&rbytes[9..13]) as u64 >> 6) & MASK26) as u128;
    let r4 = ((load32_le(&rbytes[12..16]) as u64 >> 8) & MASK26) as u128;
    let s1 = r1 * 5;
    let s2 = r2 * 5;
    let s3 = r3 * 5;
    let s4 = r4 * 5;

    let mut h = [0u128; 5];
    for chunk in msg.chunks(16) {
        let mut blk = [0u8; 17];
        blk[..chunk.len()].copy_from_slice(chunk);
        blk[chunk.len()] = 1;
        let m0 = (load32_le(&blk[0..4]) as u64 & MASK26) as u128;
        let m1 = ((load32_le(&blk[3..7]) as u64 >> 2) & MASK26) as u128;
        let m2 = ((load32_le(&blk[6..10]) as u64 >> 4) & MASK26) as u128;
        let m3 = ((load32_le(&blk[9..13]) as u64 >> 6) & MASK26) as u128;
        let m4 = (((load32_le(&blk[12..16]) as u64 >> 8) | ((blk[16] as u64) << 24)) & MASK26) as u128;
        h[0] += m0;
        h[1] += m1;
        h[2] += m2;
        h[3] += m3;
        h[4] += m4;

        let d0 = h[0] * r0 + h[1] * s4 + h[2] * s3 + h[3] * s2 + h[4] * s1;
        let d1 = h[0] * r1 + h[1] * r0 + h[2] * s4 + h[3] * s3 + h[4] * s2;
        let d2 = h[0] * r2 + h[1] * r1 + h[2] * r0 + h[3] * s4 + h[4] * s3;
        let d3 = h[0] * r3 + h[1] * r2 + h[2] * r1 + h[3] * r0 + h[4] * s4;
        let d4 = h[0] * r4 + h[1] * r3 + h[2] * r2 + h[3] * r1 + h[4] * r0;

        let mut carry;
        h[0] = d0 & MASK26 as u128;
        carry = d0 >> 26;
        let d1 = d1 + carry;
        h[1] = d1 & MASK26 as u128;
        carry = d1 >> 26;
        let d2 = d2 + carry;
        h[2] = d2 & MASK26 as u128;
        carry = d2 >> 26;
        let d3 = d3 + carry;
        h[3] = d3 & MASK26 as u128;
        carry = d3 >> 26;
        let d4 = d4 + carry;
        h[4] = d4 & MASK26 as u128;
        carry = d4 >> 26;
        h[0] += carry * 5;
        let c0 = h[0] >> 26;
        h[0] &= MASK26 as u128;
        h[1] += c0;
    }

    let mut c = h[0] >> 26;
    h[0] &= MASK26 as u128;
    h[1] += c;
    c = h[1] >> 26;
    h[1] &= MASK26 as u128;
    h[2] += c;
    c = h[2] >> 26;
    h[2] &= MASK26 as u128;
    h[3] += c;
    c = h[3] >> 26;
    h[3] &= MASK26 as u128;
    h[4] += c;
    c = h[4] >> 26;
    h[4] &= MASK26 as u128;
    h[0] += c * 5;
    let c = h[0] >> 26;
    h[0] &= MASK26 as u128;
    h[1] += c;

    let mut g = [h[0] + 5, h[1], h[2], h[3], h[4]];
    for i in 0..4 {
        g[i + 1] += g[i] >> 26;
        g[i] &= MASK26 as u128;
    }
    g[4] &= MASK26 as u128;
    let over = (g[4] >> 26) as u64;
    let mask = 0u64.wrapping_sub(over);
    for i in 0..5 {
        h[i] = ((g[i] as u64 & mask) | (h[i] as u64 & !mask)) as u128;
    }

    let acc: u128 = h[0]
        + (h[1] << 26)
        + (h[2] << 52)
        + (h[3] << 78)
        + (h[4] << 104);
    let mut s_bytes = [0u8; 16];
    s_bytes.copy_from_slice(&key[16..32]);
    let s = u128::from_le_bytes(s_bytes);
    (acc.wrapping_add(s)).to_le_bytes()
}

pub fn aead_seal(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
    let mut ciphertext = chacha_xor_nonce(key, nonce, 1, plaintext);
    let poly_block = chacha_block(key, 0, nonce);
    let mut pkey = [0u8; 32];
    pkey.copy_from_slice(&poly_block[..32]);
    let mut mac_data = Vec::with_capacity(aad.len() + ciphertext.len() + 32);
    mac_data.extend_from_slice(aad);
    if aad.len() % 16 != 0 {
        mac_data.resize(mac_data.len() + (16 - aad.len() % 16), 0);
    }
    mac_data.extend_from_slice(&ciphertext);
    if ciphertext.len() % 16 != 0 {
        mac_data.resize(mac_data.len() + (16 - ciphertext.len() % 16), 0);
    }
    mac_data.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac_data.extend_from_slice(&(ciphertext.len() as u64).to_le_bytes());
    let tag = poly1305_mac(&pkey, &mac_data);
    ciphertext.extend_from_slice(&tag);
    zeroize(&mut mac_data);
    zeroize(&mut pkey);
    ciphertext
}

pub fn aead_open(key: &[u8; 32], nonce: &[u8; 12], aad: &[u8], sealed: &[u8]) -> Option<Vec<u8>> {
    if sealed.len() < 16 {
        return None;
    }
    let ct_len = sealed.len() - 16;
    let ct = &sealed[..ct_len];
    let tag = &sealed[ct_len..];

    let poly_block = chacha_block(key, 0, nonce);
    let mut pkey = [0u8; 32];
    pkey.copy_from_slice(&poly_block[..32]);
    let mut mac_data = Vec::with_capacity(aad.len() + ct.len() + 32);
    mac_data.extend_from_slice(aad);
    if aad.len() % 16 != 0 {
        mac_data.resize(mac_data.len() + (16 - aad.len() % 16), 0);
    }
    mac_data.extend_from_slice(ct);
    if ct.len() % 16 != 0 {
        mac_data.resize(mac_data.len() + (16 - ct.len() % 16), 0);
    }
    mac_data.extend_from_slice(&(aad.len() as u64).to_le_bytes());
    mac_data.extend_from_slice(&(ct.len() as u64).to_le_bytes());
    let expected = poly1305_mac(&pkey, &mac_data);

    let mut diff = 0u8;
    for i in 0..16 {
        diff |= expected[i] ^ tag[i];
    }
    zeroize(&mut mac_data);
    zeroize(&mut pkey);
    if diff != 0 {
        return None;
    }
    Some(chacha_xor_nonce(key, nonce, 1, ct))
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(data.len() + 72);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, v) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&v.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            hex(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn chacha20_poly1305_python_cross_vectors() {
        let raw = include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../tools/pack_test_vectors.json"
        ));
        let v: Value = serde_json::from_str(raw).unwrap();
        for case in v["cases"].as_array().unwrap() {
            let key = unhex(case["key"].as_str().unwrap());
            let nonce = unhex(case["nonce"].as_str().unwrap());
            let aad = unhex(case["aad"].as_str().unwrap());
            let pt = unhex(case["pt"].as_str().unwrap());
            let expected_ct = unhex(case["ct"].as_str().unwrap());
            let mut k = [0u8; 32];
            k.copy_from_slice(&key);
            let mut n = [0u8; 12];
            n.copy_from_slice(&nonce);
            let sealed = aead_seal(&k, &n, &aad, &pt);
            assert_eq!(sealed, expected_ct);
            let opened = aead_open(&k, &n, &aad, &sealed).unwrap();
            assert_eq!(opened, pt);
            let mut tampered = sealed.clone();
            let last = tampered.len() - 1;
            tampered[last] ^= 1;
            assert!(aead_open(&k, &n, &aad, &tampered).is_none());
        }
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{:02x}", b)).collect()
    }

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }
}
