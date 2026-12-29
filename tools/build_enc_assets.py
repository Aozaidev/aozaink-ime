"""Build encrypted model/dict packs for Release APK and obfuscated Rust key module.

Plaintext source assets under android/app/src/main/assets are ONLY read, never modified.
Master key is persisted locally in android/.pack_master_key (gitignored) so Rust .so
and encrypted asset packs always match across incremental builds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "android/app/src/main/assets"
MASTER_KEY_FILE = ROOT / "android/.pack_master_key"
RUST_KEY_RS = ROOT / "rust-core/src/pack_key.rs"
VECTORS_JSON = ROOT / "tools/pack_test_vectors.json"

PACKS = {
    0: ["swype/config.bin", "swype/model.safetensors", "swype/lexicon.tsv"],
    1: ["mixsingle4/config.bin", "mixsingle4/model.safetensors", "mixsingle4/vocab.json"],
    2: ["asr/small_spd/config.bin", "asr/small_spd/model.safetensors", "asr/vocab.json"],
    4: ["t9_spatial/t9_spatial_v3_fp16.safetensors"],
}

MASK_U32 = 0xFFFFFFFF


def rotl32(x: int, n: int) -> int:
    return ((x << n) | (x >> (32 - n))) & MASK_U32


def quarter(s: list[int], a: int, b: int, c: int, d: int) -> None:
    s[a] = (s[a] + s[b]) & MASK_U32
    s[d] = rotl32(s[d] ^ s[a], 16)
    s[c] = (s[c] + s[d]) & MASK_U32
    s[b] = rotl32(s[b] ^ s[c], 12)
    s[a] = (s[a] + s[b]) & MASK_U32
    s[d] = rotl32(s[d] ^ s[a], 8)
    s[c] = (s[c] + s[d]) & MASK_U32
    s[b] = rotl32(s[b] ^ s[c], 7)


def chacha_block(key: bytes, counter: int, nonce: bytes) -> bytes:
    kw = struct.unpack("<8I", key)
    nw = struct.unpack("<3I", nonce)
    init = [
        0x61707865, 0x3320646E, 0x79622D32, 0x6B206574,
        *kw, counter, nw[0], nw[1], nw[2],
    ]
    s = init[:]
    for _ in range(10):
        quarter(s, 0, 4, 8, 12)
        quarter(s, 1, 5, 9, 13)
        quarter(s, 2, 6, 10, 14)
        quarter(s, 3, 7, 11, 15)
        quarter(s, 0, 5, 10, 15)
        quarter(s, 1, 6, 11, 12)
        quarter(s, 2, 7, 8, 13)
        quarter(s, 3, 4, 9, 14)
    out = [(s[i] + init[i]) & MASK_U32 for i in range(16)]
    return struct.pack("<16I", *out)


def chacha_xor(key: bytes, nonce: bytes, counter: int, data: bytes) -> bytes:
    out = bytearray()
    for i in range(0, len(data), 64):
        ks = chacha_block(key, counter, nonce)
        chunk = data[i:i + 64]
        out.extend(b ^ ks[j] for j, b in enumerate(chunk))
        counter += 1
    return bytes(out)


def poly1305_mac(key32: bytes, msg: bytes) -> bytes:
    rbytes = bytearray(key32[:16])
    rbytes[3] &= 15
    rbytes[4] &= 252
    rbytes[7] &= 15
    rbytes[8] &= 252
    rbytes[11] &= 15
    rbytes[12] &= 252
    rbytes[15] &= 15
    r = int.from_bytes(rbytes, "little")
    s = int.from_bytes(key32[16:32], "little")
    p = (1 << 130) - 5
    h = 0
    for i in range(0, len(msg), 16):
        chunk = msg[i:i + 16]
        n = int.from_bytes(chunk + b"\x01", "little")
        h = ((h + n) * r) % p
    tag = (h + s) % (1 << 128)
    return tag.to_bytes(16, "little")


def aead_seal(key: bytes, nonce: bytes, aad: bytes, plaintext: bytes) -> bytes:
    poly_block = chacha_block(key, 0, nonce)
    pkey = poly_block[:32]
    ciphertext = chacha_xor(key, nonce, 1, plaintext)
    mac_data = bytearray(aad)
    if len(aad) % 16:
        mac_data.extend(b"\x00" * (16 - len(aad) % 16))
    mac_data.extend(ciphertext)
    if len(ciphertext) % 16:
        mac_data.extend(b"\x00" * (16 - len(ciphertext) % 16))
    mac_data.extend(struct.pack("<QQ", len(aad), len(ciphertext)))
    return ciphertext + poly1305_mac(pkey, bytes(mac_data))


def self_test_vectors() -> None:
    k = bytes.fromhex("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b")
    msg = b"Cryptographic Forum Research Group"
    tag = poly1305_mac(k, msg).hex()
    assert tag == "a8061dc1305136c6c22b8baf0c0127a9", f"Poly1305 RFC vector failed: {tag}"


def verify_with_jdk_jca(vectors: list[dict]) -> None:
    java_home = os.environ.get("JAVA_HOME")
    java_bin = Path(java_home) / "bin" / ("java.exe" if os.name == "nt" else "java") if java_home else Path("java")
    if not java_bin.is_file():
        java_bin = Path("java")
    code = r"""
import java.util.Base64;
import javax.crypto.Cipher;
import javax.crypto.spec.IvParameterSpec;
import javax.crypto.spec.SecretKeySpec;
public class JcaCheck {
    public static void main(String[] args) throws Exception {
        String k = args[0], n = args[1], aad = args[2], pt = args[3];
        byte[] key = Base64.getDecoder().decode(k);
        byte[] nonce = Base64.getDecoder().decode(n);
        Cipher c = Cipher.getInstance("ChaCha20-Poly1305");
        c.init(Cipher.ENCRYPT_MODE, new SecretKeySpec(key, "ChaCha20"), new IvParameterSpec(nonce));
        if (aad.length() > 0) c.updateAAD(Base64.getDecoder().decode(aad));
        byte[] out = c.doFinal(Base64.getDecoder().decode(pt));
        StringBuilder sb = new StringBuilder();
        for (byte b : out) sb.append(String.format("%02x", b));
        System.out.print(sb.toString());
    }
}
"""
    import base64
    import tempfile

    with tempfile.TemporaryDirectory(prefix="jca-check-") as tmp:
        src = Path(tmp) / "JcaCheck.java"
        src.write_text(code, encoding="utf-8")
        for case in vectors:
            expected = case["ct"]
            args = [
                base64.b64encode(bytes.fromhex(case["key"])).decode(),
                base64.b64encode(bytes.fromhex(case["nonce"])).decode(),
                base64.b64encode(bytes.fromhex(case["aad"])).decode(),
                base64.b64encode(bytes.fromhex(case["pt"])).decode(),
            ]
            r = subprocess.run([str(java_bin), str(src), *args], capture_output=True, text=True, timeout=60)
            if r.returncode != 0:
                raise RuntimeError(f"JCA check failed to run: {r.stderr[:500]}")
            got = r.stdout.strip()
            if got != expected:
                raise RuntimeError(f"JCA vector mismatch!\nexpected={expected[:80]}\nactual  ={got[:80]}")


def make_test_vectors() -> list[dict]:
    lengths = [0, 15, 16, 17, 63, 64, 65, 1024]
    cases = []
    for i, n in enumerate(lengths):
        key = hashlib.sha256(b"test-key-" + str(i).encode()).digest()
        nonce = bytes((i * 7 + j) & 0xFF for j in range(12))
        aad = b"PACK1" + bytes([i % 4])
        pt = bytes((i * 13 + j * 7) & 0xFF for j in range(n))
        ct = aead_seal(key, nonce, aad, pt)
        cases.append({
            "key": key.hex(),
            "nonce": nonce.hex(),
            "aad": aad.hex(),
            "pt": pt.hex(),
            "ct": ct.hex(),
        })
    return cases


def write_if_changed(path: Path, content: bytes) -> bool:
    if path.exists() and path.read_bytes() == content:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return True


def load_or_create_master_key() -> bytes:
    if MASTER_KEY_FILE.exists():
        raw = bytes.fromhex(MASTER_KEY_FILE.read_text(encoding="ascii").strip())
        if len(raw) == 32:
            return raw
    if RUST_KEY_RS.exists():
        txt = RUST_KEY_RS.read_text(encoding="utf-8")
        arrays = []
        for name in ("K_A", "K_B", "K_C"):
            tag = "const " + name + ":"
            pos = txt.find(tag)
            if pos < 0:
                break
            b0 = txt.find("[", pos)
            b1 = txt.find("]", b0)
            nums = [int(x.strip()) for x in txt[b0 + 1:b1].split(",")]
            arrays.append(nums)
        if len(arrays) == 3 and all(len(a) == 32 for a in arrays):
            key = bytes(x ^ y ^ z for x, y, z in zip(*arrays))
            MASTER_KEY_FILE.write_text(key.hex() + chr(10), encoding="ascii")
            return key
    key = os.urandom(32)
    MASTER_KEY_FILE.write_text(key.hex() + chr(10), encoding="ascii")
    return key


def split_three(data: bytes, label: bytes) -> tuple[bytes, bytes, bytes]:
    a = hashlib.sha256(label + b":A:" + data).digest()[:len(data)]
    b = hashlib.sha256(label + b":B:" + data).digest()[:len(data)]
    c = bytes(x ^ y ^ z for x, y, z in zip(data, a, b))
    return a, b, c


def cert_sha256_list() -> list[bytes]:
    hashes: list[bytes] = []
    props = {}
    props_file = ROOT / "android/keystore.properties"
    if props_file.is_file():
        for line in props_file.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                props[k.strip()] = v.strip()
    kt_name = "keytool.exe" if os.name == "nt" else "keytool"
    keytool_candidates = (
        [Path(java_home) / "bin" / kt_name] if (java_home := os.environ.get("JAVA_HOME")) else []
    ) + [Path("keytool")]
    keytool = next((p for p in keytool_candidates if isinstance(p, Path) and (p.is_file() or str(p) == "keytool")), None)

    def read_store_hash(store: Path, store_pass: str, alias: str | None) -> bytes | None:
        if not store.is_file() or keytool is None:
            return None
        cmd = [str(keytool), "-list", "-v", "-keystore", str(store), "-storepass", store_pass]
        if alias:
            cmd += ["-alias", alias]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        m = re.search(r"SHA-?256:\s*((?:[0-9A-Fa-f]{2}:){31}[0-9A-Fa-f]{2})", r.stdout + r.stderr)
        return bytes.fromhex(m.group(1).replace(":", "")) if m else None

    if props:
        rel_store = (ROOT / "android" / props["storeFile"]).resolve()
        h = read_store_hash(rel_store, props["storePassword"], props.get("keyAlias"))
        if h is None:
            h = bytes.fromhex("08afa0026fd95cbd11f7963167bc5500d83dd70510e4d98e1726924829dba30a")
        hashes.append(h)

    dbg_home = Path.home() / ".android/debug.keystore"
    dh = read_store_hash(dbg_home, "android", "androiddebugkey")
    if dh is not None and all(dh != x for x in hashes):
        hashes.append(dh)

    if not hashes:
        hashes.append(bytes.fromhex("08afa0026fd95cbd11f7963167bc5500d83dd70510e4d98e1726924829dba30a"))
    return hashes[:2]


def rust_u8_array(name: str, data: bytes) -> str:
    body = ", ".join(str(b) for b in data)
    return f"const {name}: [u8; {len(data)}] = [{body}];"


def emit_rust_key_module() -> None:
    master = load_or_create_master_key()
    ka, kb, kc = split_three(master, b"master-key")
    lines = [
        "// Generated by tools/build_enc_assets.py. Do not edit by hand.",
        "use std::hint::black_box;",
        "use crate::pack_crypto::{sha256, zeroize};",
        "",
        rust_u8_array("K_A", ka),
        rust_u8_array("K_B", kb),
        rust_u8_array("K_C", kc),
        "",
    ]
    hashes = cert_sha256_list()
    for idx, h in enumerate(hashes):
        ha, hb, hc = split_three(h, f"cert-{idx}".encode("ascii"))
        lines.append(rust_u8_array(f"CA{idx}", ha))
        lines.append(rust_u8_array(f"CB{idx}", hb))
        lines.append(rust_u8_array(f"CC{idx}", hc))
        lines.append("")

    lines.append("fn reconstruct(a: &[u8; 32], b: &[u8; 32], c: &[u8; 32]) -> [u8; 32] {")
    lines.append("    let mut out = [0u8; 32];")
    lines.append("    for i in 0..32 {")
    lines.append("        out[i] = black_box(a[i]) ^ black_box(b[i]) ^ black_box(c[i]);")
    lines.append("    }")
    lines.append("    out")
    lines.append("}")
    lines.append("")
    lines.append("pub fn master_key() -> [u8; 32] {")
    lines.append("    reconstruct(&K_A, &K_B, &K_C)")
    lines.append("}")
    lines.append("")
    lines.append("pub fn cert_sha256_allowed(cert_der: &[u8]) -> bool {")
    lines.append("    if cert_der.is_empty() { return false; }")
    lines.append("    let mut digest = sha256(cert_der);")
    lines.append("    let mut ok = false;")
    for idx in range(len(hashes)):
        lines.append("    {")
        lines.append(f"        let mut allowed = reconstruct(&CA{idx}, &CB{idx}, &CC{idx});")
        lines.append("        let mut diff = 0u8;")
        lines.append("        for i in 0..32 { diff |= digest[i] ^ allowed[i]; }")
        lines.append("        if diff == 0 { ok = true; }")
        lines.append("        zeroize(&mut allowed);")
        lines.append("    }")
    lines.append("    zeroize(&mut digest);")
    lines.append("    ok")
    lines.append("}")
    lines.append("")
    out_text = "\n".join(lines)
    write_if_changed(RUST_KEY_RS, out_text.encode("utf-8"))


def build_packs(out_dir: Path) -> None:
    master = load_or_create_master_key()
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_names = {f"m{kind}.bin" for kind in PACKS}
    for stale in out_dir.glob("m*.bin"):
        if stale.name not in expected_names:
            stale.unlink()
    for kind, rels in PACKS.items():
        if not all((ASSETS / rel).is_file() for rel in rels):
            print(f"Skipping m{kind}.bin (model source files not present locally)")
            continue
        items = [(ASSETS / rel).read_bytes() for rel in rels]
        header = struct.pack("<I", len(items)) + b"".join(struct.pack("<I", len(x)) for x in items)
        inner = header + b"".join(items)
        compressed = zlib.compress(inner, 9)
        plain = struct.pack("<I", len(inner)) + compressed
        nonce = os.urandom(12)
        aad = b"PACK1" + bytes([kind])
        sealed = aead_seal(master, nonce, aad, plain)
        blob = nonce + sealed
        write_if_changed(out_dir / f"m{kind}.bin", blob)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--skip-jca", action="store_true")
    parser.add_argument("--key-only", action="store_true")
    args = parser.parse_args()
    emit_rust_key_module()
    if args.key_only:
        return
    if not args.out:
        parser.error("--out is required unless --key-only is given")
    self_test_vectors()
    cases = make_test_vectors()
    write_if_changed(VECTORS_JSON, json.dumps({"cases": cases}, indent=2).encode("utf-8"))
    if not args.skip_jca:
        verify_with_jdk_jca(cases[:4])
    build_packs(Path(args.out))
    print(f"Encrypted packs written to {args.out}")


if __name__ == "__main__":
    main()
