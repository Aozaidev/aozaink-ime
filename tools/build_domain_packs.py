#!/usr/bin/env python3
"""Download THUOCL domain lexicons, align pinyin via rime-ice, deduplicate against
ime_dict.bin, and emit compact low-priority overlay TSV packs for rust-ime.

Each output TSV line is: word<TAB>pinyin<TAB>score_u32
Scores are strictly clamped to [45000, 61000] so the main dictionary always leads.
"""

from __future__ import annotations

import math
import re
import struct
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "tools" / "corpus_cache" / "thuocl"
OUT_DIR = ROOT / "android" / "app" / "src" / "main" / "assets" / "ext_dicts"
RIME_BASE = ROOT / "tools" / "rime_ice_cache" / "base.dict.yaml"
DICT_BIN = ROOT / "android" / "app" / "src" / "main" / "assets" / "dict" / "ime_dict.bin"

PACKS: List[Tuple[str, str, str, int]] = [
    ("it", "THUOCL_IT.txt", "IT 理工", 12000),
    ("medical", "THUOCL_medical.txt", "医学医疗", 12000),
    ("law", "THUOCL_law.txt", "法律", 12000),
    ("finance", "THUOCL_caijing.txt", "财经", 10000),
    ("auto", "THUOCL_car.txt", "工程汽车", 8000),
    ("food", "THUOCL_food.txt", "生活饮食", 10000),
    ("idiom", "THUOCL_chengyu.txt", "人文成语", 12000),
    ("place", "THUOCL_diming.txt", "地名", 15000),
]

CJK_ONLY_RE = re.compile(r"^[\u4e00-\u9fff]{2,6}$")


def load_main_words(bin_path: Path) -> Set[str]:
    data = bin_path.read_bytes()
    magic, ver, n_entries, str_len, key_len, n_t9_k, n_t9_p, n_jp_k, n_jp_p, n_py_k, n_py_p, n_words, n_bg = struct.unpack_from("<4s12I", data, 0)
    assert magic == b"RDIC" and ver == 2
    off = 52
    str_pool = data[off : off + str_len]
    off += str_len + key_len + n_entries * 16 + n_t9_k * 16 + n_t9_p * 4 + n_jp_k * 16 + n_jp_p * 4 + n_py_k * 16 + n_py_p * 4
    word_keys_raw = data[off : off + n_words * 12]
    words: Set[str] = set()
    for i in range(n_words):
        wo, wl, _ = struct.unpack_from("<III", word_keys_raw, i * 12)
        words.add(str_pool[wo : wo + wl].decode("utf-8"))
    return words


def load_rime_pinyin(base_yaml: Path) -> Dict[str, str]:
    py_map: Dict[str, Tuple[int, str]] = {}
    in_body = False
    with base_yaml.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not in_body:
                if line.strip() == "...":
                    in_body = True
                continue
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 2:
                continue
            w = cols[0].strip()
            if not CJK_ONLY_RE.match(w):
                continue
            py = re.sub(r"\s+", " ", cols[1].strip().lower().replace("ü", "v"))
            try:
                wt = int(cols[2].strip()) if len(cols) >= 3 else 10
            except ValueError:
                wt = 10
            prev = py_map.get(w)
            if prev is None or wt > prev[0]:
                py_map[w] = (wt, py)
    return {w: py for w, (_, py) in py_map.items()}


def fetch_file(filename: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_DIR / filename
    if dest.exists() and dest.stat().st_size > 1024:
        return dest
    url = f"https://raw.githubusercontent.com/thunlp/THUOCL/master/data/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        dest.write_bytes(r.read())
    return dest


def main() -> None:
    main_words = load_main_words(DICT_BIN)
    print(f"Loaded {len(main_words):,} main words from {DICT_BIN.name}")
    py_map = load_rime_pinyin(RIME_BASE)
    print(f"Loaded {len(py_map):,} word->pinyin mappings from {RIME_BASE.name}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    for pack_id, filename, label, max_words in PACKS:
        src = fetch_file(filename)
        rows: List[Tuple[int, str, str]] = []
        seen: Set[str] = set()
        for raw in src.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if not s:
                continue
            parts = s.split("\t")
            w = parts[0].strip()
            if w in seen or w in main_words or not CJK_ONLY_RE.match(w):
                continue
            py = py_map.get(w)
            if not py:
                continue
            try:
                df = max(1, int(float(parts[1].strip()))) if len(parts) >= 2 else 1
            except ValueError:
                df = 1
            seen.add(w)
            rows.append((df, w, py))
        rows.sort(key=lambda x: (-x[0], len(x[1]), x[1]))
        rows = rows[:max_words]
        max_df = max((r[0] for r in rows), default=1)
        out_path = OUT_DIR / f"{pack_id}.tsv"
        with out_path.open("w", encoding="utf-8", newline="\n") as fh:
            for df, w, py in rows:
                # Strictly lower than main dict core words (clamped to 45000..=61000).
                norm = math.log10(df + 1) / max(math.log10(max_df + 1), 1.0)
                score = int(round(45_000 + norm * 16_000))
                score = max(45_000, min(61_000, score))
                fh.write(f"{w}\t{py}\t{score}\n")
        sz = out_path.stat().st_size
        total_bytes += sz
        print(f"  {pack_id:8s} ({label}): {len(rows):5,} new words -> {sz/1024:6.1f} KB")
    print(f"Total ext_dicts size: {total_bytes/1024:.1f} KB ({total_bytes/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
