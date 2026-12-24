#!/usr/bin/env python3
"""Convert Rime / rime-ice *.dict.yaml files into rust-core/data/pinyin_dict.tsv.

Usage:
    python tools/import_rime_ice.py path/to/8105.dict.yaml path/to/base.dict.yaml
    python tools/import_rime_ice.py rime-ice/cn_dicts/*.dict.yaml -o rust-core/data/pinyin_dict.tsv
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path
from typing import Dict, Tuple


def normalize_pinyin(raw: str) -> str:
    text = raw.strip().lower().replace("ü", "v").replace("u:", "v")
    tokens = []
    for part in re.split(r"[\s']+", text):
        cleaned = re.sub(r"[1-5]$", "", part)
        cleaned = re.sub(r"[^a-z]", "", cleaned)
        if not cleaned:
            return ""
        tokens.append(cleaned)
    return " ".join(tokens)


def parse_rime_yaml(path: Path, entries: Dict[Tuple[str, str], int]) -> int:
    in_body = False
    added = 0
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not in_body:
                if line.strip() == "...":
                    in_body = True
                continue
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            word = cols[0].strip()
            if not word:
                continue
            pinyin = normalize_pinyin(cols[1])
            if not pinyin:
                # Some phrase dicts omit pinyin (word\tfreq); skip unless pinyin is present.
                continue
            freq = 100
            if len(cols) >= 3:
                try:
                    freq = max(1, int(float(cols[2].strip())))
                except ValueError:
                    freq = 100
            key = (word, pinyin)
            prev = entries.get(key, 0)
            if freq > prev:
                entries[key] = freq
                added += 1
            elif key not in entries:
                entries[key] = freq
                added += 1
    if not in_body:
        print(f"[warn] {path}: did not find '...' YAML header terminator; skipped")
    return added


def main() -> None:
    default_out = Path(__file__).resolve().parent.parent / "rust-core" / "data" / "pinyin_dict.tsv"
    parser = argparse.ArgumentParser(description="Convert Rime *.dict.yaml to pinyin_dict.tsv")
    parser.add_argument("inputs", nargs="+", help="Input .dict.yaml files or globs")
    parser.add_argument("-o", "--output", type=Path, default=default_out, help="Output TSV path")
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Keep entries already in the output TSV and merge with higher frequencies",
    )
    args = parser.parse_args()

    entries: Dict[Tuple[str, str], int] = {}
    if args.merge_existing and args.output.exists():
        with args.output.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) >= 2:
                    word = parts[0].strip()
                    pinyin = normalize_pinyin(parts[1])
                    freq = int(parts[2]) if len(parts) >= 3 and parts[2].isdigit() else 100
                    if word and pinyin:
                        entries[(word, pinyin)] = max(entries.get((word, pinyin), 0), freq)

    files = []
    for pattern in args.inputs:
        matched = sorted(glob.glob(pattern))
        files.extend(Path(p) for p in matched if Path(p).is_file())

    if not files:
        raise SystemExit("No matching input files found.")

    for path in files:
        count = parse_rime_yaml(path, entries)
        print(f"Parsed {path}: {count} entries")

    sorted_items = sorted(entries.items(), key=lambda kv: (-kv[1], len(kv[0][0]), kv[0][1], kv[0][0]))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as fh:
        for (word, pinyin), freq in sorted_items:
            fh.write(f"{word}\t{pinyin}\t{freq}\n")

    print(f"Wrote {len(sorted_items)} unique entries to {args.output}")


if __name__ == "__main__":
    main()
