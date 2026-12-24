#!/usr/bin/env python3
"""Build a modern colloquial Chinese 1-gram + 2-gram ARPA model from LCCC-large,
segmented directly with our own RDIC v2 dictionary vocabulary (zero OOV mismatch).

Usage:
    python tools/build_spoken_bigram.py \
        --lccc tools/corpus_cache/lccc_large.jsonl.gz \
        --dict-bin android/app/src/main/assets/dict/ime_dict.bin \
        -o tools/corpus_cache/lccc_spoken.arpa \
        --workers 16
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import re
import struct
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

# Split utterances on punctuation / symbols so bigrams never cross clause boundaries.
CLAUSE_SPLIT_RE = re.compile(r"[^\u4e00-\u9fff]+")
# Ignore trivial ASCII-only / AT-mention chatter artifacts like "AT 下"
AT_PREFIX_RE = re.compile(r"\bAT\b")

# Worker globals (populated once per spawned process on Windows)
_WORDS: Set[str] = set()
_MAX_LEN: int = 6


def load_vocab_from_rdic(bin_path: Path) -> Tuple[Set[str], int]:
    data = bin_path.read_bytes()
    magic, ver, n_entries, str_len, key_len, n_t9_k, n_t9_p, n_jp_k, n_jp_p, n_py_k, n_py_p, n_words, n_bg = struct.unpack_from("<4s12I", data, 0)
    if magic != b"RDIC" or ver != 2:
        raise ValueError(f"Unsupported dict binary: {magic} v{ver}")
    off = 52
    str_pool = data[off : off + str_len]
    off += str_len + key_len + n_entries * 16
    off += n_t9_k * 16 + n_t9_p * 4
    off += n_jp_k * 16 + n_jp_p * 4
    off += n_py_k * 16 + n_py_p * 4
    word_keys_raw = data[off : off + n_words * 12]

    vocab: Set[str] = set()
    max_len = 1
    for i in range(n_words):
        wo, wl, _ = struct.unpack_from("<III", word_keys_raw, i * 12)
        w = str_pool[wo : wo + wl].decode("utf-8")
        if w:
            vocab.add(w)
            if len(w) > max_len:
                max_len = len(w)
    return vocab, min(max_len, 6)


def _init_worker(bin_path_str: str) -> None:
    global _WORDS, _MAX_LEN
    _WORDS, _MAX_LEN = load_vocab_from_rdic(Path(bin_path_str))


def _segment_fmm(text: str) -> List[str]:
    words = _WORDS
    max_len = _MAX_LEN
    n = len(text)
    out: List[str] = []
    i = 0
    while i < n:
        end = min(i + max_len, n)
        matched = False
        for j in range(end, i + 1, -1):
            cand = text[i:j]
            if cand in words:
                out.append(cand)
                i = j
                matched = True
                break
        if not matched:
            ch = text[i]
            if ch in words:
                out.append(ch)
            i += 1
    return out


def _process_batch(lines: List[str]) -> Tuple[Counter, Counter, int]:
    uni: Counter = Counter()
    bi: Counter = Counter()
    utterances = 0

    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            turns = json.loads(raw)
        except Exception:
            continue
        if not isinstance(turns, list):
            continue
        for utt in turns:
            if not isinstance(utt, str) or not utt:
                continue
            # Remove spaces inserted by LCCC tokenizer so our dictionary FMM owns boundaries.
            compact = utt.replace(" ", "")
            if AT_PREFIX_RE.search(utt):
                compact = compact.replace("AT", "")
            utterances += 1
            for clause in CLAUSE_SPLIT_RE.split(compact):
                if not clause:
                    continue
                if len(clause) == 1:
                    if clause in _WORDS:
                        uni[clause] += 1
                    continue
                toks = _segment_fmm(clause)
                if not toks:
                    continue
                for t in toks:
                    uni[t] += 1
                if len(toks) >= 2:
                    prev = toks[0]
                    for cur in toks[1:]:
                        bi[(prev, cur)] += 1
                        prev = cur
    return uni, bi, utterances


def write_arpa(
    uni: Counter,
    bi: Counter,
    out_path: Path,
    min_bi_count: int = 2,
    per_prev_cap: int = 64,
    max_bigrams: int = 800_000,
) -> None:
    total_tokens = max(1, sum(uni.values()))
    vocab_size = max(1, len(uni))

    # Filter low-count noisy bigrams and keep top `per_prev_cap` per previous word.
    per_prev: Dict[str, List[Tuple[int, str]]] = {}
    for (w1, w2), c in bi.items():
        if c < min_bi_count:
            continue
        # Skip degenerate exact repeats like ("哈哈", "哈哈")? Keep ("好", "好")? Actually
        # keep repeats only when genuine high-count phrases.
        lst = per_prev.get(w1)
        if lst is None:
            per_prev[w1] = [(c, w2)]
        else:
            lst.append((c, w2))

    # Select best bigrams globally by frequency after per-prev cap.
    selected: List[Tuple[int, str, str]] = []
    for w1, lst in per_prev.items():
        lst.sort(key=lambda x: -x[0])
        for c, w2 in lst[:per_prev_cap]:
            selected.append((c, w1, w2))

    if len(selected) > max_bigrams:
        selected.sort(key=lambda x: -x[0])
        selected = selected[:max_bigrams]

    selected.sort(key=lambda x: (x[1], -x[0], x[2]))

    # Smoothed unigram log10 P(w)
    # Absolute-discounted bigram P(w2 | w1) = max(c(w1,w2) - D, 0) / c(w1) + alpha * P(w2)
    discount = 0.75
    uni_ll: Dict[str, float] = {}
    for w, c in uni.items():
        uni_ll[w] = math.log10((c + 0.5) / (total_tokens + 0.5 * vocab_size))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\\data\\\n")
        fh.write(f"ngram 1={len(uni)}\n")
        fh.write(f"ngram 2={len(selected)}\n\n")
        fh.write("\\1-grams:\n")
        for w, c in uni.most_common():
            fh.write(f"{uni_ll[w]:.6f}\t{w}\t0\n")
        fh.write("\n\\2-grams:\n")
        for c, w1, w2 in selected:
            c1 = max(uni[w1], c)
            p2 = (uni[w2] + 0.5) / (total_tokens + 0.5 * vocab_size)
            # Mild smoothing so very frequent pairs stay crisp while rare w1 backs off gently.
            p_cond = max(c - discount, 0.1) / (c1 + 4.0) + (4.0 / (c1 + 4.0)) * p2
            ll = math.log10(max(p_cond, 1e-12))
            if ll > 0.0:
                ll = 0.0
            fh.write(f"{ll:.6f}\t{w1} {w2}\n")
        fh.write("\n\\end\\\n")

    print(
        f"Wrote {out_path} ({out_path.stat().st_size:,} bytes): "
        f"{len(uni):,} unigrams, {len(selected):,} bigrams, "
        f"{total_tokens:,} total tokens"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build modern colloquial Chinese ARPA from LCCC-large")
    parser.add_argument("--lccc", type=Path, required=True, help="Path to lccc_large.jsonl.gz")
    parser.add_argument("--dict-bin", type=Path, required=True, help="RDIC v2 ime_dict.bin for exact vocab FMM")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .arpa path")
    parser.add_argument("--workers", type=int, default=12, help="Number of worker processes")
    parser.add_argument("--batch-size", type=int, default=25000, help="JSONL lines per batch")
    parser.add_argument("--max-dialogues", type=int, default=0, help="0 = process full dataset")
    parser.add_argument("--min-bi-count", type=int, default=3, help="Minimum raw bigram count")
    parser.add_argument("--max-bigrams", type=int, default=800000, help="Max 2-grams emitted")
    args = parser.parse_args()

    t0 = time.time()
    vocab, max_len = load_vocab_from_rdic(args.dict_bin)
    print(f"Loaded {len(vocab):,} vocab words (max_len={max_len}) from {args.dict_bin.name}")

    global_uni: Counter = Counter()
    global_bi: Counter = Counter()
    total_utt = 0
    total_lines = 0

    def line_batches():
        nonlocal total_lines
        batch: List[str] = []
        with gzip.open(args.lccc, "rt", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                batch.append(line)
                total_lines += 1
                if len(batch) >= args.batch_size:
                    yield batch
                    batch = []
                if args.max_dialogues > 0 and total_lines >= args.max_dialogues:
                    break
        if batch:
            yield batch

    with mp.Pool(
        processes=max(1, args.workers),
        initializer=_init_worker,
        initargs=(str(args.dict_bin),),
    ) as pool:
        for idx, (u, b, utt) in enumerate(pool.imap_unordered(_process_batch, line_batches(), chunksize=1), 1):
            global_uni.update(u)
            global_bi.update(b)
            total_utt += utt
            if idx % 20 == 0:
                elapsed = time.time() - t0
                print(
                    f"  batch {idx}: ~{idx * args.batch_size:,} dialogues, "
                    f"{total_utt:,} utterances, {len(global_bi):,} unique bigrams ({elapsed:.1f}s)",
                    flush=True,
                )

    elapsed = time.time() - t0
    print(
        f"Done counting {total_lines:,} dialogues ({total_utt:,} utterances) in {elapsed:.1f}s: "
        f"{len(global_uni):,} unigrams, {len(global_bi):,} raw bigrams"
    )
    write_arpa(
        global_uni,
        global_bi,
        args.output,
        min_bi_count=args.min_bi_count,
        per_prev_cap=64,
        max_bigrams=args.max_bigrams,
    )


if __name__ == "__main__":
    main()
