#!/usr/bin/env python3
"""Sharded exact accumulation of LCCC native-token bigram and trigram counts.

Memory-bounded: workers flush per-shard Counters to disk every few batches and clear
them; merge happens one shard at a time in parallel processes. All files under
tools/corpus_cache/ (gitignored)."""
from __future__ import annotations

import glob
import gzip
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import time
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "tools" / "corpus_cache"
PARTS_DIR = CACHE / "lm_parts_tmp"
SHARDS = 32

_B_SHARDS: list[Counter] = []
_T_SHARDS: list[Counter] = []
_CALLS = 0
_TOKENS = 0


def _flush_worker_shards() -> None:
    global _B_SHARDS, _T_SHARDS, _CALLS
    if not _B_SHARDS:
        return
    pid = os.getpid()
    for b in range(SHARDS):
        bc = _B_SHARDS[b]
        if bc:
            with open(PARTS_DIR / f"b_{b}_{pid}.pkl", "ab") as fh:
                pickle.dump(dict(bc), fh, protocol=pickle.HIGHEST_PROTOCOL)
            bc.clear()
        tc = _T_SHARDS[b]
        if tc:
            with open(PARTS_DIR / f"t_{b}_{pid}.pkl", "ab") as fh:
                pickle.dump(dict(tc), fh, protocol=pickle.HIGHEST_PROTOCOL)
            tc.clear()
    _CALLS = 0


def _init_worker() -> None:
    global _B_SHARDS, _T_SHARDS, _CALLS
    _B_SHARDS = [Counter() for _ in range(SHARDS)]
    _T_SHARDS = [Counter() for _ in range(SHARDS)]
    _CALLS = 0
    import atexit
    atexit.register(_flush_worker_shards)


def _process_batch(lines: list[str]) -> int:
    global _CALLS
    b_sh = _B_SHARDS
    t_sh = _T_SHARDS
    toks_n = 0
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            turns = __import__("json").loads(raw)
        except Exception:
            continue
        if not isinstance(turns, list):
            continue
        for utt in turns:
            if not isinstance(utt, str) or not utt:
                continue
            toks = [t for t in utt.split() if 1 <= len(t) <= 8 and all("一" <= c <= "鿿" for c in t)]
            toks_n += len(toks)
            lt = len(toks)
            for i in range(lt - 1):
                w1, w2 = toks[i], toks[i + 1]
                b_sh[zlib.crc32(w1.encode("utf-8")) & 31][(w1, w2)] += 1
            for i in range(lt - 2):
                w1, w2, w3 = toks[i], toks[i + 1], toks[i + 2]
                t_sh[zlib.crc32(w1.encode("utf-8")) & 31][(w1, w2, w3)] += 1
    _CALLS += 1
    if _CALLS >= 4:
        _flush_worker_shards()
    return toks_n


def line_batches(path: Path, batch_size: int = 20000):
    batch: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            batch.append(line)
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def _merge_shard(args: tuple[str, int, int]) -> dict:
    kind, b, min_count = args
    c: Counter = Counter()
    for path in glob.glob(str(PARTS_DIR / f"{kind}_{b}_*.pkl")):
        with open(path, "rb") as fh:
            while True:
                try:
                    c.update(pickle.load(fh))
                except EOFError:
                    break
    return {k: v for k, v in c.items() if v >= min_count}


def main() -> None:
    t0 = time.time()
    if PARTS_DIR.exists():
        shutil.rmtree(PARTS_DIR)
    PARTS_DIR.mkdir(parents=True)
    total_tokens = 0
    batches = 0
    with mp.get_context("spawn").Pool(processes=min(20, mp.cpu_count() or 4), initializer=_init_worker) as pool:
        for toks in pool.imap_unordered(_process_batch, line_batches(CACHE / "lccc_large.jsonl.gz"), chunksize=1):
            total_tokens += toks
            batches += 1
            if batches % 50 == 0:
                print(f"batches={batches} tokens={total_tokens/1e6:.1f}M elapsed={time.time()-t0:.1f}s", flush=True)
    # Workers have exited cleanly and flushed their remaining shard counters via atexit.
    print(f"Counting done in {time.time()-t0:.1f}s, merging shards...", flush=True)

    with mp.get_context("spawn").Pool(processes=min(8, mp.cpu_count() or 4)) as mp_merge:
        bi_parts = mp_merge.map(_merge_shard, [("b", b, 8) for b in range(SHARDS)])
        tri_parts = mp_merge.map(_merge_shard, [("t", b, 6) for b in range(SHARDS)])
    bi: dict = {}
    tri: dict = {}
    for p in bi_parts:
        bi.update(p)
    for p in tri_parts:
        tri.update(p)
    out = {"bi": bi, "tri": tri, "total_tokens": total_tokens}
    out_path = CACHE / "lccc_bi_tri_clean.pkl"
    out_path.write_bytes(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
    shutil.rmtree(PARTS_DIR)
    print(f"DONE in {time.time()-t0:.1f}s: clean bi={len(bi):,}, clean tri={len(tri):,} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
