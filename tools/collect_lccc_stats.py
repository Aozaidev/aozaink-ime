#!/usr/bin/env python3
"""Collect LCCC surface counts (Aho-Corasick overlapping matches over candidate words)
and native-token unigram counts into tools/corpus_cache/lccc_stats_v2.pkl (gitignored).

Deps: pyahocorasick. On this project they can live in tools/corpus_cache/pydeps
(python -m pip install --target tools/corpus_cache/pydeps pyahocorasick).
"""
from __future__ import annotations

import gzip
import json
import multiprocessing as mp
import pickle
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "tools" / "corpus_cache"
DEPS = CACHE / "pydeps"
if DEPS.is_dir():
    sys.path.insert(0, str(DEPS))

CLAUSE_RE = re.compile(r"[^一-鿿]+")
_ac = None


def _init_worker(words: list[str]) -> None:
    global _ac
    import ahocorasick

    ac = ahocorasick.Automaton()
    for w in words:
        ac.add_word(w, w)
    ac.make_automaton()
    _ac = ac


def _process_batch(lines: list[str]) -> tuple[Counter, Counter, int]:
    surf: Counter = Counter()
    tuni: Counter = Counter()
    total_tokens = 0
    ac = _ac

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
            toks = [t for t in utt.split() if 1 <= len(t) <= 8 and all("一" <= c <= "鿿" for c in t)]
            for t in toks:
                tuni[t] += 1
            total_tokens += len(toks)

            compact = utt.replace(" ", "")
            for clause in CLAUSE_RE.split(compact):
                if len(clause) < 2:
                    continue
                chunks = (
                    [clause[j:j + 112] for j in range(0, len(clause), 104)]
                    if len(clause) > 120 else [clause]
                )
                for ch in chunks:
                    for _, w in ac.iter(ch):
                        surf[w] += 1
    return surf, tuni, total_tokens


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


def main() -> None:
    t0 = time.time()
    pool = json.loads((CACHE / "lexicon_pool.json").read_text(encoding="utf-8"))
    cand_words: set[str] = set()
    src_dict = ROOT / "tools/rime_ice_cache/base.dict.yaml"
    if not src_dict.is_file():
        src_dict = CACHE / "rime_frost/base.dict.yaml"
    if src_dict.is_file():
        for line in src_dict.read_text(encoding="utf-8").splitlines():
            cols = line.split("\t")
            if len(cols) >= 3:
                w = cols[0].strip()
                if 2 <= len(w) <= 6 and all("一" <= ch <= "鿿" for ch in w):
                    cand_words.add(w)
    for item in pool["items"]:
        w = item["word"]
        if len(w) >= 2 and all("一" <= ch <= "鿿" for ch in w):
            cand_words.add(w)
    words = sorted(cand_words)
    print(f"AC candidate multi-char words: {len(words):,}", flush=True)

    g_surf: Counter = Counter()
    g_tuni: Counter = Counter()
    total_tokens = 0
    batches = 0
    with mp.get_context("spawn").Pool(
        processes=min(20, mp.cpu_count() or 4),
        initializer=_init_worker,
        initargs=(words,),
    ) as pool_mp:
        for surf, tuni, toks in pool_mp.imap_unordered(
            _process_batch, line_batches(CACHE / "lccc_large.jsonl.gz"), chunksize=1
        ):
            g_surf.update(surf)
            g_tuni.update(tuni)
            total_tokens += toks
            batches += 1
            if batches % 50 == 0:
                print(
                    f"batches={batches} tokens={total_tokens/1e6:.1f}M "
                    f"surf={len(g_surf):,} uni={len(g_tuni):,} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )

    out = {"surf": dict(g_surf), "tok_uni": dict(g_tuni), "total_tokens": total_tokens}
    out_path = CACHE / "lccc_stats_v2.pkl"
    out_path.write_bytes(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
    print(f"DONE in {time.time()-t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
