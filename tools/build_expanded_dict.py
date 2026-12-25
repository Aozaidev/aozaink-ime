#!/usr/bin/env python3
"""Build an expanded, colloquial-first RDIC v2 main dictionary with idioms, poetry lines,
sayings and an optional TRI3 trigram trailer for LM sentence continuation.

Reads precomputed LCCC statistics from tools/corpus_cache/ (gitignored) and writes to
--out (default: tools/corpus_cache/ime_dict_candidate.bin) without touching production dict.

Full offline pipeline (raw corpora cached under gitignored tools/corpus_cache/):
  python -m pip install --target tools/corpus_cache/pydeps pyahocorasick pypinyin opencc-python-reimplemented
  # 1. Download MIT sources: chinese-xinhua idiom.json / xiehouyu.json and chinese-poetry anthologies
  #    into tools/corpus_cache/ and tools/corpus_cache/poetry/.
  python tools/build_lexicon_pool.py
  # 2. Merge rime-ice words into pool["lccc_ac_extra"] (see git history / collect_lccc_stats.py notes),
  #    then run surface + native unigram and sharded bigram/trigram passes:
  python tools/collect_lccc_stats.py
  python tools/collect_lccc_bigram_shards.py
  python tools/build_expanded_dict.py --out android/app/src/main/assets/dict/ime_dict.bin
"""
from __future__ import annotations

import argparse
import math
import pickle
import re
import struct
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import build_binary_dict as bd  # noqa: E402

CACHE = ROOT / "tools" / "corpus_cache"
MAGIC = b"RDIC"
VERSION = 2
HEADER_SIZE = 52

VALID_SYL_RE = re.compile(r"^[a-z]+$")


def clean_py_spaces(py: str) -> str:
    out: list[str] = []
    for s in py.strip().lower().split(" "):
        t = s.replace("ü", "v").replace("u:", "v")
        t = re.sub(r"[^a-z]", "", t)
        if t:
            out.append(t)
    return " ".join(out)


def load_rime_source() -> tuple[dict[tuple[str, str], int], set[str], set[tuple[str, str]]]:
    raw: dict[tuple[str, str], int] = {}
    char_words: set[str] = set()
    curated: set[tuple[str, str]] = set()
    bd.parse_rime_yaml(ROOT / "tools/rime_ice_cache/8105.dict.yaml", raw, char_words, True)
    bd.parse_rime_yaml(ROOT / "tools/rime_ice_cache/base.dict.yaml", raw, char_words, False)
    bd.parse_tsv_fallback(ROOT / "rust-core/data/pinyin_dict.tsv", raw, curated)
    return raw, char_words, curated


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CACHE / "ime_dict_candidate.bin"))
    ap.add_argument("--max-entries", type=int, default=320000)
    ap.add_argument("--max-bigrams", type=int, default=1_100_000)
    ap.add_argument("--max-trigram-contexts", type=int, default=150_000)
    ap.add_argument("--per-prev-bi", type=int, default=48)
    ap.add_argument("--per-ctx-tri", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    with open(CACHE / "lccc_stats_v2.pkl", "rb") as fh:
        st = pickle.load(fh)
    with open(CACHE / "lccc_bi_tri_clean.pkl", "rb") as fh:
        lm = pickle.load(fh)
    surf: dict[str, int] = st["surf"]
    tok_uni: dict[str, int] = st["tok_uni"]
    bi_counts: dict[tuple[str, str], int] = lm["bi"]
    tri_counts: dict[tuple[str, str], int] = lm["tri"]
    total_tokens = max(1, lm.get("total_tokens") or st["total_tokens"])

    pool = ( __import__("json").loads((CACHE / "lexicon_pool.json").read_text(encoding="utf-8")) )
    pool_items = pool["items"]

    raw_rime, char_words, curated = load_rime_source()

    # Aggregate best pinyin & prior per word from rime-ice (cap 2 readings per word).
    rime_word_pys: dict[str, list[tuple[int, str]]] = defaultdict(list)
    for (w, py), rf in raw_rime.items():
        if len(w) > 8 or not py or not all(VALID_SYL_RE.match(s) for s in py.split(" ")):
            continue
        if not (1 <= len(w) <= 8):
            continue
        rime_word_pys[w].append((rf, py))
    for w in rime_word_pys:
        rime_word_pys[w].sort(key=lambda x: -x[0])
        rime_word_pys[w] = rime_word_pys[w][:2]

    # Build candidate (word, py) -> (prior_score_u32, is_idiom, is_pool_extra) using blended colloquial unigram log10.
    total_single_tok = sum(v for k, v in tok_uni.items() if len(k) == 1)

    def colloq_ll_for_word(w: str, rf: float) -> float:
        if len(w) == 1:
            tok_c = tok_uni.get(w, 0)
            return math.log10((tok_c + 1.0) / (total_single_tok + 50000.0))
        # Use max of native-token count and discounted surface substring count (surface catches non-jieba phrases).
        tc = tok_uni.get(w, 0)
        sc = surf.get(w, 0)
        eff_c = max(tc, sc * 0.25)
        if eff_c > 0:
            return math.log10((eff_c + 1.5) / (total_tokens * 0.9))
        return math.log10((rf + 2.0) / 2.5e9) - 0.9

    # Candidate dict: key (word, py) -> freq_score_u32
    cand_scores: dict[tuple[str, str], int] = {}
    tag_of: dict[str, str] = {}

    for it in pool_items:
        tag_of[it["word"]] = it["tag"]

    old_main_words: set[str] = set()
    try:
        old_raw = (CACHE / "ime_dict_95k_orig.bin").read_bytes()
        _, _, n_old, spl_old, _, *_ = struct.unpack_from("<4s12I", old_raw, 0)
        sp_old = old_raw[52:52 + spl_old]
        pos_old = 52 + spl_old + int(struct.unpack_from("<I", old_raw, 16)[0])
        for _ in range(n_old):
            wo, _, wl, _, _ = struct.unpack_from("<IIHHI", old_raw, pos_old)
            old_main_words.add(sp_old[wo:wo + wl].decode("utf-8"))
            pos_old += 16
    except Exception:
        pass
    for line in (ROOT / "android/app/src/main/assets/ext_dicts/idiom.tsv").read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if cols and cols[0]:
            old_main_words.add(cols[0])

    # 1. Pool extras (idioms, poetry, sayings) get smooth main-scale priors differentiated by LCCC counts.
    for it in pool_items:
        w, py, tag = it["word"], clean_py_spaces(it["py"]), it["tag"]
        if not py or len(py.split(" ")) != len(w):
            continue
        cll = colloq_ll_for_word(w, 0.0)
        attested = 0.32 if w in old_main_words else 0.0
        if tag == "idiom":
            # Smooth idiom prior in main-word scale (~74k-88k), separated by spoken frequency and attestation.
            spoken_part = max(min(cll, -3.6), -6.6)
            ll = 0.55 * spoken_part + 0.45 * (-4.0) + 0.68 + attested
            ll = max(min(ll, -3.35), -4.65)
        elif tag == "poetry":
            ll = max(min(cll, -4.1), -4.6) + attested * 0.5
            ll = max(ll, -4.5)
        else:
            ll = max(cll + 0.35, -4.65) + attested * 0.5
        freq = int(round(max(0.0, (ll + 12.0) * 10000.0)))
        freq = max(45_000, min(108_000, freq))
        key = (w, py)
        if freq > cand_scores.get(key, 0):
            cand_scores[key] = freq

    # 2. Rime-ice single chars (primary reading for all chars + strong secondary polyphonic readings).
    single_items: list[tuple[str, str, int]] = []
    char_best: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for (w, py), rf in raw_rime.items():
        if len(w) != 1 or " " in py or not py:
            continue
        cll = colloq_ll_for_word(w, rf)
        ll = 0.25 * cll + 0.75 * math.log10(max(rf, 1) / 2e8)
        char_best[w].append((ll, py))
    for w, lst in char_best.items():
        lst.sort(key=lambda x: -x[0])
        for idx, (ll, py) in enumerate(lst[:2]):
            if idx == 1 and lst[0][0] - ll > 0.85:
                continue
            freq = int(round(max(35_000.0, min(112_000.0, (ll + 12.0) * 10000.0))))
            single_items.append((w, py, freq))

    # 3. Rime-ice multi-syllable words + modern spoken words from LCCC native tokens.
    phrase_items: list[tuple[str, str, int]] = []
    by_syl_count: dict[int, list[tuple[str, str, int]]] = defaultdict(list)
    existing_pool_words = set(tag_of.keys())

    for (w, py), rf in raw_rime.items():
        syls = py.split(" ")
        n_syl = len(syls)
        if n_syl < 2 or n_syl > 6 or len(w) < 2 or len(w) > 8 or len(w) != n_syl:
            continue
        if w in existing_pool_words:
            # Keep pool's curated pinyin entry for this word rather than duplicate reading variants.
            continue
        cll = colloq_ll_for_word(w, rf)
        rll = math.log10(min(rf, 1_500_000) / 3.0e9)
        # Spoken statistics lead (78%); rime-ice acts as tie-break prior (22%).
        ll = 0.78 * cll + 0.22 * rll
        if cll > -8.0:
            ll = min(ll, cll + 0.35)
        if n_syl >= 4:
            ll = min(ll, -4.8)
        freq = int(round(max(40_000.0, min(108_000.0, (ll + 12.0) * 10000.0))))
        by_syl_count[n_syl].append((w, py, freq))

    # Modern spoken phrases native to LCCC tokenizer that are absent from rime-ice pool.
    lccc_only_added = 0
    for w, c in tok_uni.items():
        if len(w) < 2 or len(w) > 5 or w in existing_pool_words or w in rime_word_pys:
            continue
        if not all("一" <= ch <= "鿿" for ch in w):
            continue
        if c < 4_000:
            continue
        # Pinyin for extra LCCC words computed lazily via pypinyin once below.
        by_syl_count[len(w)].append((w, f"__LCCC__{c}", c))

    # Annotate LCCC extra words in batch with pypinyin.
    lccc_extra_words = [w for n in (2, 3, 4, 5) for (w, py, f) in by_syl_count[n] if py.startswith("__LCCC__")]
    import sys as _sys
    _deps = str(CACHE / "pydeps")
    if _deps not in _sys.path:
        _sys.path.insert(0, _deps)
    from pypinyin import Style, pinyin as py_fn  # type: ignore
    extra_py: dict[str, str] = {}
    for i in range(0, len(lccc_extra_words), 500):
        chunk = lccc_extra_words[i:i + 500]
        # Annotate individually so multi-word list boundaries never merge syllables wrongly.
        for w in chunk:
            r = py_fn(w, style=Style.NORMAL, errors="ignore")
            syls = [x[0].lower().replace("ü", "v") for x in r if x]
            syls = [re.sub(r"[^a-z]", "", s) for s in syls]
            if len(syls) == len(w) and all(syls):
                extra_py[w] = " ".join(syls)

    for n in (2, 3, 4, 5, 6):
        cleaned_list: list[tuple[str, str, int]] = []
        for (w, py, freq) in by_syl_count.get(n, []):
            if py.startswith("__LCCC__"):
                py2 = extra_py.get(w)
                if not py2:
                    continue
                py = py2
                ll = math.log10((freq + 1.0) / (total_tokens * 0.9))
                freq = int(round(max(50_000.0, min(100_000.0, (ll + 12.0) * 10000.0))))
                lccc_only_added += 1
            cleaned_list.append((w, py, freq))
        by_syl_count[n] = cleaned_list

    # Per-syllable-count quotas to keep balanced coverage (2-char everyday words lead).
    quotas = {2: 108_000, 3: 48_000, 4: 34_000, 5: 8_000, 6: 4_000}
    # Pool extras added separately to quota budget.
    pool_keys = {(it["word"], clean_py_spaces(it["py"])) for it in pool_items}
    pool_entries = [(w, py, sc) for (w, py), sc in cand_scores.items() if (w, py) in pool_keys]

    selected: list[tuple[str, str, int]] = list(single_items) + list(pool_entries)
    seen_wp: set[tuple[str, str]] = {(w, py) for (w, py, _) in selected}
    for n, quota in quotas.items():
        lst = by_syl_count.get(n, [])
        # Keep max 2 pinyin variants per word, and unique (word, py).
        lst.sort(key=lambda x: (-x[2], len(x[0]), x[1]))
        seen_w_count: dict[str, int] = defaultdict(int)
        cnt = 0
        for (w, py, freq) in lst:
            if (w, py) in seen_wp:
                continue
            if seen_w_count[w] >= 2:
                continue
            seen_w_count[w] += 1
            seen_wp.add((w, py))
            selected.append((w, py, freq))
            cnt += 1
            if cnt >= quota:
                break

    # Final entry budget: sort by frequency with phrase-preserving mix if over max_entries.
    print(f"Pre-budget selected entries: {len(selected):,} (pool extras={len(pool_entries):,}, lccc-only={lccc_only_added:,})")
    if len(selected) > args.max_entries:
        selected.sort(key=lambda x: (-x[2], len(x[0]), x[0], x[1]))
        selected = selected[:args.max_entries]

    # Canonical entry sort: highest freq first so postings are pre-sorted by frequency desc.
    selected.sort(key=lambda x: (-x[2], len(x[0]), x[0], x[1]))

    # Build string & key pools and RDIC v2 tables (identical layout to build_binary_dict.py).
    str_pool = bytearray()
    str_intern: dict[str, tuple[int, int]] = {}

    def intern_str(s: str) -> tuple[int, int]:
        hit = str_intern.get(s)
        if hit is not None:
            return hit
        b = s.encode("utf-8")
        off = len(str_pool)
        str_pool.extend(b)
        str_intern[s] = (off, len(b))
        return off, len(b)

    key_pool = bytearray()
    key_intern: dict[bytes, tuple[int, int]] = {}

    def intern_key(kb: bytes) -> tuple[int, int]:
        hit = key_intern.get(kb)
        if hit is not None:
            return hit
        off = len(key_pool)
        key_pool.extend(kb)
        key_intern[kb] = (off, len(kb))
        return off, len(kb)

    flat_entries = bytearray()
    t9_buckets: dict[bytes, list[int]] = defaultdict(list)
    jp_buckets: dict[bytes, list[int]] = defaultdict(list)
    py_buckets: dict[bytes, list[int]] = defaultdict(list)
    word_max_freq: dict[str, int] = {}

    for idx, (word, py, freq) in enumerate(selected):
        woff, wlen = intern_str(word)
        poff, plen = intern_str(py)
        flat_entries.extend(struct.pack("<IIHHI", woff, poff, wlen, plen, freq))
        syls = py.split(" ")
        t9_str, jp_str = bd.syllables_to_t9(syls)
        t9_buckets[t9_str.encode("ascii")].append(idx)
        if len(syls) >= 2 and jp_str:
            jp_buckets[jp_str.encode("ascii")].append(idx)
        py_buckets[py.encode("ascii")].append(idx)
        if freq > word_max_freq.get(word, 0):
            word_max_freq[word] = freq

    def pack_index(buckets: dict[bytes, list[int]]):
        keys_buf = bytearray()
        posts_buf = bytearray()
        post_count = 0
        for kb in sorted(buckets.keys()):
            ids = buckets[kb]
            koff, klen = intern_key(kb)
            keys_buf.extend(struct.pack("<IIII", koff, klen, post_count, len(ids)))
            for eid in ids:
                posts_buf.extend(struct.pack("<I", eid))
            post_count += len(ids)
        return bytes(keys_buf), bytes(posts_buf), len(buckets), post_count

    t9_kb, t9_pb, nt9k, nt9p = pack_index(t9_buckets)
    jp_kb, jp_pb, njpk, njpp = pack_index(jp_buckets)
    py_kb, py_pb, npyk, npyp = pack_index(py_buckets)

    sorted_words = sorted(word_max_freq.keys(), key=lambda w: w.encode("utf-8"))
    word_to_id = {w: i for i, w in enumerate(sorted_words)}
    wk_buf = bytearray()
    for w in sorted_words:
        woff, wlen = intern_str(w)
        wk_buf.extend(struct.pack("<III", woff, wlen, word_max_freq[w]))
    n_words = len(sorted_words)

    # Build smoothed word bigram probabilities P(w2|w1) from LCCC native token counts.
    def p_uni_tok(w: str) -> float:
        return (tok_uni.get(w, 0) + 0.5) / (total_tokens + 0.5 * 300_000.0)

    ctx_uni_count = {w: tok_uni.get(w, 0) for w in sorted_words}
    grouped_bi: dict[int, list[tuple[int, int]]] = defaultdict(list)  # id1 -> list of (id2, q_milli)
    by_prev_count: dict[str, int] = defaultdict(int)
    # Per previous word cap by highest raw bigram count (equivalent to conditional prob for fixed w1).
    per_w1_candidates: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for (w1, w2), c in bi_counts.items():
        if w1 == w2 or c < 8:
            continue
        id1 = word_to_id.get(w1)
        id2 = word_to_id.get(w2)
        if id1 is None or id2 is None:
            continue
        c1 = ctx_uni_count[w1]
        lam = c1 / (c1 + 15.0)
        p_cond = lam * (c / max(1, c1)) + (1.0 - lam) * p_uni_tok(w2)
        ll = math.log10(max(p_cond, 1e-12))
        per_w1_candidates[id1].append((id2, c, ll))

    all_bi: list[tuple[float, int, int, int]] = []
    for id1, lst in per_w1_candidates.items():
        lst.sort(key=lambda x: -x[1])
        for (id2, c, ll) in lst[:args.per_prev_bi]:
            all_bi.append((ll, id1, id2, max(-12000, min(0, int(round(ll * 1000.0))))))
    if len(all_bi) > args.max_bigrams:
        # Prefer broad context coverage with strong conditional probabilities.
        all_bi.sort(key=lambda x: -x[0])
        all_bi = all_bi[:args.max_bigrams]
    grouped_bi.clear()
    for _, id1, id2, qv in all_bi:
        grouped_bi[id1].append((id2, qv))

    bigram_offsets_b = bytearray()
    bigram_next_b = bytearray()
    bigram_log10_b = bytearray()
    cursor = 0
    n_bigrams = 0
    for id1 in range(n_words):
        bigram_offsets_b.extend(struct.pack("<I", cursor))
        adj = grouped_bi.get(id1, [])
        adj.sort(key=lambda x: x[0])
        for id2, qv in adj:
            bigram_next_b.extend(struct.pack("<I", id2))
            bigram_log10_b.extend(struct.pack("<h", qv))
        cursor += len(adj)
    bigram_offsets_b.extend(struct.pack("<I", cursor))
    n_bigrams = cursor

    # Build TRI3 trailer contexts sorted by (p2_id, p1_id), successors sorted by P_est desc.
    tri_ctx_map: dict[tuple[int, int], dict[int, tuple[float, int]]] = defaultdict(dict)
    for (w1, w2, w3), c in tri_counts.items():
        if c < 6 or w1 == w3:
            continue
        p2 = word_to_id.get(w1)
        p1 = word_to_id.get(w2)
        nxt = word_to_id.get(w3)
        if p2 is None or p1 is None or nxt is None:
            continue
        c12 = bi_counts.get((w1, w2), 0)
        lam_t = c12 / (c12 + 8.0)
        bi_base = grouped_bi.get(p1, [])
        p_b = p_uni_tok(w3)
        # Look up P(w3|w2) cheaply from per_w1_candidates-free direct count formula:
        c2_uni = ctx_uni_count.get(w2, 0)
        c23 = bi_counts.get((w2, w3), 0)
        lam_b = c2_uni / (c2_uni + 15.0)
        p_b = lam_b * (c23 / max(1, c2_uni)) + (1.0 - lam_b) * p_uni_tok(w3)
        p_est = lam_t * (c / max(1, c12)) + (1.0 - lam_t) * p_b
        tri_ctx_map[(p2, p1)][nxt] = (p_est, c)

    sorted_ctx = sorted(tri_ctx_map.keys(), key=lambda ctx: -max(v[1] for v in tri_ctx_map[ctx].values()))
    sorted_ctx = sorted_ctx[:args.max_trigram_contexts]
    sorted_ctx.sort()  # sort by (p2_id, p1_id) for binary search

    tri_ctx_b = bytearray()
    tri_next_list: list[int] = []
    tri_q_list: list[int] = []
    for (p2, p1) in sorted_ctx:
        nxt_map = tri_ctx_map[(p2, p1)]
        items = sorted(nxt_map.items(), key=lambda kv: -kv[1][0])[:args.per_ctx_tri]
        start_idx = len(tri_next_list)
        for nid, (p_est, _) in items:
            ll = math.log10(max(p_est, 1e-12))
            qv = max(-12000, min(0, int(round(ll * 1000.0))))
            tri_next_list.append(nid)
            tri_q_list.append(qv)
        tri_ctx_b.extend(struct.pack("<IIII", p2, p1, start_idx, len(items)))
    total_tri = len(tri_next_list)
    tri_trailer = bytearray()
    tri_trailer.extend(b"TRI3")
    tri_trailer.extend(struct.pack("<II", len(sorted_ctx), total_tri))
    tri_trailer.extend(tri_ctx_b)
    tri_trailer.extend(struct.pack(f"<{total_tri}I", *tri_next_list) if total_tri else b"")
    tri_trailer.extend(struct.pack(f"<{total_tri}h", *tri_q_list) if total_tri else b"")

    n_entries = len(selected)
    header = struct.pack(
        "<4s12I",
        MAGIC, VERSION, n_entries, len(str_pool), len(key_pool),
        nt9k, nt9p, njpk, njpp, npyk, npyp, n_words, n_bigrams,
    )
    blob = (
        header + bytes(str_pool) + bytes(key_pool) + bytes(flat_entries)
        + t9_kb + t9_pb + jp_kb + jp_pb + py_kb + py_pb
        + bytes(wk_buf) + bytes(bigram_offsets_b) + bytes(bigram_next_b) + bytes(bigram_log10_b)
        + bytes(tri_trailer)
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)

    import zlib
    comp_size = len(zlib.compress(blob, 9))
    char_lens = defaultdict(int)
    for w, _, _ in selected:
        char_lens[len(w)] += 1
    print(
        f"Built {out_path} in {time.time()-t0:.1f}s: entries={n_entries:,} by_char_len={dict(sorted(char_lens.items()))}, "
        f"words={n_words:,}, bigrams={n_bigrams:,}, tri_ctx={len(sorted_ctx):,}, tri={total_tri:,}\n"
        f"Raw size={len(blob)/1e6:.2f}MB, zlib9 compressed={comp_size/1e6:.2f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
