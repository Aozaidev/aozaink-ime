#!/usr/bin/env python3
"""Build clean, colloquial-tuned RDIC v2 dictionary with 3-tier idioms and TRI3 LM trailer.

Word frequency basis: 白霜拼音 (rime-frost, GPL-3.0, 7.45亿字语料重构词频) normalized word
and char tables + LCCC spoken native-token / surface counts via linear probability blend.
Cold idioms (zero/low usage evidence) are excluded from the main dictionary.

Pipeline (all raw data & caches under gitignored tools/corpus_cache/):
  1. build_lexicon_pool.py -> lexicon_pool.json
  2. collect_lccc_stats.py -> lccc_stats_v2.pkl (surf, tok_uni)
  3. collect_lccc_bigram_shards.py -> lccc_bi_tri_clean.pkl (bi, tri)
  4. rime-frost 8105/base yaml in tools/corpus_cache/rime_frost/
  5. python tools/build_expanded_dict.py --out <path>
"""
from __future__ import annotations

import argparse
import json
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
FROST_DIR = CACHE / "rime_frost"
MAGIC = b"RDIC"
VERSION = 2
LOG10_OFFSET = 12.5  # Rust decodes unigram log10 P as freq/10000 - LOG10_OFFSET


def load_frost_table(path: Path) -> list[tuple[str, str, float]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    start = next((i for i, l in enumerate(lines) if l.strip() == "..."), 0) + 1
    out: list[tuple[str, str, float]] = []
    for l in lines[start:]:
        s = l.strip()
        if not s or s.startswith("#"):
            continue
        cols = l.split("\t")
        if len(cols) < 3:
            continue
        w = cols[0].strip()
        py = cols[1].strip().lower().replace("ü", "v").replace("u:", "v")
        py = " ".join(re.sub(r"[^a-z]", "", t) for t in py.split() if t)
        try:
            f = float(cols[2])
        except ValueError:
            continue
        if f > 0 and py and all(re.match(r"^[a-z]+$", sy) for sy in py.split(" ")):
            out.append((w, py, f))
    return out


def write_rdic_v2(
    out_path: Path,
    selected: list[tuple[str, str, int]],
    tok_uni: dict[str, int],
    total_tokens: int,
    bi_counts: dict[tuple[str, str], int],
    tri_counts: dict[tuple[str, str, str], int],
    per_prev_bi: int = 56,
    max_bigrams: int = 800_000,
    max_trigram_contexts: int = 140_000,
    per_ctx_tri: int = 8,
) -> dict:
    # Pack RDIC v2 binary (identical layout to parser in dict.rs).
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

    def p_uni_tok(w: str) -> float:
        return (tok_uni.get(w, 0) + 0.5) / (total_tokens + 0.5 * 300_000.0)

    per_w1: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for (w1, w2), c in bi_counts.items():
        if w1 == w2 or c < 8:
            continue
        id1 = word_to_id.get(w1)
        id2 = word_to_id.get(w2)
        if id1 is None or id2 is None:
            continue
        c1 = tok_uni.get(w1, 0)
        lam = c1 / (c1 + 15.0)
        p_cond = lam * (c / max(1, c1)) + (1.0 - lam) * p_uni_tok(w2)
        ll = math.log10(max(p_cond, 1e-12))
        per_w1[id1].append((id2, c, ll))

    all_bi: list[tuple[float, int, int, int]] = []
    for id1, lst in per_w1.items():
        lst.sort(key=lambda x: -x[1])
        for (id2, c, ll) in lst[:per_prev_bi]:
            all_bi.append((ll, id1, id2, max(-12000, min(0, int(round(ll * 1000.0))))))
    if len(all_bi) > max_bigrams:
        all_bi.sort(key=lambda x: -x[0])
        all_bi = all_bi[:max_bigrams]
    grouped_bi: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for _, id1, id2, qv in all_bi:
        grouped_bi[id1].append((id2, qv))

    bigram_offsets_b = bytearray()
    bigram_next_b = bytearray()
    bigram_log10_b = bytearray()
    cursor = 0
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

    # TRI3 trailer (bigram context counts from tok_uni / bi_counts).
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
        c2_uni = tok_uni.get(w2, 0)
        c23 = bi_counts.get((w2, w3), 0)
        lam_b = c2_uni / (c2_uni + 15.0)
        p_b = lam_b * (c23 / max(1, c2_uni)) + (1.0 - lam_b) * p_uni_tok(w3)
        p_est = lam_t * (c / max(1, c12)) + (1.0 - lam_t) * p_b
        tri_ctx_map[(p2, p1)][nxt] = (p_est, c)

    sorted_ctx = sorted(tri_ctx_map.keys(), key=lambda ctx: -max(v[1] for v in tri_ctx_map[ctx].values()))
    sorted_ctx = sorted_ctx[:max_trigram_contexts]
    sorted_ctx.sort()

    tri_ctx_b = bytearray()
    tri_next_list: list[int] = []
    tri_q_list: list[int] = []
    for (p2, p1) in sorted_ctx:
        nxt_map = tri_ctx_map[(p2, p1)]
        items = sorted(nxt_map.items(), key=lambda kv: -kv[1][0])[:per_ctx_tri]
        start_idx = len(tri_next_list)
        for nid, (p_est, _) in items:
            ll = math.log10(max(p_est, 1e-12))
            qv = max(-12000, min(0, int(round(ll * 1000.0))))
            tri_next_list.append(nid)
            tri_q_list.append(qv)
        tri_ctx_b.extend(struct.pack("<IIII", p2, p1, start_idx, len(items)))
    total_tri = len(tri_next_list)
    tri_trailer = bytearray(b"TRI3") + struct.pack("<II", len(sorted_ctx), total_tri) + tri_ctx_b
    if total_tri:
        tri_trailer.extend(struct.pack(f"<{total_tri}I", *tri_next_list))
        tri_trailer.extend(struct.pack(f"<{total_tri}h", *tri_q_list))

    n_entries = len(selected)
    header = struct.pack(
        "<4s12I", MAGIC, VERSION, n_entries, len(str_pool), len(key_pool),
        nt9k, nt9p, njpk, njpp, npyk, npyp, n_words, n_bigrams,
    )
    blob = (
        header + bytes(str_pool) + bytes(key_pool) + bytes(flat_entries)
        + t9_kb + t9_pb + jp_kb + jp_pb + py_kb + py_pb
        + bytes(wk_buf) + bytes(bigram_offsets_b) + bytes(bigram_next_b) + bytes(bigram_log10_b)
        + bytes(tri_trailer)
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    return {
        'raw_bytes': len(blob),
        'entries': n_entries,
        'words': n_words,
        'bigrams': n_bigrams,
        'trigrams': total_tri,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(CACHE / "ime_dict_v3_candidate.bin"))
    ap.add_argument("--max-bigrams", type=int, default=800_000)
    ap.add_argument("--max-trigram-contexts", type=int, default=140_000)
    ap.add_argument("--per-prev-bi", type=int, default=56)
    ap.add_argument("--per-ctx-tri", type=int, default=8)
    args = ap.parse_args()
    t0 = time.time()

    st = pickle.loads((CACHE / "lccc_stats_v2.pkl").read_bytes())
    lm = pickle.loads((CACHE / "lccc_bi_tri_clean.pkl").read_bytes())
    surf: dict[str, int] = st["surf"]
    tok_uni: dict[str, int] = st["tok_uni"]
    total_tokens = max(1, lm.get("total_tokens") or st["total_tokens"])
    bi_counts: dict[tuple[str, str], int] = lm["bi"]
    tri_counts: dict[tuple[str, str], int] = lm["tri"]

    frost_char_rows = load_frost_table(FROST_DIR / "8105.dict.yaml")
    frost_word_rows = load_frost_table(FROST_DIR / "base.dict.yaml")
    sum_char_f = sum(f for _, _, f in frost_char_rows) or 1.0
    sum_word_f = sum(f for _, _, f in frost_word_rows) or 1.0

    # Merge duplicate pinyin rows per word keeping max frost weight; also track word_max.
    frost_by_wp: dict[tuple[str, str], float] = {}
    frost_word_max: dict[str, float] = {}
    for w, py, f in frost_word_rows:
        if f > frost_by_wp.get((w, py), 0.0):
            frost_by_wp[(w, py)] = f
        if f > frost_word_max.get(w, 0.0):
            frost_word_max[w] = f

    def blend_word_ll(w: str) -> float | None:
        fw = frost_word_max.get(w, 0.0)
        tc = tok_uni.get(w, 0)
        sc = surf.get(w, 0)
        p_frost = fw / sum_word_f if fw > 0 else 0.0
        p_lccc = ((tc + sc * 0.2 + 0.5) / (total_tokens * 1.35)) if (tc > 0 or sc > 5) else 0.0
        if p_frost == 0.0 and p_lccc == 0.0:
            return None
        p = 0.60 * p_frost + 0.40 * p_lccc
        return math.log10(max(p, 1e-12))

    def ll_to_score(ll: float, lo: float, hi: float) -> int:
        return int(round(max(lo, min(hi, (ll + LOG10_OFFSET) * 10000.0))))

    # Load pool extras & tags.
    pool = json.loads((CACHE / "lexicon_pool.json").read_text(encoding="utf-8"))
    pool_items = pool["items"]
    tag_of = {it["word"]: it["tag"] for it in pool_items}

    selected_map: dict[tuple[str, str], int] = {}  # (word, py) -> score

    total_single_tok = max(1, sum(v for k, v in tok_uni.items() if len(k) == 1))
    # 1. Single characters from 白霜 8105 (clean char frequencies, includes polyphonic rows).
    import sys as _s
    _deps = str(CACHE / "pydeps")
    if _deps not in _s.path:
        _s.path.insert(0, _deps)
    from pypinyin import pinyin as _py_p, Style as _St
    char_py_list: dict[str, set[str]] = defaultdict(set)
    for w, py, f in frost_char_rows:
        if len(w) == 1 and " " not in py:
            char_py_list[w].add(py)
    char_primary: dict[str, str] = {}
    for w in char_py_list:
        r = _py_p(w, style=_St.NORMAL)
        if r and r[0]:
            char_primary[w] = r[0][0].lower().replace("ü", "v").replace("u:", "v")

    for w, py, f in frost_char_rows:
        if len(w) != 1 or " " in py:
            continue
        p_frost_c = f / sum_char_f
        tc = tok_uni.get(w, 0)
        p_lccc_c = (tc / total_single_tok) if tc > 0 else 0.0
        p = 0.85 * p_frost_c + 0.15 * p_lccc_c
        if char_primary.get(w) and py != char_primary[w]:
            p *= 0.16  # Non-primary reading discount (白霜 rows repeat total char weight).
        ll = math.log10(max(p, 1e-9))
        sc = ll_to_score(ll, 35_000, 114_000)
        if sc > selected_map.get((w, py), 0):
            selected_map[(w, py)] = sc

    # 2. Idioms: 3-tier filter & priors (Tier A common, Tier B secondary, Tier C dropped).
    idiom_a = idiom_b = idiom_drop = 0
    for it in pool_items:
        if it["tag"] != "idiom":
            continue
        w = it["word"]
        py = it["py"]
        fw = frost_word_max.get(w, 0.0)
        s = surf.get(w, 0)
        if fw >= 80 or s >= 60:
            # Tier A: smooth bounded curve in main-word band ~78.5k-87k, no flat ties.
            evid = math.log10(1.0 + fw + s)
            freq = int(round(82_000 + 4_200 * math.tanh((evid - 2.4) / 1.4)))
            idiom_a += 1
        elif fw >= 20 or s >= 15:
            # Tier B: one band lower (~70k-77k) so common idioms lead in shared jianpin buckets.
            evid = math.log10(1.0 + fw + s)
            freq = int(round(73_500 + 3_200 * math.tanh((evid - 1.9) / 1.4)))
            idiom_b += 1
        else:
            idiom_drop += 1
            continue
        key = (w, py)
        selected_map[key] = max(selected_map.get(key, 0), freq)

    # 3. Poetry lines & folk sayings from pool (already context-annotated pinyin).
    poetry_kept = say_kept = 0
    for it in pool_items:
        tag = it["tag"]
        if tag == "idiom":
            continue
        w, py = it["word"], it["py"]
        fw = frost_word_max.get(w, 0.0)
        s = surf.get(w, 0)
        if tag == "poetry":
            evid = math.log10(1.0 + s + fw)
            if s >= 15:
                freq = int(round(79_500 + 2_800 * math.tanh((evid - 2.2) / 1.4)))
            elif s >= 3:
                freq = int(round(67_500 + 4_000 * math.tanh((s - 6.0) / 6.0)))
            else:
                # Unattested/rare lines stay full-pinyin searchable below jianpin floors (62k).
                freq = int(round(50_500 + 3_000 * math.tanh(s / 3.0)))
            selected_map[(w, py)] = max(selected_map.get((w, py), 0), freq)
            poetry_kept += 1
        else:  # sayings: keep attested ones only
            if fw < 40 and s < 30:
                continue
            ll = blend_word_ll(w)
            freq = ll_to_score(ll if ll is not None else -5.0, 62_000, 80_000)
            selected_map[(w, py)] = max(selected_map.get((w, py), 0), freq)
            say_kept += 1

    # 4. General clean phrases from 白霜 base (already pruned non-words & cold freq==1 entries).
    quotas = {2: 95_000, 3: 38_000, 4: 16_000, 5: 5_000, 6: 2_500}
    by_n: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
    for (w, py), fw in frost_by_wp.items():
        syls = py.split(" ")
        n = len(syls)
        if n not in quotas or len(w) != n:
            continue
        if w in tag_of:
            continue  # pool idioms/poems already handled with curated priors
        ll = blend_word_ll(w)
        if ll is None:
            ll = math.log10((fw + 1.0) / sum_word_f)
        freq = ll_to_score(ll, 45_000, 114_000)
        if n >= 4:
            freq = min(freq, 69_500)  # keep general 4+ phrases below Tier-B idioms on jianpin
        by_n[n].append((freq, w, py))

    # 4b. Modern colloquial words attested in LCCC native tokenization but absent from 白霜 base
    # (e.g. internet/spoken words like 高富帅/好好看) — small set, high spoken evidence.
    sys.path.insert(0, str(CACHE / "pydeps"))
    from pypinyin import lazy_pinyin, Style  # noqa: E402

    extra_pairs = sorted(
        (
            (tc, w) for w, tc in tok_uni.items()
            if tc >= 1000 and len(w) in (2, 3, 4) and w not in frost_word_max and w not in tag_of
            and re.fullmatch(r"[\u4e00-\u9fff]+", w)
        ),
        reverse=True,
    )[:5000]
    selected_w_set = {w for (w, _) in selected_map}
    lccc_extra_n = 0
    for _, w in extra_pairs:
        if w in selected_w_set:
            continue
        selected_w_set.add(w)
        syls = [s.replace("ü", "v") for s in lazy_pinyin(w, style=Style.NORMAL, errors="ignore")]
        if len(syls) != len(w) or not all(s in bd.VALID_SYLLABLES for s in syls):
            continue
        py = " ".join(syls)
        ll = blend_word_ll(w)
        if ll is None:
            continue
        freq = ll_to_score(ll, 50_000, 100_000)
        if len(w) >= 4:
            freq = min(freq, 69_500)
        selected_map[(w, py)] = max(selected_map.get((w, py), 0), freq)
        lccc_extra_n += 1
    if lccc_extra_n:
        print(f"LCCC-only colloquial supplements: {lccc_extra_n}", flush=True)

    for n, quota in quotas.items():
        lst = sorted(by_n[n], key=lambda x: (-x[0], len(x[1]), x[1], x[2]))
        wp_seen = 0
        seen_w: dict[str, int] = defaultdict(int)
        for (freq, w, py) in lst:
            key = (w, py)
            if key in selected_map:
                continue
            if seen_w[w] >= 2:
                continue
            seen_w[w] += 1
            selected_map[key] = freq
            wp_seen += 1
            if wp_seen >= quota:
                break

    selected = [(w, py, sc) for (w, py), sc in selected_map.items()]
    selected.sort(key=lambda x: (-x[2], len(x[0]), x[0], x[1]))

    stats = write_rdic_v2(
        args.out, selected, tok_uni, total_tokens, bi_counts, tri_counts,
        per_prev_bi=args.per_prev_bi, max_bigrams=args.max_bigrams,
        max_trigram_contexts=args.max_trigram_contexts, per_ctx_tri=args.per_ctx_tri,
    )
    import zlib
    comp = len(zlib.compress(Path(args.out).read_bytes(), 9))
    clens = defaultdict(int)
    for w, _, _ in selected:
        clens[len(w)] += 1
    print(
        f"Built in {time.time()-t0:.1f}s: idioms A={idiom_a} B={idiom_b} dropped={idiom_drop}, poetry={poetry_kept}, sayings={say_kept}\n"
        f"entries={stats['entries']:,} by_char_len={dict(sorted(clens.items()))} words={stats['words']:,} bi={stats['bigrams']:,} tri={stats['trigrams']:,}\n"
        f"raw={stats['raw_bytes']/1e6:.2f}MB zlib9={comp/1e6:.2f}MB -> {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
