#!/usr/bin/env python3
"""Build a compact flat binary dictionary (RDIC v2) with offline statistical Bigram LM.

Format RDIC v2 (little-endian):
  Header (52 bytes, <4s12I):
    magic="RDIC", version=2, num_entries, str_pool_len, key_pool_len,
    n_t9_k, n_t9_p, n_jp_k, n_jp_p, n_py_k, n_py_p, n_word_keys, n_bigrams
  Body:
    str_pool, key_pool, flat_entries,
    t9_keys, t9_postings, jp_keys, jp_postings, py_keys, py_postings,
    word_keys (num_word_keys * <III),
    bigram_offsets ((num_word_keys + 1) * <I),
    bigram_next (n_bigrams * <I, sorted ascending per prev_word_id),
    bigram_log10_q (n_bigrams * <h, quantized log10 P(w2|w1) * 1000)

Usage:
    python tools/build_binary_dict.py tools/rime_ice_cache/8105.dict.yaml tools/rime_ice_cache/base.dict.yaml --merge-tsv rust-core/data/pinyin_dict.tsv --arpa tools/lm_cache/lm_sc.arpa -o android/app/src/main/assets/dict/ime_dict.bin
"""

from __future__ import annotations

import argparse
import glob
import heapq
import math
import re
import struct
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

MAGIC = b"RDIC"
VERSION = 2

# Must stay in exact sync with rust-core/src/t9.rs SYLLABLE_TABLE.
VALID_SYLLABLES = {
    "a", "ai", "an", "ang", "ao", "e", "ei", "en", "eng", "er", "o", "ou",
    "ba", "bai", "ban", "bang", "bao", "bei", "ben", "beng", "bi", "bian", "biao", "bie", "bin", "bing", "bo", "bu",
    "pa", "pai", "pan", "pang", "pao", "pei", "pen", "peng", "pi", "pian", "piao", "pie", "pin", "ping", "po", "pou", "pu",
    "ma", "mai", "man", "mang", "mao", "me", "mei", "men", "meng", "mi", "mian", "miao", "mie", "min", "ming", "miu", "mo", "mou", "mu",
    "fa", "fan", "fang", "fei", "fen", "feng", "fo", "fou", "fu",
    "da", "dai", "dan", "dang", "dao", "de", "dei", "den", "deng", "di", "dia", "dian", "diao", "die", "ding", "diu", "dong", "dou", "du", "duan", "dui", "dun", "duo",
    "ta", "tai", "tan", "tang", "tao", "te", "teng", "ti", "tian", "tiao", "tie", "ting", "tong", "tou", "tu", "tuan", "tui", "tun", "tuo",
    "na", "nai", "nan", "nang", "nao", "ne", "nei", "nen", "neng", "ni", "nian", "niang", "niao", "nie", "nin", "ning", "niu", "nong", "nou", "nu", "nuan", "nun", "nuo", "nv", "nve",
    "la", "lai", "lan", "lang", "lao", "le", "lei", "leng", "li", "lia", "lian", "liang", "liao", "lie", "lin", "ling", "liu", "lo", "long", "lou", "lu", "luan", "lun", "luo", "lv", "lve",
    "ga", "gai", "gan", "gang", "gao", "ge", "gei", "gen", "geng", "gong", "gou", "gu", "gua", "guai", "guan", "guang", "gui", "gun", "guo",
    "ka", "kai", "kan", "kang", "kao", "ke", "kei", "ken", "keng", "kong", "kou", "ku", "kua", "kuai", "kuan", "kuang", "kui", "kun", "kuo",
    "ha", "hai", "han", "hang", "hao", "he", "hei", "hen", "heng", "hong", "hou", "hu", "hua", "huai", "huan", "huang", "hui", "hun", "huo",
    "ji", "jia", "jian", "jiang", "jiao", "jie", "jin", "jing", "jiong", "jiu", "ju", "juan", "jue", "jun",
    "qi", "qia", "qian", "qiang", "qiao", "qie", "qin", "qing", "qiong", "qiu", "qu", "quan", "que", "qun",
    "xi", "xia", "xian", "xiang", "xiao", "xie", "xin", "xing", "xiong", "xiu", "xu", "xuan", "xue", "xun",
    "zha", "zhai", "zhan", "zhang", "zhao", "zhe", "zhei", "zhen", "zheng", "zhi", "zhong", "zhou", "zhu", "zhua", "zhuai", "zhuan", "zhuang", "zhui", "zhun", "zhuo",
    "cha", "chai", "chan", "chang", "chao", "che", "chen", "cheng", "chi", "chong", "chou", "chu", "chua", "chuai", "chuan", "chuang", "chui", "chun", "chuo",
    "sha", "shai", "shan", "shang", "shao", "she", "shei", "shen", "sheng", "shi", "shou", "shu", "shua", "shuai", "shuan", "shuang", "shui", "shun", "shuo",
    "ran", "rang", "rao", "re", "ren", "reng", "ri", "rong", "rou", "ru", "rua", "ruan", "rui", "run", "ruo",
    "za", "zai", "zan", "zang", "zao", "ze", "zei", "zen", "zeng", "zi", "zong", "zou", "zu", "zuan", "zui", "zun", "zuo",
    "ca", "cai", "can", "cang", "cao", "ce", "cen", "ceng", "ci", "cong", "cou", "cu", "cuan", "cui", "cun", "cuo",
    "sa", "sai", "san", "sang", "sao", "se", "sen", "seng", "si", "song", "sou", "su", "suan", "sui", "sun", "suo",
    "ya", "yan", "yang", "yao", "ye", "yi", "yin", "ying", "yo", "yong", "you", "yu", "yuan", "yue", "yun",
    "wa", "wai", "wan", "wang", "wei", "wen", "weng", "wo", "wu",
}

T9_MAP = {
    "a": "2", "b": "2", "c": "2",
    "d": "3", "e": "3", "f": "3",
    "g": "4", "h": "4", "i": "4",
    "j": "5", "k": "5", "l": "5",
    "m": "6", "n": "6", "o": "6",
    "p": "7", "q": "7", "r": "7", "s": "7",
    "t": "8", "u": "8", "v": "8",
    "w": "9", "x": "9", "y": "9", "z": "9",
}


def normalize_pinyin(raw: str) -> List[str]:
    text = raw.strip().lower().replace("ü", "v").replace("u:", "v")
    if not text:
        return []
    tokens: List[str] = []
    for part in re.split(r"[\s']+", text):
        cleaned = re.sub(r"[1-5]$", "", part)
        cleaned = re.sub(r"[^a-z]", "", cleaned)
        if cleaned not in VALID_SYLLABLES:
            return []
        tokens.append(cleaned)
    return tokens


def syllables_to_t9(syls: List[str]) -> Tuple[str, str]:
    t9_parts: List[str] = []
    jp_parts: List[str] = []
    for s in syls:
        d = "".join(T9_MAP[c] for c in s)
        t9_parts.append(d)
        jp_parts.append(d[0])
    return "".join(t9_parts), "".join(jp_parts)


def parse_arpa_unigrams(arpa_path: Path) -> Dict[str, float]:
    arpa_uni: Dict[str, float] = {}
    in_uni = False
    with arpa_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if not in_uni:
                if line.startswith("\\1-grams:"):
                    in_uni = True
                continue
            if line.startswith("\\2-grams:") or line.startswith("\\end\\"):
                break
            s = line.rstrip("\r\n")
            if not s:
                continue
            parts = s.split("\t")
            if len(parts) < 2:
                continue
            w = parts[1]
            if w in ("<unk>", "<s>", "</s>"):
                continue
            try:
                arpa_uni[w] = float(parts[0])
            except ValueError:
                continue
    return arpa_uni


# Curated everyday spoken Chinese phrases that must survive pruning and stay at natural spoken priority.
COLLOQUIAL_SUPPLEMENT: List[Tuple[str, str, int]] = [
    ("真的假的", "zhen de jia de", 65_000),
    ("行吧", "xing ba", 55_000),
    ("没毛病", "mei mao bing", 45_000),
    ("别闹", "bie nao", 35_000),
    ("点外卖", "dian wai mai", 40_000),
    ("没电了", "mei dian le", 42_000),
    ("卡了", "ka le", 35_000),
    ("崩了", "beng le", 32_000),
    ("烦死了", "fan si le", 48_000),
    ("累死了", "lei si le", 50_000),
    ("饿死了", "e si le", 48_000),
    ("困死了", "kun si le", 42_000),
    ("笑死了", "xiao si le", 52_000),
    ("气死了", "qi si le", 46_000),
    ("吓死了", "xia si le", 44_000),
    ("热死了", "re si le", 42_000),
    ("冷死了", "leng si le", 42_000),
    ("在干嘛", "zai gan ma", 65_000),
    ("干嘛", "gan ma", 140_000),
    ("干啥", "gan sha", 55_000),
    ("等会", "deng hui", 95_000),
    ("等一下", "deng yi xia", 110_000),
    ("一会儿", "yi hui er", 90_000),
    ("好的", "hao de", 260_000),
    ("好吧", "hao ba", 190_000),
    ("算了", "suan le", 160_000),
    ("没事", "mei shi", 320_000),
    ("没关系", "mei guan xi", 150_000),
    ("没问题", "mei wen ti", 180_000),
    ("不好意思", "bu hao yi si", 210_000),
    ("对不起", "dui bu qi", 180_000),
    ("太好了", "tai hao le", 130_000),
    ("太棒了", "tai bang le", 80_000),
    ("太难了", "tai nan le", 95_000),
    ("还可以", "hai ke yi", 95_000),
    ("挺好的", "ting hao de", 88_000),
    ("可以的", "ke yi de", 85_000),
    ("一般般", "yi ban ban", 48_000),
    ("差不多", "cha bu duo", 150_000),
    ("慢点", "man dian", 55_000),
    ("快点", "kuai dian", 95_000),
    ("拉倒", "la dao", 45_000),
    ("早安", "zao an", 75_000),
    ("晚安", "wan an", 90_000),
    ("拜拜", "bai bai", 80_000),
    ("无语", "wu yu", 95_000),
    ("离谱", "li pu", 65_000),
    ("搞笑", "gao xiao", 80_000),
    ("发消息", "fa xiao xi", 60_000),
    ("外卖", "wai mai", 120_000),
    ("下班", "xia ban", 180_000),
    ("上班", "shang ban", 360_000),
    ("加班", "jia ban", 160_000),
    ("怎么回事", "zen me hui shi", 140_000),
    ("好久不见", "hao jiu bu jian", 110_000),
]


def parse_arpa_bigrams(
    arpa_path: Path,
    word_to_id: Dict[str, int],
    arpa_uni: Dict[str, float],
    modern_uni: Dict[str, float],
    per_prev_cap: int = 32,
    max_bigrams: int = 200000,
    anchor_arpa_path: Optional[Path] = None,
) -> List[Tuple[int, int, int]]:
    per_prev_heaps: Dict[int, List[Tuple[float, int]]] = defaultdict(list)
    seen_pairs: Set[Tuple[int, int]] = set()
    id_to_uni: List[float] = [-7.0] * len(word_to_id)
    id_to_adj: List[float] = [0.0] * len(word_to_id)
    for w, wid in word_to_id.items():
        a_ll = arpa_uni.get(w, -7.2)
        m_ll = modern_uni.get(w)
        id_to_uni[wid] = m_ll if m_ll is not None else a_ll
        if m_ll is not None and w in arpa_uni:
            id_to_adj[wid] = max(-0.5, min(0.5, 0.25 * (m_ll - a_ll)))

    def ingest_arpa(path: Path, penalty: float, cap_per_prev: int, is_anchor: bool) -> None:
        in_bi = False
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                if not in_bi:
                    if line.startswith("\\2-grams:"):
                        in_bi = True
                    continue
                if line.startswith("\\3-grams:") or line.startswith("\\end\\"):
                    break
                s = line.rstrip("\r\n")
                if not s:
                    continue
                parts = s.split("\t")
                if len(parts) < 2:
                    continue
                pair = parts[1].split(" ")
                if len(pair) != 2:
                    continue
                w1, w2 = pair[0], pair[1]
                # Suppress degenerate self-repeats (e.g. 我->我, 可以->可以, 别->别) in spoken chats.
                if w1 == w2:
                    continue
                id1 = word_to_id.get(w1)
                if id1 is None:
                    continue
                id2 = word_to_id.get(w2)
                if id2 is None:
                    continue
                if is_anchor and (id1, id2) in seen_pairs:
                    continue
                try:
                    ll = float(parts[0])
                except ValueError:
                    continue
                if ll > 0.0:
                    ll = 0.0
                eff_ll = ll + id_to_adj[id2] + penalty
                if eff_ll > 0.0:
                    eff_ll = 0.0
                heap = per_prev_heaps[id1]
                if len(heap) < cap_per_prev:
                    heapq.heappush(heap, (eff_ll, id2))
                    if not is_anchor:
                        seen_pairs.add((id1, id2))
                elif eff_ll > heap[0][0]:
                    heapq.heapreplace(heap, (eff_ll, id2))
                    if not is_anchor:
                        seen_pairs.add((id1, id2))

    # Primary: modern spoken dialogue ARPA (LCCC-large, exact RDIC vocab alignment)
    ingest_arpa(arpa_path, penalty=0.0, cap_per_prev=per_prev_cap, is_anchor=False)
    # Optional secondary anchor: general Chinese ARPA to fill filtered/formal words (e.g. 微信)
    # with a gentle domain penalty so everyday spoken pairs always lead.
    if anchor_arpa_path is not None and anchor_arpa_path.is_file():
        ingest_arpa(anchor_arpa_path, penalty=-0.35, cap_per_prev=per_prev_cap, is_anchor=True)

    # Rank globally by modern-adjusted joint log10 probability P(w1) * P(w2|w1)
    # so common daily dialogue pairs win over obscure SEO/news transitions.
    all_pairs: List[Tuple[float, int, int, int]] = []
    for id1, heap in per_prev_heaps.items():
        w1_ll = id_to_uni[id1]
        for eff_ll, id2 in heap:
            joint_ll = w1_ll + eff_ll
            q_val = max(-12000, min(0, int(round(eff_ll * 1000.0))))
            all_pairs.append((joint_ll, id1, id2, q_val))

    if len(all_pairs) > max_bigrams:
        top_pairs = heapq.nlargest(max_bigrams, all_pairs, key=lambda x: x[0])
    else:
        top_pairs = all_pairs

    return [(id1, id2, q_val) for _, id1, id2, q_val in top_pairs]


def parse_rime_yaml(
    path: Path,
    raw_entries: Dict[Tuple[str, str], int],
    char_words: Set[str],
    is_char_table: bool,
) -> int:
    in_body = False
    added = 0
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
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
            if not word or len(word) > 6:
                continue
            syls = normalize_pinyin(cols[1])
            if not syls:
                continue
            py = " ".join(syls)
            raw_freq = 50
            if len(cols) >= 3:
                try:
                    raw_freq = max(1, int(float(cols[2].strip())))
                except ValueError:
                    raw_freq = 50
            key = (word, py)
            if is_char_table and len(word) == 1 and len(syls) == 1:
                char_words.add(word)
            if raw_freq > raw_entries.get(key, 0):
                raw_entries[key] = raw_freq
                added += 1
    return added


def parse_tsv_fallback(
    path: Path,
    raw_entries: Dict[Tuple[str, str], int],
    curated_keys: Set[Tuple[str, str]],
) -> int:
    added = 0
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split("\t")
            if len(cols) < 2:
                continue
            word = cols[0].strip()
            syls = normalize_pinyin(cols[1])
            if not word or not syls:
                continue
            py = " ".join(syls)
            freq = 100
            if len(cols) >= 3:
                try:
                    freq = max(1, int(float(cols[2].strip())))
                except ValueError:
                    freq = 100
            key = (word, py)
            curated_keys.add(key)
            if key not in raw_entries:
                raw_entries[key] = freq
                added += 1
    return added


def build_binary(
    raw_entries: Dict[Tuple[str, str], int],
    char_words: Set[str],
    curated_keys: Set[Tuple[str, str]],
    arpa_uni: Dict[str, float],
    arpa_path: Optional[Path],
    anchor_arpa_path: Optional[Path],
    max_entries: int,
    max_bigrams: int,
    out_path: Path,
) -> None:
    word_max_raw: Dict[str, int] = defaultdict(int)
    total_single_raw = 0.0
    for (word, py), raw_f in raw_entries.items():
        if raw_f > word_max_raw[word]:
            word_max_raw[word] = raw_f
        if len(word) == 1 and " " not in py:
            total_single_raw += raw_f
    total_single_raw = max(1.0, total_single_raw)

    single_chars: List[Tuple[str, str, int]] = []
    phrases: List[Tuple[str, str, int]] = []

    for (word, py), raw_f in raw_entries.items():
        if len(py) > 65535 or len(word.encode("utf-8")) > 65535:
            continue
        is_single = (len(word) == 1 and " " not in py)
        if not is_single:
            # Denoise 9-key vocabulary: keep everyday 2-3 char phrases, and keep 4-char
            # phrases when attested in ARPA unigrams, reasonable modern rime-ice weight, or curated.
            if len(word) >= 5 and (word, py) not in curated_keys:
                continue
            if len(word) == 4:
                in_arpa = word in arpa_uni and arpa_uni[word] >= -7.0
                if not in_arpa and raw_f < 8000 and (word, py) not in curated_keys:
                    continue

        word_raw = max(raw_f, 1)
        max_raw = max(word_max_raw.get(word, word_raw), word_raw)
        poly_adj = math.log10(word_raw / max_raw)
        if is_single:
            r8105_ll = math.log10(word_raw / total_single_raw)
            if word in arpa_uni:
                ll = 0.78 * r8105_ll + 0.22 * (arpa_uni[word] + poly_adj)
            else:
                ll = r8105_ll - 0.15
        else:
            clamped_raw = min(word_raw, 1_500_000)
            rime_phrase_ll = math.log10(max(clamped_raw, 1) / 3.0e9)
            if word in arpa_uni:
                if word_raw <= 10 and (word, py) not in curated_keys:
                    base_ll = min(arpa_uni[word], -6.5)
                elif (word, py) in curated_keys:
                    base_ll = max(rime_phrase_ll, 0.78 * rime_phrase_ll + 0.22 * arpa_uni[word])
                else:
                    # Modern rime-ice frequency dominates so 2012 news ARPA cannot invert
                    # everyday pairs like 上班>上报, 没事>美食, 等会>峰会.
                    base_ll = 0.78 * rime_phrase_ll + 0.22 * arpa_uni[word]
            elif (word, py) in curated_keys:
                base_ll = max(-5.3, min(-3.6, rime_phrase_ll))
            else:
                # Do not heavily penalize modern spoken words absent from the 2012 ARPA.
                base_ll = rime_phrase_ll - 0.08
            ll = base_ll + poly_adj
        score_u32 = max(100, min(120000, int(round((ll + 12.0) * 10000.0))))

        if is_single:
            single_chars.append((word, py, score_u32))
        else:
            phrases.append((word, py, score_u32))

    single_chars.sort(key=lambda x: (-x[2], x[1], x[0]))
    phrases.sort(key=lambda x: (-x[2], len(x[0]), x[1], x[0]))
    remaining_budget = max(0, max_entries - len(single_chars))
    kept = single_chars + phrases[:remaining_budget]
    # Canonical sort: highest log10 score first so postings lists are pre-sorted.
    kept.sort(key=lambda x: (-x[2], len(x[0]), x[0], x[1]))

    str_pool = bytearray()
    str_intern: Dict[str, Tuple[int, int]] = {}

    def intern_str(s: str) -> Tuple[int, int]:
        hit = str_intern.get(s)
        if hit is not None:
            return hit
        b = s.encode("utf-8")
        off = len(str_pool)
        str_pool.extend(b)
        pair = (off, len(b))
        str_intern[s] = pair
        return pair

    key_pool = bytearray()
    key_intern: Dict[bytes, Tuple[int, int]] = {}

    def intern_key(kb: bytes) -> Tuple[int, int]:
        hit = key_intern.get(kb)
        if hit is not None:
            return hit
        off = len(key_pool)
        key_pool.extend(kb)
        pair = (off, len(kb))
        key_intern[kb] = pair
        return pair

    flat_entries = bytearray()
    t9_buckets: Dict[bytes, List[int]] = defaultdict(list)
    jp_buckets: Dict[bytes, List[int]] = defaultdict(list)
    py_buckets: Dict[bytes, List[int]] = defaultdict(list)
    word_max_freq: Dict[str, int] = {}

    for idx, (word, py, freq) in enumerate(kept):
        woff, wlen = intern_str(word)
        poff, plen = intern_str(py)
        flat_entries.extend(struct.pack("<IIHHI", woff, poff, wlen, plen, min(freq, 0xFFFFFFFF)))

        syls = py.split(" ")
        t9_str, jp_str = syllables_to_t9(syls)
        t9_buckets[t9_str.encode("ascii")].append(idx)
        if len(syls) >= 2 and jp_str:
            jp_buckets[jp_str.encode("ascii")].append(idx)
        py_buckets[py.encode("ascii")].append(idx)

        prev_f = word_max_freq.get(word, 0)
        if freq > prev_f:
            word_max_freq[word] = freq

    def pack_index(buckets: Dict[bytes, List[int]]) -> Tuple[bytes, bytes, int, int]:
        keys_buf = bytearray()
        posts_buf = bytearray()
        post_count = 0
        sorted_keys = sorted(buckets.keys())
        for kb in sorted_keys:
            ids = buckets[kb]
            koff, klen = intern_key(kb)
            keys_buf.extend(struct.pack("<IIII", koff, klen, post_count, len(ids)))
            for eid in ids:
                posts_buf.extend(struct.pack("<I", eid))
            post_count += len(ids)
        return bytes(keys_buf), bytes(posts_buf), len(sorted_keys), post_count

    t9_keys_b, t9_posts_b, n_t9_k, n_t9_p = pack_index(t9_buckets)
    jp_keys_b, jp_posts_b, n_jp_k, n_jp_p = pack_index(jp_buckets)
    py_keys_b, py_posts_b, n_py_k, n_py_p = pack_index(py_buckets)

    word_keys_buf = bytearray()
    sorted_words = sorted(word_max_freq.keys(), key=lambda w: w.encode("utf-8"))
    word_to_id: Dict[str, int] = {}
    for wid, w in enumerate(sorted_words):
        word_to_id[w] = wid
        woff, wlen = intern_str(w)
        mf = word_max_freq[w]
        word_keys_buf.extend(struct.pack("<III", woff, wlen, min(mf, 0xFFFFFFFF)))

    n_words = len(sorted_words)
    bigram_offsets_b = bytearray()
    bigram_next_b = bytearray()
    bigram_log10_b = bytearray()
    n_bigrams = 0

    if arpa_path is not None and arpa_path.is_file():
        print(f"Streaming 2-grams from {arpa_path.name} ...")
        modern_uni = {
            w: (mf / 10000.0) - 12.0 for w, mf in word_max_freq.items()
        }
        raw_pairs = parse_arpa_bigrams(
            arpa_path,
            word_to_id,
            arpa_uni,
            modern_uni,
            per_prev_cap=128,
            max_bigrams=max_bigrams,
            anchor_arpa_path=anchor_arpa_path,
        )
        grouped: List[List[Tuple[int, int]]] = [[] for _ in range(n_words)]
        for id1, id2, q_val in raw_pairs:
            grouped[id1].append((id2, q_val))

        cursor = 0
        for id1 in range(n_words):
            bigram_offsets_b.extend(struct.pack("<I", cursor))
            adj = grouped[id1]
            if adj:
                adj.sort(key=lambda pair: pair[0])
                for id2, q_val in adj:
                    bigram_next_b.extend(struct.pack("<I", id2))
                    bigram_log10_b.extend(struct.pack("<h", q_val))
                cursor += len(adj)
        bigram_offsets_b.extend(struct.pack("<I", cursor))
        n_bigrams = cursor
    else:
        for _ in range(n_words + 1):
            bigram_offsets_b.extend(struct.pack("<I", 0))

    header = struct.pack(
        "<4s12I",
        MAGIC,
        VERSION,
        len(kept),
        len(str_pool),
        len(key_pool),
        n_t9_k,
        n_t9_p,
        n_jp_k,
        n_jp_p,
        n_py_k,
        n_py_p,
        n_words,
        n_bigrams,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(header)
        fh.write(str_pool)
        fh.write(key_pool)
        fh.write(flat_entries)
        fh.write(t9_keys_b)
        fh.write(t9_posts_b)
        fh.write(jp_keys_b)
        fh.write(jp_posts_b)
        fh.write(py_keys_b)
        fh.write(py_posts_b)
        fh.write(word_keys_buf)
        fh.write(bigram_offsets_b)
        fh.write(bigram_next_b)
        fh.write(bigram_log10_b)

    total_bytes = out_path.stat().st_size
    print(
        f"Built RDIC v2 {out_path} ({total_bytes:,} bytes): "
        f"{len(kept):,} entries ({len(single_chars):,} chars + {len(kept) - len(single_chars):,} phrases), "
        f"{n_t9_k:,} T9 keys, {n_jp_k:,} jp keys, {n_py_k:,} py keys, "
        f"{n_words:,} unique words, {n_bigrams:,} bigrams"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build compact binary RDIC v2 dictionary + Bigram LM")
    parser.add_argument("inputs", nargs="+", help="Input Rime .dict.yaml files or globs")
    parser.add_argument("--merge-tsv", type=Path, default=None, help="Fallback TSV to merge")
    parser.add_argument("--arpa", type=Path, default=None, help="Primary ARPA LM (modern spoken LCCC)")
    parser.add_argument("--arpa-anchor", type=Path, default=None, help="Optional general-domain anchor ARPA to cover formal/filtered terms")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .bin path")
    parser.add_argument("--max-entries", type=int, default=95000, help="Max total entries")
    parser.add_argument("--max-bigrams", type=int, default=520000, help="Max statistical bigrams")
    args = parser.parse_args()

    arpa_uni: Dict[str, float] = {}
    if args.arpa and args.arpa.is_file():
        arpa_uni = parse_arpa_unigrams(args.arpa)
        print(f"Loaded {len(arpa_uni):,} primary ARPA 1-grams from {args.arpa.name}")
    if args.arpa_anchor and args.arpa_anchor.is_file():
        anchor_uni = parse_arpa_unigrams(args.arpa_anchor)
        print(f"Loaded {len(anchor_uni):,} anchor ARPA 1-grams from {args.arpa_anchor.name}")
        # Blend unigrams evenly (50% spoken + 50% general anchor) for balanced homophone priors.
        for w, a_ll in anchor_uni.items():
            if w in arpa_uni:
                arpa_uni[w] = 0.50 * arpa_uni[w] + 0.50 * a_ll
            else:
                arpa_uni[w] = a_ll - 0.15

    raw_entries: Dict[Tuple[str, str], int] = {}
    char_words: Set[str] = set()
    curated_keys: Set[Tuple[str, str]] = set()
    files: List[Path] = []
    for pattern in args.inputs:
        matched = sorted(glob.glob(pattern))
        files.extend(Path(p) for p in matched if Path(p).is_file())
    if not files:
        raise SystemExit("No matching input YAML files found.")

    for path in files:
        is_char = "8105" in path.name
        cnt = parse_rime_yaml(path, raw_entries, char_words, is_char_table=is_char)
        print(f"Parsed {path.name}: {cnt:,} entries")

    if args.merge_tsv and args.merge_tsv.exists():
        cnt = parse_tsv_fallback(args.merge_tsv, raw_entries, curated_keys)
        print(f"Merged fallback {args.merge_tsv.name}: {cnt:,} new entries")

    for w, py, floor_f in COLLOQUIAL_SUPPLEMENT:
        key = (w, py)
        curated_keys.add(key)
        if floor_f > raw_entries.get(key, 0):
            raw_entries[key] = floor_f
    print(f"Applied colloquial supplement: {len(COLLOQUIAL_SUPPLEMENT)} phrases")

    build_binary(
        raw_entries=raw_entries,
        char_words=char_words,
        curated_keys=curated_keys,
        arpa_uni=arpa_uni,
        arpa_path=args.arpa,
        anchor_arpa_path=args.arpa_anchor,
        max_entries=args.max_entries,
        max_bigrams=args.max_bigrams,
        out_path=args.output,
    )


if __name__ == "__main__":
    main()
