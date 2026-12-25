#!/usr/bin/env python3
"""Extract idioms, classical poetry lines and short sayings into a deduplicated pool
with context-aware pinyin. Raw sources live in tools/corpus_cache/ (gitignored)."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "tools" / "corpus_cache"
DEPS = CACHE / "pydeps"
if DEPS.is_dir():
    sys.path.insert(0, str(DEPS))

from opencc import OpenCC
from pypinyin import Style, pinyin

TONE_SRC = (
    "āáǎà" + "ēéěè" + "īíǐì" + "ōóǒò" + "ūúǔù" + "ǖǘǚǜü"
)
TONE_DST = (
    "aaaa" + "eeee" + "iiii" + "oooo" + "uuuu" + "vvvvv"
)
TONE_TABLE = str.maketrans(TONE_SRC, TONE_DST)
HAN_ONLY_RE = re.compile(r"[^一-鿿]+")
VALID_SYL_RE = re.compile(r"^[a-z]+$")

# Carefully reviewed overrides for famous lines where generic phrase tables can miss.
LINE_PINYIN_OVERRIDES: dict[str, str] = {
    "一行白鹭上青天": "yi hang bai lu shang qing tian",
    "一行白鹭": "yi hang bai lu",
    "两个黄鹂鸣翠柳": "liang ge huang li ming cui liu",
    "不亦说乎": "bu yi yue hu",
    "不亦君子乎": "bu yi jun zi hu",
    "人不知而不愠": "ren bu zhi er bu yun",
    "学而不思则罔": "xue er bu si ze wang",
    "思而不学则殆": "si er bu xue ze dai",
    "温故而知新": "wen gu er zhi xin",
    "不耻下问": "bu chi xia wen",
    "有朋自远方来": "you peng zi yuan fang lai",
    "四海之内皆兄弟": "si hai zhi nei jie xiong di",
    "己所不欲勿施于人": "ji suo bu yu wu shi yu ren",
    "己所不欲": "ji suo bu yu",
    "勿施于人": "wu shi yu ren",
    "会当凌绝顶": "hui dang ling jue ding",
    "读书破万卷": "du shu po wan juan",
    "下笔如有神": "xia bi ru you shen",
    "朱门酒肉臭": "zhu men jiu rou chou",
    "路有冻死骨": "lu you dong si gu",
    "天生我材必有用": "tian sheng wo cai bi you yong",
    "千金散尽还复来": "qian jin san jin hai fu lai",
    "君不见黄河之水天上来": "jun bu jian huang he zhi shui tian shang lai",
    "抽刀断水水更流": "chou dao duan shui shui geng liu",
    "举杯消愁愁更愁": "ju bei xiao chou chou geng chou",
    "人生得意须尽欢": "ren sheng de yi xu jin huan",
    "莫使金樽空对月": "mo shi jin zun kong dui yue",
    "古来圣贤皆寂寞": "gu lai sheng xian jie ji mo",
    "惟有饮者留其名": "wei you yin zhe liu qi ming",
}


def norm_tone_py(raw: str) -> str:
    text = raw.lower().replace("u:", "v").replace("ü", "v").translate(TONE_TABLE)
    parts: list[str] = []
    for tok in re.split(r"[\s'·.,/]+", text):
        t = re.sub(r"[^a-z]", "", tok)
        if t and VALID_SYL_RE.match(t):
            parts.append(t)
    return " ".join(parts)


def pinyin_for_phrase(text: str) -> str:
    if text in LINE_PINYIN_OVERRIDES:
        return LINE_PINYIN_OVERRIDES[text]
    res = pinyin(text, style=Style.NORMAL, errors="ignore")
    syls: list[str] = []
    for item in res:
        if not item:
            continue
        s = item[0].lower().replace("ü", "v").replace("u:", "v")
        s = re.sub(r"[^a-z]", "", s)
        if s:
            syls.append(s)
    return " ".join(syls)


def walk_paragraph_lists(obj, out: list[str]) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            walk_paragraph_lists(v, out)
    elif isinstance(obj, list):
        if obj and all(isinstance(x, str) for x in obj):
            out.extend(obj)
        else:
            for v in obj:
                walk_paragraph_lists(v, out)


def load_poem_clauses(cc: OpenCC) -> set[str]:
    names = [
        "tang300.json", "qianjia.json", "songci300.json",
        "shijing.json", "lunyu.json", "zengguang.json", "youxue.json",
    ]
    paras: list[str] = []
    for name in names:
        data = json.loads((CACHE / "poetry" / name).read_text(encoding="utf-8"))
        walk_paragraph_lists(data, paras)
    joined = cc.convert("\n".join(paras))
    out: set[str] = set()
    for line in joined.splitlines():
        for seg in HAN_ONLY_RE.split(line):
            if 4 <= len(seg) <= 8:
                out.add(seg)
    return out


def main() -> None:
    t0 = __import__("time").time()
    cc = OpenCC("t2s")
    items: dict[str, dict] = {}

    # 1. 30,895 idioms with authoritative pinyin and abbreviation.
    idioms = json.loads((CACHE / "idiom_xinhua.json").read_text(encoding="utf-8"))
    idiom_count = 0
    for e in idioms:
        w = (e.get("word") or "").strip()
        if not (4 <= len(w) <= 7) or not all("一" <= ch <= "鿿" for ch in w):
            continue
        py = norm_tone_py(e.get("pinyin") or "")
        if not py or len(py.split(" ")) != len(w):
            continue
        items[w] = {"word": w, "py": py, "tag": "idiom"}
        idiom_count += 1

    # 2. Classical poetry lines & aphorisms from anthologies (T2S + phrase pypinyin).
    clauses = load_poem_clauses(cc)
    poetry_count = 0
    for w in sorted(clauses):
        if w in items:
            continue
        py = pinyin_for_phrase(w)
        if not py or len(py.split(" ")) != len(w):
            continue
        tag = "poetry"
        items[w] = {"word": w, "py": py, "tag": tag}
        poetry_count += 1

    # 3. Xiehouyu first halves (4-8 char folk sayings/riddles).
    xy = json.loads((CACHE / "xiehouyu.json").read_text(encoding="utf-8"))
    say_count = 0
    for e in xy:
        raw_w = (e.get("riddle") or "").strip()
        w = cc.convert(raw_w)
        if not (4 <= len(w) <= 8) or not all("一" <= ch <= "鿿" for ch in w) or w in items:
            continue
        py = pinyin_for_phrase(w)
        if not py or len(py.split(" ")) != len(w):
            continue
        items[w] = {"word": w, "py": py, "tag": "saying"}
        say_count += 1

    out = {
        "items": list(items.values()),
        "lccc_ac_extra": [],
    }
    out_path = CACHE / "lexicon_pool.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(
        f"Pool built in {__import__('time').time()-t0:.1f}s: idioms={idiom_count}, "
        f"poetry_lines={poetry_count}, sayings={say_count}, total_unique={len(items)} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
