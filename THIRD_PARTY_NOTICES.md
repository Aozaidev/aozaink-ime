# 第三方数据与许可说明 (Third-Party Notices)

本项目代码（不含下述第三方数据及闭源模型权重）采用 MIT 许可证，见 `LICENSE`。
本项目为个人非商业开源项目，不收费、不含广告、不用于商业用途。

## 1. 离线主词库 `ime_dict.bin` 的词源

`android/app/src/main/assets/dict/ime_dict.bin` 为本项目自建的**非 GPL** 离线二进制词库（RDIC v2 格式，含词表索引与二/三元统计语言模型），完全不包含 `rime-frost` / `rime-ice` 等 GPL 词表衍生物，其数据来源与许可边界如下：

### jieba（结巴分词词表）
- 来源：<https://github.com/fxsjy/jieba>
- 许可证：**MIT License**
- 用途：`dict.txt` 基础词表与词性/词频先验，用于构建普通中文词骨架与口语形态派生词根。

### OpenCC（繁简词表与构建期转换）
- 来源：<https://github.com/BYVoid/OpenCC>（Python 构建期使用 `opencc-python-reimplemented`）
- 许可证：**Apache-2.0 License**
- 用途：取 `STPhrases.txt` 简体侧词条补充普通词骨架，并在构建期将古典诗句转为简体（工具本身不随 APK 分发）。

### LCCC-large（中文对话语料统计）
- 来源：thu-coai / CDial-GPT，<https://github.com/thu-coai/CDial-GPT>
- 上游声明：作者声明 LCCC 数据集**仅限科研用途**。本项目为非商业个人项目，仅使用其统计聚合词频（单字频、1-gram / Bigram / Trigram 及重叠词串计数），不含原始对话文本。
- 引用：Wang, Y., Ke, P., Zheng, Y., Huang, K., Jiang, Y., Zhu, X., & Huang, M. (2020). *A Large-Scale Chinese Short-Text Conversation Dataset*. NLPCC 2020. <https://arxiv.org/abs/2008.03946>
- 用途：作为单字频、口语一元词频与二/三元统计语言模型的主导统计源。
- **使用限制提示**：因词库包含 LCCC 语料统计，随包分发的 `ime_dict.bin` 仅适用于非商业场景；若用于商业用途需替换 LCCC 统计层。

### chinese-poetry（古典诗词数据）
- 来源：<https://github.com/chinese-poetry/chinese-poetry>
- 许可证：**MIT License**（Copyright (c) 2016 JackeyGao；古诗词原文本身属于公有领域）
- 用途：提取《唐诗三百首》《千家诗》《宋词三百首》《诗经》中的 4～7 字诗句短句，经 OpenCC 繁简转换后注音，按口语出现频次分层赋权。

### chinese-xinhua（成语数据）
- 来源：<https://github.com/pwxcoo/chinese-xinhua>
- 许可证：**MIT License**
- 用途：`idiom.json` 成语词条及其词典注音（修正上游少量非法拼音拼写，并按非 GPL 口语/词频信号与质检做四档分层，剔除冷僻异形成语）。

### pypinyin（构建期注音工具，不分发进 APK）
- 来源：<https://github.com/mozillazg/python-pinyin>
- 许可证：**MIT License**
- 用途：构建期为主词库、现代词层、诗句/成语备选读音及领域扩展词包生成拼音标注。

## 2. 领域扩展词库 `ext_dicts/*.tsv`（THUOCL）

- 来源：THUOCL（清华大学开放中文词库），<https://github.com/thunlp/THUOCL>，<http://thuocl.thunlp.org/>
- 说明：由 `tools/build_domain_packs.py` 下载原始领域词表，经 `pypinyin`（MIT）注音并与主词库去重、截断词频至 `[45000, 61000]` 生成，默认关闭、可在设置中按需启用。
- 按 THUOCL 要求注明来源并建议引用：
  - 清华大学自然语言处理与社会人文计算实验室. THUOCL：清华大学开放中文词库.

## 3. 闭源模型权重与 Release 二进制中的加密资产

- 以下模型权重为本项目自行训练的产物，**不包含在本开源仓库中，也不适用 MIT 许可证**：
  - 中英双语滑行输入模型（源资产 `swype/`）
  - MixSingle4 手写识别模型（源资产 `mixsingle4/`）
  - `small_spd` 语音识别模型（源资产 `asr/small_spd/`）
- GitHub Releases 分发的官方 APK 中，上述三个模型以 ChaCha20-Poly1305 加密压缩包形式（`m0.bin`、`m1.bin`、`m2.bin`）内置，并仅对官方发布签名证书授权解密。加密/解密实现源码（`rust-core/src/pack_crypto.rs`、`rust-core/src/pack_loader.rs`、`tools/build_enc_assets.py`）已在本仓库公开；第三方自行构建时不会获得官方模型权重或官方解密密钥，拼音与词库等明文功能可正常独立编译运行。
- 模型训练涉及公开手写/语音研究数据集（如 CASIA-HWDB / OLHWDB 等）；本仓库及 Release APK 均**不包含**任何数据集的原始样本、图片或音频文件。
