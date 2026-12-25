# 第三方数据与许可说明 (Third-Party Notices)

本项目代码（不含下述第三方数据及闭源模型权重）采用 MIT 许可证，见 `LICENSE`。
本项目为个人非商业开源项目，不收费、不含广告、不用于商业用途。

## 1. 离线词库 `ime_dict.bin` 的词源

`android/app/src/main/assets/dict/ime_dict.bin` 由 `tools/build_expanded_dict.py`（流水线：`build_lexicon_pool.py` → `collect_lccc_stats.py` / `collect_lccc_bigram_shards.py` → `build_expanded_dict.py`）将以下词表与口语统计融合编译而成。作为包含 rime-frost 衍生物的编译词库，`ime_dict.bin` 按 **GPL-3.0** 授权提供，其完整许可证文本见 `licenses/GPL-3.0.txt`，生成脚本见本仓库 `tools/build_lexicon_pool.py`、`tools/build_expanded_dict.py`、`tools/build_binary_dict.py`（提供二进制格式与音节表常量）。

### rime-frost（白霜拼音）
- 来源：<https://github.com/gaboolic/rime-frost>
- 对应快照 commit：`9b3988029f118b170af9e34b62d5112f6d82dd07`
- 许可证：**GPL-3.0**（完整文本见 `licenses/GPL-3.0.txt`；白霜词表源自雾凇拼音体系，亦包含 rime-ice 上游衍生物）
- 用途：`base.dict.yaml` 词条/拼音/重构词频与 `8105.dict.yaml` 字频，作为 `ime_dict.bin` 主词表与拼音词频的基础（与白霜字频分别按词/字同 LCCC 口语统计线性混合），并用于剔除过冷词条；补充少量 LCCC 原生分词中高频但白霜未收的口语词。
- 对应源码/获取方式：可从上游仓库下载对应 commit 的 `.dict.yaml` 原始文件放入 `tools/corpus_cache/rime_frost/`，再运行上述构建脚本生成 `ime_dict.bin`。

### rime-ice（雾凇拼音）
- 来源：<https://github.com/iDvel/rime-ice>
- 许可证：**GPL-3.0**（完整文本见 `licenses/GPL-3.0.txt`）
- 用途：白霜词表的词表体系上游；`tools/build_domain_packs.py` 参考其拼音标注生成领域扩展词库。



### LCCC-large（中文对话语料统计）
- 来源：thu-coai / CDial-GPT，<https://github.com/thu-coai/CDial-GPT>
- 上游声明：作者声明 LCCC 数据集**仅限科研用途**，本项目为非商业个人项目，仅使用其统计聚合词频（1-gram / Bigram / Trigram 及重叠词串计数），不含原始对话文本。
- 引用：Wang, Y., Ke, P., Zheng, Y., Huang, K., Jiang, Y., Zhu, X., & Huang, M. (2020). *A Large-Scale Chinese Short-Text Conversation Dataset*. NLPCC 2020. <https://arxiv.org/abs/2008.03946>
- 用途：由 `tools/collect_lccc_stats.py` 与 `tools/collect_lccc_bigram_shards.py` 统计口语词频与 N-gram 搭配（不混入 2012 新闻 LM），作为口语词频与语言模型的主导统计源。

## 1b. 成语、诗词与歇后语词条来源

扩充版主词库（`tools/build_expanded_dict.py` 编译）在主词库内直接纳入以下公开词条来源（原始 JSON 文件仅存于本地 `tools/corpus_cache/` 缓存，不进 git、不进安装包，仅编译后的二进制词库随包分发）：

### chinese-poetry（古典诗词数据）
- 来源：<https://github.com/chinese-poetry/chinese-poetry>
- 许可证：**MIT License**（Copyright (c) 2016 JackeyGao；古诗词原文本身属于公有领域）
- 用途：提取《唐诗三百首》《千家诗》《宋词三百首》《诗经》中的 4～7 字诗句短句，经 OpenCC 繁简转换后注音；按在 LCCC 口语语料中的出现次数分层赋权（名句高优先，无口语实证的冷僻诗句仅保留全拼可查的低权重，不占简拼前排）。

### chinese-xinhua（成语与歇后语数据）
- 来源：<https://github.com/pwxcoo/chinese-xinhua>
- 许可证：**MIT License**
- 用途：`idiom.json` 成语词条及其词典注音（经拼音规范化并按口语/白霜证据做三级分层，仅常用前两层入词库）、`xiehouyu.json` 中有口语/词频实证的歇后语前半句短句。

### OpenCC 与 pypinyin（构建期转换工具，不分发进 APK）
- OpenCC（`opencc-python-reimplemented`，Apache-2.0）：构建期将繁体诗句转换为简体。
- pypinyin（MIT）：构建期为诗句/俗语注音。

## 2. 领域扩展词库 `ext_dicts/*.tsv`（THUOCL）

- 来源：THUOCL（清华大学开放中文词库），<https://github.com/thunlp/THUOCL>，<http://thuocl.thunlp.org/>
- 说明：由 `tools/build_domain_packs.py` 下载原始领域词表并对齐拼音、截断词频至 `[45000, 61000]` 生成。
- 按 THUOCL 要求注明来源并建议引用：
  - 清华大学自然语言处理与社会人文计算实验室. THUOCL：清华大学开放中文词库.

## 3. 闭源模型权重与 Release 二进制中的加密资产

- 以下模型权重为本项目自行训练的产物，**不包含在本开源仓库中，也不适用 MIT 许可证**：
  - 中英双语滑行输入模型（源资产 `swype/`）
  - MixSingle4 手写识别模型（源资产 `mixsingle4/`）
  - `small_spd` 语音识别模型（源资产 `asr/small_spd/`）
- GitHub Releases 分发的官方 APK 中，上述三个模型以 ChaCha20-Poly1305 加密压缩包形式（`m0.bin`、`m1.bin`、`m2.bin`）内置，并仅对官方发布签名证书授权解密。加密/解密实现源码（`rust-core/src/pack_crypto.rs`、`rust-core/src/pack_loader.rs`、`tools/build_enc_assets.py`）已在本仓库公开；第三方自行构建时不会获得官方模型权重或官方解密密钥，拼音与词库等明文功能可正常独立编译运行。
- 模型训练涉及公开手写/语音研究数据集（如 CASIA-HWDB / OLHWDB 等）；本仓库及 Release APK 均**不包含**任何数据集的原始样本、图片或音频文件。
