# 第三方数据与许可说明 (Third-Party Notices)

本项目代码（不含下述第三方数据及闭源模型权重）采用 MIT 许可证，见 `LICENSE`。
本项目为个人非商业开源项目，不收费、不含广告、不用于商业用途。

## 1. 离线词库 `ime_dict.bin` 的词源

`android/app/src/main/assets/dict/ime_dict.bin` 由 `tools/build_binary_dict.py` 将以下词表与语言模型统计融合编译而成。作为包含 rime-ice 衍生物的编译词库，`ime_dict.bin` 按 **GPL-3.0** 授权提供，其完整许可证文本见 `licenses/GPL-3.0.txt`，生成脚本见本仓库 `tools/build_binary_dict.py`、`tools/import_rime_ice.py`、`tools/build_spoken_bigram.py`。

### rime-ice（雾凇拼音）
- 来源：<https://github.com/iDvel/rime-ice>
- 许可证：**GPL-3.0**（完整文本见 `licenses/GPL-3.0.txt`）
- 用途：`8105.dict.yaml`、`base.dict.yaml` 等词表条目与拼音词频融合进 `ime_dict.bin` 及拼音词表；`tools/build_domain_packs.py` 亦参考其拼音标注。
- 对应源码/获取方式：可从上游仓库下载对应 `.dict.yaml` 原始文件后运行上述构建脚本生成 `ime_dict.bin`。

### Fcitx5 / libime（`lm_sc.arpa`）
- 来源：<https://github.com/fcitx/libime>
- 许可证：**LGPL-2.1**（许可证文本见 `licenses/LGPL-2.1.txt`）
- 用途：`lm_sc.arpa` 作为 `--arpa-anchor` 通用语言模型锚点参与词频平滑与条目校准（不单独打包分发原始 ARPA 文件）。

### LCCC-large（中文对话语料统计）
- 来源：thu-coai / CDial-GPT，<https://github.com/thu-coai/CDial-GPT>
- 上游声明：作者声明 LCCC 数据集**仅限科研用途**，本项目为非商业个人项目，仅使用其统计聚合词频（词频 1-gram / Bigram），不含原始对话文本。
- 引用：Wang, Y., Ke, P., Zheng, Y., Huang, K., Jiang, Y., Zhu, X., & Huang, M. (2020). *A Large-Scale Chinese Short-Text Conversation Dataset*. NLPCC 2020. <https://arxiv.org/abs/2008.03946>
- 用途：由 `tools/build_spoken_bigram.py` 统计生成口语 Bigram ARPA，作为 `--arpa` 主统计源融合进 `ime_dict.bin`。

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
