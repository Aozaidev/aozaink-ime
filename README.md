# Aozaink (`aozaink-ime`)

> 离线优先、零联网权限、零大模型的 Android 输入法（Rust 核心 + Android 原生 IME）  
> 当前版本：**`v0.5.66`**

---

## 核心特性

- **9 键 & 26 键中文输入**
  - 9 键简拼索引、多段顺序音节锁定与精确字母锁定，支持长按四向滑选与 9 键表面直写手写并存。
  - 支持 26 键中文全拼输入，以及双向模糊音（`zh↔z`、`ch↔c`、`sh↔s`、`ang↔an`、`eng↔en`、`ing↔in`、`n↔l`、`f↔h`）。
- **中英双语 26 键滑行输入（Swype）**：纯 Rust 推理引擎（模型权重闭源，官方 Release 内加密打包）。
- **口语优先的精选主词库与语言模型**：约 18.4 万主词条（内置三级精选常用成语、按口语实证分层的经典诗句、口语词与常用短语，默认全部开启且无需额外词包；冷僻成语与无人使用的冷句不占简拼前排），融合 `rime-frost`（白霜拼音）词频与 LCCC 口语词频及二元/三元统计 LM；成语/诗句支持全拼与简拼直达，支持简全混输入与整句候选。`ime_dict.bin` 明文随仓库提供并按 GPL-3.0 授权。
- **离线手写识别与离线语音识别**：纯 Rust 推理引擎（模型权重闭源，官方 Release 内加密打包）。
- **运行时内存克制**：语音 Q4/Q8 权重保持量化态常驻内存（不整体膨胀为 F32），仅在矩阵计算时经复用缓冲反量化；拼音词库与手写共享同一份只读字节缓冲并零拷贝索引。
- **日常效率与系统体验**：拼音表面手写、Emoji 候选与专栏、单手模式、离线剪贴板历史、快捷短语、符号面板与数字侧栏顺序自定义、功能键按格调宽/高、空格滑动光标、墨/宣纸墨双风格宿主界面并自动跟随系统主题。

---

## 目录结构

```text
rust-ime/
├── rust-core/                  # Rust 核心引擎（拼音解码、Viterbi、热区、Emoji、手写/滑行/ASR 推理、JNI 桥）
│   ├── src/
│   │   ├── pack_crypto.rs      # ChaCha20-Poly1305 / SHA-256 纯 Rust 实现
│   │   ├── pack_loader.rs      # 密文内存解密 + zlib 解压加载（含证书校验）
│   │   └── ...
│   ├── crates/
│   │   ├── olsingle-infer/     # 纯 Rust 手写模型推理引擎
│   │   ├── swype-infer/        # 纯 Rust 滑行模型推理引擎
│   │   └── rustasr-infer/      # 纯 Rust 语音识别推理引擎
│   └── data/pinyin_dict.tsv
├── android/                    # Android IME 应用与宿主 UI（Kotlin + XML）
│   ├── build-rust.ps1          # Android NDK 双架构交叉编译脚本（自动生成 JNI 注册与本地密钥模块）
│   └── app/src/main/assets/
│       ├── dict/ime_dict.bin   # 离线二进制词典与 Bigram 模型（GPL-3.0，见 THIRD_PARTY_NOTICES.md）
│       └── ext_dicts/          # 领域扩展词库 TSV（来源 THUOCL）
└── tools/                      # 离线词库、图标与模型加密打包工具脚本
```

> 三个模型权重（`swype`、`mixsingle4`、`asr/small_spd`）不在本仓库中。官方 GitHub Release 的 APK 内置它们的加密包 `m0.bin`、`m1.bin`、`m2.bin`，解压 APK 无法直接获取模型权重。`asr/base` 不随任何安装包分发。

---

## 构建与测试

### 1. 运行 Rust 单元测试
```powershell
cd rust-core
cargo test --release --offline
```
> 首次编译若缺少本地 `pack_key.rs`，`build.rs` 会自动调用 `tools/build_enc_assets.py --key-only` 在本地生成随机主密钥及密钥模块（均不进入 git）。

### 2. 交叉编译 Android 原生库（`.so`）
需要本机已配置 Android NDK 与 `cargo-ndk`（输出至 `android/app/src/main/jniLibs/`）：
```powershell
cd android
.\build-rust.ps1
```

### 3. 构建 Android APK
```powershell
cd android
gradle assembleDebug
gradle assembleRelease
```
- **不放置模型权重的第三方构建**：Debug / Release 都会自动走明文词库 `dict/ime_dict.bin`；三个私有模型缺失时对应模型功能不启用，但 9 键/26 键拼音、词库整句、Emoji、快捷短语等核心功能均可正常编译和使用。
- **本地持有模型的 Release 构建**：Gradle 的 `generateEncryptedReleaseAssets` 任务会调用 `tools/build_enc_assets.py` 将本地存在的模型压缩加密为 `m0~m2.bin`（用本机 `.pack_master_key` 加密，`.so` 密钥分片与之匹配），并自动从 Release 资产中剔除模型明文目录。第三方用自己的密钥编出的 Release 包只能加载他自己模型对应的密文包（模型证书白名单默认包含官方发布证书与本机 debug 证书；自签 release 证书如需自训模型，可自行调整 `tools/build_enc_assets.py` 的证书白名单逻辑）。
- 签名配置放在 `android/keystore.properties`（不入库）。

### 4. 重建离线二进制词典（可选）
主词库由 `rime-frost` `.dict.yaml` 与 LCCC 口语统计离线编译（上游来源见 `THIRD_PARTY_NOTICES.md`，原始数据与缓存均放在本地忽略的 `tools/corpus_cache/` 下）。准备 Python 依赖 `pypinyin`、`pyahocorasick`、`opencc-python-reimplemented`（可装入 `tools/corpus_cache/pydeps/`）并将 `rime-frost` 的 `base.dict.yaml`、`8105.dict.yaml` 放入 `tools/corpus_cache/rime_frost/`、LCCC 语料 `lccc_large.jsonl.gz` 与成语/诗词源数据放入 `tools/corpus_cache/` 后依次运行（`surf` 串计数候选集优先取 `tools/rime_ice_cache/base.dict.yaml` 的 2～6 字词，无该文件时回退白霜 `base.dict.yaml`）：
```powershell
python tools/build_lexicon_pool.py
python tools/collect_lccc_stats.py
python tools/collect_lccc_bigram_shards.py
python tools/build_expanded_dict.py --out android/app/src/main/assets/dict/ime_dict.bin
```

---

## 许可证与第三方声明

- **代码**：MIT License（见 `LICENSE`），允许自由修改与再分发。
- **词库 `ime_dict.bin`**：因包含 GPL-3.0 授权的 `rime-frost`（白霜拼音，词表源自雾凇拼音体系）衍生物，词库文件本身按 **GPL-3.0** 授权（见 `licenses/GPL-3.0.txt`）。它未加密、未绑定签名证书，任何人可修改后自行构建运行。
- **模型权重**：`swype`、`mixsingle4`、`small_spd` 三个模型权重为闭源私有产物，不随源码分发，官方 Release 中仅授权在官方签名包内解密使用。
- 完整第三方来源、论文引用与许可说明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
