# Aozaink (`aozaink-ime`)

> 离线优先、零联网权限、零大模型的 Android 输入法（Rust 核心 + Android 原生 IME）  
> 当前版本：**`v0.6.0`**

---

## 核心特性

- **9 键 & 26 键中文输入**
  - 9 键简拼索引、多段顺序音节锁定与精确字母锁定，支持长按四向滑选与 9 键表面直写手写并存。
  - 支持 26 键中文全拼输入，以及双向模糊音（`zh↔z`、`ch↔c`、`sh↔s`、`ang↔an`、`eng↔en`、`ing↔in`、`n↔l`、`f↔h`）。
- **中英双语 26 键滑行输入（Swype）**：纯 Rust 推理引擎（模型权重闭源，官方 Release 内加密打包）。
- **自建非 GPL 口语优先主词库与语言模型**：约 24.3 万词条（`243,050` 条），以 `jieba`（MIT）+ OpenCC 简体词表（Apache-2.0）+ LCCC-large 口语统计（一元词频与二/三元统计 LM）为基础，叠加现代日常核心词/2026 新词层、四档分层精选成语（`chinese-xinhua`，MIT）与经典诗句（`chinese-poetry`，MIT），默认全部开启且无需额外词包；成语与诗句支持全拼与简拼直达，支持简全混输入与整句候选。主词库 `ime_dict.bin` 完全不含 GPL 词源，明文随仓库提供。
- **按需领域扩展词包**：内置 IT 理工、医学、法律、财经、汽车、饮食、扩展成语、地名 8 个低权重扩展词包（THUOCL + `pypinyin` 注音），默认关闭，可在设置中按需开启。
- **离线手写识别与离线语音识别**：纯 Rust 推理引擎（模型权重闭源，官方 Release 内加密打包）。
- **运行时内存克制**：语音 Q4/Q8 权重保持量化态常驻内存（不整体膨胀为 F32），仅在矩阵计算时经复用缓冲反量化；拼音词库与手写共享同一份只读字节缓冲并零拷贝索引。
- **日常效率与交互打磨**：
  - 顶部工具栏朱砂灯条 + 暖色扇形扩散，键盘内 8 格设置与零滚动紧凑子页（外观 / 按键 / 输入 / 单手 / 词库）；
  - 紧贴 2×2 键盘切换面板（支持四向滑动选择）、剪贴板 / 常用语顶部胶囊跟手滑动切换、候选栏与 Emoji 分类栏双侧动态弧形淡出；
  - 拼音表面手写、Emoji 候选与专栏、单手模式、离线剪贴板历史、快捷短语、符号面板与数字侧栏顺序自定义、功能键按格调宽/高、空格滑动光标；
  - 墨/宣纸双风格宿主界面（自动跟随系统主题，支持实时检测当前输入法状态与可视化「符号与键位」微调）。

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
│       ├── dict/ime_dict.bin   # 离线二进制主词典与二/三元语言模型（自建非 GPL，见 THIRD_PARTY_NOTICES.md）
│       └── ext_dicts/          # 领域扩展词库 TSV（THUOCL + pypinyin）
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

### 4. 重建领域扩展词库（可选）
领域扩展词包（`android/app/src/main/assets/ext_dicts/*.tsv`）由 `tools/build_domain_packs.py` 从 THUOCL 原始词表拉取并经 `pypinyin`（MIT）注音、与主词库去重后生成：
```powershell
python tools/build_domain_packs.py
```

---

## 许可证与第三方声明

- **代码**：MIT License（见 `LICENSE`），允许自由修改与再分发。
- **词库 `ime_dict.bin`**：自建非 GPL 二进制词库（融合 MIT / Apache-2.0 公开词表与 LCCC-large 非商业科研统计），不含任何 GPL 词源，未加密、未绑定签名证书；因含 LCCC 统计，仅限非商业用途（详情见 `THIRD_PARTY_NOTICES.md`）。
- **模型权重**：`swype`、`mixsingle4`、`small_spd` 三个模型权重为闭源私有产物，不随源码分发，官方 Release 中仅授权在官方签名包内解密使用。
- 完整第三方来源、论文引用与许可说明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
