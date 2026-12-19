<p align="center">
  <img src="assets/logo.png" alt="Nuiro" width="520">
</p>

<h1 align="center">fcitx5-nuiro</h1>

<p align="center">
  基于 <a href="https://github.com/ggml-org/ggml">ggml</a> 的 <a href="https://github.com/fcitx/fcitx5">Fcitx 5</a> 本地神经网络拼音输入法。
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--only-5b7cfa?labelColor=344276" alt="License"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-5b7cfa?labelColor=344276" alt="C++20">
  <img src="https://img.shields.io/badge/Fcitx-5.1.13%2B-5b7cfa?labelColor=344276" alt="Fcitx 5">
</p>

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

## 特性

- **离线神经网络整句输入**：基于 `ggml` 在本地 CPU 上运行量化 GPT-2 语言模型，结合编译词库实现高准确率整句转换。
- **可插拔多模型**：自动发现兼容的 GGUF 模型（Nova-1、Nova-1 Lite、Suzu 或自定义模型），在 Fcitx 5 设置中即可直接切换。
- **全拼与双拼**：支持全拼、自然码、小鹤双拼，以及声母简拼、模糊音、常见拼写纠错与行内中英混输。
- **上下文消歧与本地学习**：结合光标前文辅助同音词与切分消歧，并在本地记录你的选词与纠错习惯。
- **原生 Fcitx 5 引擎**：纯 C++20 直接对接 Fcitx 5，原生集成 Emoji、英语候选、快速输入以及以词定字（`[` / `]`）。

## 安装

### Arch Linux

> 由于 AUR 目前暂停注册，Arch 打包脚本直接托管在 [arch/](arch/) 目录下。

使用 [paru](https://github.com/Morganamilo/paru)，在 `/etc/paru.conf` 或 `~/.config/paru/paru.conf` 中添加：

```ini
[nuiro]
Url = https://github.com/tsubaki39/fcitx5-nuiro
Path = arch
```

安装 `fcitx5-nuiro`，并在提示 `nuiro-model` 时选择模型：

```bash
paru -Syu fcitx5-nuiro
paru -S nuiro-moegirl  # 可选
```

| 包名 | 说明 |
| --- | --- |
| `fcitx5-nuiro` | Fcitx 5 输入法引擎 |
| `nuiro-ice` | 基础拼音词库（[rime-ice](https://github.com/iDvel/rime-ice)） |
| `nuiro-moegirl` | 可选萌娘百科词库（[mw2fcitx](https://github.com/outloudvi/mw2fcitx)） |
| `nuiro-nova` | [Nova-1](https://github.com/nova-ime/nova-model) 模型（12 层） |
| `nuiro-nova-lite` | [Nova-1 Lite](https://github.com/nova-ime/nova-model) 模型（6 层） |
| `nuiro-suzu` | [Suzu-UER12-PG100](https://huggingface.co/IzumiThe3rd/Suzu-UER12-PG100) 模型（12 层） |

重启 Fcitx 5 后，在 `fcitx5-configtool` 中添加 **Nuiro** 即可。

### 从源码构建

依赖：

- `fcitx5 >= 5.1.13`
- `ggml`
- `cmake >= 3.22`、`ninja`、`gettext`

编译与安装：

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/usr
cmake --build build
sudo cmake --install build
```

词典编译方式见 [arch/](arch/) 下的 PKGBUILD。

## 模型与词典

Nuiro 从 `~/.local/share/fcitx5/nuiro/` 与 `/usr/share/fcitx5/nuiro/` 读取数据：

- `dicts/ice.nuiro`：基础词典
- `dicts/moegirl.nuiro`：可选的萌娘百科词典
- `models/*.gguf`：兼容的 GPT-2 GGUF 模型

将新的 `.gguf` 模型放入 `~/.local/share/fcitx5/nuiro/models/` 并重载 Fcitx 5 即可生效。如需自定义显示名称和上下文长度，可附带同名 `.conf` 文件：

```ini
Name=My Model
ContextLength=30
```

## 为什么叫 "Nuiro"（ぬいろ）？

- **Neuro**：顾名思义，神经网络。
- **縫い色（縫う + 色）**：将碎片化的拼音与上下文编织成自然流畅的句子。
- ~~**[Neuro-sama](https://www.youtube.com/@Neurosama)**：如果它偶尔抽风联想出了什么逆天候选词，请不要惊慌，那只是输入法在自主思考喵~~

## 许可证

[GPL-3.0-only](LICENSE)
