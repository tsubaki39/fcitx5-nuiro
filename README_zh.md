<p align="center">
  <img src="assets/logo.png" alt="Nuiro" width="520">
</p>

<h1 align="center">fcitx5-nuiro</h1>

<p align="center">
  基于 <a href="https://github.com/ggml-org/ggml">ggml</a> 的 <a href="https://github.com/fcitx/fcitx5">Fcitx 5</a> 本地神经网络拼音输入法。
</p>

<p align="center">
  <a href="https://huggingface.co/tsubaki39/Evil-1"><img src="https://img.shields.io/badge/Hugging%20Face-Evil--1-5b7cfa?labelColor=344276&logo=huggingface" alt="Hugging Face"></a>
  <img src="https://img.shields.io/badge/Fcitx-5.1.13%2B-5b7cfa?labelColor=344276" alt="Fcitx 5">
  <img src="https://img.shields.io/badge/C%2B%2B-20-5b7cfa?labelColor=344276" alt="C++20">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-GPL--3.0--only-5b7cfa?labelColor=344276" alt="License"></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

## 特性

- **神经网络整句输入**：基于 `ggml` 在本地 CPU 上运行量化 Llama 模型 [Evil-1](https://huggingface.co/tsubaki39/Evil-1)，结合词库实现高准确率整句转换。
- **全拼与双拼**：支持全拼、自然码、小鹤双拼，以及声母简拼、模糊音、常见拼音纠错和中英混输。
- **上下文消歧与本地学习**：结合光标前文辅助同音词和切分消歧，并在本地记录选词和纠错习惯。
- **原生 Fcitx 5 引擎**：纯 C++20 直接接入 Fcitx 5，集成 Emoji、英文候选、快速输入以及以词定字。

## 安装

### Arch Linux

> 由于 AUR 目前暂停注册，Arch 打包脚本直接托管在 [arch/](arch/) 目录下。

使用 [paru](https://github.com/Morganamilo/paru)，在 `/etc/paru.conf` 或 `~/.config/paru/paru.conf` 中添加：

```ini
[nuiro]
Url = https://github.com/tsubaki39/fcitx5-nuiro
Path = arch
```

安装 `fcitx5-nuiro`，在提示选择 `nuiro-model` 时任选一个模型：

```bash
paru -Syu fcitx5-nuiro
paru -S nuiro-moegirl  # 可选
```

| 包名 | 说明 |
| --- | --- |
| `fcitx5-nuiro` | Fcitx 5 输入法引擎 |
| `nuiro-ice` | 基础拼音词库（[rime-ice](https://github.com/iDvel/rime-ice)） |
| `nuiro-moegirl` | 可选萌娘百科词库（[mw2fcitx](https://github.com/outloudvi/mw2fcitx)） |
| `nuiro-evil` | [Evil-1](https://huggingface.co/tsubaki39/Evil-1) 模型（76M） |
| `nuiro-evil-mini` | [Evil-1 Mini](https://huggingface.co/tsubaki39/Evil-1) 模型（38M） |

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

词库编译和模型安装方式见 [arch/](arch/) 下的 PKGBUILD。

## 为什么叫 <ruby>Nuiro<rp>(</rp><rt>ぬいろ</rt><rp>)</rp></ruby>？

- **Neuro**：顾名思义，神经网络。
- **<ruby>縫<rp>(</rp><rt>ぬ</rt><rp>)</rp></ruby>う + <ruby>色<rp>(</rp><rt>いろ</rt><rp>)</rp></ruby>**：将零散的拼音和上下文编织成自然流畅的句子。
- ~~**[Neuro-sama](https://www.youtube.com/@Neurosama)**：如果它偶尔抽风联想出了什么逆天候选词，请不要惊慌，那只是输入法在自主思考喵~~

## 致谢

- [Fcitx 5](https://github.com/fcitx/fcitx5) — 输入法框架
- [fcitx5-chinese-addons](https://github.com/fcitx/fcitx5-chinese-addons) — 功能与交互参考
- [ggml](https://github.com/ggml-org/ggml) — 机器学习张量库
- [rime-ice](https://github.com/iDvel/rime-ice) — 雾凇拼音词库
- [mw2fcitx](https://github.com/outloudvi/mw2fcitx) — 萌娘百科词库

## 许可证

[GPL-3.0-only](LICENSE)
