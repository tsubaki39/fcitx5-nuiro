<p align="center">
  <img src="assets/logo.png" alt="Nuiro" width="520">
</p>

<h1 align="center">fcitx5-nuiro</h1>

<p align="center">
  Offline neural Pinyin input method for <a href="https://github.com/fcitx/fcitx5">Fcitx 5</a>, powered by <a href="https://github.com/ggml-org/ggml">ggml</a>.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--only-5b7cfa?labelColor=344276" alt="License"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-20-5b7cfa?labelColor=344276" alt="C++20">
  <img src="https://img.shields.io/badge/Fcitx-5.1.13%2B-5b7cfa?labelColor=344276" alt="Fcitx 5">
</p>

<p align="center">
  <strong>English</strong> | <a href="README_zh.md">简体中文</a>
</p>

## Features

- **Offline neural conversion**: Combines quantized GPT-2 language models running on CPU via `ggml` with compiled Pinyin dictionaries for accurate whole-sentence input.
- **Pluggable models**: Automatically discovers compatible GGUF models (Nova-1, Nova-1 Lite, Suzu, or custom models) and lets you switch between them directly in Fcitx 5 settings.
- **Full & double Pinyin**: Supports full Pinyin, Ziranma, and Xiaohe double Pinyin, with initial abbreviations, fuzzy Pinyin, common typo correction, and inline Chinese-English input.
- **Context-aware & adaptive**: Uses preceding text to disambiguate homophones and word boundaries, and learns locally from your corrections.
- **Native Fcitx 5 addon**: Built directly for Fcitx 5 in C++20, integrating Emoji, Spell, QuickPhrase, and first/last-character selection (`[` / `]`).

## Installation

### Arch Linux

> Since AUR registration is currently paused, Arch PKGBUILDs are hosted directly under [arch/](arch/).

With [paru](https://github.com/Morganamilo/paru), add this repository to `/etc/paru.conf` or `~/.config/paru/paru.conf`:

```ini
[nuiro]
Url = https://github.com/tsubaki39/fcitx5-nuiro
Path = arch
```

Install `fcitx5-nuiro` and pick a model when prompted for `nuiro-model`:

```bash
paru -Syu fcitx5-nuiro
paru -S nuiro-moegirl  # optional
```

| Package | Description |
| --- | --- |
| `fcitx5-nuiro` | Fcitx 5 input method engine |
| `nuiro-ice` | Base Pinyin dictionary ([rime-ice](https://github.com/iDvel/rime-ice)) |
| `nuiro-moegirl` | Optional Moegirl dictionary ([mw2fcitx](https://github.com/outloudvi/mw2fcitx)) |
| `nuiro-nova` | [Nova-1](https://github.com/nova-ime/nova-model) model (12 layers) |
| `nuiro-nova-lite` | [Nova-1 Lite](https://github.com/nova-ime/nova-model) model (6 layers) |
| `nuiro-suzu` | [Suzu-UER12-PG100](https://huggingface.co/IzumiThe3rd/Suzu-UER12-PG100) model (12 layers) |

Restart Fcitx 5 and add **Nuiro** in `fcitx5-configtool`.

### Build from Source

Dependencies:

- `fcitx5 >= 5.1.13`
- `ggml`
- `cmake >= 3.22`, `ninja`, `gettext`

Build and install:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/usr
cmake --build build
sudo cmake --install build
```

For dictionary compilation, see the PKGBUILDs under [arch/](arch/).

## Models & Dictionaries

Nuiro reads runtime data from `~/.local/share/fcitx5/nuiro/` and `/usr/share/fcitx5/nuiro/`:

- `dicts/ice.nuiro`: base dictionary
- `dicts/moegirl.nuiro`: optional Moegirl dictionary
- `models/*.gguf`: compatible GPT-2 GGUF models

Drop a new `.gguf` model into `~/.local/share/fcitx5/nuiro/models/` and reload Fcitx 5 to use it. A matching `.conf` file can set its display name and context length:

```ini
Name=My Model
ContextLength=30
```

## Why <ruby>Nuiro<rp>(</rp><rt>ぬいろ</rt><rp>)</rp></ruby>?

- **Neuro**: Short for neural network.
- **<ruby>縫<rp>(</rp><rt>ぬ</rt><rp>)</rp></ruby>う + <ruby>色<rp>(</rp><rt>いろ</rt><rp>)</rp></ruby>**: Weaving fragmented Pinyin and context into natural sentences.
- ~~**[Neuro-sama](https://www.youtube.com/@Neurosama)**: If it occasionally comes up with an unhinged candidate, don't panic — the input method is just thinking for itself.~~

## License

[GPL-3.0-only](LICENSE)
