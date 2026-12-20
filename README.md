---
title: VisionAI
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.17.3
app_file: app.py
pinned: true
license: mit
short_description: Multimodal assistive vision studio with scene intelligence, hybrid OCR, spatial radar, and voice narration
---

<div align="center">
  <img src="docs/assets/banner.svg" alt="VisionAI — Multimodal Assistive Vision Studio" width="100%" />

  <p>
    <a href="https://rajvardhan0105.github.io/VisionAI/"><img src="https://img.shields.io/badge/Website-GitHub%20Pages-22D3EE?logo=githubpages&logoColor=white" alt="GitHub Pages" /></a>
    <a href="https://github.com/rajvardhan0105/VisionAI/actions/workflows/ci.yml"><img src="https://github.com/rajvardhan0105/VisionAI/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
    <img src="https://img.shields.io/badge/Gradio-6.x-FF7C00?logo=gradio&logoColor=white" alt="Gradio 6" />
    <img src="https://img.shields.io/badge/VLM-Florence--2--base-0EA5E9" alt="Florence-2-base" />
    <img src="https://img.shields.io/badge/OCR-PP--OCRv4%20ONNX-6366F1" alt="PP-OCRv4 ONNX" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-10B981" alt="MIT License" /></a>
  </p>

  <p>
    <a href="https://rajvardhan0105.github.io/VisionAI/">Live Site</a> &middot;
    <a href="#overview">Overview</a> &middot;
    <a href="#visual-preview">Preview</a> &middot;
    <a href="#features">Features</a> &middot;
    <a href="#architecture">Architecture</a> &middot;
    <a href="#quick-start">Quick Start</a> &middot;
    <a href="#keyboard--voice-controls">Controls</a>
  </p>
</div>

---

## Overview

**VisionAI** is a multimodal assistive vision studio designed for blind and low-vision accessibility, scene inspection, and real-time spatial awareness. It unifies **Microsoft Florence-2-base** (beam-search captioning, phrase grounding, open-vocabulary detection, referring segmentation, and dense region captioning) with **RapidOCR (PP-OCRv4 ONNX)**, **adaptive OpenCV preprocessing**, an **annotated Vision HUD**, an interactive **ego-centric spatial radar**, and **dual-mode neural + offline speech synthesis**.

Everything runs locally on CPU or CUDA with a dark-first, WCAG 2.1-aware Gradio interface, hands-free Web Speech voice commands, and exportable JSON/HTML session telemetry.

---

## Visual Preview

| Annotated Vision HUD | 2×2 Computer Vision Diagnostic Board |
| :---: | :---: |
| <img src="docs/assets/hud_preview.png" alt="VisionAI Annotated HUD Preview" width="100%" /> | <img src="docs/assets/cv_pipeline_board.png" alt="VisionAI 2x2 CV Diagnostic Board" width="100%" /> |

---

## Features

### Multimodal Vision & Hybrid OCR
- **Selectable Decoding Profiles:** Switch between *High Accuracy (Beam-3 + Fusion)*, *Balanced (Beam-2)*, and *Fast Realtime (Beam-1)* with n-gram repetition control.
- **Confidence-Gated Hybrid OCR with Auto-Deskew:** Corrects tilted text angles prior to recognition, runs **RapidOCR (PP-OCRv4 ONNX)** with reading-order clustering, falls back to **Florence-2 `<OCR_WITH_REGION>`** for stylized or low-confidence text, and merges detections using IoS + substring deduplication.
- **Automatic Phrase Grounding & Semantic Roles:** Grounds scene description entities visually and classifies detections into assistive roles (*Hazard*, *Obstacle*, *Waypoint*, *Person*, *Object*) with dense region fusion.
- **Visual Search with Pixel Segmentation:** Locate spoken or typed targets (e.g., `"red mug"`, `"exit sign"`, `"stairs"`) using open-vocabulary detection and referring expression segmentation masks.
- **Navigation & Hazard Scan:** Scores Left / Center / Right walking corridors by combining object proximity tiers, Canny edge obstacle density, and detected warning signs.
- **Adaptive CV Preprocessing & IQA:** Evaluates Laplacian sharpness, luminance, and RMS contrast, automatically applying gamma recovery, LAB-space CLAHE, denoising, and unsharp masking on dim or low-contrast frames.
- **Multi-Signal Realtime Drift Gate:** Prevents redundant inference using a weighted composite drift score (`0.55 * dHash + 0.25 * structural MAD + 0.20 * HSV Bhattacharyya`).

### Visualization & Studio Interface
- **Obsidian Glassmorphic Studio UI:** Custom Gradio 6 dark-first theme with an inline SVG brand deck, tabbed Upload/Webcam input switcher, 2×4 mode grid, collapsible engine settings, and live standby graphics.
- **High-DPI Annotated Vision HUD:** Renders anti-aliased corner-bracket boxes color-coded by proximity (*Near / Mid / Far*), numbered OCR quadrilaterals, translucent segmentation masks, and 3-corridor clearance meters.
- **Interactive Plotly Analytics:** Includes a polar ego-centric spatial radar (`10–2 o'clock` forward cone), raw vs. enhanced luminance histograms, latency/drift waveforms, and mode/class distributions.
- **Benchmark Lab & Session Export:** Built-in quantitative benchmark suite comparing baseline vs. enhanced pipelines across controlled test scenes, plus one-click JSON and self-contained HTML session report exports.

### Dual-Mode Speech & Accessibility
- **31 Neural Voices + Offline Fallbacks:** Microsoft Edge-TTS primary synthesis with automatic Windows SAPI5 offline WAV fallback and browser `speechSynthesis` fallback.
- **WCAG 2.1 Accessibility:** Three font-size scales (`A`, `A+`, `A++`), High Contrast mode, screen-reader ARIA live announcements, and full keyboard navigation.
- **Hands-Free Voice Commands:** Supports natural voice triggers including *"Describe"*, *"Read text"*, *"Navigation"*, *"Find `<object>`"*, *"What color"*, and *"Start realtime"*.

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="VisionAI 6-Stage Multimodal Architecture" width="100%" />
</p>

| Stage | Responsibility |
| :--- | :--- |
| **01. Input Capture** | Live webcam streaming, image upload, built-in demo scenes, Web Speech commands, and global hotkeys |
| **02. CV Preprocessing** | Image quality assessment (blur, luminance, contrast), adaptive gamma + LAB-CLAHE, skew deskew, HSV palette extraction |
| **03. Drift Gate** | Multi-signal perceptual fingerprinting (`dHash`, structural MAD, HSV histogram distance) to skip static frames |
| **04. Multimodal AI** | Florence-2-base decoding, phrase grounding, open-vocab detection, segmentation, and PP-OCRv4 confidence-gated fusion |
| **05. Spatial HUD** | Clock-face bearing estimation, proximity tiering, corridor clearance meters, polar radar, and 2×2 CV board |
| **06. Audio UI** | FIFO interruptible audio queue, Edge-TTS neural voices, SAPI5 offline WAV fallback, ARIA announcements, and report export |

---

## Quick Start

### Prerequisites
- Python **3.10+** (3.11 or 3.12 recommended)
- Optional: NVIDIA GPU with CUDA for accelerated Florence-2 FP16 inference

### 1. Clone & Install

```bash
git clone https://github.com/rajvardhan0105/VisionAI.git
cd VisionAI

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure (Optional)

Copy `.env.example` to `.env` and adjust any runtime settings:

```bash
cp .env.example .env
```

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GRADIO_SERVER_NAME` | `127.0.0.1` | Bind host (`127.0.0.1` is required locally for browser webcam/mic access) |
| `GRADIO_SERVER_PORT` | `7860` | Preferred local port (auto-scans ahead if busy) |
| `GRADIO_SHARE` | `false` | Create a temporary public Gradio share link |
| `GRADIO_DEBUG` | `0` | Set to `1` to enable verbose Gradio debug mode |
| `DEVICE_OVERRIDE` | auto | Force `cpu`, `cuda`, or `mps` |
| `VISION_MODEL` | `microsoft/Florence-2-base` | Hugging Face vision-language backbone |
| `CAPTURE_INTERVAL` | `3.0` | Realtime webcam sampling interval in seconds |
| `SCENE_THRESHOLD` | `0.10` | Minimum composite drift required to trigger realtime re-inference |
| `TTS_VOICE` | `Aria - Female US (Expressive)` | Default Edge-TTS voice profile |
| `TTS_RATE` | `+8%` | Speech rate offset |

### 3. Launch

- **Windows (One-Click):** Double-click `run.bat` — verifies Python and dependencies, clears any stale listener on port `7860`, and opens the app automatically.
- **Cross-Platform Terminal:**
  ```bash
  python app.py
  ```
  Then open [http://127.0.0.1:7860](http://127.0.0.1:7860).

> **Note:** First launch downloads the `microsoft/Florence-2-base` model weights into the local Hugging Face cache. Subsequent boots initialize in a few seconds.

---

## Keyboard & Voice Controls

| Shortcut | Voice Command | Action |
| :---: | :--- | :--- |
| `D` | *"Describe"* / *"What do you see?"* | Analyze active input with HUD overlay & narration |
| `O` | *"Read text"* / *"OCR"* | Run deskewed dual-engine Hybrid OCR |
| `N` | *"Navigation"* / *"Hazard scan"* | Scan Left / Center / Right walking corridors |
| `R` | *"Start realtime"* / *"Stop realtime"* | Toggle continuous multi-signal drift monitoring |
| `P` | *"Repeat"* / *"Say again"* | Replay the last spoken description |
| `V` | *"Help"* / *"Commands"* | Toggle hands-free Web Speech voice assistant |
| `Esc` | *"Stop"* / *"Silence"* | Stop active audio playback and realtime mode |
| — | *"Find `<object>`"* | Open-vocabulary search with pixel segmentation |
| — | *"What color"* / *"Lighting"* | Read dominant HSV colors and lighting status |
| — | *"Next voice"* | Cycle through the 31 neural voices |
| — | *"Bigger text"* / *"High contrast"* | Adjust WCAG 2.1 scaling and contrast mode |

---

## Project Structure

```text
VisionAI/
├── .github/
│   └── workflows/
│       └── ci.yml                 # Automated syntax & repository hygiene CI
├── docs/
│   └── assets/                    # README banner, architecture SVG & HUD previews
├── tests/
│   └── test_visionai.py           # Unit & end-to-end integration test suite
├── visionai/
│   ├── __init__.py                # Package version metadata
│   ├── audio_engine.py            # Interruptible AudioQueue, Edge-TTS & SAPI5 fallback
│   ├── benchmark.py               # Controlled demo scenes & live v1 vs v2 benchmark
│   ├── config.py                  # Runtime config, 31 voices, 8 tasks, decoding profiles
│   ├── graphics.py                # High-DPI HUD overlays, 2x2 CV board & Plotly charts
│   ├── preprocessing.py           # IQA, Gamma + LAB-CLAHE, skew deskew & drift metrics
│   ├── state.py                   # Thread-safe telemetry state, JSON & HTML export
│   ├── ui_assets.py               # Dark Gradio theme, CSS, Architecture SVG & JS voice engine
│   └── vision_engine.py           # Florence-2 + RapidOCR fusion & spatial reasoning
├── .env.example                   # Environment configuration template
├── .gitignore
├── app.py                         # Gradio 6 application entrypoint & event wiring
├── CONTRIBUTING.md
├── LICENSE
├── pyproject.toml                 # Project metadata, pytest & ruff configuration
├── README.md
├── requirements.txt
└── run.bat                        # Windows one-click launcher
```

---

## Testing

Run the automated test suite with `pytest`:

```bash
pytest tests/test_visionai.py -v
```

---

## Contributing

Contributions are welcome! Please review [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and pull request guidelines.

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
