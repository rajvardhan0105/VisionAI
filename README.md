---
title: VisionAI v2.0
emoji: 👁️
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 6.17.3
app_file: app.py
pinned: true
license: mit
short_description: Realtime Vision Assistant for Blind & Low-Vision Users
---

<div align="center">
  <h1>👁️ VisionAI v2.0</h1>
  <p><strong>Realtime Vision Assistant for Blind & Low-Vision Users</strong></p>

  [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
  [![Gradio](https://img.shields.io/badge/Gradio-6.x-orange)](https://gradio.app)
  [![Model: Florence-2](https://img.shields.io/badge/Model-Florence--2--base-purple)](https://huggingface.co/microsoft/Florence-2-base)
</div>

<br />

## 📖 Overview

**VisionAI** is an accessible, real-time vision assistant designed to empower blind and low-vision users by providing auditory descriptions of their surroundings. By leveraging advanced AI-powered image captioning and text-to-speech technologies, VisionAI translates visual information from a webcam into clear, natural language descriptions in real-time.

---

## ✨ Key Features

*   **⚡ Instant Scene Description:** Receive immediate auditory feedback of the camera's view with a single keystroke (`D`) or button click.
*   **🔄 Intelligent Realtime Mode:** Automatically analyzes the scene every 3 seconds. To conserve resources and reduce auditory fatigue, it utilizes perceptual hashing (dHash) to skip unchanged frames.
*   **🧠 Comprehensive Vision Tasks:**
    *   **Quick Caption:** A brief, one-line summary.
    *   **Describe Scene:** A detailed, multi-sentence breakdown.
    *   **Detailed Description:** A thorough, paragraph-length analysis.
    *   **Read Text (OCR):** Extracts and reads text from signs, labels, and screens.
    *   **Detect Objects:** Identifies objects and their spatial positions (left, center, right).
*   **🗣️ Natural Text-to-Speech (TTS):** Integrated with Microsoft Edge TTS, offering 10 distinct, natural-sounding voices across various accents (US, UK, Australia, India).
*   **♿ Accessibility-First Design:**
    *   **ARIA Live Regions:** Full screen-reader compatibility.
    *   **Keyboard Navigation:** Completely usable without a mouse.
    *   **Visual Adjustments:** Three font scaling levels and a high-contrast toggle mode.
*   **⚙️ Hardware Optimized:** Automatically detects and utilizes the optimal hardware accelerator (CUDA, MPS for Apple Silicon, or CPU) with appropriate data types.

---

## 🎹 Keyboard Shortcuts

VisionAI supports global keyboard shortcuts for seamless operation without requiring UI element focus (disabled while typing in text inputs):

| Key | Action |
| :--- | :--- |
| <kbd>D</kbd> | Describe the current camera view |
| <kbd>R</kbd> | Toggle realtime auto-description |
| <kbd>P</kbd> | Repeat the last description |
| <kbd>Esc</kbd> | Stop all audio and exit realtime mode |

---

## 🛠️ Architecture

VisionAI employs a highly optimized pipeline to ensure low latency and minimal resource consumption:

```mermaid
graph TD
    A[Webcam / Upload] --> B(Preprocess: Resize & Enhance)
    B --> C{dHash Scene Change?}
    C -- Unchanged --> D[Skip Inference]
    C -- Changed --> E[Microsoft Florence-2-base]
    E --> F[Generate Output: Caption, OCR, or OD]
    F --> G[Edge TTS Async Thread]
    G --> H[Autoplay Audio in Gradio UI]
```

*   **Smart Scene Detection:** Uses a configured Hamming-distance threshold (`SCENE_THRESHOLD = 0.10`). If the new frame is >=90% similar to the previous, inference is skipped.
*   **Non-Blocking TTS:** The Text-to-Speech engine runs on a dedicated `asyncio` event loop in a background thread, ensuring the vision model and UI remain perfectly responsive.

---

## 🚀 Getting Started

### Prerequisites

*   Python 3.10+
*   Git

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/rajvardhan0105/VisionAI.git
    cd VisionAI
    ```

2.  **Install dependencies:**
    It is recommended to use a virtual environment.
    ```bash
    pip install -r requirements.txt
    ```

3.  **Launch the application:**
    ```bash
    python app.py
    ```

    The application will be accessible at `http://localhost:7860`.

    > **Note:** Upon the first launch, the `Florence-2-base` model (~460 MB) will be downloaded automatically. A brief background warmup inference will also occur.

---

## ⚙️ Configuration

System parameters can be adjusted by modifying the `Config` class located at the top of `app.py`:

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `CAPTURE_INTERVAL` | `3.0` | Seconds between realtime captures |
| `SCENE_THRESHOLD` | `0.10` | dHash distance tolerance for scene change detection |
| `MAX_DIM` | `768` | Maximum image dimension before inference |
| `TTS_RATE` | `+8%` | Edge TTS speech rate adjustment |
| `DEBOUNCE_MS` | `800` | Minimum milliseconds between frame processing |

Additionally, you can use the `.env` file to configure environmental variables like server ports and sharing settings.

---

## 🧠 Core Technologies

*   **Vision-Language Model:** [Microsoft Florence-2-base](https://huggingface.co/microsoft/Florence-2-base)
*   **Speech Synthesis:** [Edge TTS](https://github.com/rany2/edge-tts)
*   **User Interface:** [Gradio](https://gradio.app)
*   **Deep Learning Framework:** [PyTorch](https://pytorch.org/) & [Transformers](https://github.com/huggingface/transformers)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.