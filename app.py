"""
=====================================================================================
  VISIONAI -- Realtime Vision Assistant for Blind & Low-Vision Users

  Keyboard:  D = Describe  |  R = Toggle realtime  |  Esc = Stop  |  P = Repeat
  Voice Commands: Click "Enable Voice Commands" for hands-free control
=====================================================================================
"""
from __future__ import annotations

import sys
import os

if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import asyncio
import hashlib
import io
import os
import re
import threading
import time
import warnings
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import gradio as gr
import numpy as np
import torch
from PIL import Image, ImageEnhance
from transformers import AutoModelForCausalLM, AutoProcessor

warnings.filterwarnings("ignore", message=".*Torch was not compiled with flash attention.*")
warnings.filterwarnings("ignore", message=".*Using the model.*inference mode.*")


class Config:
    CAPTURE_INTERVAL: float = 3.0
    SCENE_THRESHOLD: float = 0.10
    DEBOUNCE_MS: int = 800
    MAX_DIM: int = 768
    HASH_SIZE: int = 16

    TTS_TIMEOUT: float = 12.0
    TTS_RATE: str = "+8%"
    AUDIO_FORMAT: str = "mp3"
    MAX_QUEUE_SIZE: int = 3

    MODEL_NAME: str = "microsoft/Florence-2-base"
    MAX_NEW_TOKENS: Dict[str, int] = {
        "<CAPTION>": 64,
        "<DETAILED_CAPTION>": 120,
        "<MORE_DETAILED_CAPTION>": 200,
        "<OD>": 256,
        "<OCR>": 300,
    }

    APP_NAME: str = "VISIONAI"
    APP_VERSION: str = "2.0"


CONFIG = Config()

VOICE_MAP: Dict[str, str] = {
    "Aria — Female US": "en-US-AriaNeural",
    "Guy — Male US": "en-US-GuyNeural",
    "Jenny — Female US": "en-US-JennyNeural",
    "Sonia — Female UK": "en-GB-SoniaNeural",
    "Ryan — Male UK": "en-GB-RyanNeural",
    "Emily — Female Australia": "en-AU-EmilyNeural",
    "William — Male Australia": "en-AU-WilliamNeural",
    "Natasha — Female Australia": "en-AU-NatashaNeural",
    "Swara — Female India (Hindi)": "hi-IN-SwaraNeural",
    "Madhur — Male India (Hindi)": "hi-IN-MadhurNeural",
}

TASKS: Dict[str, str] = {
    "Quick Caption": "<CAPTION>",
    "Describe Scene": "<DETAILED_CAPTION>",
    "Detailed Description": "<MORE_DETAILED_CAPTION>",
    "Read Text (OCR)": "<OCR>",
    "Detect Objects": "<OD>",
}

TASK_DESCRIPTIONS: Dict[str, str] = {
    "Quick Caption": "A brief one-sentence description",
    "Describe Scene": "A paragraph describing the scene",
    "Detailed Description": "A thorough multi-sentence description",
    "Read Text (OCR)": "Reads any visible text aloud",
    "Detect Objects": "Names objects and their locations",
}


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE: str = get_device()
DTYPE: torch.dtype = torch.float16 if DEVICE == "cuda" else torch.float32

print(f"[Device] {DEVICE.upper()}")
print(f"[Dtype]  {DTYPE}")

_model_loaded = threading.Event()

processor: Optional[AutoProcessor] = None
model: Optional[AutoModelForCausalLM] = None


def _load_model():
    global model, processor
    try:
        model = AutoModelForCausalLM.from_pretrained(
            CONFIG.MODEL_NAME,
            trust_remote_code=True,
            torch_dtype=DTYPE,
        ).to(DEVICE).eval()

        processor = AutoProcessor.from_pretrained(
            CONFIG.MODEL_NAME,
            trust_remote_code=True,
        )
        print("[OK] Model loaded successfully")
    except Exception as e:
        print(f"[ERROR] Model loading failed: {e}")
        raise


_load_model()
_model_loaded.set()

_warmup_done = threading.Event()


def _warmup_model():
    if model is None or processor is None:
        return
    try:
        dummy = Image.new("RGB", (224, 224), 128)
        inputs = processor(text="<CAPTION>", images=dummy, return_tensors="pt").to(DEVICE)
        with torch.inference_mode():
            model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=10,
                num_beams=1,
            )
        _warmup_done.set()
        print("[OK] Model warmed up")
    except Exception as e:
        print(f"Warmup warning: {e}")


threading.Thread(target=_warmup_model, daemon=True).start()


class AudioQueue:
    def __init__(self, max_size: int = 3):
        self._queue: deque[Tuple[str, str]] = deque()
        self._current: Optional[str] = None
        self._lock = threading.Lock()
        self._counter = 0
        self._max_size = max_size

    def enqueue(self, text: str, audio_path: str) -> Optional[str]:
        with self._lock:
            if len(self._queue) >= self._max_size:
                oldest = self._queue.popleft()
                self._safe_delete(oldest[1])
            self._queue.append((text, audio_path))
            self._counter += 1
            return audio_path

    def dequeue(self) -> Optional[Tuple[str, str]]:
        with self._lock:
            if self._queue:
                item = self._queue.popleft()
                self._current = item[1]
                return item
            return None

    def clear(self):
        with self._lock:
            for _, path in self._queue:
                self._safe_delete(path)
            self._queue.clear()
            self._current = None

    def interrupt(self):
        self.clear()

    @property
    def is_empty(self) -> bool:
        with self._lock:
            return len(self._queue) == 0

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._queue)

    @staticmethod
    def _safe_delete(path: str):
        try:
            if path and os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


AUDIO_QUEUE = AudioQueue(max_size=CONFIG.MAX_QUEUE_SIZE)


def init_tts_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()

    def _run():
        asyncio.set_event_loop(loop)
        loop.run_forever()

    threading.Thread(target=_run, daemon=True).start()
    return loop


_TTS_LOOP = init_tts_loop()


def text_to_speech(text: str, voice_id: str = "en-US-AriaNeural") -> Optional[str]:
    if not text or not text.strip():
        return None

    try:
        import tempfile

        import edge_tts

        async def _generate():
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{CONFIG.AUDIO_FORMAT}") as f:
                path = f.name
            communicate = edge_tts.Communicate(
                text.strip(),
                voice=voice_id,
                rate=CONFIG.TTS_RATE,
            )
            await communicate.save(path)
            return path

        future = asyncio.run_coroutine_threadsafe(_generate(), _TTS_LOOP)
        return future.result(timeout=CONFIG.TTS_TIMEOUT)
    except Exception as e:
        print(f"TTS error: {e}")
        return None


@dataclass
class AppState:
    last_hash: Optional[bytes] = None
    last_task: str = ""
    last_text: str = ""
    last_audio: Optional[str] = None

    realtime_active: bool = False
    last_capture_time: float = 0.0

    history: List[Dict[str, Any]] = field(default_factory=list)
    max_history: int = 50

    total_describes: int = 0
    total_realtime_captures: int = 0

    _lock: threading.Lock = field(default_factory=threading.Lock)
    _tmp_files: List[Tuple[str, float]] = field(default_factory=list)

    def update(self, hash_val: bytes, task: str, text: str, audio: Optional[str]):
        with self._lock:
            self._cleanup_old_files()
            if self.last_audio and os.path.exists(self.last_audio):
                try:
                    os.unlink(self.last_audio)
                except OSError:
                    pass
            self.last_hash = hash_val
            self.last_task = task
            self.last_text = text
            self.last_audio = audio
            if audio:
                self._tmp_files.append((audio, time.time()))
            self.history.insert(0, {
                "time": time.strftime("%H:%M:%S"),
                "task": task,
                "text": text,
            })
            if len(self.history) > self.max_history:
                self.history = self.history[: self.max_history]

    def is_duplicate(self, hash_val: bytes, task: str) -> bool:
        with self._lock:
            return (
                self.last_hash is not None
                and self.last_hash == hash_val
                and self.last_task == task
                and self.last_text != ""
            )

    def get_last(self) -> Tuple[str, Optional[str]]:
        with self._lock:
            return self.last_text, self.last_audio

    def add_stat(self, key: str):
        with self._lock:
            if key == "describe":
                self.total_describes += 1
            elif key == "realtime":
                self.total_realtime_captures += 1

    def get_stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "describes": self.total_describes,
                "realtime_captures": self.total_realtime_captures,
                "history_count": len(self.history),
            }

    def _cleanup_old_files(self):
        now = time.time()
        keep = []
        for path, ts in self._tmp_files:
            if now - ts > 300:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            else:
                keep.append((path, ts))
        self._tmp_files = keep


APP_STATE = AppState()


def compute_hash(image: Image.Image, size: int = 16) -> bytes:
    gray = image.resize((size + 1, size), Image.LANCZOS).convert("L")
    pixels = list(gray.getdata())
    return bytes(
        1 if pixels[y * (size + 1) + x] > pixels[y * (size + 1) + x + 1] else 0
        for y in range(size)
        for x in range(size)
    )


def hash_distance(a: Optional[bytes], b: Optional[bytes]) -> float:
    if a is None or b is None:
        return 1.0
    if len(a) != len(b):
        return 1.0
    return sum(x != y for x, y in zip(a, b)) / len(a)


def preprocess_image(image: Image.Image) -> Image.Image:
    w, h = image.size
    if max(w, h) <= CONFIG.MAX_DIM:
        return image
    scale = CONFIG.MAX_DIM / max(w, h)
    new_size = (int(w * scale), int(h * scale))
    return image.resize(new_size, Image.LANCZOS)


def auto_enhance(image: Image.Image) -> Image.Image:
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(1.1)
    return image


def run_inference(image: Image.Image, task_label: str) -> str:
    if model is None or processor is None:
        return "Error: Model not loaded. Please wait or restart."

    task_token = TASKS.get(task_label, "<CAPTION>")
    max_tokens = CONFIG.MAX_NEW_TOKENS.get(task_token, 64)

    try:
        image = preprocess_image(image)
        image = auto_enhance(image)

        inputs = processor(
            text=task_token,
            images=image,
            return_tensors="pt",
        ).to(DEVICE)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=max_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
            )

        raw_text = processor.batch_decode(output_ids, skip_special_tokens=False)[0]
        result = processor.post_process_generation(
            raw_text,
            task=task_token,
            image_size=(image.width, image.height),
        )

        if task_token == "<OD>":
            od_data = result.get("<OD>", {})
            return format_object_detection(od_data)
        elif task_token == "<OCR>":
            text_found = result.get("<OCR>", "").strip()
            if not text_found:
                return "No text detected in the image."
            return f"Text found: {text_found}"
        else:
            caption = result.get(task_token, "").strip()
            if not caption:
                return "I couldn't understand what's in the image. Please try again."
            return caption

    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return "The image is too large for memory. Try a smaller image."
    except Exception as e:
        print(f"Inference error: {e}")
        return f"Sorry, I had trouble analyzing that image. Please try again."


def format_object_detection(od_data: Dict) -> str:
    if not od_data or not od_data.get("labels"):
        return "No objects detected in the image."

    labels = od_data.get("labels", [])
    bboxes = od_data.get("bboxes", [])

    if not labels:
        return "No objects detected in the image."

    objects: List[Tuple[str, str]] = []
    for label, bbox in zip(labels, bboxes):
        x1, _, x2, _ = bbox
        cx = (x1 + x2) / 2
        if cx < 333:
            pos = "on the left"
        elif cx < 666:
            pos = "in the center"
        else:
            pos = "on the right"
        objects.append((label.strip(), pos))

    seen: set = set()
    unique: List[Tuple[str, str]] = []
    for lbl, pos in objects:
        key = lbl.lower()
        if key and key not in seen:
            seen.add(key)
            unique.append((lbl, pos))

    if not unique:
        return "No objects detected in the image."

    if len(unique) == 1:
        lbl, pos = unique[0]
        return f"I see {lbl} {pos}."

    parts = [f"{lbl} {pos}" for lbl, pos in unique]

    if len(parts) <= 5:
        return "I see " + ", ".join(parts[:-1]) + f", and {parts[-1]}."
    else:
        summary = ", ".join(parts[:5])
        return f"I see {len(unique)} objects: {summary}, and {len(unique) - 5} more."


def _status_html(msg: str) -> str:
    return f'<div id="vai-status" role="status" aria-live="polite">{msg}</div>'


def describe_now(image, task_label: str, voice_name: str):
    if image is None:
        yield "📷 Please open the camera or upload an image first.", None, _status_html("Waiting for image...")
        return

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    img_hash = compute_hash(image)
    task_key = TASKS.get(task_label, "<CAPTION>")

    if APP_STATE.is_duplicate(img_hash, task_key):
        text, audio = APP_STATE.get_last()
        yield text, audio, _status_html(f"✔ Cached result • {task_label}")
        return

    yield "⏳ Analyzing image...", None, _status_html("⏳ Processing image...")

    caption = run_inference(image, task_label)
    APP_STATE.add_stat("describe")

    words = caption.split()
    partial = ""
    for i, w in enumerate(words):
        partial += (" " if partial else "") + w
        if (i + 1) % 3 == 0 or i == len(words) - 1:
            yield partial, None, _status_html(f"⏳ Generating description... ({i + 1}/{len(words)} words)")

    voice_id = VOICE_MAP.get(voice_name, "en-US-AriaNeural")
    audio_path = text_to_speech(caption, voice_id)

    APP_STATE.update(img_hash, task_key, caption, audio_path)

    yield caption, audio_path, _status_html(f"✅ {task_label} complete • {len(words)} words")


def handle_upload(image, task_label: str, voice_name: str):
    if image is None:
        yield "📂 Please upload an image first.", None, _status_html("Waiting for upload...")
        return

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    yield "⏳ Analyzing uploaded image...", None, _status_html("⏳ Processing uploaded image...")

    caption = run_inference(image, task_label)
    APP_STATE.add_stat("describe")

    words = caption.split()
    partial = ""
    for i, w in enumerate(words):
        partial += (" " if partial else "") + w
        if (i + 1) % 3 == 0 or i == len(words) - 1:
            yield partial, None, _status_html(f"⏳ Generating description... ({i + 1}/{len(words)} words)")

    voice_id = VOICE_MAP.get(voice_name, "en-US-AriaNeural")
    audio_path = text_to_speech(caption, voice_id)

    img_hash = compute_hash(image)
    APP_STATE.update(img_hash, TASKS.get(task_label, "<CAPTION>"), caption, audio_path)

    yield caption, audio_path, _status_html(f"✅ Upload — {task_label} complete • {len(words)} words")


def handle_realtime_stream(image, task_label: str, voice_name: str, rt_active: bool):
    if not rt_active:
        return gr.update(), gr.update(), _status_html("⚫ Realtime paused — press R to start")

    if image is None:
        return gr.update(), gr.update(), _status_html("📷 No camera feed detected")

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    now = time.time()
    if now - APP_STATE.last_capture_time < 1.0:
        return gr.update(), gr.update(), _status_html("⏳ Debouncing...")
    APP_STATE.last_capture_time = now

    img_hash = compute_hash(image)
    task_key = TASKS.get(task_label, "<CAPTION>")

    if APP_STATE.last_hash is not None:
        dist = hash_distance(img_hash, APP_STATE.last_hash)
        if dist < CONFIG.SCENE_THRESHOLD:
            return (
                gr.update(),
                gr.update(),
                _status_html(f"🟢 Realtime active • Scene unchanged ({1 - dist:.0%} similar)"),
            )

    if APP_STATE.is_duplicate(img_hash, task_key):
        text, audio = APP_STATE.get_last()
        return (
            text,
            audio,
            _status_html("🟢 Realtime active • Used cached result"),
        )

    caption = run_inference(image, task_label)
    APP_STATE.add_stat("realtime")

    voice_id = VOICE_MAP.get(voice_name, "en-US-AriaNeural")
    audio_path = text_to_speech(caption, voice_id)

    APP_STATE.update(img_hash, task_key, caption, audio_path)

    dist = hash_distance(img_hash, APP_STATE.last_hash) if APP_STATE.last_hash else 1.0
    status = _status_html(f"🟢 Realtime active • Scene changed • {len(caption.split())} words")

    return caption, audio_path, status


def toggle_realtime(current: bool) -> Tuple[bool, str, str]:
    new_state = not current
    if new_state:
        label = "🟢 Stop Realtime (R)"
        status = _status_html("🟢 Realtime ON — describing every 3 seconds")
    else:
        AUDIO_QUEUE.interrupt()
        label = "⚫ Start Realtime (R)"
        status = _status_html("⚫ Realtime OFF — press R or click to start")
    return new_state, label, status


def repeat_last(voice_name: str):
    text, _ = APP_STATE.get_last()
    if not text:
        return "No previous description to repeat.", None, _status_html("ℹ️ No history available")

    voice_id = VOICE_MAP.get(voice_name, "en-US-AriaNeural")
    audio_path = text_to_speech(text, voice_id)

    return text, audio_path, _status_html("🔁 Repeated last description")


def stop_all():
    AUDIO_QUEUE.interrupt()
    return "", None, _status_html("⏹ Stopped — press D to describe or R for realtime")


def get_history() -> str:
    if not APP_STATE.history:
        return "No descriptions yet."
    lines = []
    for i, item in enumerate(APP_STATE.history[:10], 1):
        lines.append(f"{i}. [{item['time']}] {item['task']}: {item['text'][:80]}...")
    return "\n".join(lines)


def get_stats() -> str:
    stats = APP_STATE.get_stats()
    return (
        f"📊 Statistics:\n"
        f"• Manual describes: {stats['describes']}\n"
        f"• Realtime captures: {stats['realtime_captures']}\n"
        f"• History entries: {stats['history_count']}"
    )


CSS = """
:root {
    --accent: #2563eb;
    --accent-hover: #1d4ed8;
    --success: #059669;
    --warning: #d97706;
    --danger: #dc2626;
    --bg-primary: #ffffff;
    --bg-secondary: #f8fafc;
    --bg-dark: #0f172a;
    --text-primary: #1e293b;
    --text-secondary: #64748b;
    --border: #e2e8f0;
    --radius: 12px;
    --shadow: 0 1px 3px rgba(0,0,0,0.1), 0 1px 2px rgba(0,0,0,0.06);
    --shadow-lg: 0 10px 25px -5px rgba(0,0,0,0.1), 0 8px 10px -6px rgba(0,0,0,0.1);
}

body.fs-normal  { --base-size: 16px; }
body.fs-large   { --base-size: 20px; }
body.fs-xlarge  { --base-size: 26px; }

body {
    font-size: var(--base-size, 16px) !important;
}

body.hc {
    filter: contrast(1.7) brightness(1.05);
}
body.hc .gr-button {
    border: 2px solid #000 !important;
}
body.hc .gr-input,
body.hc .gr-textbox textarea {
    border: 2px solid #000 !important;
}

.gr-button {
    min-height: 52px !important;
    font-size: var(--base-size, 16px) !important;
    border-radius: var(--radius) !important;
    font-weight: 600 !important;
    transition: all 0.15s ease !important;
    box-shadow: var(--shadow) !important;
}
.gr-button:hover {
    transform: translateY(-1px);
    box-shadow: var(--shadow-lg) !important;
}
.gr-button:active {
    transform: translateY(0);
}

.gr-button-primary {
    background: linear-gradient(135deg, var(--accent), var(--accent-hover)) !important;
    border: none !important;
}

.gr-textbox textarea {
    font-size: calc(var(--base-size, 16px) * 1.15) !important;
    line-height: 1.7 !important;
    border-radius: var(--radius) !important;
    padding: 14px !important;
    font-family: 'Segoe UI', system-ui, sans-serif !important;
}

#vai-status {
    background: linear-gradient(135deg, #1e293b, #0f172a);
    color: #f1f5f9;
    padding: 14px 20px;
    border-radius: var(--radius);
    font-size: calc(var(--base-size, 16px) * 0.95);
    font-weight: 600;
    margin-bottom: 16px;
    box-shadow: var(--shadow);
    border-left: 4px solid var(--accent);
    transition: all 0.3s ease;
}

.vai-card {
    background: var(--bg-secondary);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px;
    margin-bottom: 16px;
    box-shadow: var(--shadow);
}

.vai-kbd {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    background: #e2e8f0;
    border-radius: 6px;
    font-size: calc(var(--base-size, 16px) * 0.8);
    font-family: monospace;
    font-weight: 600;
    color: #334155;
}

.vai-tips {
    background: linear-gradient(135deg, #ecfdf5, #d1fae5);
    border: 1px solid #a7f3d0;
    border-radius: var(--radius);
    padding: 18px;
    margin-top: 14px;
    font-size: calc(var(--base-size, 16px) * 0.9);
    line-height: 1.7;
}

.gr-radio {
    font-size: calc(var(--base-size, 16px) * 0.95) !important;
}

.gr-dropdown {
    font-size: calc(var(--base-size, 16px) * 0.95) !important;
}

.vai-section-title {
    font-size: calc(var(--base-size, 16px) * 1.2);
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 2px solid var(--border);
}

.vai-toolbar {
    display: flex;
    gap: 10px;
    flex-wrap: wrap;
    margin-bottom: 16px;
    padding: 12px;
    background: var(--bg-secondary);
    border-radius: var(--radius);
    border: 1px solid var(--border);
    align-items: center;
}

.vai-toolbar button {
    padding: 8px 16px;
    border-radius: 8px;
    border: 1px solid var(--border);
    background: white;
    cursor: pointer;
    font-weight: 600;
    font-size: calc(var(--base-size, 16px) * 0.85);
    transition: all 0.15s;
}
.vai-toolbar button:hover {
    background: #e2e8f0;
    transform: translateY(-1px);
}

.vai-stats {
    font-family: monospace;
    font-size: calc(var(--base-size, 16px) * 0.85);
    color: var(--text-secondary);
    background: var(--bg-secondary);
    padding: 10px 14px;
    border-radius: var(--radius);
    margin-top: 10px;
}

@media (max-width: 768px) {
    .gr-button {
        width: 100% !important;
        min-height: 56px !important;
    }
    .vai-toolbar {
        flex-direction: column;
        align-items: stretch;
    }
    .vai-toolbar button {
        width: 100%;
    }
}

button:focus-visible,
.gr-button:focus-visible {
    outline: 3px solid var(--accent) !important;
    outline-offset: 2px !important;
}

.sr-only {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border-width: 0;
}

@keyframes pulse-dot {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}
.vai-loading::after {
    content: "...";
    animation: pulse-dot 1.5s infinite;
}
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(
        title=f"{CONFIG.APP_NAME} v{CONFIG.APP_VERSION} — Vision Assistant",
        analytics_enabled=False,
    ) as demo:

        gr.HTML(
            '<div class="sr-only" aria-live="assertive" aria-atomic="true" '
            'id="aria-live-region" role="status"></div>'
        )

        status_bar = gr.HTML(
            '<div id="vai-status" role="status" aria-live="polite">'
            "Ready — Press D to describe what the camera sees"
            "</div>"
        )

        gr.Markdown(
            f"# {CONFIG.APP_NAME} -- Realtime Vision Assistant",
            elem_classes=["vai-section-title"],
        )
        gr.Markdown(
            "Helping blind and visually impaired users understand their surroundings. "
            "Press **D** to describe, **R** for realtime mode, **P** to repeat."
        )

        gr.HTML("""
        <div class="vai-toolbar" role="toolbar" aria-label="Accessibility controls">
            <span style="font-weight:600;color:#475569;font-size:0.9em">Text Size:</span>
            <button onclick="document.body.classList.remove('fs-large','fs-xlarge');document.body.classList.add('fs-normal')"
                aria-label="Normal text size">A</button>
            <button onclick="document.body.classList.remove('fs-large','fs-xlarge');document.body.classList.add('fs-large')"
                aria-label="Large text size" style="font-size:1.15em">A+</button>
            <button onclick="document.body.classList.remove('fs-large','fs-xlarge');document.body.classList.add('fs-xlarge')"
                aria-label="Extra large text size" style="font-size:1.3em">A++</button>
            <button onclick="document.body.classList.toggle('hc')"
                aria-label="Toggle high contrast mode"
                style="background:#1e293b;color:white">High Contrast</button>
            <span style="margin-left:auto;font-size:0.85em;color:#6b7280;align-self:center">
                <span class="vai-kbd">D</span> describe |
                <span class="vai-kbd">R</span> realtime |
                <span class="vai-kbd">P</span> repeat |
                <span class="vai-kbd">Esc</span> stop
            </span>
        </div>
        """)

        rt_state = gr.State(False)

        with gr.Row():
            with gr.Column(scale=1):

                webcam = gr.Image(
                    label="Camera Feed",
                    type="numpy",
                    sources=["webcam"],
                    streaming=True,
                    height=260,
                    elem_id="vai-webcam",
                )

                upload = gr.Image(
                    label="Or Upload Image",
                    type="numpy",
                    sources=["upload"],
                    height=140,
                    elem_id="vai-upload",
                )

                task_radio = gr.Radio(
                    choices=list(TASKS.keys()),
                    value="Quick Caption",
                    label="What should I do?",
                    info="Select the type of description you want",
                )

                task_info = gr.Textbox(
                    value=TASK_DESCRIPTIONS["Quick Caption"],
                    label="",
                    interactive=False,
                    max_lines=1,
                    show_label=False,
                    container=False,
                    elem_classes=["vai-stats"],
                )

                voice_dropdown = gr.Dropdown(
                    choices=list(VOICE_MAP.keys()),
                    value="Aria — Female US",
                    label="Voice",
                    info="Choose a voice for spoken descriptions",
                )

                describe_btn = gr.Button(
                    "Describe Now (D)",
                    variant="primary",
                    size="lg",
                    elem_id="vai-describe-btn",
                )

                realtime_btn = gr.Button(
                    "Start Realtime (R)",
                    variant="secondary",
                    size="lg",
                    elem_id="vai-rt-btn",
                )

            with gr.Column(scale=1):

                caption_box = gr.Textbox(
                    label="Description",
                    lines=6,
                    interactive=False,
                    buttons=["copy"],
                    placeholder="Description will appear here...",
                    elem_id="vai-caption",
                )

                audio_player = gr.Audio(
                    label="Audio",
                    type="filepath",
                    autoplay=True,
                    elem_id="vai-audio",
                )

                with gr.Row():
                    repeat_btn = gr.Button(
                        "Repeat Last (P)",
                        variant="secondary",
                        size="lg",
                        elem_id="vai-repeat-btn",
                    )
                    stop_btn = gr.Button(
                        "Stop All (Esc)",
                        variant="stop",
                        size="lg",
                        elem_id="vai-stop-btn",
                    )

                gr.HTML("""
                <div class="vai-tips" role="complementary" aria-label="Tips for users">
                    <strong style="color:#065f46;font-size:1.05em">Tips:</strong><br>
                    - <strong>D</strong> -- Describe what the camera sees right now<br>
                    - <strong>R</strong> -- Start/stop auto-description every 3 seconds<br>
                    - <strong>P</strong> -- Repeat the last description<br>
                    - <strong>Esc</strong> -- Stop all audio and realtime mode<br>
                    - <strong>Read Text</strong> -- Reads signs, labels, screens (OCR)<br>
                    - <strong>Detect Objects</strong> -- Hear what is where in the scene
                </div>
                """)

        with gr.Accordion("Session Statistics", open=False):
            stats_box = gr.Textbox(
                value="Press 'Get Stats' to see usage statistics",
                label="Statistics",
                interactive=False,
                lines=4,
            )
            stats_btn = gr.Button("Refresh Statistics", size="sm")

        def update_task_info(task_label):
            return TASK_DESCRIPTIONS.get(task_label, "")

        task_radio.change(
            update_task_info,
            inputs=[task_radio],
            outputs=[task_info],
        )

        describe_btn.click(
            describe_now,
            inputs=[webcam, task_radio, voice_dropdown],
            outputs=[caption_box, audio_player, status_bar],
            show_progress="minimal",
        )

        upload.change(
            handle_upload,
            inputs=[upload, task_radio, voice_dropdown],
            outputs=[caption_box, audio_player, status_bar],
            show_progress="minimal",
        )

        realtime_btn.click(
            toggle_realtime,
            inputs=[rt_state],
            outputs=[rt_state, realtime_btn, status_bar],
        )

        webcam.stream(
            handle_realtime_stream,
            inputs=[webcam, task_radio, voice_dropdown, rt_state],
            outputs=[caption_box, audio_player, status_bar],
            stream_every=CONFIG.CAPTURE_INTERVAL,
            time_limit=None,
        )

        repeat_btn.click(
            repeat_last,
            inputs=[voice_dropdown],
            outputs=[caption_box, audio_player, status_bar],
            show_progress=False,
        )


        stop_btn.click(
            stop_all,
            inputs=[],
            outputs=[caption_box, audio_player, status_bar],
            show_progress=False,
        )

        stats_btn.click(
            get_stats,
            inputs=[],
            outputs=[stats_box],
        )

        gr.HTML("""
            <script>
        function gradioBtn(id) {
            var wrapper = document.getElementById(id);
                if (!wrapper) return null;
            return wrapper.tagName === 'BUTTON' ? wrapper : wrapper.querySelector('button');
        }

        function clickGradioBtn(id) {
            var btn = gradioBtn(id);
            if (btn) {
                btn.click();
                return true;
            }
            return false;
        }

        document.addEventListener('keydown', function(e) {
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.isContentEditable) {
                return;
            }

            var key = e.key.toLowerCase();

            if (key === 'd') {
                e.preventDefault();
                clickGradioBtn('vai-describe-btn');
            }
            else if (key === 'r') {
                e.preventDefault();
                clickGradioBtn('vai-rt-btn');
            }
            else if (key === 'p') {
                e.preventDefault();
                clickGradioBtn('vai-repeat-btn');
            }
            else if (key === 'escape') {
                e.preventDefault();
                clickGradioBtn('vai-stop-btn');
            }
        });

        function announce(message) {
            var live = document.getElementById('aria-live-region');
            if (live) {
                live.textContent = message;
                setTimeout(function() { live.textContent = ''; }, 1000);
            }
        }

        document.addEventListener('click', function(e) {
            var btn = e.target.closest('button');
            if (!btn) return;
            var wrapper = btn.closest('[id]');
            if (!wrapper) return;
            if (wrapper.id === 'vai-describe-btn') announce('Describing scene');
            if (wrapper.id === 'vai-rt-btn') announce('Toggling realtime mode');
            if (wrapper.id === 'vai-repeat-btn') announce('Repeating last description');
            if (wrapper.id === 'vai-stop-btn') announce('Stopping all audio');
        });
        </script>
        """)

    return demo


if __name__ == "__main__":
    print(f"[START] {CONFIG.APP_NAME} v{CONFIG.APP_VERSION}")
    print(f"  Device: {DEVICE.upper()}")
    print(f"  Tasks: {list(TASKS.keys())}")
    print(f"  Voices: {list(VOICE_MAP.keys())}")
    print(f"  Realtime interval: {CONFIG.CAPTURE_INTERVAL}s")

    demo = build_ui()

    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        debug=True,
        show_error=True,
        favicon_path=None,
        css=CSS,
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="slate",
            spacing_size="md",
            radius_size="md",
        ),
    )
