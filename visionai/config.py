"""
Central configuration, voice profiles, vision tasks, and hardware discovery for VisionAI.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict

# Disable TensorFlow backend & remote telemetry so startup stays fast and offline-safe
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
# Ensure Gradio localhost startup healthcheck bypasses system HTTP proxies
_no_proxy_existing = os.environ.get("NO_PROXY", os.environ.get("no_proxy", ""))
if "127.0.0.1" not in _no_proxy_existing:
    _merged_no_proxy = ",".join(p for p in [_no_proxy_existing, "127.0.0.1", "localhost"] if p)
    os.environ["NO_PROXY"] = _merged_no_proxy
    os.environ["no_proxy"] = _merged_no_proxy

if sys.platform == "win32":
    os.environ.setdefault("PYTHONUTF8", "1")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import torch


def load_dotenv(env_path: Path) -> None:
    """Load key=value pairs from a local .env file without overriding process env vars."""
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, val)
    except OSError:
        pass


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _parse_int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)).strip())
    except (TypeError, ValueError):
        return default


def _parse_float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)).strip())
    except (TypeError, ValueError):
        return default


@dataclass
class Config:
    """Central runtime configuration for VisionAI."""

    # Timing & Scene Change Detection
    CAPTURE_INTERVAL: float = _parse_float_env("CAPTURE_INTERVAL", 3.0)
    SCENE_THRESHOLD: float = _parse_float_env("SCENE_THRESHOLD", 0.10)
    DEBOUNCE_MS: int = _parse_int_env("DEBOUNCE_MS", 800)
    MAX_DIM: int = _parse_int_env("MAX_DIM", 768)
    HIGH_ACC_MAX_DIM: int = _parse_int_env("HIGH_ACC_MAX_DIM", 768)
    HASH_SIZE: int = 16

    # Image Quality Gate Thresholds
    BLUR_WARN_THRESHOLD: float = 45.0  # Laplacian variance threshold
    DARK_LUMA_THRESHOLD: float = 75.0  # Trigger low-light CLAHE + gamma boost
    BRIGHT_LUMA_THRESHOLD: float = 205.0

    # Audio & TTS
    TTS_TIMEOUT: float = 10.0
    TTS_RATE: str = os.getenv("TTS_RATE", "+8%").strip() or "+8%"
    DEFAULT_VOICE: str = os.getenv("TTS_VOICE", "Aria - Female US (Expressive)").strip()
    AUDIO_FORMAT: str = "mp3"
    MAX_QUEUE_SIZE: int = 3

    # Vision Models
    MODEL_NAME: str = os.getenv("VISION_MODEL", "microsoft/Florence-2-base").strip()
    MAX_NEW_TOKENS: Dict[str, int] = field(
        default_factory=lambda: {
            "<CAPTION>": 72,
            "<DETAILED_CAPTION>": 140,
            "<MORE_DETAILED_CAPTION>": 220,
            "<OD>": 256,
            "<DENSE_REGION_CAPTION>": 256,
            "<OCR>": 300,
            "<OCR_WITH_REGION>": 384,
            "<CAPTION_TO_PHRASE_GROUNDING>": 256,
            "<OPEN_VOCABULARY_DETECTION>": 192,
            "<REFERRING_EXPRESSION_SEGMENTATION>": 384,
        }
    )

    # UI & Server
    APP_NAME: str = "VisionAI"
    APP_VERSION: str = "v2.0.0"
    DEFAULT_SERVER_NAME: str = (
        "0.0.0.0"
        if os.getenv("SPACE_ID")
        else (os.getenv("GRADIO_SERVER_NAME", "127.0.0.1").strip() or "127.0.0.1")
    )
    DEFAULT_PORT: int = _parse_int_env("GRADIO_SERVER_PORT", 7860)
    SHARE: bool = os.getenv("GRADIO_SHARE", "false").strip().lower() in ("1", "true", "yes")
    DEBUG: bool = os.getenv("GRADIO_DEBUG", "false").strip().lower() in ("1", "true", "yes")


CONFIG = Config()

# 31 High-Quality Voices across Accents & Genders
VOICE_MAP: Dict[str, str] = {
    # United States (English)
    "Aria - Female US (Expressive)": "en-US-AriaNeural",
    "Guy - Male US (Natural)": "en-US-GuyNeural",
    "Jenny - Female US (Friendly)": "en-US-JennyNeural",
    "Ava - Female US (Conversational)": "en-US-AvaNeural",
    "Andrew - Male US (Warm)": "en-US-AndrewNeural",
    "Emma - Female US (Clear)": "en-US-EmmaNeural",
    "Brian - Male US (Narrator)": "en-US-BrianNeural",
    "Christopher - Male US (Formal)": "en-US-ChristopherNeural",
    "Michelle - Female US (Gentle)": "en-US-MichelleNeural",
    "Eric - Male US (Casual)": "en-US-EricNeural",
    "Steffan - Male US (Deep)": "en-US-SteffanNeural",
    "Ana - Female US (Youth)": "en-US-AnaNeural",
    # United Kingdom (English)
    "Sonia - Female UK (Polite)": "en-GB-SoniaNeural",
    "Ryan - Male UK (Conversational)": "en-GB-RyanNeural",
    "Libby - Female UK (Crisp)": "en-GB-LibbyNeural",
    "Maisie - Female UK (Youth)": "en-GB-MaisieNeural",
    "Thomas - Male UK (Formal)": "en-GB-ThomasNeural",
    # India (English & Hindi)
    "Neerja - Female India (English)": "en-IN-NeerjaNeural",
    "Neerja Expressive - Female India (English)": "en-IN-NeerjaExpressiveNeural",
    "Prabhat - Male India (English)": "en-IN-PrabhatNeural",
    "Swara - Female India (Hindi)": "hi-IN-SwaraNeural",
    "Madhur - Male India (Hindi)": "hi-IN-MadhurNeural",
    # Australia & New Zealand
    "Natasha - Female Australia": "en-AU-NatashaNeural",
    "William - Male Australia": "en-AU-WilliamMultilingualNeural",
    "Molly - Female New Zealand": "en-NZ-MollyNeural",
    "Mitchell - Male New Zealand": "en-NZ-MitchellNeural",
    # Canada, Ireland & South Africa
    "Clara - Female Canada": "en-CA-ClaraNeural",
    "Liam - Male Canada": "en-CA-LiamNeural",
    "Emily - Female Ireland": "en-IE-EmilyNeural",
    "Connor - Male Ireland": "en-IE-ConnorNeural",
    "Leah - Female South Africa": "en-ZA-LeahNeural",
}

TASKS: Dict[str, str] = {
    "Quick Caption": "<CAPTION>",
    "Describe Scene": "<DETAILED_CAPTION>",
    "Detailed Description": "<MORE_DETAILED_CAPTION>",
    "Read Text (Hybrid OCR)": "<OCR_HYBRID>",
    "Detect Objects": "<OD>",
    "Dense Scene Breakdown": "<DENSE_REGION_CAPTION>",
    "Navigation & Hazard Scan": "<NAV_HAZARD>",
    "Visual Search (Find Object)": "<VISUAL_SEARCH>",
}

# Backward-compatible mapping for older saved references / voice phrases
TASK_ALIASES: Dict[str, str] = {
    "Read Text (OCR)": "Read Text (Hybrid OCR)",
    "OCR": "Read Text (Hybrid OCR)",
    "Navigation": "Navigation & Hazard Scan",
    "Hazard Scan": "Navigation & Hazard Scan",
    "Visual Search": "Visual Search (Find Object)",
    "Dense Breakdown": "Dense Scene Breakdown",
}

TASK_LABELS: Dict[str, str] = {token: label for label, token in TASKS.items()}
TASK_LABELS["<OCR>"] = "Read Text (Hybrid OCR)"
TASK_LABELS["<OCR_WITH_REGION>"] = "Read Text (Hybrid OCR)"

TASK_DESCRIPTIONS: Dict[str, str] = {
    "Quick Caption": "Fast one-sentence scene overview with quality score",
    "Describe Scene": "Natural scene paragraph + automatic visual phrase grounding boxes",
    "Detailed Description": "Rich multi-sentence visual analysis + grounded entity overlays",
    "Read Text (Hybrid OCR)": "Dual-engine PP-OCRv4 + Florence-2 fusion with reading order & confidence",
    "Detect Objects": "Multi-object detection with clock-face bearings, proximity tiers & HUD boxes",
    "Dense Scene Breakdown": "Detailed region-by-region captioning across every salient object",
    "Navigation & Hazard Scan": "Assistive obstacle clearance across Left/Center/Right corridors + sign scan",
    "Visual Search (Find Object)": "Locate & segment any custom object or phrase (e.g. 'keys', 'exit sign')",
}

ACCURACY_PROFILES: Dict[str, Dict[str, Any]] = {
    "High Accuracy (Beam-3 + Fusion)": {
        "num_beams": 3,
        "max_dim": CONFIG.HIGH_ACC_MAX_DIM,
        "ground_captions": True,
        "dense_fusion": True,
        "hybrid_ocr": True,
        "include_segmentation": True,
    },
    "Balanced (Beam-2)": {
        "num_beams": 2,
        "max_dim": CONFIG.MAX_DIM,
        "ground_captions": True,
        "dense_fusion": False,
        "hybrid_ocr": True,
        "include_segmentation": True,
    },
    "Fast Realtime (Beam-1)": {
        "num_beams": 1,
        "max_dim": 640,
        "ground_captions": False,
        "dense_fusion": False,
        "hybrid_ocr": True,
        "include_segmentation": False,
    },
}

ENHANCEMENT_MODES: list[str] = [
    "Auto Adaptive (CLAHE + Quality)",
    "Low-Light Boost (Gamma + CLAHE)",
    "OCR Sharpness Boost",
    "Raw (No Enhancement)",
]


def get_device() -> str:
    """Select best available hardware accelerator (respecting optional DEVICE_OVERRIDE)."""
    override = os.getenv("DEVICE_OVERRIDE", "").strip().lower()
    if override == "cuda" and torch.cuda.is_available():
        return "cuda"
    if override == "mps" and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if override == "cpu":
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE: str = get_device()
DTYPE: torch.dtype = torch.float16 if DEVICE == "cuda" else torch.float32
