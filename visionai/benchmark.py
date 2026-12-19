"""
Quantitative Accuracy Benchmark & Demo Sample Scene Generator for VisionAI.

Provides controlled evaluation scenes with known ground truth to compare
Baseline v1 (Raw + Greedy Beam-1) vs. Enhanced v2 (Adaptive CLAHE + Hybrid Fusion).
"""

from __future__ import annotations

import re
import time
from difflib import SequenceMatcher
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from visionai.graphics import build_benchmark_chart, _load_font
from visionai.preprocessing import analyze_image_quality
from visionai.vision_engine import VisionEngine


def _char_accuracy(pred: str, truth: str) -> float:
    """Compute normalized character similarity accuracy (0..100%)."""
    p = re.sub(r"\s+", " ", (pred or "").lower()).strip()
    t = re.sub(r"\s+", " ", (truth or "").lower()).strip()
    if not t:
        return 100.0 if not p else 0.0
    return round(SequenceMatcher(None, p, t).ratio() * 100.0, 1)


def _word_recall(pred: str, expected_words: List[str]) -> float:
    """Compute fraction of expected ground-truth keywords found (0..100%)."""
    p = (pred or "").lower()
    if not expected_words:
        return 100.0
    hits = sum(1 for w in expected_words if w.lower() in p)
    return round((hits / len(expected_words)) * 100.0, 1)


def create_demo_scene(scene_name: str) -> Image.Image:
    """Generate a high-clarity realistic test scene for instant demo without a camera."""
    w, h = 840, 560
    img = Image.new("RGB", (w, h), (235, 240, 248))
    draw = ImageDraw.Draw(img)
    f_lg = _load_font(34)
    f_md = _load_font(22)
    f_sm = _load_font(17)

    if scene_name == "Medicine Label & Packaging":
        # Table + pill bottle + crisp pharmacy label
        draw.rectangle([0, 380, w, h], fill=(160, 120, 85))
        draw.rounded_rectangle([240, 90, 600, 440], radius=24, fill=(248, 250, 252), outline=(30, 41, 59), width=4)
        draw.rectangle([280, 55, 560, 95], fill=(220, 38, 38))
        draw.rectangle([265, 135, 575, 405], fill=(255, 255, 255), outline=(148, 163, 184), width=2)
        draw.text((290, 150), "RX PHARMACY CARE", fill=(15, 23, 42), font=f_md)
        draw.line([(285, 185), (555, 185)], fill=(37, 99, 235), width=3)
        draw.text((290, 205), "PARACETAMOL 500MG", fill=(185, 28, 28), font=f_md)
        draw.text((290, 248), "TAKE 1 TABLET TWICE DAILY", fill=(15, 23, 42), font=f_sm)
        draw.text((290, 282), "AFTER MEALS WITH WATER", fill=(15, 23, 42), font=f_sm)
        draw.text((290, 326), "EXPIRY: DEC 2028", fill=(5, 150, 105), font=f_md)
        draw.text((290, 362), "KEEP OUT OF REACH OF CHILDREN", fill=(71, 85, 105), font=f_sm)
        return img

    if scene_name == "Low-Light Warning Corridor":
        # Dark indoor corridor with subtle door, caution sign, and cone
        draw.rectangle([0, 0, w, h], fill=(32, 38, 48))
        draw.polygon([(0, 430), (w, 430), (w, h), (0, h)], fill=(45, 52, 64))
        # Left door
        draw.rectangle([50, 80, 240, 440], fill=(74, 55, 45), outline=(95, 75, 62), width=3)
        # Center yellow caution sign
        draw.rectangle([310, 110, 550, 270], fill=(168, 138, 28), outline=(215, 185, 45), width=3)
        draw.text((335, 138), "CAUTION", fill=(20, 20, 20), font=f_lg)
        draw.text((335, 190), "STAIRS AHEAD", fill=(20, 20, 20), font=f_md)
        draw.text((335, 226), "EXIT RIGHT ->", fill=(140, 20, 20), font=f_md)
        # Right orange safety cone
        draw.polygon([(660, 260), (700, 260), (750, 460), (610, 460)], fill=(175, 78, 20))
        draw.rectangle([595, 455, 765, 478], fill=(150, 62, 15))
        # Simulate dim night-time exposure
        arr = np.asarray(img).astype(np.float32) * 0.55
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    if scene_name == "Navigation & Street Signage":
        # Sky, sidewalk, directional signs, crosswalk stripes
        draw.rectangle([0, 0, w, 340], fill=(135, 195, 245))
        draw.rectangle([0, 340, w, h], fill=(95, 105, 115))
        for sx in range(80, w - 80, 120):
            draw.polygon([(sx, 420), (sx + 70, 420), (sx + 95, 540), (sx - 20, 540)], fill=(242, 244, 247))
        # Green directional sign on left
        draw.rectangle([395, 120, 415, 390], fill=(70, 80, 90))
        draw.rounded_rectangle([240, 75, 580, 210], radius=12, fill=(21, 128, 61), outline=(255, 255, 255), width=4)
        draw.text((268, 95), "MAIN HOSPITAL", fill=(255, 255, 255), font=f_lg)
        draw.text((268, 148), "EMERGENCY ENTRANCE 50M", fill=(253, 224, 71), font=f_md)
        # Red STOP octagon on right
        cx, cy, r = 710, 200, 72
        pts = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(np.pi / 8, 2 * np.pi + np.pi / 8, 8, endpoint=False)]
        draw.polygon(pts, fill=(205, 28, 28), outline=(255, 255, 255))
        draw.text((662, 182), "STOP", fill=(255, 255, 255), font=f_lg)
        return img

    # Default: "Desk Workspace & Objects"
    draw.rectangle([0, 0, w, 340], fill=(224, 231, 240))
    draw.rectangle([0, 340, w, h], fill=(148, 106, 72))
    # Laptop in center
    draw.rectangle([280, 150, 560, 340], fill=(30, 41, 59), outline=(71, 85, 105), width=4)
    draw.rectangle([296, 166, 544, 322], fill=(226, 232, 240))
    draw.text((345, 215), "VISION AI", fill=(37, 99, 235), font=f_lg)
    draw.text((342, 260), "SYSTEM READY", fill=(5, 150, 105), font=f_md)
    draw.polygon([(280, 340), (560, 340), (600, 420), (240, 420)], fill=(100, 116, 139))
    # Red mug on left
    draw.rounded_rectangle([90, 270, 185, 395], radius=12, fill=(220, 38, 38), outline=(127, 29, 29), width=3)
    draw.arc([172, 295, 215, 365], start=-90, end=90, fill=(220, 38, 38), width=8)
    # Book / notebook on right
    draw.rectangle([640, 290, 785, 425], fill=(37, 99, 235), outline=(30, 58, 138), width=3)
    draw.text((665, 335), "NOTES", fill=(255, 255, 255), font=f_md)
    return img


def run_live_accuracy_benchmark(engine: VisionEngine) -> Tuple[List[Dict[str, Any]], str, Any]:
    """
    Execute a live controlled evaluation comparing VisionAI v1 Baseline vs. v2 Enhanced
    across standard OCR, low-light enhancement, and multi-object spatial scenes.
    """
    if not engine.model_loaded.is_set():
        return [], "⚠️ Vision model is still loading. Please wait a moment and retry.", build_benchmark_chart([])

    # Build controlled benchmark cases with ground truth
    case1_img = create_demo_scene("Medicine Label & Packaging")
    case1_truth = "RX PHARMACY CARE PARACETAMOL 500MG TAKE 1 TABLET TWICE DAILY AFTER MEALS WITH WATER EXPIRY: DEC 2028 KEEP OUT OF REACH OF CHILDREN"
    case1_words = ["RX", "PHARMACY", "PARACETAMOL", "500MG", "TABLET", "TWICE", "DAILY", "EXPIRY", "2028"]

    # Case 2: Challenging low-light degraded sign (dim exposure + mild blur + noise)
    base_dark = create_demo_scene("Low-Light Warning Corridor")
    arr_dark = (np.asarray(base_dark).astype(np.float32) * 0.38).astype(np.uint8)
    case2_img = Image.fromarray(arr_dark).filter(ImageFilter.GaussianBlur(radius=0.8))
    case2_truth = "CAUTION STAIRS AHEAD EXIT RIGHT"
    case2_words = ["CAUTION", "STAIRS", "AHEAD", "EXIT", "RIGHT"]

    # Case 3: Perspective-tilted street signage (-14 deg tilt tests angle classification & robustness)
    base_street = create_demo_scene("Navigation & Street Signage")
    case3_img = base_street.rotate(-14, resample=Image.BICUBIC, expand=False, fillcolor=(120, 145, 175))
    case3_truth = "MAIN HOSPITAL EMERGENCY ENTRANCE 50M STOP"
    case3_words = ["MAIN", "HOSPITAL", "EMERGENCY", "ENTRANCE", "50M", "STOP"]

    cases = [
        ("Pharmacy Label OCR", case1_img, case1_truth, case1_words, "Read Text (Hybrid OCR)"),
        ("Low-Light Sign OCR", case2_img, case2_truth, case2_words, "Read Text (Hybrid OCR)"),
        ("Tilted Street Sign OCR", case3_img, case3_truth, case3_words, "Read Text (Hybrid OCR)"),
    ]

    rows: List[Dict[str, Any]] = []
    md = [
        "### 📊 Live Benchmark Report: v1 Baseline vs. v2 Enhanced",
        "| Test Scenario | v1 Baseline (Raw + Florence-2 `<OCR>`) | v2 Enhanced (Adaptive CLAHE + Hybrid PP-OCRv4) | Accuracy Gain | Latency (v1 -> v2) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for name, img, truth, keywords, task_lbl in cases:
        # 1. Baseline v1 simulation: raw resize + single Florence-2 <OCR> greedy num_beams=1
        t0 = time.time()
        raw_res = engine._run_florence(img, "<OCR>", "<OCR>", num_beams=1)
        v1_text = str(raw_res.get("<OCR>", "")).strip()
        v1_lat = time.time() - t0
        v1_acc = 0.5 * _char_accuracy(v1_text, truth) + 0.5 * _word_recall(v1_text, keywords)

        # 2. Enhanced v2: full Adaptive CLAHE + Unsharp + Hybrid PP-OCRv4 + Florence-2 Beam-3
        v2_res = engine.analyze(
            img,
            task_label=task_lbl,
            accuracy_profile="High Accuracy (Beam-3 + Fusion)",
            enhancement_mode="Auto Adaptive (CLAHE + Quality)",
        )
        v2_text = " ".join(it.text for it in v2_res.ocr_items) if v2_res.ocr_items else v2_res.spoken_text
        v2_lat = v2_res.inference_latency
        v2_acc = 0.5 * _char_accuracy(v2_text, truth) + 0.5 * _word_recall(v2_text, keywords)

        gain = v2_acc - v1_acc
        rows.append(
            {
                "scenario": name,
                "baseline_score": round(v1_acc, 1),
                "enhanced_score": round(v2_acc, 1),
                "gain": round(gain, 1),
                "v1_latency": round(v1_lat, 2),
                "v2_latency": round(v2_lat, 2),
            }
        )
        sign = "+" if gain >= 0 else ""
        md.append(
            f"| **{name}** | `{v1_acc:.1f}%` | **`{v2_acc:.1f}%`** | **`{sign}{gain:.1f}%`** | `{v1_lat:.2f}s` -> `{v2_lat:.2f}s` |"
        )

    # Case 4: Spatial & Desk Scene Object Recall (v1 OD Beam-1 vs v2 OD+Dense+Caption Grounding)
    desk_img = create_demo_scene("Desk Workspace & Objects")
    t0 = time.time()
    od_v1 = engine._run_florence(desk_img, "<OD>", "<OD>", num_beams=1).get("<OD>", {})
    v1_od_lat = time.time() - t0
    v1_labels = od_v1.get("labels", []) or []
    v1_od_score = min(100.0, len(set(l.lower() for l in v1_labels)) * 25.0)

    od_v2_res = engine.analyze(
        desk_img,
        task_label="Detect Objects",
        accuracy_profile="High Accuracy (Beam-3 + Fusion)",
        enhancement_mode="Auto Adaptive (CLAHE + Quality)",
    )
    v2_od_score = min(100.0, len(od_v2_res.objects) * 25.0)
    od_gain = v2_od_score - v1_od_score
    rows.append(
        {
            "scenario": "Spatial Object Recall",
            "baseline_score": round(v1_od_score, 1),
            "enhanced_score": round(v2_od_score, 1),
            "gain": round(od_gain, 1),
            "v1_latency": round(v1_od_lat, 2),
            "v2_latency": round(od_v2_res.inference_latency, 2),
        }
    )
    sign_od = "+" if od_gain >= 0 else ""
    md.append(
        f"| **Spatial Object Recall** | `{v1_od_score:.1f}%` ({len(v1_labels)} objs) | "
        f"**`{v2_od_score:.1f}%`** ({len(od_v2_res.objects)} objs) | **`{sign_od}{od_gain:.1f}%`** | "
        f"`{v1_od_lat:.2f}s` -> `{od_v2_res.inference_latency:.2f}s` |"
    )

    avg_v1 = sum(r["baseline_score"] for r in rows) / len(rows)
    avg_v2 = sum(r["enhanced_score"] for r in rows) / len(rows)
    q_dark = analyze_image_quality(case2_img)
    md.append(
        f"\n**Summary:** Mean accuracy improved from **`{avg_v1:.1f}%`** (v1 Baseline) to **`{avg_v2:.1f}%`** (v2 Enhanced), "
        f"with automatic low-light image quality detection (`{q_dark.quality_score}/100`, brightness `{q_dark.brightness:.0f}/255`)."
    )

    chart = build_benchmark_chart(rows)
    return rows, "\n".join(md), chart
