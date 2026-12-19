"""
High-Accuracy Multimodal Vision Engine for VisionAI.

Combines Microsoft Florence-2 (captioning, phrase grounding, open-vocabulary detection,
referring segmentation, dense region captioning, OCR-with-region) with RapidOCR (PP-OCRv4 ONNX)
and OpenCV spatial corridor analysis.
"""

from __future__ import annotations

import os
import re
import threading
import time
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForCausalLM, AutoProcessor

from visionai.config import ACCURACY_PROFILES, CONFIG, DEVICE, DTYPE, TASKS, TASK_ALIASES
from visionai.preprocessing import (
    ImageQualityReport,
    analyze_image_quality,
    corridor_edge_density,
    enhance_image,
    estimate_and_correct_skew,
    preprocess_image,
)

try:
    from rapidocr_onnxruntime import RapidOCR
except Exception:
    RapidOCR = None  # type: ignore[assignment]


@dataclass
class DetectedObject:
    """Structured object detection / grounded region with spatial telemetry."""

    label: str
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float = 0.85
    source: str = "OD"
    zone_h: str = "center"
    zone_v: str = "middle"
    clock_bearing: str = "12 o'clock"
    angle_deg: float = 0.0
    area_ratio: float = 0.0
    proximity_tier: str = "Mid"
    est_distance_m: float = 2.2
    polygon: Optional[List[float]] = None


@dataclass
class OCRDetection:
    """Structured OCR text region with quadrilateral coordinates and confidence."""

    text: str
    quad_box: List[Tuple[float, float]]
    bbox: Tuple[float, float, float, float]
    confidence: float
    engine: str
    order_idx: int = 1


@dataclass
class VisionResult:
    """Complete structured output from a VisionAI inference pass."""

    task_label: str
    task_token: str
    spoken_text: str
    detailed_breakdown: str
    objects: List[DetectedObject] = field(default_factory=list)
    ocr_items: List[OCRDetection] = field(default_factory=list)
    corridor_density: Dict[str, float] = field(default_factory=lambda: {"left": 0.0, "center": 0.0, "right": 0.0})
    quality: Optional[ImageQualityReport] = None
    raw_image: Optional[Image.Image] = None
    enhanced_image: Optional[Image.Image] = None
    inference_latency: float = 0.0
    engine_used: str = "Florence-2-base"
    mean_confidence: float = 0.0


def _clean_text_token(text: str) -> str:
    """Strip residual Florence-2 special tokens like <s>, </s>, <pad>."""
    cleaned = re.sub(r"</?(?:s|pad|unk|ground|obj)>", "", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()


def classify_semantic_role(label: str) -> str:
    """Categorize detected object labels into assistive navigation roles."""
    low = (label or "").lower()
    if any(k in low for k in ("stair", "step", "cone", "curb", "hole", "fire", "warning", "caution", "car", "truck", "bike", "vehicle", "traffic")):
        return "Hazard"
    if any(k in low for k in ("person", "man", "woman", "child", "pedestrian", "face")):
        return "Person"
    if any(k in low for k in ("sign", "exit", "door", "gate", "window", "crosswalk")):
        return "Waypoint"
    if any(k in low for k in ("chair", "table", "desk", "bench", "sofa", "couch", "bed", "cabinet", "box")):
        return "Obstacle"
    return "Object"


def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / (area_a + area_b - inter)


def _bbox_ios(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Compute Intersection-over-Smaller-Area to catch word boxes nested inside line boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    if inter <= 0.0:
        return 0.0
    smaller = min(max(1e-6, (ax2 - ax1) * (ay2 - ay1)), max(1e-6, (bx2 - bx1) * (by2 - by1)))
    return inter / smaller


def _quad_to_bbox(quad: List[Tuple[float, float]]) -> Tuple[float, float, float, float]:
    xs = [pt[0] for pt in quad]
    ys = [pt[1] for pt in quad]
    return (min(xs), min(ys), max(xs), max(ys))


def enrich_object_spatial(
    label: str,
    bbox: Tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    confidence: float = 0.85,
    source: str = "OD",
    polygon: Optional[List[float]] = None,
) -> DetectedObject:
    """Compute clock-face bearing, 3x3 zone, polar angle, and relative proximity tier."""
    w = max(1.0, float(img_w))
    h = max(1.0, float(img_h))
    x1, y1, x2, y2 = bbox
    x1 = float(np.clip(x1, 0.0, w))
    x2 = float(np.clip(x2, 0.0, w))
    y1 = float(np.clip(y1, 0.0, h))
    y2 = float(np.clip(y2, 0.0, h))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    cx_norm = ((x1 + x2) * 0.5) / w
    cy_norm = ((y1 + y2) * 0.5) / h
    bottom_norm = y2 / h
    area_ratio = ((x2 - x1) * (y2 - y1)) / (w * h)

    if cx_norm < 0.333:
        zone_h = "left"
    elif cx_norm < 0.666:
        zone_h = "center"
    else:
        zone_h = "right"

    if cy_norm < 0.333:
        zone_v = "upper"
    elif cy_norm < 0.666:
        zone_v = "middle"
    else:
        zone_v = "lower"

    if cx_norm < 0.18:
        clock_bearing = "10 o'clock (far left)"
    elif cx_norm < 0.36:
        clock_bearing = "11 o'clock (left)"
    elif cx_norm < 0.64:
        clock_bearing = "12 o'clock (center)"
    elif cx_norm < 0.82:
        clock_bearing = "1 o'clock (right)"
    else:
        clock_bearing = "2 o'clock (far right)"

    angle_deg = float(np.clip((cx_norm - 0.5) * 80.0, -40.0, 40.0))

    # Relative monocular proximity heuristic combining apparent size and ground-plane elevation
    if area_ratio >= 0.18 or (bottom_norm >= 0.85 and area_ratio >= 0.055):
        proximity_tier = "Near"
        est_distance_m = float(np.clip(1.5 - min(0.9, area_ratio * 2.2), 0.55, 1.45))
    elif area_ratio >= 0.04 or bottom_norm >= 0.68:
        proximity_tier = "Mid"
        est_distance_m = float(np.clip(3.1 - min(1.5, area_ratio * 8.0), 1.5, 3.0))
    else:
        proximity_tier = "Far"
        est_distance_m = float(np.clip(5.2 - min(2.0, area_ratio * 45.0), 3.1, 5.4))

    return DetectedObject(
        label=_clean_text_token(label),
        bbox=(x1, y1, x2, y2),
        confidence=float(np.clip(confidence, 0.05, 0.99)),
        source=source,
        zone_h=zone_h,
        zone_v=zone_v,
        clock_bearing=clock_bearing,
        angle_deg=angle_deg,
        area_ratio=area_ratio,
        proximity_tier=proximity_tier,
        est_distance_m=round(est_distance_m, 1),
        polygon=polygon,
    )


def deduplicate_objects(objects: List[DetectedObject], iou_thresh: float = 0.68) -> List[DetectedObject]:
    """Apply label-aware NMS and prune overly generic full-frame background boxes."""
    if not objects:
        return []

    has_focused = any(o.area_ratio < 0.78 for o in objects)
    filtered = [o for o in objects if o.label and not (has_focused and o.area_ratio > 0.94)]
    if not filtered:
        filtered = [o for o in objects if o.label]

    # Sort highest richness / confidence first (prefer Dense/Search descriptive labels when IoU overlaps)
    source_rank = {"Search": 3, "Dense": 2, "Grounded": 2, "OD": 1}
    filtered.sort(key=lambda o: (source_rank.get(o.source, 0), len(o.label), o.confidence), reverse=True)

    kept: List[DetectedObject] = []
    for cand in filtered:
        duplicate = False
        for existing in kept:
            iou = _bbox_iou(cand.bbox, existing.bbox)
            same_name = cand.label.lower() == existing.label.lower()
            name_overlap = (
                cand.label.lower() in existing.label.lower()
                or existing.label.lower() in cand.label.lower()
            )
            if iou >= iou_thresh and (same_name or name_overlap or iou >= 0.78):
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def sort_ocr_reading_order(items: List[OCRDetection]) -> List[OCRDetection]:
    """Cluster OCR boxes into visual lines and sort top-to-bottom, left-to-right."""
    if not items:
        return []
    heights = [max(8.0, it.bbox[3] - it.bbox[1]) for it in items]
    line_tol = max(12.0, float(np.median(heights)) * 0.55)

    # Sort primarily by y_center, then group adjacent rows
    by_y = sorted(items, key=lambda it: (it.bbox[1] + it.bbox[3]) * 0.5)
    rows: List[List[OCRDetection]] = []
    for item in by_y:
        yc = (item.bbox[1] + item.bbox[3]) * 0.5
        if not rows:
            rows.append([item])
            continue
        prev_row_yc = float(np.mean([(x.bbox[1] + x.bbox[3]) * 0.5 for x in rows[-1]]))
        if abs(yc - prev_row_yc) <= line_tol:
            rows[-1].append(item)
        else:
            rows.append([item])

    ordered: List[OCRDetection] = []
    idx = 1
    for row in rows:
        row.sort(key=lambda it: it.bbox[0])
        for it in row:
            it.order_idx = idx
            ordered.append(it)
            idx += 1
    return ordered


def format_spatial_summary(objects: List[DetectedObject], include_bearing: bool = True) -> str:
    """Convert structured DetectedObject list into clear spoken assistive language."""
    if not objects:
        return "No specific objects identified in the current view."

    # Group by (label, zone_h) while retaining closest proximity
    prioritized = sorted(objects, key=lambda o: (o.proximity_tier != "Near", -o.area_ratio))
    phrases: List[str] = []
    seen = set()
    for obj in prioritized:
        key = (obj.label.lower(), obj.zone_h)
        if key in seen:
            continue
        seen.add(key)
        if include_bearing:
            phrases.append(f"{obj.label} at {obj.clock_bearing} ({obj.proximity_tier.lower()} range)")
        else:
            phrases.append(f"{obj.label} on the {obj.zone_h}")
        if len(phrases) >= 6:
            break

    if len(phrases) == 1:
        return f"I detect {phrases[0]}."
    if len(phrases) <= 4:
        return "I detect " + ", ".join(phrases[:-1]) + f", and {phrases[-1]}."
    extra = len(objects) - len(phrases)
    tail = f" plus {extra} more items" if extra > 0 else ""
    return "I detect " + ", ".join(phrases[:5]) + tail + "."


class VisionEngine:
    """Thread-safe multimodal inference engine managing Florence-2 + RapidOCR."""

    def __init__(self) -> None:
        self.model: Optional[AutoModelForCausalLM] = None
        self.processor: Optional[AutoProcessor] = None
        self.ocr_engine: Optional[Any] = None
        self.lock = threading.Lock()
        self.model_loaded = threading.Event()
        self.warmup_done = threading.Event()
        self.load_source = "unloaded"

    def load(self) -> None:
        """Load Florence-2 (local cache first) and RapidOCR ONNX models."""
        print("[*] Loading VisionAI Multimodal Engine (Florence-2 + PP-OCRv4 ONNX)...")
        if DEVICE == "cpu":
            torch.set_num_threads(min(8, os.cpu_count() or 4))

        for local_only in (True, False):
            try:
                loaded_model = (
                    AutoModelForCausalLM.from_pretrained(
                        CONFIG.MODEL_NAME,
                        trust_remote_code=True,
                        torch_dtype=DTYPE,
                        local_files_only=local_only,
                    )
                    .to(DEVICE)
                    .eval()
                )
                self._configure_generation_defaults(loaded_model)
                loaded_proc = AutoProcessor.from_pretrained(
                    CONFIG.MODEL_NAME,
                    trust_remote_code=True,
                    local_files_only=local_only,
                )
                self.model = loaded_model
                self.processor = loaded_proc
                self.load_source = "Local Cache" if local_only else "Hugging Face Hub"
                print(f"[OK] Florence-2 loaded from {self.load_source} on {DEVICE.upper()}")
                break
            except Exception as exc:
                if local_only:
                    print(f"[*] Local cache check: {exc}. Trying online download...")
                else:
                    print(f"[ERROR] Florence-2 loading failed: {exc}")
                    raise

        if RapidOCR is not None:
            try:
                self.ocr_engine = RapidOCR()
                print("[OK] RapidOCR PP-OCRv4 ONNX engine ready")
            except Exception as exc:
                print(f"[WARN] RapidOCR initialization failed (using Florence-2 OCR only): {exc}")
                self.ocr_engine = None

        self.model_loaded.set()

    @staticmethod
    def _configure_generation_defaults(loaded_model: AutoModelForCausalLM) -> None:
        if getattr(loaded_model, "generation_config", None):
            loaded_model.generation_config.early_stopping = False
        lm = getattr(loaded_model, "language_model", None)
        if lm is not None and getattr(lm, "generation_config", None):
            lm.generation_config.early_stopping = False

    def warmup_async(self) -> None:
        """Run a lightweight warmup pass in background thread to prime kernels."""
        def _worker() -> None:
            if self.model is None or self.processor is None:
                return
            try:
                dummy = Image.new("RGB", (224, 224), 128)
                self._run_florence(dummy, "<CAPTION>", "<CAPTION>", num_beams=1, max_new_tokens=10)
                if self.ocr_engine is not None:
                    self.ocr_engine(np.asarray(dummy))
                self.warmup_done.set()
                print("[OK] Multimodal vision kernels warmed up and ready")
            except Exception as exc:
                print(f"[WARN] Warmup note: {exc}")

        threading.Thread(target=_worker, daemon=True, name="vai-warmup").start()

    def _run_florence(
        self,
        image: Image.Image,
        prompt_text: str,
        parse_task: str,
        num_beams: int = 3,
        max_new_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute a single Florence-2 forward pass cleanly under inference lock."""
        if self.model is None or self.processor is None:
            raise RuntimeError("Vision model is still loading.")

        tokens_limit = max_new_tokens or CONFIG.MAX_NEW_TOKENS.get(parse_task, 160)
        is_pure_caption = parse_task in ("<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>")

        raw_inputs = self.processor(text=prompt_text, images=image, return_tensors="pt")
        inputs = {
            k: (v.to(DEVICE, dtype=DTYPE) if torch.is_floating_point(v) else v.to(DEVICE))
            for k, v in raw_inputs.items()
        }

        gen_kwargs: Dict[str, Any] = {
            "input_ids": inputs["input_ids"],
            "pixel_values": inputs["pixel_values"],
            "max_new_tokens": tokens_limit,
            "do_sample": False,
            "num_beams": max(1, int(num_beams)),
            "use_cache": True,
        }
        if num_beams > 1:
            gen_kwargs["early_stopping"] = True
            if is_pure_caption:
                gen_kwargs["no_repeat_ngram_size"] = 3

        with self.lock, torch.inference_mode():
            output_ids = self.model.generate(**gen_kwargs)

        raw_decoded = self.processor.batch_decode(output_ids, skip_special_tokens=False)[0]
        return self.processor.post_process_generation(
            raw_decoded,
            task=parse_task,
            image_size=(image.width, image.height),
        )

    def _run_rapidocr(self, image: Image.Image) -> List[OCRDetection]:
        """Run RapidOCR PP-OCRv4 ONNX with optional upscaling on smaller frames."""
        if self.ocr_engine is None:
            return []
        w, h = image.size
        scale = 1.0
        target_img = image
        if max(w, h) < 960:
            scale = min(1.8, 960.0 / max(1, max(w, h)))
            target_img = image.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)

        arr = np.asarray(target_img)
        raw_res, _ = self.ocr_engine(arr)
        detections: List[OCRDetection] = []
        if not raw_res:
            return detections

        for entry in raw_res:
            if not entry or len(entry) < 3:
                continue
            pts, text, conf = entry[0], str(entry[1]).strip(), float(entry[2])
            if not text or conf < 0.35:
                continue
            quad = [(float(pt[0]) / scale, float(pt[1]) / scale) for pt in pts]
            detections.append(
                OCRDetection(
                    text=text,
                    quad_box=quad,
                    bbox=_quad_to_bbox(quad),
                    confidence=conf,
                    engine="PP-OCRv4",
                )
            )
        return detections

    def _run_florence_ocr_regions(self, image: Image.Image, num_beams: int) -> List[OCRDetection]:
        """Run Florence-2 <OCR_WITH_REGION> for contextual & stylized scene text."""
        parsed = self._run_florence(
            image,
            "<OCR_WITH_REGION>",
            "<OCR_WITH_REGION>",
            num_beams=num_beams,
        ).get("<OCR_WITH_REGION>", {})
        quads = parsed.get("quad_boxes", []) or []
        labels = parsed.get("labels", []) or []

        detections: List[OCRDetection] = []
        for q, lbl in zip(quads, labels):
            clean = _clean_text_token(lbl)
            if not clean or len(q) < 8:
                continue
            quad = [(float(q[0]), float(q[1])), (float(q[2]), float(q[3])), (float(q[4]), float(q[5])), (float(q[6]), float(q[7]))]
            detections.append(
                OCRDetection(
                    text=clean,
                    quad_box=quad,
                    bbox=_quad_to_bbox(quad),
                    confidence=0.84,
                    engine="Florence-2",
                )
            )
        return detections

    def _run_hybrid_ocr(self, image: Image.Image, num_beams: int, hybrid: bool = True) -> Tuple[List[OCRDetection], str]:
        """
        Confidence-gated dual-engine OCR combining RapidOCR (PP-OCRv4 ONNX) and Florence-2.

        Runs fast PP-OCRv4 first; triggers Florence-2 <OCR_WITH_REGION> when RapidOCR
        yields sparse or low-confidence detections, then merges with IoS/substring deduplication.
        """
        rapid_items = self._run_rapidocr(image)
        rapid_conf = float(np.mean([r.confidence for r in rapid_items])) if rapid_items else 0.0
        florence_items: List[OCRDetection] = []

        need_florence = (
            not rapid_items
            or rapid_conf < 0.85
            or (hybrid and len(rapid_items) <= 1)
        )
        if need_florence and self.model is not None:
            florence_items = self._run_florence_ocr_regions(image, num_beams=max(1, min(2, num_beams)))

        merged: List[OCRDetection] = list(rapid_items)
        for f_item in florence_items:
            f_norm = re.sub(r"[^a-z0-9]+", "", f_item.text.lower())
            matched = False
            for r_item in merged:
                r_norm = re.sub(r"[^a-z0-9]+", "", r_item.text.lower())
                iou = _bbox_iou(f_item.bbox, r_item.bbox)
                ios = _bbox_ios(f_item.bbox, r_item.bbox)
                sim = SequenceMatcher(None, f_item.text.lower(), r_item.text.lower()).ratio()
                contained = bool(f_norm and r_norm and (f_norm in r_norm or r_norm in f_norm))
                if iou >= 0.25 or ios >= 0.45 or sim >= 0.70 or (contained and (ios >= 0.20 or len(f_norm) >= 4)):
                    if sim >= 0.65 or contained:
                        r_item.confidence = min(0.99, max(r_item.confidence, 0.90) + 0.04)
                        r_item.engine = "Fused"
                    matched = True
                    break
            if not matched:
                merged.append(f_item)

        if not merged and self.model is not None:
            raw_ocr = self._run_florence(image, "<OCR>", "<OCR>", num_beams=num_beams).get("<OCR>", "")
            cleaned = _clean_text_token(raw_ocr)
            if cleaned:
                w, h = image.size
                quad = [(w * 0.05, h * 0.05), (w * 0.95, h * 0.05), (w * 0.95, h * 0.95), (w * 0.05, h * 0.95)]
                merged.append(
                    OCRDetection(
                        text=cleaned,
                        quad_box=quad,
                        bbox=(w * 0.05, h * 0.05, w * 0.95, h * 0.95),
                        confidence=0.78,
                        engine="Florence-2",
                    )
                )

        ordered = sort_ocr_reading_order(merged)
        engines = sorted({it.engine for it in ordered})
        engine_str = " + ".join(engines) if engines else "PP-OCRv4 + Florence-2"
        return ordered, engine_str

    def _detect_objects_florence(
        self,
        image: Image.Image,
        num_beams: int,
        dense_fusion: bool = False,
    ) -> List[DetectedObject]:
        """Run <OD>, fuse <DENSE_REGION_CAPTION>, and fallback to caption grounding if sparse."""
        w, h = image.size
        od_raw = self._run_florence(image, "<OD>", "<OD>", num_beams=num_beams).get("<OD>", {})
        objects: List[DetectedObject] = []
        for lbl, box in zip(od_raw.get("labels", []), od_raw.get("bboxes", [])):
            if len(box) != 4:
                continue
            objects.append(
                enrich_object_spatial(lbl, tuple(box), w, h, confidence=0.88 if num_beams >= 2 else 0.81, source="OD")
            )

        if dense_fusion:
            dense_raw = self._run_florence(
                image, "<DENSE_REGION_CAPTION>", "<DENSE_REGION_CAPTION>", num_beams=max(1, min(2, num_beams))
            ).get("<DENSE_REGION_CAPTION>", {})
            for lbl, box in zip(dense_raw.get("labels", []), dense_raw.get("bboxes", [])):
                if len(box) != 4:
                    continue
                objects.append(
                    enrich_object_spatial(lbl, tuple(box), w, h, confidence=0.86, source="Dense")
                )

            deduped_so_far = deduplicate_objects(objects)
            if len(deduped_so_far) < 2:
                cap = self._run_florence(image, "<DETAILED_CAPTION>", "<DETAILED_CAPTION>", num_beams=max(1, min(2, num_beams))).get("<DETAILED_CAPTION>", "")
                grounded = self._ground_caption_phrases(image, _clean_text_token(cap))
                objects.extend(grounded)

        return deduplicate_objects(objects)

    def _ground_caption_phrases(self, image: Image.Image, caption: str) -> List[DetectedObject]:
        """Localize phrases from a natural caption onto bounding boxes."""
        if not caption or len(caption.split()) < 3:
            return []
        w, h = image.size
        res = self._run_florence(
            image,
            f"<CAPTION_TO_PHRASE_GROUNDING>{caption}",
            "<CAPTION_TO_PHRASE_GROUNDING>",
            num_beams=1,
        ).get("<CAPTION_TO_PHRASE_GROUNDING>", {})

        objects: List[DetectedObject] = []
        for lbl, box in zip(res.get("labels", []), res.get("bboxes", [])):
            if len(box) != 4:
                continue
            objects.append(enrich_object_spatial(lbl, tuple(box), w, h, confidence=0.87, source="Grounded"))
        return deduplicate_objects(objects)

    def _visual_search(
        self,
        image: Image.Image,
        query: str,
        num_beams: int,
        include_segmentation: bool = True,
    ) -> Tuple[List[DetectedObject], str]:
        """Locate and segment a user-requested object/phrase via open-vocab detection + segmentation."""
        clean_query = (query or "").strip() or "person or main object"
        w, h = image.size
        ov_res = self._run_florence(
            image,
            f"<OPEN_VOCABULARY_DETECTION>{clean_query}",
            "<OPEN_VOCABULARY_DETECTION>",
            num_beams=num_beams,
        ).get("<OPEN_VOCABULARY_DETECTION>", {})

        objects: List[DetectedObject] = []
        bboxes = ov_res.get("bboxes", []) or []
        labels = ov_res.get("bboxes_labels", []) or []

        poly_pts: Optional[List[float]] = None
        if include_segmentation and bboxes:
            seg_res = self._run_florence(
                image,
                f"<REFERRING_EXPRESSION_SEGMENTATION>{clean_query}",
                "<REFERRING_EXPRESSION_SEGMENTATION>",
                num_beams=max(1, min(2, num_beams)),
            ).get("<REFERRING_EXPRESSION_SEGMENTATION>", {})
            polys = seg_res.get("polygons", []) or []
            if polys and polys[0]:
                # Flatten first primary polygon sequence
                first_poly = polys[0][0] if isinstance(polys[0][0], list) else polys[0]
                if len(first_poly) >= 6:
                    poly_pts = [float(v) for v in first_poly]

        for idx, (box, lbl) in enumerate(zip(bboxes, labels)):
            if len(box) != 4:
                continue
            objects.append(
                enrich_object_spatial(
                    lbl or clean_query,
                    tuple(box),
                    w,
                    h,
                    confidence=0.90,
                    source="Search",
                    polygon=poly_pts if idx == 0 else None,
                )
            )

        objects = deduplicate_objects(objects)
        if not objects:
            return [], f"I searched for '{clean_query}', but could not locate it clearly in the current view."

        best = objects[0]
        spoken = (
            f"Found {best.label} at {best.clock_bearing}, {best.proximity_tier.lower()} range "
            f"(about {best.est_distance_m:.1f} meters), covering {best.area_ratio:.0%} of the frame."
        )
        if len(objects) > 1:
            spoken += f" Also spotted {len(objects) - 1} additional match."
        return objects, spoken

    def analyze(
        self,
        image: Image.Image,
        task_label: str,
        accuracy_profile: str = "High Accuracy (Beam-3 + Fusion)",
        enhancement_mode: str = "Auto Adaptive (CLAHE + Quality)",
        search_query: str = "",
    ) -> VisionResult:
        """Run full quality-gated, enhanced multimodal vision analysis."""
        resolved_label = TASK_ALIASES.get(task_label, task_label)
        task_token = TASKS.get(resolved_label, "<CAPTION>")
        profile = ACCURACY_PROFILES.get(accuracy_profile, ACCURACY_PROFILES["High Accuracy (Beam-3 + Fusion)"])
        num_beams = int(profile["num_beams"])
        max_dim = int(profile["max_dim"])

        t0 = time.time()
        raw_scaled = preprocess_image(image, max_dim=max_dim)
        quality = analyze_image_quality(raw_scaled)
        enhanced, applied_name = enhance_image(raw_scaled, mode=enhancement_mode, quality=quality, task_token=task_token)
        quality.enhancement_applied = applied_name
        corridors = corridor_edge_density(enhanced)

        objects: List[DetectedObject] = []
        ocr_items: List[OCRDetection] = []
        spoken_text = ""
        engine_used = f"Florence-2-base (Beam-{num_beams})"
        breakdown_lines: List[str] = []

        try:
            if task_token in ("<CAPTION>", "<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"):
                res = self._run_florence(enhanced, task_token, task_token, num_beams=num_beams)
                spoken_text = _clean_text_token(res.get(task_token, ""))
                if not spoken_text:
                    spoken_text = "I couldn't identify the scene clearly. Please try adjusting the camera angle."
                if profile["ground_captions"] and task_token in ("<DETAILED_CAPTION>", "<MORE_DETAILED_CAPTION>"):
                    objects = self._ground_caption_phrases(enhanced, spoken_text)
                    if objects:
                        engine_used += " + Phrase Grounding"

            elif task_token == "<OCR_HYBRID>":
                deskewed, skew_deg = estimate_and_correct_skew(enhanced)
                if abs(skew_deg) >= 1.8:
                    enhanced = deskewed
                    quality.enhancement_applied += f" + Deskew({skew_deg:+.1f}°)"
                ocr_items, ocr_eng = self._run_hybrid_ocr(
                    enhanced, num_beams=num_beams, hybrid=bool(profile["hybrid_ocr"])
                )
                engine_used = ocr_eng + (" + Deskew" if abs(skew_deg) >= 1.8 else "")
                if not ocr_items:
                    spoken_text = "No readable text or signs detected in the scene."
                else:
                    lines = [item.text for item in ocr_items]
                    joined = ". ".join(lines)
                    mean_c = float(np.mean([it.confidence for it in ocr_items])) * 100.0
                    spoken_text = f"Detected text ({mean_c:.0f}% confidence): {joined}"

            elif task_token == "<OD>":
                objects = self._detect_objects_florence(
                    enhanced, num_beams=num_beams, dense_fusion=bool(profile["dense_fusion"])
                )
                if not objects:
                    # Fallback to dense region captioning if <OD> returned nothing
                    w, h = enhanced.size
                    dense_fb = self._run_florence(
                        enhanced, "<DENSE_REGION_CAPTION>", "<DENSE_REGION_CAPTION>", num_beams=max(1, min(2, num_beams))
                    ).get("<DENSE_REGION_CAPTION>", {})
                    for lbl, box in zip(dense_fb.get("labels", []), dense_fb.get("bboxes", [])):
                        if len(box) == 4:
                            objects.append(enrich_object_spatial(lbl, tuple(box), w, h, confidence=0.80, source="Dense"))
                    objects = deduplicate_objects(objects)
                engine_used = "Florence-2 OD" + (" + Dense Fusion" if profile["dense_fusion"] else "")
                spoken_text = format_spatial_summary(objects, include_bearing=True)

            elif task_token == "<DENSE_REGION_CAPTION>":
                w, h = enhanced.size
                dense = self._run_florence(
                    enhanced, "<DENSE_REGION_CAPTION>", "<DENSE_REGION_CAPTION>", num_beams=num_beams
                ).get("<DENSE_REGION_CAPTION>", {})
                for lbl, box in zip(dense.get("labels", []), dense.get("bboxes", [])):
                    if len(box) == 4:
                        objects.append(enrich_object_spatial(lbl, tuple(box), w, h, confidence=0.87, source="Dense"))
                objects = deduplicate_objects(objects)
                engine_used = f"Florence-2 Dense Region (Beam-{num_beams})"
                spoken_text = format_spatial_summary(objects, include_bearing=True)

            elif task_token == "<NAV_HAZARD>":
                objects = self._detect_objects_florence(
                    enhanced, num_beams=max(1, min(2, num_beams)), dense_fusion=False
                )
                ocr_items = self._run_rapidocr(enhanced)
                engine_used = "Florence-2 Spatial + Corridor Edge Map" + (" + PP-OCRv4" if ocr_items else "")

                # Evaluate corridor safety
                near_objs = [o for o in objects if o.proximity_tier == "Near"]
                center_objs = [o for o in objects if o.zone_h == "center" and o.proximity_tier in ("Near", "Mid")]
                if center_objs:
                    c_desc = ", ".join(f"{o.label} ({o.proximity_tier.lower()})" for o in center_objs[:2])
                    path_msg = f"Caution ahead at 12 o'clock: {c_desc}."
                elif corridors["center"] > 9.5:
                    path_msg = "Center path shows high visual clutter; proceed carefully."
                else:
                    path_msg = "Center walking corridor appears relatively clear."

                side_notes = []
                for o in near_objs:
                    if o.zone_h != "center":
                        side_notes.append(f"{o.label} near you at {o.clock_bearing}")
                sign_note = ""
                if ocr_items:
                    sign_txt = " / ".join(it.text for it in ocr_items[:2])
                    sign_note = f" Visible sign text: {sign_txt}."

                parts = [path_msg]
                if side_notes:
                    parts.append("Nearby obstacles: " + ", ".join(side_notes[:3]) + ".")
                if sign_note:
                    parts.append(sign_note.strip())
                spoken_text = " ".join(parts)

            elif task_token == "<VISUAL_SEARCH>":
                objects, spoken_text = self._visual_search(
                    enhanced,
                    query=search_query,
                    num_beams=num_beams,
                    include_segmentation=bool(profile["include_segmentation"]),
                )
                engine_used = "Florence-2 Open-Vocab" + (
                    " + Pixel Segmentation" if profile["include_segmentation"] else ""
                )

            else:
                res = self._run_florence(enhanced, "<CAPTION>", "<CAPTION>", num_beams=num_beams)
                spoken_text = _clean_text_token(res.get("<CAPTION>", "")) or "Scene processed."

        except torch.cuda.OutOfMemoryError:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            spoken_text = "Vision model ran out of GPU memory. Switched recovery ready — please retry."
        except Exception as exc:
            print(f"[ERROR] Vision inference failed: {exc}")
            spoken_text = "Sorry, I encountered an error analyzing that image. Please try again."

        # Prepend quality warning only if critically blurry
        if quality.is_blurry and quality.sharpness_raw < 18.0 and not spoken_text.startswith("Sorry"):
            spoken_text = f"Note: the image is blurry. {spoken_text}"

        latency = time.time() - t0

        # Compute aggregate confidence score
        conf_values = [o.confidence for o in objects] + [c.confidence for c in ocr_items]
        if conf_values:
            mean_conf = float(np.mean(conf_values) * 100.0)
        else:
            # Caption confidence conditioned on image sharpness/exposure quality
            mean_conf = float(np.clip(68.0 + quality.quality_score * 0.28, 55.0, 96.0))

        # Structured Markdown Telemetry Breakdown
        breakdown_lines.append(
            f"**Engine:** `{engine_used}` · **Latency:** `{latency:.2f}s` · "
            f"**Quality Score:** `{quality.quality_score}/100` ({quality.enhancement_applied}) · "
            f"**Lighting:** `{quality.lighting_label}` · **Colors:** `{quality.dominant_colors}`"
        )
        if quality.advisory:
            breakdown_lines.append(f"> ⚠️ *{quality.advisory}*")

        if objects:
            breakdown_lines.append("\n#### 🎯 Spatial Detections")
            breakdown_lines.append("| Object | Bearing | Proximity | Est. Range | Frame Share | Confidence |")
            breakdown_lines.append("| :-- | :-- | :-: | :-: | :-: | :-: |")
            for obj in objects[:12]:
                role = classify_semantic_role(obj.label)
                breakdown_lines.append(
                    f"| **{obj.label}** (`{role}`) | {obj.clock_bearing} | `{obj.proximity_tier}` | "
                    f"~{obj.est_distance_m:.1f}m | {obj.area_ratio:.1%} | {obj.confidence:.0%} |"
                )

        if ocr_items:
            breakdown_lines.append("\n#### 📖 Extracted Text (Reading Order)")
            breakdown_lines.append("| # | Engine | Confidence | Text |")
            breakdown_lines.append("| :-: | :-: | :-: | :-- |")
            for item in ocr_items[:15]:
                safe_txt = item.text.replace("|", "-").replace("\n", " ")
                breakdown_lines.append(f"| {item.order_idx} | `{item.engine}` | `{item.confidence:.0%}` | {safe_txt} |")

        if task_token == "<NAV_HAZARD>":
            breakdown_lines.append(
                f"\n#### 🧭 Corridor Clutter Density\n"
                f"- **Left:** `{corridors['left']:.1f}%` · **Center:** `{corridors['center']:.1f}%` · **Right:** `{corridors['right']:.1f}%`"
            )

        return VisionResult(
            task_label=resolved_label,
            task_token=task_token,
            spoken_text=spoken_text,
            detailed_breakdown="\n".join(breakdown_lines),
            objects=objects,
            ocr_items=ocr_items,
            corridor_density=corridors,
            quality=quality,
            raw_image=raw_scaled,
            enhanced_image=enhanced,
            inference_latency=latency,
            engine_used=engine_used,
            mean_confidence=mean_conf,
        )
