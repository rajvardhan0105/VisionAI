"""
Adaptive Computer Vision preprocessing, image quality assessment, and
multi-signal perceptual scene-change detection for VisionAI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageEnhance

from visionai.config import CONFIG


@dataclass
class ImageQualityReport:
    """Quantitative visual quality diagnostics for an input frame."""

    sharpness_raw: float
    sharpness_score: float  # 0..100
    brightness: float  # 0..255
    contrast: float  # std dev of luminance
    edge_density: float  # 0..100 %
    quality_score: int  # 0..100
    is_blurry: bool
    is_low_light: bool
    is_overexposed: bool
    enhancement_applied: str = "None"
    advisory: str = ""
    dominant_colors: str = ""
    lighting_label: str = "Balanced"


@dataclass
class SceneDriftMetrics:
    """Multi-signal visual change metrics between consecutive frames."""

    dhash_dist: float
    color_dist: float
    structural_mad: float
    composite_drift: float
    similarity: float


def to_pil_image(image: Any) -> Image.Image:
    """Convert PIL Image or NumPy array cleanly to RGB PIL Image."""
    if isinstance(image, Image.Image):
        return image.convert("RGB") if image.mode != "RGB" else image
    arr = np.asarray(image)
    if arr.ndim == 2:
        return Image.fromarray(arr).convert("RGB")
    if arr.shape[2] == 4:
        return Image.fromarray(arr[:, :, :3]).convert("RGB")
    return Image.fromarray(arr.astype(np.uint8)).convert("RGB")


def preprocess_image(image: Image.Image, max_dim: int = CONFIG.MAX_DIM) -> Image.Image:
    """Normalize to RGB and resize preserving aspect ratio via Lanczos resampling."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    w, h = image.size
    if w <= 0 or h <= 0 or max(w, h) <= max_dim:
        return image
    scale = max_dim / max(w, h)
    new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
    return image.resize(new_size, Image.LANCZOS)


def analyze_image_quality(image: Image.Image) -> ImageQualityReport:
    """Evaluate frame sharpness, brightness, RMS contrast, and edge density."""
    rgb = np.asarray(preprocess_image(image, max_dim=512))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sharpness_score = float(np.clip((lap_var / 220.0) * 100.0, 0.0, 100.0))

    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))

    edges = cv2.Canny(gray, 80, 180)
    edge_density = float(np.mean(edges > 0) * 100.0)

    is_blurry = lap_var < CONFIG.BLUR_WARN_THRESHOLD
    is_low_light = brightness < CONFIG.DARK_LUMA_THRESHOLD
    is_overexposed = brightness > CONFIG.BRIGHT_LUMA_THRESHOLD

    # Composite quality index weighted for assistive reliability
    exposure_penalty = 0.0
    if is_low_light:
        exposure_penalty = min(30.0, (CONFIG.DARK_LUMA_THRESHOLD - brightness) * 0.65)
    elif is_overexposed:
        exposure_penalty = min(25.0, (brightness - CONFIG.BRIGHT_LUMA_THRESHOLD) * 0.6)

    contrast_score = float(np.clip((contrast / 58.0) * 100.0, 0.0, 100.0))
    raw_score = 0.48 * sharpness_score + 0.32 * contrast_score + 0.20 * min(100.0, edge_density * 6.5)
    quality_score = int(np.clip(round(raw_score - exposure_penalty), 5, 100))

    lighting_label = (
        "Dim / Low-Light" if is_low_light else ("Bright / Glare" if is_overexposed else "Well-Lit")
    )
    dominant_colors = describe_dominant_colors(rgb)

    advisories = []
    if is_blurry and lap_var < 22.0:
        advisories.append("Frame appears blurry; hold the camera steady for sharper accuracy.")
    if is_low_light:
        advisories.append("Low-light conditions detected; adaptive CLAHE illumination boost applied.")
    elif is_overexposed:
        advisories.append("Bright glare detected; highlights may reduce fine text clarity.")

    return ImageQualityReport(
        sharpness_raw=lap_var,
        sharpness_score=sharpness_score,
        brightness=brightness,
        contrast=contrast,
        edge_density=edge_density,
        quality_score=quality_score,
        is_blurry=is_blurry,
        is_low_light=is_low_light,
        is_overexposed=is_overexposed,
        advisory=" ".join(advisories),
        dominant_colors=dominant_colors,
        lighting_label=lighting_label,
    )


def describe_dominant_colors(rgb: np.ndarray, top_k: int = 2) -> str:
    """Summarize dominant human-friendly scene colors from downsampled HSV pixels."""
    small = cv2.resize(rgb, (48, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).reshape(-1, 3)

    names: list[str] = []
    for h, s, v in hsv:
        if v < 48:
            names.append("Black/Charcoal")
        elif s < 35:
            names.append("White/Light Gray" if v > 195 else "Gray")
        elif h < 10 or h >= 168:
            names.append("Red")
        elif h < 22:
            names.append("Orange")
        elif h < 34:
            names.append("Yellow")
        elif h < 78:
            names.append("Green")
        elif h < 102:
            names.append("Cyan/Teal")
        elif h < 130:
            names.append("Blue")
        elif h < 155:
            names.append("Purple")
        else:
            names.append("Pink")

    counts: Dict[str, int] = {}
    for n in names:
        counts[n] = counts.get(n, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
    return ", ".join(name for name, _ in ranked[:top_k])


def _apply_clahe_lab(rgb: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Enhance local contrast in LAB L-channel without distorting hues."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_ch)
    merged = cv2.merge((l_enh, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def _apply_gamma(rgb: np.ndarray, gamma: float) -> np.ndarray:
    """Apply fast LUT gamma correction (>1 brightens shadows)."""
    inv_gamma = 1.0 / max(0.1, gamma)
    table = np.array([((i / 255.0) ** inv_gamma) * 255.0 for i in range(256)], dtype=np.uint8)
    return cv2.LUT(rgb, table)


def _apply_unsharp_mask(rgb: np.ndarray, amount: float = 0.45, sigma: float = 1.2) -> np.ndarray:
    """Crisp edge enhancement helpful for distant objects and small OCR text."""
    blurred = cv2.GaussianBlur(rgb, (0, 0), sigmaX=sigma)
    sharpened = cv2.addWeighted(rgb, 1.0 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def enhance_image(
    image: Image.Image,
    mode: str = "Auto Adaptive (CLAHE + Quality)",
    quality: Optional[ImageQualityReport] = None,
    task_token: str = "<CAPTION>",
) -> Tuple[Image.Image, str]:
    """Apply adaptive enhancement tuned to scene lighting and vision task."""
    if quality is None:
        quality = analyze_image_quality(image)

    if mode == "Raw (No Enhancement)":
        return image, "Raw (Unmodified)"

    rgb = np.asarray(image)

    if mode == "OCR Sharpness Boost" or (
        mode == "Auto Adaptive (CLAHE + Quality)" and task_token in ("<OCR>", "<OCR_WITH_REGION>", "<OCR_HYBRID>")
    ):
        boosted = _apply_clahe_lab(rgb, clip_limit=2.4 if quality.is_low_light else 1.7)
        boosted = _apply_unsharp_mask(boosted, amount=0.55, sigma=1.1)
        label = "OCR CLAHE + Unsharp Mask"
        if quality.is_low_light:
            norm_b = max(quality.brightness / 255.0, 0.05)
            gamma = float(np.clip(np.log(norm_b) / np.log(0.48), 1.25, 2.8))
            boosted = _apply_gamma(boosted, gamma)
            label = f"Low-Light Gamma({gamma:.2f}) + OCR Sharpen"
        return Image.fromarray(boosted), label

    if mode == "Low-Light Boost (Gamma + CLAHE)" or (
        mode == "Auto Adaptive (CLAHE + Quality)" and quality.is_low_light
    ):
        norm_b = max(quality.brightness / 255.0, 0.05)
        gamma = float(np.clip(np.log(norm_b) / np.log(0.48), 1.25, 3.0))
        denoised = cv2.bilateralFilter(rgb, d=5, sigmaColor=28, sigmaSpace=28)
        brightened = _apply_gamma(denoised, gamma)
        clahe_img = _apply_clahe_lab(brightened, clip_limit=2.3)
        sharpened = _apply_unsharp_mask(clahe_img, amount=0.35, sigma=1.0)
        return Image.fromarray(sharpened), f"Gamma({gamma:.2f}) + LAB-CLAHE + Denoise"

    if quality.contrast < 40.0:
        clahe_img = _apply_clahe_lab(rgb, clip_limit=1.65)
        sharpened = _apply_unsharp_mask(clahe_img, amount=0.30, sigma=1.0)
        return Image.fromarray(sharpened), "Adaptive LAB-CLAHE (Low Contrast)"

    # Gentle polish for well-exposed standard frames
    enhanced = ImageEnhance.Contrast(image).enhance(1.06)
    enhanced = ImageEnhance.Sharpness(enhanced).enhance(1.08)
    return enhanced, "Balanced Contrast + Micro-Sharpen"


def auto_enhance(image: Image.Image) -> Image.Image:
    """Backward-compatible wrapper returning enhanced image with auto adaptive mode."""
    enhanced, _ = enhance_image(image, mode="Auto Adaptive (CLAHE + Quality)")
    return enhanced


def compute_hash(image: Image.Image, size: int = CONFIG.HASH_SIZE) -> bytes:
    """Compute 16x16 difference hash (dHash) for fast frame-to-frame comparison."""
    gray = np.asarray(image.resize((size + 1, size), Image.LANCZOS).convert("L"), dtype=np.uint8)
    diff = (gray[:, :-1] > gray[:, 1:]).astype(np.uint8).ravel()
    return diff.tobytes()


def hash_distance(a: Optional[bytes], b: Optional[bytes]) -> float:
    """Compute normalized Hamming distance between two dHashes in [0, 1]."""
    if a is None or b is None or len(a) != len(b):
        return 1.0
    return sum(x != y for x, y in zip(a, b)) / len(a)


def compute_scene_signature(image: Image.Image) -> Dict[str, Any]:
    """Compute multi-signal scene fingerprint (dHash + HSV color histogram + 32x32 luma thumb)."""
    dhash = compute_hash(image, size=CONFIG.HASH_SIZE)
    rgb_small = np.asarray(image.resize((64, 64), Image.BILINEAR))
    hsv = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    gray_thumb = cv2.cvtColor(rgb_small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gray_thumb = cv2.resize(gray_thumb, (32, 32), interpolation=cv2.INTER_AREA)
    return {
        "dhash": dhash,
        "hist": hist,
        "thumb": gray_thumb,
    }


def compare_scene_signatures(
    curr: Dict[str, Any],
    prev: Optional[Dict[str, Any]],
) -> SceneDriftMetrics:
    """Compare current and previous scene signatures into calibrated drift metrics."""
    if not prev:
        return SceneDriftMetrics(
            dhash_dist=1.0,
            color_dist=1.0,
            structural_mad=1.0,
            composite_drift=1.0,
            similarity=0.0,
        )

    d_dist = hash_distance(curr.get("dhash"), prev.get("dhash"))
    hist_curr = curr.get("hist")
    hist_prev = prev.get("hist")
    if hist_curr is not None and hist_prev is not None:
        c_dist = float(np.clip(cv2.compareHist(hist_curr, hist_prev, cv2.HISTCMP_BHATTACHARYYA), 0.0, 1.0))
    else:
        c_dist = d_dist

    t_curr = curr.get("thumb")
    t_prev = prev.get("thumb")
    if t_curr is not None and t_prev is not None:
        s_mad = float(np.clip(np.mean(np.abs(t_curr - t_prev)) * 2.5, 0.0, 1.0))
    else:
        s_mad = d_dist

    composite = float(np.clip(0.55 * d_dist + 0.25 * s_mad + 0.20 * c_dist, 0.0, 1.0))
    return SceneDriftMetrics(
        dhash_dist=d_dist,
        color_dist=c_dist,
        structural_mad=s_mad,
        composite_drift=composite,
        similarity=max(0.0, 1.0 - composite),
    )


def corridor_edge_density(image: Image.Image) -> Dict[str, float]:
    """Measure normalized visual obstacle/edge density across Left, Center, Right corridors."""
    rgb = np.asarray(preprocess_image(image, max_dim=480))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Focus slightly more on lower 70% where walking obstacles sit
    h, w = gray.shape
    roi = gray[int(h * 0.25) :, :]
    blurred = cv2.GaussianBlur(roi, (5, 5), 0)
    edges = cv2.Canny(blurred, 65, 160)

    third = max(1, w // 3)
    left = float(np.mean(edges[:, :third] > 0) * 100.0)
    center = float(np.mean(edges[:, third : 2 * third] > 0) * 100.0)
    right = float(np.mean(edges[:, 2 * third :] > 0) * 100.0)
    return {"left": left, "center": center, "right": right}


def estimate_and_correct_skew(image: Image.Image) -> Tuple[Image.Image, float]:
    """
    Detect dominant text-line skew angle (1.8°..22°) via morphological line clustering
    and return a gently deskewed copy for sharper OCR alignment.
    """
    rgb = np.asarray(image)
    h, w = rgb.shape[:2]
    if h < 64 or w < 64:
        return image, 0.0

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.convertScaleAbs(cv2.magnitude(grad_x, grad_y))
    _, thresh = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 3))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    max_area = float(h * w) * 0.12
    angles: list[float] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 150 or area > max_area:
            continue
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        if rw <= 1 or rh <= 1 or max(rw, rh) < 28 or min(rw, rh) < 4:
            continue
        aspect = max(rw, rh) / min(rw, rh)
        if aspect < 2.2:
            continue
        angle = float(rect[2])
        # Normalize angle relative to the long horizontal axis (works in OpenCV 4.x & 5.x)
        if rw < rh:
            angle = angle - 90.0
        while angle > 45.0:
            angle -= 90.0
        while angle < -45.0:
            angle += 90.0
        if abs(angle) <= 24.0:
            angles.append(angle)

    if len(angles) < 2:
        return image, 0.0

    median_angle = float(np.median(angles))
    spread = float(np.std(angles))
    if not (1.8 <= abs(median_angle) <= 22.0) or spread > 8.5:
        return image, 0.0

    center = (w * 0.5, h * 0.5)
    mat = cv2.getRotationMatrix2D(center, median_angle, 1.0)
    border_col = tuple(int(v) for v in np.median(rgb.reshape(-1, 3), axis=0))
    rotated = cv2.warpAffine(
        rgb,
        mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_col,
    )
    return Image.fromarray(rotated), round(median_angle, 2)

