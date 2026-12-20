"""
High-DPI Graphics, HUD overlay rendering, Standby Studio graphics,
2x2 Computer Vision diagnostic boards, luminance histograms,
and interactive Plotly radar & telemetry charts for VisionAI.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from PIL import Image, ImageDraw, ImageFont

from visionai.vision_engine import DetectedObject, OCRDetection, VisionResult, classify_semantic_role

# Cyber-Assistive Palette (RGB)
TIER_COLORS: Dict[str, Tuple[int, int, int]] = {
    "Near": (244, 63, 94),   # Coral Red
    "Mid": (34, 211, 238),   # Luminous Cyan
    "Far": (52, 211, 153),   # Emerald Mint
}
OCR_COLOR: Tuple[int, int, int] = (250, 204, 21)     # Amber Gold
SEG_COLOR: Tuple[int, int, int] = (192, 132, 252)    # Neon Violet


def _load_font(size: int = 15, bold: bool = True) -> ImageFont.ImageFont:
    """Load a crisp TrueType font on Windows/Linux with safe PIL fallback."""
    candidates = (
        [
            "C:/Windows/Fonts/seguisb.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _draw_corner_brackets(
    draw: ImageDraw.ImageDraw,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    thickness: int = 3,
) -> None:
    """Draw aerospace-grade HUD corner brackets around a bounding box."""
    rgba = (*color, 255)
    bw = max(10, min(28, (x2 - x1) // 4))
    bh = max(10, min(28, (y2 - y1) // 4))
    draw.line([(x1, y1 + bh), (x1, y1), (x1 + bw, y1)], fill=rgba, width=thickness)
    draw.line([(x2 - bw, y1), (x2, y1), (x2, y1 + bh)], fill=rgba, width=thickness)
    draw.line([(x1, y2 - bh), (x1, y2), (x1 + bw, y2)], fill=rgba, width=thickness)
    draw.line([(x2 - bw, y2), (x2, y2), (x2, y2 - bh)], fill=rgba, width=thickness)


def _corridor_status(density: float, has_near: bool) -> Tuple[str, Tuple[int, int, int]]:
    if has_near or density >= 11.0:
        return "CAUTION", (244, 63, 94)
    if density >= 6.5:
        return "MODERATE", (250, 204, 21)
    return "CLEAR", (52, 211, 153)


def render_standby_hud() -> Image.Image:
    """Render a sleek cyber-assistive standby HUD visual on initial app load."""
    w, h = 1120, 620
    canvas = Image.new("RGB", (w, h), (8, 14, 28))
    draw = ImageDraw.Draw(canvas, "RGBA")

    # Subtle radial glow & grid
    for gx in range(0, w, 56):
        draw.line([(gx, 0), (gx, h)], fill=(30, 41, 59, 95), width=1)
    for gy in range(0, h, 56):
        draw.line([(0, gy), (w, gy)], fill=(30, 41, 59, 95), width=1)

    # 3-zone spatial corridor vertical guides
    for frac in (0.333, 0.666):
        x_g = int(w * frac)
        for y_d in range(52, h - 78, 18):
            draw.line([(x_g, y_d), (x_g, min(h - 78, y_d + 9))], fill=(34, 211, 238, 110), width=2)

    # Concentric radar reticle in center
    cx, cy = w // 2, h // 2 - 12
    for r, alpha in [(85, 95), (165, 75), (245, 55)]:
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(34, 211, 238, alpha), width=2)
    draw.line([(cx - 32, cy), (cx + 32, cy)], fill=(56, 189, 248, 160), width=2)
    draw.line([(cx, cy - 32), (cx, cy + 32)], fill=(56, 189, 248, 160), width=2)

    # Center card badge
    card_w, card_h = 590, 154
    cx1, cy1 = cx - card_w // 2, cy - card_h // 2
    draw.rounded_rectangle(
        [cx1, cy1, cx1 + card_w, cy1 + card_h],
        radius=16,
        fill=(11, 18, 34, 235),
        outline=(34, 211, 238, 190),
        width=2,
    )
    _draw_corner_brackets(draw, cx1 - 6, cy1 - 6, cx1 + card_w + 6, cy1 + card_h + 6, (99, 102, 241), thickness=3)

    f_xl = _load_font(26)
    f_md = _load_font(15)
    f_sm = _load_font(13, bold=False)

    draw.text((cx1 + 28, cy1 + 22), "VISIONAI  //  HUD STANDBY", fill=(34, 211, 238, 255), font=f_xl)
    draw.text(
        (cx1 + 28, cy1 + 66),
        "Pipeline Ready: Florence-2 Beam-3  ·  PP-OCRv4  ·  Spatial Radar",
        fill=(226, 232, 240, 255),
        font=f_md,
    )
    draw.text(
        (cx1 + 28, cy1 + 102),
        "Upload an image, enable the webcam, or load a demo scene to begin.",
        fill=(148, 163, 184, 255),
        font=f_sm,
    )

    # Top & Bottom HUD bars with brand mark
    draw.rectangle([0, 0, w, 40], fill=(6, 11, 22, 230))
    draw.polygon([(14, 20), (24, 11), (34, 20), (24, 29)], fill=(34, 211, 238, 255))
    draw.polygon([(18, 20), (24, 15), (30, 20), (24, 25)], fill=(9, 18, 36, 255))
    draw.ellipse([22, 18, 26, 22], fill=(165, 180, 252, 255))
    draw.text((44, 11), "VISIONAI HUD  |  STATUS: STANDBY  |  CAMERA & UPLOAD READY  |  HOTKEYS: [D] [N] [O] [R] [V]", fill=(186, 230, 253, 255), font=f_md)
    draw.rectangle([0, h - 42, w, h], fill=(6, 11, 22, 230))
    draw.text((16, h - 29), "10-11h LEFT CORRIDOR            |            12h CENTER CORRIDOR            |            1-2h RIGHT CORRIDOR", fill=(148, 163, 184, 255), font=f_sm)

    return canvas


def render_standby_cv_board() -> Image.Image:
    """Render a sleek 2x2 placeholder diagnostic board on initial app load."""
    panel_w, panel_h = 520, 300
    gap = 18
    title_h = 36
    total_w = panel_w * 2 + gap * 3
    total_h = (panel_h + title_h) * 2 + gap * 3

    board = Image.new("RGB", (total_w, total_h), (8, 14, 28))
    draw = ImageDraw.Draw(board, "RGBA")
    f_t = _load_font(15)
    f_s = _load_font(13, bold=False)

    cards = [
        (0, 0, "1. Raw Camera / Input Frame", "Original RGB capture with sharpness & luminance metrics", (148, 163, 184)),
        (1, 0, "2. Adaptive CV Enhanced (Gamma + LAB-CLAHE)", "Dynamic low-light illumination recovery & edge unsharp mask", (34, 211, 238)),
        (0, 1, "3. Canny Edge Density & Corridor Obstacle Map", "Left / Center / Right obstacle density estimation", (250, 204, 21)),
        (1, 1, "4. Spatial Proximity & Saliency Depth-Cue Map", "Perspective ground-plane & detected object proximity heatmap", (244, 114, 182)),
    ]
    for col_i, row_i, title, desc, col in cards:
        x = gap + col_i * (panel_w + gap)
        y = gap + row_i * (panel_h + title_h + gap)
        draw.rounded_rectangle([x, y, x + panel_w, y + title_h + panel_h], radius=12, fill=(13, 21, 38, 255), outline=(30, 41, 59, 255), width=2)
        draw.ellipse([x + 12, y + 11, x + 22, y + 21], fill=(*col, 255))
        draw.text((x + 30, y + 8), title, fill=(241, 245, 249, 255), font=f_t)
        draw.rectangle([x + 10, y + title_h, x + panel_w - 10, y + title_h + panel_h - 10], fill=(9, 15, 28, 255), outline=(30, 41, 59, 180))
        draw.text((x + 28, y + title_h + panel_h // 2 - 12), desc, fill=(148, 163, 184, 255), font=f_s)

    return board


def render_hud_overlay(result: VisionResult) -> Optional[Image.Image]:
    """Render a high-DPI annotated AI Vision HUD with corner brackets, corridor gauges, & masks."""
    base = result.enhanced_image or result.raw_image
    if base is None:
        return render_standby_hud()

    orig_w, orig_h = base.size
    target_min_w = 1040
    scale = max(1.0, min(2.6, target_min_w / max(1, orig_w)))
    w, h = max(480, int(round(orig_w * scale))), max(320, int(round(orig_h * scale)))
    canvas = base.resize((w, h), Image.LANCZOS).convert("RGBA")

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ov_draw = ImageDraw.Draw(overlay)

    # 1. Subtle 3-zone spatial corridor guides
    x_left = int(w * 0.333)
    x_right = int(w * 0.666)
    for x_line in (x_left, x_right):
        for y_dash in range(48, max(49, h - 78), 18):
            ov_draw.line([(x_line, y_dash), (x_line, min(h - 78, y_dash + 9))], fill=(34, 211, 238, 95), width=1)

    # 2. Pixel segmentation polygons with glowing halo
    for obj in result.objects:
        if obj.polygon and len(obj.polygon) >= 6:
            pts = [
                (float(obj.polygon[i]) * scale, float(obj.polygon[i + 1]) * scale)
                for i in range(0, len(obj.polygon) - 1, 2)
            ]
            ov_draw.polygon(pts, fill=(*SEG_COLOR, 78), outline=(*SEG_COLOR, 240))

    # 3. Object bounding boxes (translucent fill)
    for obj in result.objects:
        x1, y1, x2, y2 = [int(round(v * scale)) for v in obj.bbox]
        col = TIER_COLORS.get(obj.proximity_tier, (34, 211, 238))
        ov_draw.rectangle([x1, y1, x2, y2], fill=(*col, 26), outline=(*col, 165), width=2)

    # 4. OCR Quadrilateral polygons
    for item in result.ocr_items:
        pts = [(pt[0] * scale, pt[1] * scale) for pt in item.quad_box]
        if len(pts) >= 3:
            ov_draw.polygon(pts, fill=(*OCR_COLOR, 38), outline=(*OCR_COLOR, 235))

    # 5. Top & bottom frosted obsidian HUD bars
    ov_draw.rectangle([0, 0, w, 42], fill=(6, 11, 22, 222))
    ov_draw.line([(0, 42), (w, 42)], fill=(34, 211, 238, 120), width=1)
    ov_draw.rectangle([0, h - 74, w, h], fill=(6, 11, 22, 224))
    ov_draw.line([(0, h - 74), (w, h - 74)], fill=(34, 211, 238, 100), width=1)

    canvas = Image.alpha_composite(canvas, overlay)
    draw = ImageDraw.Draw(canvas)

    font_sm = _load_font(13)
    font_hud = _load_font(15)

    q_score = result.quality.quality_score if result.quality else 0
    colors_str = result.quality.dominant_colors if result.quality else ""
    top_text = (
        f"VISIONAI HUD   |   {result.task_label}   |   {result.inference_latency:.2f}s   |   "
        f"Quality {q_score}/100   |   Conf {result.mean_confidence:.0f}%"
    )
    draw.ellipse([14, 15, 24, 25], fill=(52, 211, 153, 255))
    draw.text((32, 11), top_text, fill=(241, 245, 249, 255), font=font_hud)

    # 3-Corridor graphical clearance bars inside bottom HUD
    c = result.corridor_density
    zones = [
        ("left", "10-11h LEFT", 12, x_left - 8),
        ("center", "12h CENTER", x_left + 6, x_right - 6),
        ("right", "1-2h RIGHT", x_right + 8, w - 12),
    ]
    for z_key, z_lbl, zx1, zx2 in zones:
        dens = c.get(z_key, 0.0)
        has_near = any(o.zone_h == z_key and o.proximity_tier == "Near" for o in result.objects)
        status_txt, status_col = _corridor_status(dens, has_near)
        zx2_safe = max(zx1 + 70, zx2)
        draw.rounded_rectangle(
            [zx1, h - 68, zx2_safe, h - 32],
            radius=6,
            fill=(15, 23, 42, 230),
            outline=(*status_col, 210),
            width=1,
        )
        draw.text((zx1 + 8, h - 64), f"{z_lbl}: {status_txt}", fill=(*status_col, 255), font=font_sm)
        # Graphical meter bar inside pill
        bar_x1, bar_x2 = zx1 + 8, zx2_safe - 8
        bar_y1, bar_y2 = h - 42, h - 36
        draw.rounded_rectangle([bar_x1, bar_y1, bar_x2, bar_y2], radius=3, fill=(30, 41, 59, 255))
        fill_frac = min(1.0, max(0.06, dens / 18.0))
        fill_x2 = max(bar_x1 + 6, int(bar_x1 + (bar_x2 - bar_x1) * fill_frac))
        draw.rounded_rectangle([bar_x1, bar_y1, fill_x2, bar_y2], radius=3, fill=(*status_col, 255))

    bot_text = (
        f"Objects: {len(result.objects)}   ·   OCR Lines: {len(result.ocr_items)}   ·   "
        f"Colors: {colors_str or '--'}   ·   {result.engine_used}"
    )
    draw.text((14, h - 24), bot_text, fill=(186, 230, 253, 255), font=font_sm)

    # Corner brackets & collision-avoided pill labels
    placed_labels: List[Tuple[int, int, int, int]] = []
    safe_bottom = max(84, h - 80)

    for obj in result.objects:
        x1, y1, x2, y2 = [int(round(v * scale)) for v in obj.bbox]
        col = TIER_COLORS.get(obj.proximity_tier, (34, 211, 238))
        _draw_corner_brackets(draw, x1, y1, x2, y2, col, thickness=3)

        role = classify_semantic_role(obj.label)
        tag = f"{obj.label} [{role}] · {obj.proximity_tier} ~{obj.est_distance_m:.1f}m · {obj.confidence:.0%}"
        tb = draw.textbbox((0, 0), tag, font=font_sm)
        pad_l, pad_r, pad_y = 20, 10, 5
        tw = (tb[2] - tb[0]) + pad_l + pad_r
        th = (tb[3] - tb[1]) + pad_y * 2

        lx = max(6, min(w - tw - 6, x1))
        ly = y1 - th - 4 if y1 - th - 4 >= 46 else min(safe_bottom - th, y1 + 6)

        for px1, py1, px2, py2 in placed_labels:
            if not (lx + tw < px1 or lx > px2 or ly + th < py1 or ly > py2):
                ly = min(safe_bottom - th, py2 + 4)

        lx = max(6, lx)
        ly = max(46, ly)
        lx2 = max(lx + 8, min(w - 4, lx + tw))
        ly2 = max(ly + 8, min(safe_bottom, ly + th))

        placed_labels.append((lx, ly, lx2, ly2))
        draw.rounded_rectangle([lx, ly, lx2, ly2], radius=6, fill=(8, 14, 28, 240), outline=(*col, 255), width=2)
        cy_dot = (ly + ly2) // 2
        draw.ellipse([lx + 7, cy_dot - 4, lx + 15, cy_dot + 4], fill=(*col, 255))
        draw.text((lx + pad_l - tb[0], ly + pad_y - tb[1]), tag, fill=(248, 250, 252, 255), font=font_sm)

    for item in result.ocr_items:
        x1, y1, _, _ = [int(round(v * scale)) for v in item.bbox]
        badge = f"#{item.order_idx} · {item.confidence:.0%}"
        tb = draw.textbbox((0, 0), badge, font=font_sm)
        pad_x, pad_y = 7, 4
        tw = (tb[2] - tb[0]) + pad_x * 2
        th = (tb[3] - tb[1]) + pad_y * 2
        lx = max(6, min(w - tw - 6, x1))
        ly = max(46, min(safe_bottom - th, y1 - th - 4))
        lx2 = max(lx + 8, min(w - 4, lx + tw))
        ly2 = max(ly + 8, min(safe_bottom, ly + th))
        draw.rounded_rectangle([lx, ly, lx2, ly2], radius=5, fill=(8, 14, 28, 244), outline=(*OCR_COLOR, 255), width=1)
        draw.text((lx + pad_x - tb[0], ly + pad_y - tb[1]), badge, fill=(*OCR_COLOR, 255), font=font_sm)

    return canvas.convert("RGB")


def _compute_proximity_saliency_map(
    enh_rgb: np.ndarray, objects: List[DetectedObject], orig_size: Tuple[int, int]
) -> np.ndarray:
    """Synthesize a visual spatial proximity & gradient saliency depth-cue heatmap."""
    ph, pw = enh_rgb.shape[:2]
    gray = cv2.cvtColor(enh_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    y_grad = np.linspace(0.12, 0.72, ph, dtype=np.float32)[:, None]
    depth_cue = np.repeat(y_grad, pw, axis=1)

    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    saliency = np.abs(gray - blur)
    saliency = cv2.GaussianBlur(saliency, (15, 15), 0)
    if saliency.max() > 1e-4:
        saliency = saliency / saliency.max()
    depth_cue = np.clip(depth_cue * 0.65 + saliency * 0.35, 0.0, 1.0)

    ow, oh = max(1, orig_size[0]), max(1, orig_size[1])
    sx, sy = pw / ow, ph / oh
    obj_mask = np.zeros((ph, pw), dtype=np.float32)
    for obj in objects:
        x1 = int(np.clip(obj.bbox[0] * sx, 0, pw - 1))
        y1 = int(np.clip(obj.bbox[1] * sy, 0, ph - 1))
        x2 = int(np.clip(obj.bbox[2] * sx, x1 + 1, pw))
        y2 = int(np.clip(obj.bbox[3] * sy, y1 + 1, ph))
        val = 0.96 if obj.proximity_tier == "Near" else (0.68 if obj.proximity_tier == "Mid" else 0.38)
        obj_mask[y1:y2, x1:x2] = np.maximum(obj_mask[y1:y2, x1:x2], val)

    if obj_mask.max() > 0:
        obj_mask = cv2.GaussianBlur(obj_mask, (17, 17), 0)
        depth_cue = np.clip(np.maximum(depth_cue * 0.75, obj_mask), 0.0, 1.0)

    heat_bgr = cv2.applyColorMap((depth_cue * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(enh_rgb, 0.32, heat_rgb, 0.68, 0)

    # Draw subtle FAR -> NEAR legend strip in bottom-right corner
    bar_w, bar_h = 120, 12
    bx1, by1 = pw - bar_w - 14, ph - 26
    grad_bar = np.linspace(0, 255, bar_w, dtype=np.uint8)[None, :]
    grad_bar = np.repeat(grad_bar, bar_h, axis=0)
    bar_rgb = cv2.cvtColor(cv2.applyColorMap(grad_bar, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
    blended[by1 : by1 + bar_h, bx1 : bx1 + bar_w] = bar_rgb
    return blended


def render_cv_diagnostics_strip(result: VisionResult) -> Optional[Image.Image]:
    """Build a high-DPI 2x2 CV Diagnostic Board: Raw, Enhanced, Edge Map, & Depth-Cue Map."""
    raw = result.raw_image
    enh = result.enhanced_image
    if raw is None or enh is None:
        return render_standby_cv_board()

    panel_w, panel_h = 520, 300
    raw_rs = np.asarray(raw.resize((panel_w, panel_h), Image.LANCZOS))
    enh_rs = np.asarray(enh.resize((panel_w, panel_h), Image.LANCZOS))

    gray = cv2.cvtColor(enh_rs, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 60, 160)
    kernel = np.ones((7, 7), np.uint8)
    density_map = cv2.GaussianBlur(cv2.dilate(edges, kernel, iterations=1), (15, 15), 0)
    heat_bgr = cv2.applyColorMap(density_map, cv2.COLORMAP_INFERNO)
    heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
    bg_gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    panel3 = cv2.addWeighted(bg_gray, 0.35, heat_rgb, 0.85, 0)

    panel4 = _compute_proximity_saliency_map(enh_rs, result.objects, enh.size)

    gap = 18
    title_h = 38
    cell_h = panel_h + title_h
    total_w = panel_w * 2 + gap * 3
    total_h = cell_h * 2 + gap * 3 + 34
    board = Image.new("RGB", (total_w, total_h), (8, 14, 28))
    draw = ImageDraw.Draw(board, "RGBA")

    x1, x2 = gap, gap * 2 + panel_w
    y1, y2 = gap + title_h, gap * 2 + cell_h + title_h

    # Draw glass cards around each panel
    for cx, cy in [(x1, y1 - title_h), (x2, y1 - title_h), (x1, y2 - title_h), (x2, y2 - title_h)]:
        draw.rounded_rectangle([cx - 4, cy - 4, cx + panel_w + 4, cy + title_h + panel_h + 4], radius=12, fill=(13, 21, 38, 255), outline=(30, 41, 59, 255), width=2)

    board.paste(Image.fromarray(raw_rs), (x1, y1))
    board.paste(Image.fromarray(enh_rs), (x2, y1))
    board.paste(Image.fromarray(panel3), (x1, y2))
    board.paste(Image.fromarray(panel4), (x2, y2))

    draw = ImageDraw.Draw(board, "RGBA")
    font_title = _load_font(15)
    font_sub = _load_font(12)

    q = result.quality
    c = result.corridor_density
    headers = [
        (x1, y1 - title_h, "1. Raw Input Frame", (148, 163, 184)),
        (x2, y1 - title_h, f"2. Adaptive Enhanced ({q.enhancement_applied if q else 'Auto'})", (34, 211, 238)),
        (x1, y2 - title_h, "3. Canny Edge Density & Corridor Obstacle Map", (250, 204, 21)),
        (x2, y2 - title_h, "4. Spatial Proximity & Saliency Depth-Cue Map (FAR -> NEAR)", (244, 114, 182)),
    ]
    for hx, hy, text, dot_col in headers:
        draw.ellipse([hx + 10, hy + 11, hx + 20, hy + 21], fill=(*dot_col, 255))
        draw.text((hx + 28, hy + 7), text, fill=(241, 245, 249, 255), font=font_title)

    for frac in (0.333, 0.666):
        lx = int(x1 + panel_w * frac)
        draw.line([(lx, y2), (lx, y2 + panel_h)], fill=(34, 211, 238, 210), width=2)

    draw.text((x2 + panel_w - 135, y2 + panel_h - 42), "FAR          NEAR", fill=(248, 250, 252, 240), font=font_sub)

    footer_y = total_h - 26
    if q:
        draw.text(
            (x1, footer_y),
            f"Sharpness: {q.sharpness_score:.0f}/100  ·  Luma: {q.brightness:.0f}/255  ·  Contrast: {q.contrast:.1f}  ·  "
            f"Colors: {q.dominant_colors}  ·  Corridors L:{c.get('left',0):.1f}% C:{c.get('center',0):.1f}% R:{c.get('right',0):.1f}%",
            fill=(148, 163, 184, 255),
            font=font_sub,
        )
    return board


def build_histogram_plot(result: Optional[VisionResult] = None) -> go.Figure:
    """Plot Raw vs. Adaptive Enhanced grayscale luminance distribution (0..255)."""
    fig = go.Figure()
    if result is not None and result.raw_image is not None and result.enhanced_image is not None:
        raw_gray = cv2.cvtColor(np.asarray(result.raw_image.resize((320, 240))), cv2.COLOR_RGB2GRAY)
        enh_gray = cv2.cvtColor(np.asarray(result.enhanced_image.resize((320, 240))), cv2.COLOR_RGB2GRAY)
        bins = list(range(256))
        h_raw = cv2.calcHist([raw_gray], [0], None, [256], [0, 256]).ravel()
        h_enh = cv2.calcHist([enh_gray], [0], None, [256], [0, 256]).ravel()
        h_raw = h_raw / max(1.0, h_raw.sum()) * 100.0
        h_enh = h_enh / max(1.0, h_enh.sum()) * 100.0

        fig.add_trace(
            go.Scatter(
                x=bins,
                y=h_raw,
                mode="lines",
                fill="tozeroy",
                name="Raw Input Luminance",
                line=dict(color="#94a3b8", width=2),
                fillcolor="rgba(148, 163, 184, 0.18)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=bins,
                y=h_enh,
                mode="lines",
                fill="tozeroy",
                name=f"Enhanced ({result.quality.enhancement_applied if result.quality else 'Auto'})",
                line=dict(color="#22d3ee", width=2.4),
                fillcolor="rgba(34, 211, 238, 0.25)",
            )
        )
    else:
        fig.add_trace(go.Scatter(x=[0, 128, 255], y=[0, 0, 0], mode="lines", name="Awaiting capture", line=dict(color="#22d3ee")))

    fig.update_layout(
        title=dict(text="Luminance Distribution: Raw vs. Adaptive CLAHE", font=dict(color="#f1f5f9", size=14), x=0.5),
        xaxis=dict(title="Pixel Intensity (0 = Shadow, 255 = Highlight)", range=[0, 255], gridcolor="rgba(148,163,184,0.14)"),
        yaxis=dict(title="Pixel Share (%)", gridcolor="rgba(148,163,184,0.14)"),
        paper_bgcolor="#0b1222",
        plot_bgcolor="#080e1c",
        font=dict(color="#cbd5e1"),
        height=390,
        margin=dict(l=48, r=22, t=52, b=42),
        legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
    )
    return fig


def build_spatial_radar_plot(
    objects: Optional[List[DetectedObject]] = None,
    corridors: Optional[Dict[str, float]] = None,
) -> go.Figure:
    """Create an interactive Plotly Polar Spatial Radar showing object bearings & proximity."""
    fig = go.Figure()

    cone_angles = list(range(-42, 43, 2))
    fig.add_trace(
        go.Scatterpolar(
            r=[0.0] + [5.6] * len(cone_angles) + [0.0],
            theta=[0.0] + cone_angles + [0.0],
            mode="lines",
            fill="toself",
            fillcolor="rgba(34, 211, 238, 0.08)",
            line=dict(color="rgba(34, 211, 238, 0.45)", width=1.6, dash="dot"),
            name="Camera FOV Cone (±42°)",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatterpolar(
            r=[0.15],
            theta=[0],
            mode="markers+text",
            marker=dict(size=14, color="#22d3ee", symbol="triangle-up"),
            text=["YOU"],
            textposition="bottom center",
            textfont=dict(color="#e2e8f0", size=11),
            name="User / Camera",
            hovertext="User Position (0m)",
            hoverinfo="text",
        )
    )

    if objects:
        for tier, hex_col in [("Near", "#f43f5e"), ("Mid", "#22d3ee"), ("Far", "#34d399")]:
            subset = [o for o in objects if o.proximity_tier == tier]
            if not subset:
                continue
            fig.add_trace(
                go.Scatterpolar(
                    r=[o.est_distance_m for o in subset],
                    theta=[o.angle_deg for o in subset],
                    mode="markers+text",
                    marker=dict(
                        size=[max(14, min(34, 12 + o.area_ratio * 70)) for o in subset],
                        color=hex_col,
                        line=dict(color="#ffffff", width=1.6),
                        opacity=0.92,
                    ),
                    text=[o.label[:18] for o in subset],
                    textposition="top center",
                    textfont=dict(color="#f8fafc", size=11),
                    name=f"{tier} Range",
                    hovertext=[
                        f"<b>{o.label}</b><br>Bearing: {o.clock_bearing}<br>"
                        f"Est. Range: ~{o.est_distance_m:.1f}m ({o.proximity_tier})<br>"
                        f"Confidence: {o.confidence:.0%} | Area: {o.area_ratio:.1%}"
                        for o in subset
                    ],
                    hoverinfo="text",
                )
            )

    corridor_note = ""
    if corridors:
        corridor_note = (
            f" · L:{corridors.get('left',0):.0f}% C:{corridors.get('center',0):.0f}% R:{corridors.get('right',0):.0f}%"
        )

    fig.update_layout(
        title=dict(
            text=f"Assistive Spatial Radar (Ego-Centric FOV){corridor_note}",
            font=dict(color="#f1f5f9", size=14),
            x=0.5,
        ),
        paper_bgcolor="#0b1222",
        plot_bgcolor="#0b1222",
        font=dict(color="#cbd5e1"),
        height=390,
        margin=dict(l=30, r=30, t=52, b=30),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(color="#e2e8f0", size=11),
        ),
        polar=dict(
            bgcolor="#080e1c",
            sector=[35, 145],
            radialaxis=dict(
                range=[0, 5.8],
                tickvals=[1.5, 3.0, 4.5],
                ticktext=["1.5m Near", "3.0m Mid", "4.5m Far"],
                tickfont=dict(color="#94a3b8", size=10),
                gridcolor="rgba(148, 163, 184, 0.22)",
                linecolor="rgba(148, 163, 184, 0.22)",
            ),
            angularaxis=dict(
                direction="clockwise",
                rotation=90,
                tickvals=[-40, -20, 0, 20, 40],
                ticktext=["10h Left", "11h", "12h Center", "1h", "2h Right"],
                tickfont=dict(color="#cbd5e1", size=11),
                gridcolor="rgba(148, 163, 184, 0.18)",
            ),
        ),
    )
    return fig


def build_telemetry_charts(snapshot: Dict[str, Any]) -> Tuple[go.Figure, go.Figure]:
    """Generate live Plotly telemetry charts: (1) Latency & Drift Timeline, (2) Task & Object Analytics."""
    history = list(reversed(snapshot.get("history", [])))
    drift_log = list(snapshot.get("drift_log", []))

    fig1 = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=False,
        vertical_spacing=0.18,
        subplot_titles=("Inference vs. TTS Latency Timeline (Seconds)", "Realtime Frame Drift vs. Threshold (0.10)"),
    )

    if history:
        xs = [f"#{it['index']}" for it in history[-20:]]
        inf_lat = [float(it.get("latency_num", 0.0)) for it in history[-20:]]
        tts_lat = [float(it.get("tts_num", 0.0)) for it in history[-20:]]
        fig1.add_trace(go.Bar(x=xs, y=inf_lat, name="Vision Inference (s)", marker_color="#22d3ee"), row=1, col=1)
        fig1.add_trace(go.Bar(x=xs, y=tts_lat, name="TTS Audio (s)", marker_color="#818cf8"), row=1, col=1)
    else:
        fig1.add_trace(go.Bar(x=["Waiting"], y=[0], name="Vision Inference (s)", marker_color="#22d3ee"), row=1, col=1)

    if drift_log:
        dx = list(range(1, len(drift_log) + 1))
        d_vals = [d["composite"] for d in drift_log[-40:]]
        dx = dx[-len(d_vals) :]
        colors = ["#34d399" if d["skipped"] else "#f43f5e" for d in drift_log[-40:]]
        fig1.add_trace(
            go.Scatter(
                x=dx,
                y=d_vals,
                mode="lines+markers",
                name="Composite Drift",
                line=dict(color="#fbbf24", width=2),
                marker=dict(color=colors, size=8),
            ),
            row=2,
            col=1,
        )
        fig1.add_hline(y=0.10, line_dash="dash", line_color="#ef4444", annotation_text="Threshold 0.10", row=2, col=1)
    else:
        fig1.add_trace(go.Scatter(x=[0], y=[0], mode="lines", name="Composite Drift", line=dict(color="#fbbf24")), row=2, col=1)

    fig1.update_layout(
        barmode="stack",
        paper_bgcolor="#0b1222",
        plot_bgcolor="#080e1c",
        font=dict(color="#e2e8f0"),
        height=400,
        margin=dict(l=45, r=20, t=45, b=35),
        legend=dict(orientation="h", y=-0.14, x=0.5, xanchor="center"),
    )
    fig1.update_xaxes(gridcolor="rgba(148,163,184,0.14)")
    fig1.update_yaxes(gridcolor="rgba(148,163,184,0.14)")

    fig2 = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "domain"}, {"type": "xy"}]],
        subplot_titles=("Vision Mode Distribution", "Top Detected Objects / Classes"),
    )

    task_counts = Counter(it.get("task", "Other") for it in history)
    if task_counts:
        fig2.add_trace(
            go.Pie(
                labels=list(task_counts.keys()),
                values=list(task_counts.values()),
                hole=0.52,
                marker=dict(colors=["#22d3ee", "#818cf8", "#34d399", "#fbbf24", "#f472b6", "#fb7185"]),
            ),
            row=1,
            col=1,
        )
    else:
        fig2.add_trace(go.Pie(labels=["No Captures Yet"], values=[1], hole=0.52, marker=dict(colors=["#1e293b"])), row=1, col=1)

    obj_counts = snapshot.get("object_counts", {})
    if obj_counts:
        top_items = sorted(obj_counts.items(), key=lambda kv: kv[1], reverse=True)[:8]
        fig2.add_trace(
            go.Bar(
                x=[kv[1] for kv in top_items],
                y=[kv[0] for kv in top_items],
                orientation="h",
                marker_color="#34d399",
                name="Count",
            ),
            row=1,
            col=2,
        )
    else:
        fig2.add_trace(go.Bar(x=[0], y=["No Objects Yet"], orientation="h", marker_color="#1e293b"), row=1, col=2)

    fig2.update_layout(
        paper_bgcolor="#0b1222",
        plot_bgcolor="#080e1c",
        font=dict(color="#e2e8f0"),
        height=330,
        margin=dict(l=30, r=20, t=45, b=30),
        showlegend=False,
    )
    return fig1, fig2


def build_benchmark_chart(bench_rows: List[Dict[str, Any]]) -> go.Figure:
    """Render comparative accuracy & latency chart for the Benchmark & Evaluation Lab."""
    if not bench_rows:
        fig = go.Figure()
        fig.update_layout(
            title="Run Live Accuracy Benchmark to Compare Baseline v1 vs. Enhanced v2",
            paper_bgcolor="#0b1222",
            plot_bgcolor="#080e1c",
            font=dict(color="#e2e8f0"),
            height=330,
        )
        return fig

    scenarios = [r["scenario"] for r in bench_rows]
    v1_scores = [r["baseline_score"] for r in bench_rows]
    v2_scores = [r["enhanced_score"] for r in bench_rows]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="v1 Baseline (Raw + Beam-1 / Single Engine)",
            x=scenarios,
            y=v1_scores,
            marker_color="#475569",
            text=[f"{v:.1f}%" for v in v1_scores],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            name="v2 Enhanced (Adaptive CLAHE + Deskew + Hybrid Fusion)",
            x=scenarios,
            y=v2_scores,
            marker_color="#22d3ee",
            text=[f"{v:.1f}%" for v in v2_scores],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Quantitative Accuracy Comparison: VisionAI v1 Baseline vs. v2 Enhanced",
        barmode="group",
        yaxis=dict(title="Accuracy / Recall (%)", range=[0, 108], gridcolor="rgba(148,163,184,0.18)"),
        xaxis=dict(gridcolor="rgba(148,163,184,0.1)"),
        paper_bgcolor="#0b1222",
        plot_bgcolor="#080e1c",
        font=dict(color="#e2e8f0"),
        height=360,
        margin=dict(l=45, r=20, t=55, b=45),
        legend=dict(orientation="h", y=-0.20, x=0.5, xanchor="center"),
    )
    return fig
