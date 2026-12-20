"""
=====================================================================================
  VISIONAI -- Multimodal Assistive Vision Studio

  Keyboard Shortcuts:
    D = Describe Now  |  R = Toggle Realtime  |  N = Navigation Scan  |  O = Hybrid OCR
    P = Repeat Last   |  Esc = Stop All       |  V = Voice Assistant
=====================================================================================
"""

from __future__ import annotations

import html
import os
import socket
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Optional, Tuple

# Ensure local project root is importable and config sets env flags BEFORE importing gradio/transformers
_APP_ROOT = Path(__file__).resolve().parent
if str(_APP_ROOT) not in sys.path:
    sys.path.insert(0, str(_APP_ROOT))

print("[1/4] Booting VisionAI (loading UI & multimodal AI libraries)...", flush=True)

from visionai.config import (
    ACCURACY_PROFILES,
    CONFIG,
    DEVICE,
    DTYPE,
    ENHANCEMENT_MODES,
    TASKS,
    TASK_ALIASES,
    TASK_DESCRIPTIONS,
    VOICE_MAP,
)

import gradio as gr
import numpy as np

from visionai.audio_engine import AUDIO_QUEUE, resolve_voice_choice, text_to_speech
from visionai.benchmark import create_demo_scene, run_live_accuracy_benchmark
from visionai.graphics import (
    build_benchmark_chart,
    build_histogram_plot,
    build_spatial_radar_plot,
    build_telemetry_charts,
    render_cv_diagnostics_strip,
    render_hud_overlay,
    render_standby_cv_board,
    render_standby_hud,
)
from visionai.preprocessing import (
    compare_scene_signatures,
    compute_scene_signature,
    preprocess_image,
    to_pil_image,
)
from visionai.state import APP_STATE
from visionai.ui_assets import (
    ARCHITECTURE_SVG_HTML,
    CSS,
    HEAD_SCRIPTS,
    build_visionai_theme,
)
from visionai.vision_engine import VisionEngine, VisionResult

print(f"[2/4] Initializing VisionEngine on {DEVICE.upper()} ({DTYPE})...", flush=True)

# Initialize and warm up multimodal engine (Florence-2 + RapidOCR PP-OCRv4)
VISION_ENGINE = VisionEngine()
VISION_ENGINE.load()
VISION_ENGINE.warmup_async()


# ---------------------------------------------------------------------------
#  NETWORK & UI HELPERS
# ---------------------------------------------------------------------------

def pick_available_port(host: str, preferred_port: int, scan_count: int = 20) -> int:
    """Return preferred_port if free, otherwise scan ahead so startup never crashes on busy ports."""
    bind_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    for offset in range(scan_count):
        candidate = preferred_port + offset
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((bind_host, candidate))
            if offset > 0:
                print(f"[Server] Port {preferred_port} busy; switched cleanly to port {candidate}")
            return candidate
        except OSError:
            continue
        finally:
            sock.close()
    return preferred_port


def _status_html(msg: str, tts: str = "idle") -> str:
    safe_msg = html.escape(msg)
    return f'<div id="vai-status" data-tts="{tts}" role="status" aria-live="polite">{safe_msg}</div>'


def _diag_strip_html(result: Optional[VisionResult] = None) -> str:
    if result is None or result.quality is None:
        return """
        <div class="vai-diag-pill-row">
            <div class="vai-diag-pill"><div class="vai-diag-pill-label">Input Quality</div><div class="vai-diag-pill-val">Ready</div></div>
            <div class="vai-diag-pill"><div class="vai-diag-pill-label">Sharpness</div><div class="vai-diag-pill-val">--</div></div>
            <div class="vai-diag-pill"><div class="vai-diag-pill-label">Mean Confidence</div><div class="vai-diag-pill-val">--</div></div>
            <div class="vai-diag-pill"><div class="vai-diag-pill-label">Colors &amp; Lighting</div><div class="vai-diag-pill-val">--</div></div>
            <div class="vai-diag-pill"><div class="vai-diag-pill-label">Active Pipeline</div><div class="vai-diag-pill-val">Standby</div></div>
        </div>
        """
    q = result.quality
    q_color = "#10b981" if q.quality_score >= 70 else ("#f59e0b" if q.quality_score >= 45 else "#ef4444")
    blur_badge = "Blur Warn" if q.is_blurry else "Sharp"
    light_badge = "Low-Light" if q.is_low_light else ("Glare" if q.is_overexposed else "Balanced")
    return f"""
    <div class="vai-diag-pill-row">
        <div class="vai-diag-pill">
            <div class="vai-diag-pill-label">Input Quality</div>
            <div class="vai-diag-pill-val" style="color:{q_color};">{q.quality_score}/100 ({light_badge})</div>
        </div>
        <div class="vai-diag-pill">
            <div class="vai-diag-pill-label">Sharpness</div>
            <div class="vai-diag-pill-val">{q.sharpness_score:.0f}/100 · {blur_badge}</div>
        </div>
        <div class="vai-diag-pill">
            <div class="vai-diag-pill-label">Mean Confidence</div>
            <div class="vai-diag-pill-val" style="color:#38bdf8;">{result.mean_confidence:.0f}%</div>
        </div>
        <div class="vai-diag-pill">
            <div class="vai-diag-pill-label">Colors &amp; Lighting</div>
            <div class="vai-diag-pill-val" style="font-size:0.86em;">{html.escape(q.dominant_colors or '--')} ({html.escape(q.lighting_label)})</div>
        </div>
        <div class="vai-diag-pill">
            <div class="vai-diag-pill-label">Active Pipeline</div>
            <div class="vai-diag-pill-val" style="font-size:0.86em;">{html.escape(result.engine_used)}</div>
        </div>
    </div>
    """


def _tts_for_caption(caption: str, voice_name: str, prefer_offline: bool = False) -> Tuple[Optional[str], str, float]:
    t0 = time.time()
    audio_path, tts_mode = text_to_speech(caption, voice_name, prefer_offline=prefer_offline)
    return audio_path, tts_mode, time.time() - t0


# ---------------------------------------------------------------------------
#  CORE CAPTURE & STREAM HANDLERS
# ---------------------------------------------------------------------------

def _process_image_capture(
    image: Any,
    task_label: str,
    voice_name: str,
    accuracy_profile: str,
    enhancement_mode: str,
    search_query: str,
    prefer_offline_tts: bool,
    processing_label: str,
    done_prefix: str,
):
    """Shared generator yielding text, audio, status, HUD visuals, radar, histogram, and analytics."""
    pil_img = to_pil_image(image)
    no_change = (gr.update(),) * 10

    yield (
        f"⏳ {processing_label}",
        None,
        _status_html(f"⏳ Running {task_label} ({accuracy_profile})...", tts="pending"),
        *no_change,
    )

    result = VISION_ENGINE.analyze(
        pil_img,
        task_label=task_label,
        accuracy_profile=accuracy_profile,
        enhancement_mode=enhancement_mode,
        search_query=search_query,
    )
    APP_STATE.add_stat("describe")

    hud_img = render_hud_overlay(result)
    cv_strip = render_cv_diagnostics_strip(result)
    radar_fig = build_spatial_radar_plot(result.objects, result.corridor_density)
    hist_fig = build_histogram_plot(result)
    diag_html = _diag_strip_html(result)

    yield (
        result.spoken_text,
        None,
        _status_html(f"⏳ Synthesizing speech... ({result.inference_latency:.2f}s vision)", tts="pending"),
        hud_img,
        diag_html,
        result.detailed_breakdown,
        radar_fig,
        hist_fig,
        cv_strip,
        gr.update(),
        gr.update(),
        gr.update(),
        gr.update(),
    )

    audio_path, tts_mode, tts_lat = _tts_for_caption(
        result.spoken_text, voice_name, prefer_offline=prefer_offline_tts
    )

    sig = compute_scene_signature(preprocess_image(pil_img, max_dim=384))
    img_hash = sig["dhash"]
    APP_STATE.update(
        hash_val=img_hash,
        task_label=result.task_token,
        text=result.spoken_text,
        audio=audio_path,
        voice_name=voice_name,
        latency=result.inference_latency,
        tts_latency=tts_lat,
        similarity=0.0,
        quality_score=result.quality.quality_score if result.quality else 0,
        mean_confidence=result.mean_confidence,
        detected_labels=[o.label for o in result.objects],
        breakdown=result.detailed_breakdown,
        signature=sig,
        engine_used=result.engine_used,
    )

    fig1, fig2 = build_telemetry_charts(APP_STATE.get_snapshot())
    words = len(result.spoken_text.split())
    tts_tag = "Offline SAPI5" if tts_mode == "sapi5" else ("Edge-TTS" if tts_mode == "edge" else "WebSpeech")

    yield (
        result.spoken_text,
        audio_path,
        _status_html(
            f"✓ {done_prefix} {result.task_label} complete in {result.inference_latency:.2f}s · "
            f"{words} words · Quality {result.quality.quality_score if result.quality else 0}/100 · {tts_tag}",
            tts=tts_mode,
        ),
        hud_img,
        diag_html,
        result.detailed_breakdown,
        radar_fig,
        hist_fig,
        cv_strip,
        APP_STATE.get_metrics_html(),
        APP_STATE.get_history_markdown(),
        fig1,
        fig2,
    )


def describe_now(
    webcam_img,
    upload_img,
    task_label: str,
    voice_name: str,
    accuracy_profile: str,
    enhancement_mode: str,
    search_query: str,
    prefer_offline_tts: bool,
    active_source: str = "upload",
):
    if active_source == "webcam":
        image = webcam_img if webcam_img is not None else upload_img
    else:
        image = upload_img if upload_img is not None else webcam_img
    if image is None:
        msg = "Please enable your camera, upload an image, or load a demo scene first."
        audio_path, tts_mode, _ = _tts_for_caption(msg, voice_name, prefer_offline=prefer_offline_tts)
        APP_STATE.register_tmp_file(audio_path)
        yield (
            f"📸 {msg}",
            audio_path,
            _status_html("Waiting for camera feed, upload, or demo scene...", tts=tts_mode),
            *((gr.update(),) * 10),
        )
        return

    yield from _process_image_capture(
        image,
        task_label,
        voice_name,
        accuracy_profile,
        enhancement_mode,
        search_query,
        prefer_offline_tts,
        "Analyzing scene with multimodal pipeline...",
        "Scene",
    )


def handle_upload(
    image,
    task_label: str,
    voice_name: str,
    accuracy_profile: str,
    enhancement_mode: str,
    search_query: str,
    prefer_offline_tts: bool,
):
    if image is None:
        yield (
            "📁 Please upload an image file or choose a demo sample scene.",
            None,
            _status_html("Waiting for image upload...", tts="idle"),
            *((gr.update(),) * 10),
        )
        return

    yield from _process_image_capture(
        image,
        task_label,
        voice_name,
        accuracy_profile,
        enhancement_mode,
        search_query,
        prefer_offline_tts,
        "Analyzing uploaded image...",
        "Upload",
    )


def handle_realtime_stream(
    image,
    task_label: str,
    voice_name: str,
    accuracy_profile: str,
    enhancement_mode: str,
    search_query: str,
    prefer_offline_tts: bool,
    rt_active: bool,
):
    """Realtime webcam stream handler using multi-signal drift detection."""
    no_op = (gr.update(),) * 13
    if not rt_active:
        return no_op

    if image is None:
        return (
            gr.update(),
            gr.update(),
            _status_html("📷 Camera active — waiting for frame", tts="idle"),
            *((gr.update(),) * 10),
        )

    if VISION_ENGINE.lock.locked():
        return (
            gr.update(),
            gr.update(),
            _status_html("🟢 Realtime Active • Inference in progress...", tts="idle"),
            *((gr.update(),) * 10),
        )

    now = time.time()
    if now - APP_STATE.last_capture_time < (CONFIG.DEBOUNCE_MS / 1000.0):
        return no_op
    APP_STATE.last_capture_time = now

    pil_img = to_pil_image(image)
    curr_sig = compute_scene_signature(preprocess_image(pil_img, max_dim=384))
    drift = compare_scene_signatures(curr_sig, APP_STATE.last_signature)

    if APP_STATE.last_signature is not None and drift.composite_drift < CONFIG.SCENE_THRESHOLD:
        APP_STATE.record_skipped(
            similarity=drift.similarity,
            dhash_dist=drift.dhash_dist,
            composite_drift=drift.composite_drift,
        )
        return (
            gr.update(),
            gr.update(),
            _status_html(
                f"🟢 Realtime Active • Scene Stable ({drift.similarity:.0%} match, drift {drift.composite_drift:.3f}) • Skipped",
                tts="idle",
            ),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            APP_STATE.get_metrics_html(),
            gr.update(),
            gr.update(),
            gr.update(),
        )

    APP_STATE.record_drift(drift.dhash_dist, drift.composite_drift, skipped=False)
    result = VISION_ENGINE.analyze(
        pil_img,
        task_label=task_label,
        accuracy_profile=accuracy_profile,
        enhancement_mode=enhancement_mode,
        search_query=search_query,
    )
    APP_STATE.add_stat("realtime")

    hud_img = render_hud_overlay(result)
    cv_strip = render_cv_diagnostics_strip(result)
    radar_fig = build_spatial_radar_plot(result.objects, result.corridor_density)
    hist_fig = build_histogram_plot(result)
    diag_html = _diag_strip_html(result)

    audio_path, tts_mode, tts_lat = _tts_for_caption(
        result.spoken_text, voice_name, prefer_offline=prefer_offline_tts
    )
    APP_STATE.update(
        hash_val=curr_sig["dhash"],
        task_label=result.task_token,
        text=result.spoken_text,
        audio=audio_path,
        voice_name=voice_name,
        latency=result.inference_latency,
        tts_latency=tts_lat,
        similarity=drift.similarity,
        quality_score=result.quality.quality_score if result.quality else 0,
        mean_confidence=result.mean_confidence,
        detected_labels=[o.label for o in result.objects],
        breakdown=result.detailed_breakdown,
        signature=curr_sig,
        engine_used=result.engine_used,
    )
    fig1, fig2 = build_telemetry_charts(APP_STATE.get_snapshot())

    return (
        result.spoken_text,
        audio_path,
        _status_html(
            f"🟢 Realtime Active • Updated in {result.inference_latency:.2f}s (drift {drift.composite_drift:.2f})",
            tts=tts_mode,
        ),
        hud_img,
        diag_html,
        result.detailed_breakdown,
        radar_fig,
        hist_fig,
        cv_strip,
        APP_STATE.get_metrics_html(),
        APP_STATE.get_history_markdown(),
        fig1,
        fig2,
    )


def toggle_realtime(current: bool) -> Tuple[bool, str, str]:
    new_state = not current
    if new_state:
        label = "🟢 Stop Realtime (R)"
        status = _status_html("🟢 Realtime ON — multi-signal drift monitor active every 3 seconds")
    else:
        AUDIO_QUEUE.interrupt()
        label = "▶ Start Realtime (R)"
        status = _status_html("⏸ Realtime OFF — press R, click, or say 'Start Realtime'")
    return new_state, label, status


def repeat_last(voice_name: str, prefer_offline_tts: bool):
    text, prev_audio, prev_voice = APP_STATE.get_last()
    if not text:
        return "No previous description to repeat.", None, _status_html("ℹ No previous description recorded", tts="idle")

    if prev_audio and os.path.exists(prev_audio) and prev_voice == voice_name and not prefer_offline_tts:
        return text, prev_audio, _status_html("🔁 Repeating last description", tts="edge")

    audio_path, tts_mode, _ = _tts_for_caption(text, voice_name, prefer_offline=prefer_offline_tts)
    APP_STATE.register_tmp_file(audio_path)
    return text, audio_path, _status_html("🔁 Repeating last description", tts=tts_mode)


def stop_all():
    AUDIO_QUEUE.interrupt()
    return (
        "",
        None,
        _status_html("⏹ Stopped — press D or say 'Describe' to resume", tts="idle"),
        False,
        "▶ Start Realtime (R)",
    )


def test_voice_handler(voice_name: str, prefer_offline_tts: bool):
    sample_text = f"Hello! This is a test of {voice_name.split(' - ')[0]} voice in VisionAI."
    audio_path, tts_mode, _ = _tts_for_caption(sample_text, voice_name, prefer_offline=prefer_offline_tts)
    APP_STATE.register_tmp_file(audio_path)
    label = "Offline SAPI5" if tts_mode == "sapi5" else voice_name
    return audio_path, _status_html(f"🎵 Testing voice: {label}", tts=tts_mode)


def speak_description_handler(current_text: str, voice_name: str, prefer_offline_tts: bool):
    cleaned = (current_text or "").strip()
    if not cleaned or cleaned.startswith("⏳"):
        return None, _status_html("ℹ No description text available to speak.", tts="idle")

    last_text, prev_audio, prev_voice = APP_STATE.get_last()
    if cleaned == last_text and prev_audio and os.path.exists(prev_audio) and prev_voice == voice_name and not prefer_offline_tts:
        return prev_audio, _status_html(f"🔊 Speaking with {voice_name.split(' - ')[0]}", tts="edge")

    audio_path, tts_mode, _ = _tts_for_caption(cleaned, voice_name, prefer_offline=prefer_offline_tts)
    APP_STATE.register_tmp_file(audio_path)
    return audio_path, _status_html(f"🔊 Speaking with {voice_name.split(' - ')[0]}", tts=tts_mode)


def refresh_session_dashboard():
    fig1, fig2 = build_telemetry_charts(APP_STATE.get_snapshot())
    return APP_STATE.get_metrics_html(), APP_STATE.get_history_markdown(), fig1, fig2


def reset_session_history():
    metrics_html, history_md = APP_STATE.clear_history()
    fig1, fig2 = build_telemetry_charts(APP_STATE.get_snapshot())
    return (
        metrics_html,
        history_md,
        fig1,
        fig2,
        gr.update(value="", visible=False),
        gr.update(value=None, visible=False),
        _status_html("🗑️ Session history and telemetry reset.", tts="idle"),
    )


def export_session_json_handler():
    return APP_STATE.export_json()


def export_html_report_handler():
    """Write a formatted HTML session report to a temp file for one-click download."""
    html_body = APP_STATE.export_html_report()
    with tempfile.NamedTemporaryFile(delete=False, prefix="visionai_report_", suffix=".html", mode="w", encoding="utf-8") as f:
        f.write(html_body)
        report_path = f.name
    return gr.update(value=report_path, visible=True)


def select_demo_task_handler(sample_name: str):
    """Map a sample demo scene to its ideal analysis task."""
    suggested_task = "Read Text (Hybrid OCR)" if "Medicine" in sample_name else (
        "Navigation & Hazard Scan" if ("Corridor" in sample_name or "Street" in sample_name) else "Detect Objects"
    )
    return suggested_task, TASK_DESCRIPTIONS.get(suggested_task, "")


def load_demo_sample_image(sample_name: str):
    """Return the generated demo test scene as a numpy RGB array."""
    return np.asarray(create_demo_scene(sample_name))


def load_demo_and_select_upload(sample_name: str):
    """Load demo test scene and activate upload source priority."""
    return load_demo_sample_image(sample_name), "upload"


def run_benchmark_handler():
    _, report_md, chart = run_live_accuracy_benchmark(VISION_ENGINE)
    return report_md, chart


def handle_voice_command_bridge(cmd_text: str, current_voice: str, current_task: str):
    new_voice = current_voice
    new_task = current_task
    task_desc = TASK_DESCRIPTIONS.get(current_task, "")
    status_msg = "🎙️ Voice command executed"

    if not cmd_text:
        return new_voice, new_task, task_desc, _status_html(status_msg), ""

    cmd = cmd_text.strip().split("|", 1)[0].strip()

    if cmd == "CYCLE_VOICE":
        voices = list(VOICE_MAP.keys())
        try:
            idx = voices.index(current_voice)
            new_voice = voices[(idx + 1) % len(voices)]
        except ValueError:
            new_voice = voices[0]
        status_msg = f"🗣️ Voice switched to: {new_voice.split(' - ')[0]}"

    elif cmd.startswith("SET_VOICE:"):
        target = cmd.split(":", 1)[1].strip().lower()
        for v in VOICE_MAP.keys():
            if target in v.lower():
                new_voice = v
                status_msg = f"🗣️ Voice set to: {new_voice.split(' - ')[0]}"
                break

    elif cmd.startswith("SET_TASK:"):
        target = cmd.split(":", 1)[1].strip()
        target = TASK_ALIASES.get(target, target)
        for t, desc in TASK_DESCRIPTIONS.items():
            if target.lower() in t.lower():
                new_task = t
                task_desc = desc
                status_msg = f"🎯 Task switched to: {new_task}"
                break

    return new_voice, new_task, task_desc, _status_html(status_msg, tts="idle"), ""


# ---------------------------------------------------------------------------
#  UI BUILDER
# ---------------------------------------------------------------------------

def build_ui() -> gr.Blocks:
    """Build the VisionAI Multimodal Assistive Vision Studio Gradio Interface."""
    init_fig1, init_fig2 = build_telemetry_charts(APP_STATE.get_snapshot())
    init_radar = build_spatial_radar_plot()
    init_hist = build_histogram_plot(None)
    init_bench_chart = build_benchmark_chart([])
    init_hud = render_standby_hud()
    init_cv_board = render_standby_cv_board()
    default_voice = resolve_voice_choice(CONFIG.DEFAULT_VOICE)

    with gr.Blocks(
        title=f"{CONFIG.APP_NAME} — Multimodal Assistive Vision Studio",
        analytics_enabled=False,
    ) as demo:

        gr.HTML(
            '<div class="sr-only" aria-live="assertive" aria-atomic="true" '
            'id="aria-live-region" role="status"></div>'
        )

        # -- Unified Studio Header & Accessibility Deck ---------------------
        ocr_badge = "PP-OCRv4 + Florence-2" if VISION_ENGINE.ocr_engine else "Florence-2 OCR"
        gr.HTML(f"""
        <div class="vai-studio-header">
            <div class="vai-brand-row">
                <div class="vai-logo-mark" aria-hidden="true">
                    <svg width="32" height="32" viewBox="0 0 120 120" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <defs>
                            <linearGradient id="hdrVaiTop" x1="14" y1="36" x2="106" y2="56" gradientUnits="userSpaceOnUse">
                                <stop offset="0%" stop-color="#0284c7"/>
                                <stop offset="48%" stop-color="#22d3ee"/>
                                <stop offset="100%" stop-color="#818cf8"/>
                            </linearGradient>
                            <linearGradient id="hdrVaiBot" x1="14" y1="64" x2="106" y2="84" gradientUnits="userSpaceOnUse">
                                <stop offset="0%" stop-color="#818cf8"/>
                                <stop offset="52%" stop-color="#22d3ee"/>
                                <stop offset="100%" stop-color="#0284c7"/>
                            </linearGradient>
                            <linearGradient id="hdrVaiEye" x1="36" y1="48" x2="84" y2="72" gradientUnits="userSpaceOnUse">
                                <stop offset="0%" stop-color="#0ea5e9"/>
                                <stop offset="50%" stop-color="#38bdf8"/>
                                <stop offset="100%" stop-color="#a5b4fc"/>
                            </linearGradient>
                        </defs>
                        <path d="M12 46 L60 15 L108 46 L108 55 L96 63 L85 55 L95 48 L60 26 L26 48 Z" fill="url(#hdrVaiTop)" stroke="url(#hdrVaiTop)" stroke-width="2" stroke-linejoin="round"/>
                        <path d="M108 74 L60 105 L12 74 L12 65 L24 57 L35 65 L25 72 L60 94 L94 72 Z" fill="url(#hdrVaiBot)" stroke="url(#hdrVaiBot)" stroke-width="2" stroke-linejoin="round"/>
                        <path d="M27 60 L60 39 L93 60 L60 81 Z" fill="none" stroke="#0d1527" stroke-width="7.5" stroke-linejoin="round"/>
                        <path d="M27 60 L60 39 L93 60 L60 81 Z" fill="url(#hdrVaiEye)" stroke="url(#hdrVaiEye)" stroke-width="1.8" stroke-linejoin="round"/>
                        <path d="M42 60 L60 48.5 L78 60 L60 71.5 Z" fill="#0d1527"/>
                        <circle cx="60" cy="60" r="6.2" fill="url(#hdrVaiEye)"/>
                        <circle cx="60" cy="60" r="2.6" fill="#0d1527"/>
                    </svg>
                </div>
                <div class="vai-brand-block">
                    <div class="vai-title-line">
                        <h1 class="vai-hero-title">VisionAI</h1>
                        <span class="vai-version-pill">{CONFIG.APP_VERSION}</span>
                    </div>
                    <div class="vai-hero-sub">
                        Multimodal Assistive Vision Studio &middot; Spatial Scene Intelligence, Hybrid OCR &amp; Voice Narration
                    </div>
                    <div class="vai-badge-row">
                        <span class="vai-badge"><span class="vai-dot vai-dot-cyan"></span>Florence-2 Beam-3</span>
                        <span class="vai-badge"><span class="vai-dot vai-dot-indigo"></span>{ocr_badge}</span>
                        <span class="vai-badge"><span class="vai-dot vai-dot-emerald"></span>Ego Spatial Radar</span>
                        <span class="vai-badge"><span class="vai-dot vai-dot-amber"></span>31 Neural + SAPI5</span>
                        <span class="vai-badge">{DEVICE.upper()} ({DTYPE})</span>
                    </div>
                </div>
            </div>
            <div class="vai-toolbar-controls" role="toolbar" aria-label="Accessibility and Voice controls">
                <span style="font-size:0.75em;color:#64748b;font-weight:700;letter-spacing:0.06em;">TEXT</span>
                <button id="vai-fs-normal" class="vai-fs-active" onclick="window.setFontSize('fs-normal')">A</button>
                <button id="vai-fs-large" onclick="window.setFontSize('fs-large')" style="font-size:1.05em">A+</button>
                <button id="vai-fs-xlarge" onclick="window.setFontSize('fs-xlarge')" style="font-size:1.15em">A++</button>
                <button id="vai-hc-btn" class="vai-btn-hc" onclick="window.toggleHighContrast()" aria-pressed="false">High Contrast</button>
                <button id="vai-voice-btn" class="vai-btn-voice" aria-pressed="false">Voice Assistant (V)</button>
            </div>
        </div>
        """)

        gr.HTML(
            '<div id="vai-voice-indicator" role="status" aria-live="assertive">'
            '<span class="vai-dot vai-dot-cyan"></span> '
            '<span id="vai-voice-text">Listening... Say "Describe", "Read Text", "Navigation", "What color", "Find keys", or "Help"</span>'
            '</div>'
        )

        status_bar = gr.HTML(
            _status_html(
                "Ready — Upload an image, load a demo scene, enable webcam, or press D / N / O / V",
                tts="idle",
            )
        )

        # -- Compact Quick Command Chips Strip ------------------------------
        gr.HTML("""
        <div class="vai-quick-bar" role="navigation" aria-label="Quick Command Actions">
            <span class="vai-quick-label">Quick Actions</span>
            <button class="vai-quick-btn" onclick="window.clickGradioBtn('vai-describe-btn')">Describe</button>
            <button class="vai-quick-btn" onclick="window.runQuickTask('Read Text (Hybrid OCR)')">Hybrid OCR</button>
            <button class="vai-quick-btn" onclick="window.runQuickTask('Detect Objects')">Objects</button>
            <button class="vai-quick-btn" onclick="window.runQuickTask('Navigation & Hazard Scan')">Nav Hazard</button>
            <button class="vai-quick-btn" onclick="window.runQuickTask('Dense Scene Breakdown')">Dense</button>
            <button class="vai-quick-btn" onclick="window.runQuickTask('Visual Search (Find Object)')">Search</button>
            <button class="vai-quick-btn" onclick="window.clickGradioBtn('vai-rt-btn')">Realtime</button>
            <button class="vai-quick-btn" onclick="window.clickGradioBtn('vai-repeat-btn')">Repeat</button>
            <button class="vai-quick-btn" onclick="window.stopAllPageAudio();window.clickGradioBtn('vai-stop-btn')">Stop</button>
            <button class="vai-quick-btn" onclick="window.sendBackendCommand('CYCLE_VOICE')">Next Voice</button>
            <span style="margin-left:auto;font-size:0.74em;color:#64748b;display:flex;gap:4px;align-items:center;">
                <span class="vai-kbd">D</span>
                <span class="vai-kbd">N</span>
                <span class="vai-kbd">O</span>
                <span class="vai-kbd">R</span>
                <span class="vai-kbd">P</span>
                <span class="vai-kbd">V</span>
                <span class="vai-kbd">Esc</span>
            </span>
        </div>
        """)

        rt_state = gr.State(False)
        active_source = gr.State("upload")

        with gr.Tabs():
            # ===============================================================
            # TAB 1: VISION STUDIO & LIVE HUD
            # ===============================================================
            with gr.Tab("Vision Studio"):
                with gr.Row(equal_height=False):
                    # Left Column: Input Deck & Mode Matrix
                    with gr.Column(scale=5):
                        with gr.Tabs():
                            with gr.Tab("Upload / Demo Scene", render_children=True) as upload_tab:
                                upload = gr.Image(
                                    label="Scene Input (Upload Image or Load Demo Scene)",
                                    type="numpy",
                                    sources=["upload"],
                                    height=230,
                                    elem_id="vai-upload",
                                )
                                with gr.Row(equal_height=True):
                                    sample_dropdown = gr.Dropdown(
                                        choices=[
                                            "Desk Workspace & Objects",
                                            "Medicine Label & Packaging",
                                            "Low-Light Warning Corridor",
                                            "Navigation & Street Signage",
                                        ],
                                        value="Desk Workspace & Objects",
                                        label="Built-In Demo Scene",
                                        scale=3,
                                    )
                                    load_sample_btn = gr.Button(
                                        "Load & Analyze",
                                        variant="secondary",
                                        size="sm",
                                        scale=1,
                                    )

                            with gr.Tab("Live Webcam", render_children=True) as webcam_tab:
                                webcam = gr.Image(
                                    label="Live Camera Stream (Enable & Click Analyze or Start Realtime)",
                                    type="numpy",
                                    sources=["webcam"],
                                    streaming=True,
                                    height=275,
                                    elem_id="vai-webcam",
                                )

                        task_radio = gr.Radio(
                            choices=list(TASKS.keys()),
                            value="Describe Scene",
                            label="Analysis Mode",
                            elem_id="vai-task-radio",
                        )

                        task_info = gr.Textbox(
                            value=TASK_DESCRIPTIONS["Describe Scene"],
                            interactive=False,
                            lines=1,
                            max_lines=2,
                            show_label=False,
                            container=False,
                            elem_id="vai-task-info",
                        )

                        search_query = gr.Textbox(
                            value="",
                            label="Open-Vocabulary Target Query (Visual Search / Voice 'Find <item>')",
                            placeholder="e.g., red cup, laptop, exit sign, bottle, stairs...",
                            elem_id="vai-search-query",
                        )

                        with gr.Row(equal_height=True):
                            describe_btn = gr.Button(
                                "Analyze & Describe (D)",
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

                        with gr.Accordion("Engine Profiles, CV Preprocessing & Voice Settings", open=False):
                            with gr.Row():
                                accuracy_dropdown = gr.Dropdown(
                                    choices=list(ACCURACY_PROFILES.keys()),
                                    value="High Accuracy (Beam-3 + Fusion)",
                                    label="Accuracy / Decoding Profile",
                                )
                                enhancement_dropdown = gr.Dropdown(
                                    choices=ENHANCEMENT_MODES,
                                    value="Auto Adaptive (CLAHE + Quality)",
                                    label="CV Preprocessing Pipeline",
                                )

                            with gr.Row(equal_height=True):
                                voice_dropdown = gr.Dropdown(
                                    choices=list(VOICE_MAP.keys()),
                                    value=default_voice,
                                    label="Neural Speaker Voice (31 Accents)",
                                    scale=3,
                                    elem_id="vai-voice-dropdown",
                                )
                                test_voice_btn = gr.Button(
                                    "Test Voice",
                                    size="sm",
                                    scale=1,
                                    elem_id="vai-test-voice-btn",
                                )

                            offline_tts_chk = gr.Checkbox(
                                value=False,
                                label="Force Offline Windows SAPI5 TTS (Zero-Internet Mode)",
                            )

                    # Right Column: High-DPI HUD Viewport & Assistive Narration
                    with gr.Column(scale=7):
                        hud_image = gr.Image(
                            value=init_hud,
                            label="Annotated Vision HUD (Boxes · OCR Quads · Segmentation · Corridor Gauges)",
                            type="pil",
                            interactive=False,
                            height=390,
                            elem_id="vai-hud-image",
                        )

                        gr.HTML(
                            '<div class="vai-legend-bar">'
                            '<span><strong style="color:#cbd5e1;">Legend</strong></span>'
                            '<span class="vai-legend-item"><span class="vai-dot vai-dot-rose"></span>Near (&lt;1.5m)</span>'
                            '<span class="vai-legend-item"><span class="vai-dot vai-dot-cyan"></span>Mid (1.5–3m)</span>'
                            '<span class="vai-legend-item"><span class="vai-dot vai-dot-emerald"></span>Far (&gt;3m)</span>'
                            '<span class="vai-legend-item"><span class="vai-dot vai-dot-amber"></span>OCR Quad</span>'
                            '<span class="vai-legend-item"><span class="vai-dot vai-dot-violet"></span>Segmentation Mask</span>'
                            '</div>'
                        )

                        diag_strip = gr.HTML(_diag_strip_html(None), elem_id="vai-diag-strip")

                        caption_box = gr.Textbox(
                            label="Spoken Scene Description",
                            lines=3,
                            interactive=False,
                            buttons=["copy"],
                            placeholder="Upload an image, capture camera, or load a demo scene to inspect HUD detections and spoken narration...",
                            elem_id="vai-caption",
                        )

                        with gr.Row(equal_height=True):
                            speak_btn = gr.Button("Speak", variant="primary", elem_id="vai-speak-btn")
                            repeat_btn = gr.Button("Repeat Last (P)", variant="secondary", elem_id="vai-repeat-btn")
                            stop_btn = gr.Button("Stop All (Esc)", variant="stop", elem_id="vai-stop-btn")

                        audio_player = gr.Audio(
                            label="Speech Audio Output (Edge-TTS Neural / SAPI5 Offline)",
                            type="filepath",
                            autoplay=True,
                            elem_id="vai-audio",
                        )

                        with gr.Accordion("Spatial Detections, OCR Reading Order & Telemetry Details", open=False):
                            detail_breakdown = gr.Markdown(
                                "*Run an analysis or click 'Load & Analyze' on a demo scene to inspect spatial coordinates, clock-face bearings, color palette, and OCR confidence.*"
                            )

            # ===============================================================
            # TAB 2: SPATIAL RADAR & COMPUTER VISION PIPELINE
            # ===============================================================
            with gr.Tab("Spatial Radar & CV"):
                gr.Markdown(
                    "### Ego-Centric Proximity Radar, Luminance Distribution & 2×2 CV Pipeline\n"
                    "Inspect object clock-face bearings (L/C/R corridors), before/after adaptive LAB-CLAHE pixel intensity histograms, "
                    "skew-corrected inputs, Canny obstacle clutter heatmaps, and monocular proximity depth-cue maps."
                )
                with gr.Row():
                    radar_plot = gr.Plot(value=init_radar, label="Assistive Spatial Radar (10–2 o'clock FOV)")
                    hist_plot = gr.Plot(value=init_hist, label="Raw vs. Enhanced Luminance Histogram")
                cv_strip_image = gr.Image(
                    value=init_cv_board,
                    label="2×2 Computer Vision Diagnostic Board (Raw · Adaptive Enhanced · Edge Obstacle Map · Proximity Depth-Cue Map)",
                    type="pil",
                    interactive=False,
                    height=500,
                )

            # ===============================================================
            # TAB 3: TELEMETRY & SESSION REPORTS
            # ===============================================================
            with gr.Tab("Telemetry & Reports"):
                metrics_display = gr.HTML(APP_STATE.get_metrics_html(), elem_id="vai-metrics-display")

                gr.HTML(f"""
                <div id="vai-hardware-info">
                    <span><strong>Hardware Engine:</strong> {DEVICE.upper()} ({DTYPE})</span>
                    <span><strong>VLM Backbone:</strong> {CONFIG.MODEL_NAME} ({VISION_ENGINE.load_source})</span>
                    <span><strong>OCR Fusion:</strong> {"PP-OCRv4 ONNX + Florence-2 + Deskew" if VISION_ENGINE.ocr_engine else "Florence-2 + Deskew"}</span>
                    <span><strong>TTS Stack:</strong> Edge-TTS Neural + Windows SAPI5 + Web Speech</span>
                    <span><strong>Server:</strong> http://{CONFIG.DEFAULT_SERVER_NAME}:{CONFIG.DEFAULT_PORT}</span>
                </div>
                """)

                with gr.Row():
                    telemetry_chart_1 = gr.Plot(value=init_fig1, label="Latency & Multi-Signal Drift Waveform")
                    telemetry_chart_2 = gr.Plot(value=init_fig2, label="Mode Usage & Top Detected Classes")

                gr.Markdown("### Session Capture History")
                history_table = gr.Markdown(APP_STATE.get_history_markdown(), elem_id="vai-history-table")

                with gr.Row():
                    refresh_stats_btn = gr.Button("Refresh Dashboard", size="sm", elem_id="vai-stats-refresh-btn")
                    reset_history_btn = gr.Button("Reset Session History", size="sm", variant="secondary", elem_id="vai-reset-history-btn")
                    export_json_btn = gr.Button("View Session JSON", size="sm", elem_id="vai-export-json-btn")
                    export_html_btn = gr.Button("Export HTML Report", size="sm", variant="primary", elem_id="vai-export-html-btn")

                json_export_box = gr.Code(
                    label="Session Telemetry Export (JSON)",
                    language="json",
                    visible=False,
                    elem_id="vai-json-export",
                )
                report_file_box = gr.File(
                    label="Download Formatted HTML Session Report",
                    visible=False,
                )

            # ===============================================================
            # TAB 4: BENCHMARKS & ARCHITECTURE
            # ===============================================================
            with gr.Tab("Benchmarks & Architecture"):
                gr.HTML(ARCHITECTURE_SVG_HTML)

                gr.Markdown(
                    "### Quantitative Evaluation Suite: v1 Baseline vs. v2 Enhanced\n"
                    "Measure live character/word accuracy and recall across **Pharmacy Label OCR**, **Low-Light Sign OCR**, "
                    "**Tilted Street Sign Deskew OCR**, and **Spatial Object Recall** directly on your machine."
                )
                run_bench_btn = gr.Button("Run Live v1 vs. v2 Benchmark", variant="primary")
                bench_chart = gr.Plot(value=init_bench_chart, label="v1 vs v2 Quantitative Accuracy Comparison")
                bench_report_md = gr.Markdown("*Click 'Run Live v1 vs. v2 Benchmark' to generate quantitative metrics.*")

                with gr.Accordion("Voice Commands, Lighting Queries & Keyboard Shortcuts", open=False):
                    gr.Markdown("""
| Voice Command / Hotkey | Action Executed |
| :--- | :--- |
| **"Describe"** / **"What do you see?"** / `D` | Captures scene from active input with HUD overlay & phrase grounding |
| **"Read text"** / **"OCR"** / `O` | Runs Deskewed Dual-Engine Hybrid OCR (PP-OCRv4 + Florence-2) |
| **"Detect objects"** / **"Objects"** | Detects objects with clock-face bearings, semantic role & proximity tiers |
| **"Navigation"** / **"Hazard scan"** / `N` | Evaluates Left/Center/Right corridors & obstacles |
| **"What color"** / **"Lighting"** | Reports dominant HSV palette & ambient lighting condition |
| **"Find `<object>`"** / **"Where is `<object>`"** | Runs Open-Vocabulary Detection + Pixel Segmentation mask |
| **"Dense breakdown"** | Captures detailed per-region captions across the scene |
| **"Start realtime"** / **"Stop realtime"** / `R` | Toggles continuous multi-signal drift monitoring |
| **"Repeat"** (`P`) / **"Stop"** (`Esc`) / **"Next voice"** | Audio playback & voice cycling controls |
| **"Bigger text"** / **"High contrast"** / `V` | WCAG 2.1 visual scaling, contrast toggle & voice control |
                    """)

        gr.HTML(f"""
        <div class="vai-footer">
            <span><strong>VisionAI</strong> {CONFIG.APP_VERSION} &middot; Multimodal Assistive Vision Studio</span>
            <span>Florence-2 &middot; RapidOCR PP-OCRv4 &middot; OpenCV &middot; Edge-TTS &middot; MIT License</span>
        </div>
        """)

        # Hidden bridge for JS Voice Assistant -> Gradio state sync
        voice_cmd_val = gr.Textbox(value="", elem_id="vai-voice-cmd-val", elem_classes=["vai-hidden-bridge"], visible=True)
        voice_cmd_btn = gr.Button("Execute Voice Bridge", elem_id="vai-voice-cmd-btn", elem_classes=["vai-hidden-bridge"], visible=True)

        # -------------------------------------------------------------------
        #  EVENT WIRING
        # -------------------------------------------------------------------
        capture_outputs = [
            caption_box,
            audio_player,
            status_bar,
            hud_image,
            diag_strip,
            detail_breakdown,
            radar_plot,
            hist_plot,
            cv_strip_image,
            metrics_display,
            history_table,
            telemetry_chart_1,
            telemetry_chart_2,
        ]
        capture_inputs_base = [
            task_radio,
            voice_dropdown,
            accuracy_dropdown,
            enhancement_dropdown,
            search_query,
            offline_tts_chk,
        ]

        upload_tab.select(
            lambda: "upload",
            inputs=[],
            outputs=[active_source],
            show_progress=False,
        )

        webcam_tab.select(
            lambda: "webcam",
            inputs=[],
            outputs=[active_source],
            show_progress=False,
        )

        task_radio.change(
            lambda t: TASK_DESCRIPTIONS.get(t, ""),
            inputs=[task_radio],
            outputs=[task_info],
        )

        load_sample_btn.click(
            select_demo_task_handler,
            inputs=[sample_dropdown],
            outputs=[task_radio, task_info],
        ).then(
            load_demo_and_select_upload,
            inputs=[sample_dropdown],
            outputs=[upload, active_source],
        )

        describe_btn.click(
            describe_now,
            inputs=[webcam, upload, *capture_inputs_base, active_source],
            outputs=capture_outputs,
            show_progress="minimal",
        )

        upload.change(
            handle_upload,
            inputs=[upload, *capture_inputs_base],
            outputs=capture_outputs,
            show_progress="minimal",
        )

        realtime_btn.click(
            toggle_realtime,
            inputs=[rt_state],
            outputs=[rt_state, realtime_btn, status_bar],
        )

        webcam.stream(
            handle_realtime_stream,
            inputs=[webcam, *capture_inputs_base, rt_state],
            outputs=capture_outputs,
            stream_every=CONFIG.CAPTURE_INTERVAL,
            time_limit=None,
        )

        speak_btn.click(
            speak_description_handler,
            inputs=[caption_box, voice_dropdown, offline_tts_chk],
            outputs=[audio_player, status_bar],
        )

        test_voice_btn.click(
            test_voice_handler,
            inputs=[voice_dropdown, offline_tts_chk],
            outputs=[audio_player, status_bar],
        )

        repeat_btn.click(
            repeat_last,
            inputs=[voice_dropdown, offline_tts_chk],
            outputs=[caption_box, audio_player, status_bar],
            show_progress=False,
        )

        stop_btn.click(
            stop_all,
            inputs=[],
            outputs=[caption_box, audio_player, status_bar, rt_state, realtime_btn],
            show_progress=False,
        )

        refresh_stats_btn.click(
            refresh_session_dashboard,
            inputs=[],
            outputs=[metrics_display, history_table, telemetry_chart_1, telemetry_chart_2],
        )

        reset_history_btn.click(
            reset_session_history,
            inputs=[],
            outputs=[metrics_display, history_table, telemetry_chart_1, telemetry_chart_2, json_export_box, report_file_box, status_bar],
        )

        export_json_btn.click(
            lambda: gr.update(value=export_session_json_handler(), visible=True),
            inputs=[],
            outputs=[json_export_box],
        )

        export_html_btn.click(
            export_html_report_handler,
            inputs=[],
            outputs=[report_file_box],
        )

        run_bench_btn.click(
            run_benchmark_handler,
            inputs=[],
            outputs=[bench_report_md, bench_chart],
            show_progress="minimal",
        )

        voice_cmd_btn.click(
            handle_voice_command_bridge,
            inputs=[voice_cmd_val, voice_dropdown, task_radio],
            outputs=[voice_dropdown, task_radio, task_info, status_bar, voice_cmd_val],
        )

        demo.load(
            None,
            None,
            None,
            js="() => { if (window.updateVoiceBtnState) window.updateVoiceBtnState(); }",
        )

    return demo


if __name__ == "__main__":
    try:
        launch_port = pick_available_port(CONFIG.DEFAULT_SERVER_NAME, CONFIG.DEFAULT_PORT)
        print(f"[3/4] Building {CONFIG.APP_NAME} {CONFIG.APP_VERSION} interface...", flush=True)
        demo = build_ui()
        print(
            f"[4/4] Launching server at http://{CONFIG.DEFAULT_SERVER_NAME}:{launch_port} "
            f"({DEVICE.upper()} | {len(TASKS)} Tasks | {len(VOICE_MAP)} Voices)...",
            flush=True,
        )
        favicon_path = str(_APP_ROOT / "docs" / "assets" / "favicon.ico")
        if not os.path.exists(favicon_path):
            favicon_path = str(_APP_ROOT / "docs" / "assets" / "favicon.png")
        demo.launch(
            server_name=CONFIG.DEFAULT_SERVER_NAME,
            server_port=launch_port,
            inbrowser=not bool(os.getenv("SPACE_ID")),
            share=CONFIG.SHARE,
            debug=CONFIG.DEBUG,
            show_error=True,
            favicon_path=favicon_path if os.path.exists(favicon_path) else None,
            head=HEAD_SCRIPTS,
            css=CSS,
            theme=build_visionai_theme(),
        )
    except Exception:
        print("\n[ERROR] VisionAI failed during startup:", flush=True)
        traceback.print_exc()
        sys.exit(1)
