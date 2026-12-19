"""
Automated Unit & Integration Test Suite for VisionAI.
"""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from visionai.audio_engine import AudioQueue, resolve_voice_choice, resolve_voice_id, text_to_speech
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
from visionai.ui_assets import ARCHITECTURE_SVG_HTML, build_visionai_theme
from visionai.preprocessing import (
    analyze_image_quality,
    compare_scene_signatures,
    compute_hash,
    compute_scene_signature,
    corridor_edge_density,
    enhance_image,
    estimate_and_correct_skew,
    hash_distance,
)
from visionai.state import AppState
from visionai.vision_engine import (
    OCRDetection,
    VisionEngine,
    VisionResult,
    classify_semantic_role,
    deduplicate_objects,
    enrich_object_spatial,
    sort_ocr_reading_order,
)


def test_image_quality_and_low_light_enhancement():
    dark_scene = create_demo_scene("Low-Light Warning Corridor")
    arr = (np.asarray(dark_scene).astype(np.float32) * 0.45).astype(np.uint8)
    very_dark = Image.fromarray(arr)

    q_dark = analyze_image_quality(very_dark)
    assert q_dark.is_low_light is True
    assert q_dark.brightness < 75.0
    assert q_dark.lighting_label == "Dim / Low-Light"
    assert len(q_dark.dominant_colors) > 0

    enhanced, applied = enhance_image(very_dark, mode="Auto Adaptive (CLAHE + Quality)", quality=q_dark)
    q_after = analyze_image_quality(enhanced)
    assert "CLAHE" in applied or "Gamma" in applied
    assert q_after.brightness > q_dark.brightness + 25.0

    blurry = dark_scene.filter(ImageFilter.GaussianBlur(radius=4.5))
    q_blur = analyze_image_quality(blurry)
    assert q_blur.is_blurry is True


def test_ocr_skew_estimation_and_correction():
    med = create_demo_scene("Medicine Label & Packaging")
    tilted = med.rotate(-10.0, resample=Image.BICUBIC, expand=False, fillcolor=(235, 240, 248))
    corrected, angle = estimate_and_correct_skew(tilted)
    assert corrected.size == tilted.size
    assert abs(angle) >= 1.8


def test_scene_drift_and_corridors():
    scene_a = create_demo_scene("Desk Workspace & Objects")
    scene_b = create_demo_scene("Medicine Label & Packaging")

    h_a = compute_hash(scene_a)
    assert hash_distance(h_a, h_a) == 0.0

    sig_a = compute_scene_signature(scene_a)
    sig_b = compute_scene_signature(scene_b)

    same = compare_scene_signatures(sig_a, sig_a)
    diff = compare_scene_signatures(sig_b, sig_a)
    assert same.composite_drift < 0.01
    assert same.similarity > 0.99
    assert diff.composite_drift > 0.25

    corridors = corridor_edge_density(scene_a)
    assert set(corridors.keys()) == {"left", "center", "right"}


def test_spatial_enrichment_dedup_and_ocr_order():
    obj1 = enrich_object_spatial("laptop", (250, 120, 560, 420), 800, 600, confidence=0.88, source="OD")
    obj2 = enrich_object_spatial("black laptop computer", (252, 122, 558, 418), 800, 600, confidence=0.86, source="Dense")
    obj3 = enrich_object_spatial("red cup", (40, 300, 160, 480), 800, 600, confidence=0.90, source="OD")

    assert "12 o'clock" in obj1.clock_bearing
    assert "10 o'clock" in obj3.clock_bearing or "11 o'clock" in obj3.clock_bearing
    assert classify_semantic_role("stairs") == "Hazard"
    assert classify_semantic_role("person") == "Person"

    deduped = deduplicate_objects([obj1, obj2, obj3])
    assert len(deduped) == 2

    o1 = OCRDetection("WORLD", [(200, 20), (290, 20), (290, 45), (200, 45)], (200, 20, 290, 45), 0.95, "PP-OCRv4")
    o2 = OCRDetection("SECOND LINE", [(30, 90), (180, 90), (180, 115), (30, 115)], (30, 90, 180, 115), 0.92, "PP-OCRv4")
    o3 = OCRDetection("HELLO", [(30, 20), (120, 20), (120, 45), (30, 45)], (30, 20, 120, 45), 0.97, "PP-OCRv4")
    ordered = sort_ocr_reading_order([o1, o2, o3])
    assert [x.text for x in ordered] == ["HELLO", "WORLD", "SECOND LINE"]


def test_graphics_and_plotly_charts():
    scene = create_demo_scene("Desk Workspace & Objects")
    q = analyze_image_quality(scene)
    obj = enrich_object_spatial(
        "laptop",
        (280, 150, 560, 420),
        840,
        560,
        confidence=0.92,
        source="Search",
        polygon=[280, 150, 560, 150, 560, 420, 280, 420],
    )
    ocr = OCRDetection("VISION AI", [(340, 215), (490, 215), (490, 250), (340, 250)], (340, 215, 490, 250), 0.98, "Fused", 1)

    res = VisionResult(
        task_label="Detect Objects",
        task_token="<OD>",
        spoken_text="Laptop detected at 12 o'clock.",
        detailed_breakdown="Test breakdown",
        objects=[obj],
        ocr_items=[ocr],
        corridor_density={"left": 4.2, "center": 8.1, "right": 3.5},
        quality=q,
        raw_image=scene,
        enhanced_image=scene,
        inference_latency=0.85,
        engine_used="Test Engine",
        mean_confidence=95.0,
    )

    standby_hud = render_standby_hud()
    standby_board = render_standby_cv_board()
    assert standby_hud is not None and standby_hud.size[0] >= 1040
    assert standby_board is not None and standby_board.size[0] >= 1000 and standby_board.size[1] >= 600
    assert "<svg" in ARCHITECTURE_SVG_HTML
    assert build_visionai_theme() is not None

    hud = render_hud_overlay(res)
    board = render_cv_diagnostics_strip(res)
    radar = build_spatial_radar_plot(res.objects, res.corridor_density)
    hist = build_histogram_plot(res)
    assert hud is not None and hud.size[0] >= 1040
    assert board is not None and board.size[0] >= 900 and board.size[1] >= 600
    assert len(radar.data) >= 3
    assert len(hist.data) == 2

    state = AppState()
    state.update(
        b"1" * 256,
        "<OD>",
        "Laptop",
        None,
        latency=1.1,
        tts_latency=0.4,
        quality_score=88,
        mean_confidence=91.0,
        detected_labels=["laptop"],
    )
    state.record_skipped(0.95, 0.03, 0.04)
    f1, f2 = build_telemetry_charts(state.get_snapshot())
    assert len(f1.data) >= 3
    assert len(f2.data) >= 2
    html_report = state.export_html_report()
    assert "VisionAI" in html_report and "Laptop" in html_report


def test_audio_queue_and_offline_tts():
    q = AudioQueue(max_size=2)
    q.enqueue("one", "a.mp3")
    q.enqueue("two", "b.mp3")
    assert q.size == 2
    assert q.dequeue() == ("one", "a.mp3")
    q.clear()
    assert q.is_empty

    assert resolve_voice_id("Neerja") == "en-IN-NeerjaNeural"
    assert resolve_voice_choice("en-GB-SoniaNeural").startswith("Sonia")

    if sys.platform == "win32":
        path, mode = text_to_speech("Offline voice check", prefer_offline=True)
        assert mode == "sapi5"
        assert path and os.path.exists(path) and os.path.getsize(path) > 200
        os.unlink(path)


def test_port_fallback_and_end_to_end():
    import app

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    busy_port = s.getsockname()[1]
    try:
        chosen = app.pick_available_port("127.0.0.1", busy_port, scan_count=5)
        assert chosen > busy_port
    finally:
        s.close()

    demo = app.build_ui()
    assert len(demo.blocks) > 40

    sample_arr, src = app.load_demo_and_select_upload("Desk Workspace & Objects")
    assert isinstance(sample_arr, np.ndarray) and sample_arr.ndim == 3 and src == "upload"

    _, switched_task, _, _, _ = app.handle_voice_command_bridge(
        "SET_TASK:Navigation & Hazard Scan",
        "Neerja - India (English Female)",
        "Describe Scene",
    )
    assert switched_task == "Navigation & Hazard Scan"

    gen = app.describe_now(
        np.zeros((24, 24, 3), dtype=np.uint8),
        sample_arr,
        "Describe Scene",
        "Neerja - India (English Female)",
        "Fast (Greedy)",
        "Raw Frame",
        "",
        True,
        "upload",
    )
    first_step = next(gen)
    gen.close()
    assert "Analyzing" in first_step[0]

    engine = VisionEngine()
    engine.load()
    assert engine.model_loaded.is_set()

    med_img = create_demo_scene("Medicine Label & Packaging")
    ocr_res = engine.analyze(med_img, "Read Text (Hybrid OCR)")
    assert "PARACETAMOL" in ocr_res.spoken_text.upper()
    assert len(ocr_res.ocr_items) >= 3

    desk_img = create_demo_scene("Desk Workspace & Objects")
    search_res = engine.analyze(desk_img, "Visual Search (Find Object)", search_query="red mug")
    assert len(search_res.objects) >= 1

    rows, report_md, chart = run_live_accuracy_benchmark(engine)
    assert len(rows) == 4
    assert "Summary" in report_md
    assert len(chart.data) == 2
