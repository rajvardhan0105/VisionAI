"""
Thread-safe application state, session analytics, and telemetry tracking for VisionAI.
"""

from __future__ import annotations

import html
import json
import os
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from visionai.config import DEVICE, TASK_LABELS


@dataclass
class AppState:
    """Thread-safe application state and telemetry intelligence."""

    # Scene hashing & cache
    last_hash: Optional[bytes] = None
    last_signature: Optional[Dict[str, Any]] = None
    last_task: str = ""
    last_text: str = ""
    last_breakdown: str = ""
    last_voice: str = ""
    last_audio: Optional[str] = None

    # Realtime & Timing
    realtime_active: bool = False
    last_capture_time: float = 0.0
    session_start_time: float = field(default_factory=time.time)

    # History & Telemetry
    history: List[Dict[str, Any]] = field(default_factory=list)
    drift_log: List[Dict[str, Any]] = field(default_factory=list)
    object_counts: Counter = field(default_factory=Counter)
    quality_scores: List[int] = field(default_factory=list)
    confidence_scores: List[float] = field(default_factory=list)
    max_history: int = 100
    _entry_counter: int = 0

    # Counts & Metrics
    total_describes: int = 0
    total_realtime_captures: int = 0
    scenes_skipped: int = 0
    scene_changes: int = 0
    latencies: List[float] = field(default_factory=list)
    tts_latencies: List[float] = field(default_factory=list)
    last_latency: float = 0.0
    last_similarity: float = 1.0

    # Synchronization & temp cleanup
    _lock: threading.RLock = field(default_factory=threading.RLock)
    _tmp_files: List[Tuple[str, float]] = field(default_factory=list)

    def register_tmp_file(self, audio_path: Optional[str]) -> None:
        if not audio_path:
            return
        with self._lock:
            self._cleanup_old_files()
            self._tmp_files.append((audio_path, time.time()))

    def update(
        self,
        hash_val: bytes,
        task_label: str,
        text: str,
        audio: Optional[str],
        voice_name: str = "",
        latency: float = 0.0,
        tts_latency: float = 0.0,
        similarity: float = 0.0,
        quality_score: int = 0,
        mean_confidence: float = 0.0,
        detected_labels: Optional[List[str]] = None,
        breakdown: str = "",
        signature: Optional[Dict[str, Any]] = None,
        engine_used: str = "Florence-2-base",
    ) -> None:
        """Record new inference capture and update session telemetry."""
        with self._lock:
            self._cleanup_old_files()
            self.last_hash = hash_val
            if signature is not None:
                self.last_signature = signature
            self.last_task = task_label
            self.last_text = text
            self.last_breakdown = breakdown
            self.last_voice = voice_name
            self.last_audio = audio
            self.last_latency = latency
            self.last_similarity = similarity
            self.scene_changes += 1
            self._entry_counter += 1

            if latency > 0:
                self.latencies.append(latency)
            if tts_latency > 0:
                self.tts_latencies.append(tts_latency)
            if quality_score > 0:
                self.quality_scores.append(quality_score)
            if mean_confidence > 0:
                self.confidence_scores.append(mean_confidence)
            if detected_labels:
                for lbl in detected_labels:
                    clean_lbl = lbl.strip().lower()
                    if clean_lbl:
                        self.object_counts[clean_lbl] += 1
            if audio:
                self._tmp_files.append((audio, time.time()))

            display_task = TASK_LABELS.get(task_label, task_label)
            self.history.insert(
                0,
                {
                    "index": self._entry_counter,
                    "time": time.strftime("%H:%M:%S"),
                    "task": display_task,
                    "engine": engine_used,
                    "latency": f"{latency:.2f}s" if latency > 0 else "<0.1s",
                    "latency_num": round(latency, 3),
                    "tts_num": round(tts_latency, 3),
                    "quality": quality_score,
                    "confidence": round(mean_confidence, 1),
                    "similarity": f"{similarity:.0%}" if similarity > 0 else "New",
                    "text": text,
                },
            )
            if len(self.history) > self.max_history:
                self.history = self.history[: self.max_history]

    def record_drift(self, dhash_dist: float, composite_drift: float, skipped: bool) -> None:
        """Log frame-to-frame drift measurement for realtime chart visualization."""
        with self._lock:
            self.drift_log.append(
                {
                    "dhash": round(dhash_dist, 4),
                    "composite": round(composite_drift, 4),
                    "skipped": skipped,
                }
            )
            if len(self.drift_log) > 80:
                self.drift_log = self.drift_log[-80:]

    def record_skipped(self, similarity: float, dhash_dist: float = 0.0, composite_drift: float = 0.0) -> None:
        with self._lock:
            self.scenes_skipped += 1
            self.last_similarity = similarity
            self.record_drift(dhash_dist, composite_drift, skipped=True)

    def is_duplicate(self, hash_val: bytes, task_label: str) -> bool:
        with self._lock:
            return (
                self.last_hash is not None
                and self.last_hash == hash_val
                and self.last_task == task_label
                and self.last_text != ""
            )

    def get_last(self) -> Tuple[str, Optional[str], str]:
        with self._lock:
            return self.last_text, self.last_audio, self.last_voice

    def add_stat(self, key: str) -> None:
        with self._lock:
            if key == "describe":
                self.total_describes += 1
            elif key == "realtime":
                self.total_realtime_captures += 1

    def get_snapshot(self) -> Dict[str, Any]:
        """Return a thread-safe shallow copy of telemetry for charts and exports."""
        with self._lock:
            return {
                "history": list(self.history),
                "drift_log": list(self.drift_log),
                "object_counts": dict(self.object_counts),
                "quality_scores": list(self.quality_scores),
                "confidence_scores": list(self.confidence_scores),
                "latencies": list(self.latencies),
            }

    def _get_metrics_html_unlocked(self) -> str:
        elapsed = max(0, int(time.time() - self.session_start_time))
        mins, secs = divmod(elapsed, 60)
        avg_lat = sum(self.latencies) / len(self.latencies) if self.latencies else 0.0
        avg_qual = sum(self.quality_scores) / len(self.quality_scores) if self.quality_scores else 0.0
        avg_conf = sum(self.confidence_scores) / len(self.confidence_scores) if self.confidence_scores else 0.0
        total_captures = self.total_describes + self.total_realtime_captures
        total_frames = total_captures + self.scenes_skipped
        skip_pct = (self.scenes_skipped / total_frames * 100.0) if total_frames > 0 else 0.0

        return f"""
        <div class="vai-metrics-grid">
            <div class="vai-metric-card">
                <div class="vai-metric-label">⏱️ SESSION UPTIME</div>
                <div class="vai-metric-val" style="color:#38bdf8;">{mins}m {secs:02d}s</div>
                <div class="vai-metric-sub">Active multimodal pipeline</div>
            </div>
            <div class="vai-metric-card">
                <div class="vai-metric-label">📸 TOTAL ANALYSES</div>
                <div class="vai-metric-val" style="color:#34d399;">{total_captures}</div>
                <div class="vai-metric-sub">{self.total_describes} Manual • {self.total_realtime_captures} Realtime</div>
            </div>
            <div class="vai-metric-card">
                <div class="vai-metric-label">⚡ AVG INFERENCE LATENCY</div>
                <div class="vai-metric-val" style="color:#a78bfa;">{avg_lat:.2f}s</div>
                <div class="vai-metric-sub">Last: {self.last_latency:.2f}s on {DEVICE.upper()}</div>
            </div>
            <div class="vai-metric-card">
                <div class="vai-metric-label">🎯 ACCURACY & QUALITY</div>
                <div class="vai-metric-val" style="color:#f472b6;">{avg_conf:.0f}%</div>
                <div class="vai-metric-sub">Mean Input Quality: {avg_qual:.0f}/100</div>
            </div>
            <div class="vai-metric-card">
                <div class="vai-metric-label">🛡️ DRIFT OPTIMIZATION</div>
                <div class="vai-metric-val" style="color:#fbbf24;">{self.scenes_skipped} Skipped</div>
                <div class="vai-metric-sub">{skip_pct:.0f}% compute saved • {self.scene_changes} updates</div>
            </div>
        </div>
        """

    def get_metrics_html(self) -> str:
        with self._lock:
            return self._get_metrics_html_unlocked()

    def _get_history_markdown_unlocked(self) -> str:
        if not self.history:
            return "*No scene descriptions generated in this session yet.*"

        md_lines = [
            "| # | Time | Task | Speed | Quality | Conf | Spoken Description |",
            "| :-: | :-: | :-: | :-: | :-: | :-: | :-- |",
        ]
        for item in self.history[:15]:
            task_name = html.escape(TASK_LABELS.get(item["task"], item["task"]))
            text_clean = item["text"].replace("|", "-").replace("\n", " ").strip()
            if len(text_clean) > 90:
                text_clean = text_clean[:90] + "..."
            text_clean = html.escape(text_clean)
            q = item.get("quality", 0)
            c = item.get("confidence", 0)
            md_lines.append(
                f"| {item['index']} | `{item['time']}` | **{task_name}** | `{item['latency']}` | "
                f"`{q}/100` | `{c:.0f}%` | {text_clean} |"
            )
        return "\n".join(md_lines)

    def get_history_markdown(self) -> str:
        with self._lock:
            return self._get_history_markdown_unlocked()

    def export_json(self) -> str:
        with self._lock:
            avg_lat = sum(self.latencies) / len(self.latencies) if self.latencies else 0.0
            avg_conf = sum(self.confidence_scores) / len(self.confidence_scores) if self.confidence_scores else 0.0
            data = {
                "app_version": "VisionAI v2.0.0",
                "session_start": time.ctime(self.session_start_time),
                "device": DEVICE.upper(),
                "total_describes": self.total_describes,
                "total_realtime_captures": self.total_realtime_captures,
                "scenes_skipped": self.scenes_skipped,
                "scene_changes": self.scene_changes,
                "avg_latency_sec": round(avg_lat, 3),
                "avg_confidence_pct": round(avg_conf, 2),
                "top_detected_objects": dict(self.object_counts.most_common(20)),
                "history": self.history,
            }
            return json.dumps(data, indent=2)

    def export_html_report(self) -> str:
        """Render a self-contained HTML session telemetry report."""
        with self._lock:
            avg_lat = sum(self.latencies) / len(self.latencies) if self.latencies else 0.0
            avg_conf = sum(self.confidence_scores) / len(self.confidence_scores) if self.confidence_scores else 0.0
            avg_qual = sum(self.quality_scores) / len(self.quality_scores) if self.quality_scores else 0.0
            rows_html = "\n".join(
                f"<tr><td>{it['index']}</td><td>{html.escape(str(it['time']))}</td>"
                f"<td>{html.escape(TASK_LABELS.get(it['task'], it['task']))}</td>"
                f"<td>{html.escape(str(it['latency']))}</td>"
                f"<td>{it.get('quality', 0)}/100</td><td>{it.get('confidence', 0):.0f}%</td>"
                f"<td>{html.escape(str(it['text']))}</td></tr>"
                for it in self.history
            ) or "<tr><td colspan='7'>No captures recorded yet.</td></tr>"
            return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>VisionAI Session Report</title>
<style>
body{{font-family:Segoe UI,system-ui,sans-serif;background:#0f172a;color:#e2e8f0;margin:32px;line-height:1.5}}
h1{{color:#38bdf8;margin-bottom:4px}} .meta{{color:#94a3b8;margin-bottom:20px}}
.kpis{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-bottom:24px}}
.kpi{{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:14px}}
.kpi .val{{font-size:1.5em;font-weight:700;color:#38bdf8}}
table{{width:100%;border-collapse:collapse;background:#1e293b;border-radius:10px;overflow:hidden}}
th,td{{padding:10px 12px;border-bottom:1px solid #334155;text-align:left;font-size:0.92em}}
th{{background:#172554;color:#bae6fd}}
</style></head><body>
<h1>VisionAI — Session Telemetry Report</h1>
<div class="meta">Started: {html.escape(time.ctime(self.session_start_time))} | Device: {DEVICE.upper()}</div>
<div class="kpis">
  <div class="kpi"><div>Total Captures</div><div class="val">{self.total_describes + self.total_realtime_captures}</div></div>
  <div class="kpi"><div>Avg Inference Latency</div><div class="val">{avg_lat:.2f}s</div></div>
  <div class="kpi"><div>Mean Confidence</div><div class="val">{avg_conf:.1f}%</div></div>
  <div class="kpi"><div>Mean Input Quality</div><div class="val">{avg_qual:.0f}/100</div></div>
</div>
<table><thead><tr><th>#</th><th>Time</th><th>Mode</th><th>Latency</th><th>Quality</th><th>Conf</th><th>Output</th></tr></thead>
<tbody>{rows_html}</tbody></table></body></html>"""

    def clear_history(self) -> Tuple[str, str]:
        with self._lock:
            self.history.clear()
            self.drift_log.clear()
            self.object_counts.clear()
            self.quality_scores.clear()
            self.confidence_scores.clear()
            self._entry_counter = 0
            self.total_describes = 0
            self.total_realtime_captures = 0
            self.scenes_skipped = 0
            self.scene_changes = 0
            self.latencies.clear()
            self.tts_latencies.clear()
            self.last_hash = None
            self.last_signature = None
            self.last_task = ""
            self.last_text = ""
            self.last_breakdown = ""
            self.last_voice = ""
            self.last_audio = None
            self.last_latency = 0.0
            self.last_similarity = 1.0
            self.session_start_time = time.time()
            return self._get_metrics_html_unlocked(), "*Session history reset successfully.*"

    def _cleanup_old_files(self) -> None:
        now = time.time()
        keep = []
        for path, ts in self._tmp_files:
            if now - ts > 300 and path != self.last_audio:
                try:
                    os.unlink(path)
                except OSError:
                    pass
            else:
                keep.append((path, ts))
        self._tmp_files = keep


APP_STATE = AppState()
