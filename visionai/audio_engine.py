"""
Audio queue and Dual-Mode TTS engine (Microsoft Edge-TTS Neural + Windows SAPI5 Offline Fallback).
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import threading
from collections import deque
from typing import Any, Dict, Optional, Tuple

from visionai.config import CONFIG, VOICE_MAP


class AudioQueue:
    """Thread-safe FIFO audio queue with immediate interruption support."""

    def __init__(self, max_size: int = 3) -> None:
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

    def clear(self) -> None:
        with self._lock:
            for _, path in self._queue:
                self._safe_delete(path)
            self._queue.clear()
            self._current = None

    def interrupt(self) -> None:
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
    def _safe_delete(path: str) -> None:
        try:
            if path and os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


AUDIO_QUEUE = AudioQueue(max_size=CONFIG.MAX_QUEUE_SIZE)


def resolve_voice_id(voice_input: str) -> str:
    """Resolve user display selection or voice string to an Edge-TTS neural voice ID."""
    if not voice_input:
        return "en-US-AriaNeural"
    if voice_input in VOICE_MAP:
        return VOICE_MAP[voice_input]
    if voice_input in VOICE_MAP.values():
        return voice_input
    cleaned = voice_input.lower()
    for name, vid in VOICE_MAP.items():
        if cleaned in name.lower() or name.lower() in cleaned:
            return vid
    return "en-US-AriaNeural"


def resolve_voice_choice(voice_input: str) -> str:
    """Resolve voice ID or partial label back to a VOICE_MAP display label."""
    if voice_input in VOICE_MAP:
        return voice_input
    cleaned = (voice_input or "").strip().lower()
    for label, vid in VOICE_MAP.items():
        if cleaned == vid.lower() or (cleaned and cleaned in label.lower()):
            return label
    return "Aria - Female US (Expressive)"


def _synthesize_edge_tts(text: str, voice_id: str, rate: str) -> Tuple[Optional[str], bool]:
    """Synthesize text via Microsoft Edge-TTS in an isolated worker thread."""
    import edge_tts

    result_box: Dict[str, Any] = {"path": None, "error": None, "done": threading.Event()}

    def _run_tts_worker() -> None:
        tmp_path: Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{CONFIG.AUDIO_FORMAT}") as f:
                tmp_path = f.name

            async def _generate() -> str:
                communicate = edge_tts.Communicate(text.strip(), voice=voice_id, rate=rate)
                await asyncio.wait_for(communicate.save(tmp_path), timeout=CONFIG.TTS_TIMEOUT)
                return tmp_path

            result_box["path"] = asyncio.run(_generate())
        except BaseException as exc:
            result_box["error"] = exc
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
        finally:
            result_box["done"].set()

    threading.Thread(target=_run_tts_worker, daemon=True, name="vai-edge-tts").start()
    finished = result_box["done"].wait(timeout=CONFIG.TTS_TIMEOUT + 0.5)
    if not finished:
        print(f"[TTS] Edge-TTS timeout ({voice_id}) > {CONFIG.TTS_TIMEOUT:.1f}s")
        return None, True

    err = result_box["error"]
    if err is not None:
        timed_out = isinstance(err, (TimeoutError, asyncio.TimeoutError))
        print(f"[TTS] Edge-TTS error ({voice_id}): {err!r}")
        return None, timed_out

    out_path = result_box["path"]
    if out_path and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        return out_path, False
    return None, False


def _synthesize_sapi5_offline(text: str, rate_pct: int = 1) -> Optional[str]:
    """Synthesize offline WAV speech using Windows SAPI5 COM engine (zero network required)."""
    if sys.platform != "win32":
        return None
    tmp_path: Optional[str] = None
    try:
        import pythoncom  # type: ignore
        import win32com.client  # type: ignore

        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f:
            tmp_path = f.name

        pythoncom.CoInitialize()
        try:
            speaker = win32com.client.Dispatch("SAPI.SpVoice")
            speaker.Rate = max(-5, min(5, rate_pct))
            stream = win32com.client.Dispatch("SAPI.SpFileStream")
            stream.Open(tmp_path, 3)  # SSFMCreateForWrite
            speaker.AudioOutputStream = stream
            speaker.Speak(text.strip())
            stream.Close()
        finally:
            pythoncom.CoUninitialize()

        if tmp_path and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 128:
            return tmp_path
    except Exception as exc:
        print(f"[TTS] Offline SAPI5 fallback unavailable: {exc}")
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
    return None


def text_to_speech(
    text: str,
    voice_input: str = "en-US-AriaNeural",
    rate: Optional[str] = None,
    prefer_offline: bool = False,
) -> Tuple[Optional[str], str]:
    """
    Convert text to speech audio file.

    Returns (audio_filepath, engine_mode) where engine_mode is 'edge', 'sapi5', or 'fallback'.
    """
    if not text or not text.strip():
        return None, "idle"

    if not prefer_offline:
        effective_rate = rate or CONFIG.TTS_RATE
        voice_id = resolve_voice_id(voice_input)
        out, timed_out = _synthesize_edge_tts(text, voice_id, effective_rate)
        if out is not None:
            return out, "edge"
        if not timed_out and voice_id != "en-US-AriaNeural":
            fallback_out, _ = _synthesize_edge_tts(text, "en-US-AriaNeural", effective_rate)
            if fallback_out is not None:
                return fallback_out, "edge"

    offline_out = _synthesize_sapi5_offline(text)
    if offline_out is not None:
        return offline_out, "sapi5"

    return None, "fallback"
