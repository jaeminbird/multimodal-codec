"""Timestamped transcript with faster-whisper: CUDA float16 (Turing has no bf16), CPU int8 fallback."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from codec.elements import Element, ElementKind

logger = logging.getLogger(__name__)

DEFAULT_WHISPER_MODEL = "large-v3-turbo"


def _add_nvidia_dll_directories() -> None:
    """Make pip-installed CUDA 12 DLLs (the `cuda-asr` extra) discoverable on Windows."""
    if sys.platform != "win32":
        return
    for entry in sys.path:
        nvidia_root = Path(entry) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for bin_dir in nvidia_root.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def load_whisper_with_fallback(model_size: str = DEFAULT_WHISPER_MODEL):
    from faster_whisper import WhisperModel

    _add_nvidia_dll_directories()
    try:
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
        # CTranslate2 loads cuBLAS lazily; transcribing silence surfaces a missing DLL now.
        segments, _info = model.transcribe(np.zeros(16000, dtype=np.float32))
        list(segments)
        return model
    except (RuntimeError, ValueError, OSError) as cuda_error:
        logger.warning("Whisper on CUDA failed (%s); falling back to CPU int8", cuda_error)
        return WhisperModel(model_size, device="cpu", compute_type="int8")


def segments_to_elements(segments: Iterable) -> list[Element]:
    elements: list[Element] = []
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        start = float(segment.start)
        elements.append(
            Element(
                id=f"sp{len(elements):04d}",
                kind=ElementKind.SPEECH,
                t_start=start,
                t_end=max(start, float(segment.end)),
                score=float(len(text.split())),
                text=text,
            )
        )
    return elements


def _decode_audio(audio_path: str | Path) -> np.ndarray:
    # faster-whisper 1.2.1 calls av.open(metadata_errors=...), which PyAV 19 rejects, so decode with ffmpeg.
    source = Path(audio_path).resolve()
    completed = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(source),
            "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
        ],
        capture_output=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg could not decode {source}: {completed.stderr.decode(errors='replace').strip()}")
    return np.frombuffer(completed.stdout, dtype=np.float32)


def transcribe(
    audio_path: str | Path, model=None, model_size: str = DEFAULT_WHISPER_MODEL
) -> list[Element]:
    model = model or load_whisper_with_fallback(model_size)
    segments, _info = model.transcribe(_decode_audio(audio_path), beam_size=1, vad_filter=True)
    return segments_to_elements(segments)
