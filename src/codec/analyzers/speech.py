"""Timestamped transcript with faster-whisper: CUDA float16 (Turing has no bf16), CPU int8 fallback."""

from __future__ import annotations

import importlib.metadata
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
    """Make pip-installed CUDA 12 DLLs (the nvidia-cublas-cu12 dependency) discoverable on Windows."""
    if sys.platform != "win32":
        return
    for entry in sys.path:
        nvidia_root = Path(entry) / "nvidia"
        if not nvidia_root.is_dir():
            continue
        for bin_dir in nvidia_root.glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"


def load_whisper_with_fallback(model_size: str = DEFAULT_WHISPER_MODEL, *, device: str | None = None):
    """Load a faster-whisper model and return it.

    `device` is "auto" (CUDA float16, falling back to CPU int8 with a warning), "cuda" (CUDA float16 only;
    RuntimeError carrying the original error on failure) or "cpu" (CPU int8). When None it comes from the
    CODEC_WHISPER_DEVICE environment variable, else "auto". Any other value raises ValueError.

    The returned model carries `codec_runtime`, a dict with keys "model_size", "device", "compute_type",
    "faster_whisper" and "ctranslate2" (package versions), for the encode manifest.
    """
    from faster_whisper import WhisperModel

    device = device or os.environ.get("CODEC_WHISPER_DEVICE") or "auto"
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError(f"unknown whisper device {device!r}; expected 'auto', 'cuda' or 'cpu'")

    def finish(model, used_device: str, compute_type: str):
        model.codec_runtime = {
            "model_size": model_size,
            "device": used_device,
            "compute_type": compute_type,
            "faster_whisper": importlib.metadata.version("faster-whisper"),
            "ctranslate2": importlib.metadata.version("ctranslate2"),
        }
        return model

    if device != "cpu":
        _add_nvidia_dll_directories()
        try:
            model = WhisperModel(model_size, device="cuda", compute_type="float16")
            # CTranslate2 loads cuBLAS lazily; transcribing silence surfaces a missing DLL now.
            segments, _info = model.transcribe(np.zeros(16000, dtype=np.float32))
            list(segments)
            return finish(model, "cuda", "float16")
        except (RuntimeError, ValueError, OSError) as cuda_error:
            if device == "cuda":
                raise RuntimeError(f"Whisper on CUDA failed: {cuda_error}") from cuda_error
            logger.warning("Whisper on CUDA failed (%s); falling back to CPU int8", cuda_error)
    return finish(WhisperModel(model_size, device="cpu", compute_type="int8"), "cpu", "int8")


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


def _has_audio_stream(path: Path) -> bool:
    import av

    with av.open(str(path)) as container:
        return len(container.streams.audio) > 0


def transcribe(
    audio_path: str | Path, model=None, model_size: str = DEFAULT_WHISPER_MODEL
) -> list[Element]:
    if not _has_audio_stream(Path(audio_path).resolve()):
        return []
    model = model or load_whisper_with_fallback(model_size)
    segments, _info = model.transcribe(_decode_audio(audio_path), beam_size=1, vad_filter=True)
    return segments_to_elements(segments)
