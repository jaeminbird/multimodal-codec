"""Shot boundaries (PySceneDetect 0.7.3, ContentDetector) and one keyframe per shot."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scenedetect import ContentDetector, detect

from codec.elements import Element, ElementKind, asset_name
from codec.video import frames_at, probe

NOVELTY_FULL_SCALE = 64.0  # mean absolute gray difference (0-255) that counts as fully novel


def _seconds(timecode) -> float:
    """PySceneDetect timecode to seconds; 0.7 offers `seconds`, older releases `get_seconds()`."""
    seconds = getattr(timecode, "seconds", None)
    if seconds is not None and not callable(seconds):
        return float(seconds)
    return float(timecode.get_seconds())


def detect_shots(
    path: str | Path, threshold: float = 27.0, min_scene_len_frames: int = 15
) -> list[tuple[float, float]]:
    scenes = detect(
        str(path),
        ContentDetector(threshold=threshold, min_scene_len=min_scene_len_frames),
        backend="pyav",
    )
    if not scenes:
        return [(0.0, probe(path).duration_s)]
    return [(_seconds(start), _seconds(end)) for start, end in scenes]


def _thumbnail_gray(frame: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(frame).convert("L").resize((64, 36)), dtype=np.float32)


def keyframes(
    path: str | Path, shots: list[tuple[float, float]], max_side: int | None = 1280
) -> tuple[list[Element], dict[str, np.ndarray]]:
    midpoints = [(start + end) / 2 for start, end in shots]
    frames = frames_at(path, midpoints, max_side)
    elements: list[Element] = []
    images: dict[str, np.ndarray] = {}
    previous_thumbnail: np.ndarray | None = None
    for index, ((start, end), frame) in enumerate(zip(shots, frames, strict=True)):
        thumbnail = _thumbnail_gray(frame)
        if previous_thumbnail is None:
            novelty = 1.0
        else:
            difference = float(np.abs(thumbnail - previous_thumbnail).mean())
            novelty = min(1.0, difference / NOVELTY_FULL_SCALE)
        previous_thumbnail = thumbnail
        element_id = f"kf{index:04d}"
        elements.append(
            Element(
                id=element_id,
                kind=ElementKind.KEYFRAME,
                t_start=start,
                t_end=end,
                score=novelty,
                width=frame.shape[1],
                height=frame.shape[0],
                asset=asset_name(element_id),
            )
        )
        images[element_id] = frame
    return elements, images
