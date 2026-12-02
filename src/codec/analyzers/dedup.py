"""Drop near-duplicate frames: perceptual hash, SSIM and a changed-pixel check must all agree."""

from __future__ import annotations

from collections.abc import Iterable

import imagehash
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity

COMPARE_WIDTH = 256
PIXEL_DIFF_THRESHOLD = 25


def _comparison_gray(frame: np.ndarray) -> np.ndarray:
    image = Image.fromarray(frame).convert("L")
    height = max(1, round(image.height * COMPARE_WIDTH / image.width))
    return np.asarray(image.resize((COMPARE_WIDTH, height)), dtype=np.uint8)


def is_near_duplicate(
    previous: np.ndarray,
    current: np.ndarray,
    max_phash_distance: int = 6,
    ssim_min: float = 0.95,
    max_changed_fraction: float = 0.002,
) -> bool:
    hash_distance = imagehash.phash(Image.fromarray(previous)) - imagehash.phash(
        Image.fromarray(current)
    )
    if hash_distance > max_phash_distance:
        return False
    previous_gray, current_gray = _comparison_gray(previous), _comparison_gray(current)
    if previous_gray.shape != current_gray.shape:
        return False
    difference = np.abs(previous_gray.astype(np.int16) - current_gray.astype(np.int16))
    if float((difference > PIXEL_DIFF_THRESHOLD).mean()) > max_changed_fraction:
        return False
    return structural_similarity(previous_gray, current_gray, data_range=255) >= ssim_min


def dedup(
    frames: Iterable[tuple[float, np.ndarray]],
    max_phash_distance: int = 6,
    ssim_min: float = 0.95,
    max_changed_fraction: float = 0.002,
) -> list[tuple[float, np.ndarray]]:
    kept: list[tuple[float, np.ndarray]] = []
    for seconds, frame in frames:
        if kept and is_near_duplicate(
            kept[-1][1], frame, max_phash_distance, ssim_min, max_changed_fraction
        ):
            continue
        kept.append((seconds, frame))
    return kept
