"""Small image helpers shared by analyzers, the container and renderers."""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def fit_within(width: int, height: int, max_side: int | None) -> tuple[int, int]:
    if max_side is None or max(width, height) <= max_side:
        return width, height
    scale = max_side / max(width, height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def array_to_image(array: np.ndarray) -> Image.Image:
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError(f"expected an RGB uint8 array (height, width, 3), got {array.shape} {array.dtype}")
    return Image.fromarray(array)


def resize_to_max_side(image: Image.Image, max_side: int | None) -> Image.Image:
    size = fit_within(image.width, image.height, max_side)
    if size == image.size:
        return image
    return image.resize(size, Image.Resampling.LANCZOS)


def jpeg_base64(image: Image.Image, quality: int = 85) -> str:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
