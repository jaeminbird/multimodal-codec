"""The v1 container: a zip of manifest.json plus one WebP asset per image element."""

from __future__ import annotations

import io
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np
from PIL import Image

from codec.elements import Manifest
from codec.imaging import array_to_image

MANIFEST_NAME = "manifest.json"
WEBP_QUALITY = 90

ImageLoader = Callable[[str], Image.Image]


def write_vcf(path: str | Path, manifest: Manifest, images: Mapping[str, np.ndarray]) -> None:
    path = Path(path)
    missing = [e.id for e in manifest.elements if e.is_image and e.id not in images]
    if missing:
        raise KeyError(f"no image array for elements: {missing[:5]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(MANIFEST_NAME, manifest.to_json())
        for element in manifest.elements:
            if not element.is_image:
                continue
            buffer = io.BytesIO()
            array_to_image(images[element.id]).save(
                buffer, format="WEBP", quality=WEBP_QUALITY, method=4
            )
            archive.writestr(element.asset, buffer.getvalue(), compress_type=zipfile.ZIP_STORED)
    temporary.replace(path)


def read_manifest(path: str | Path) -> Manifest:
    with zipfile.ZipFile(path) as archive:
        return Manifest.from_json(archive.read(MANIFEST_NAME).decode("utf-8"))


def read_vcf(path: str | Path) -> tuple[Manifest, ImageLoader]:
    path = Path(path)
    manifest = read_manifest(path)
    assets = {e.id: e.asset for e in manifest.elements if e.is_image}

    def load_image(element_id: str) -> Image.Image:
        with zipfile.ZipFile(path) as archive:
            data = archive.read(assets[element_id])
        image = Image.open(io.BytesIO(data))
        image.load()
        return image.convert("RGB")

    return manifest, load_image
