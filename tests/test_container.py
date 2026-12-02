import zipfile

import numpy as np
import pytest

from codec.container import MANIFEST_NAME, read_manifest, read_vcf, write_vcf
from codec.elements import MANIFEST_VERSION, Element, ElementKind, Manifest, asset_name


def gradient(height: int, width: int) -> np.ndarray:
    row = np.linspace(0, 255, width, dtype=np.uint8)
    return np.repeat(np.repeat(row[None, :, None], height, axis=0), 3, axis=2)


def sample() -> tuple[Manifest, dict[str, np.ndarray]]:
    elements = [
        Element("kf0000", ElementKind.KEYFRAME, 0.0, 4.0, 1.0, width=160, height=90,
                asset=asset_name("kf0000")),
        Element("pt0000", ElementKind.PATCH, 1.0, 2.0, 0.01, width=32, height=24,
                bbox=(10, 10, 32, 24), asset=asset_name("pt0000")),
        Element("tx0000", ElementKind.TEXT, 1.0, 3.0, 5.0, text="HELLO"),
    ]
    manifest = Manifest(MANIFEST_VERSION, {"file": "x.mp4", "duration_s": 4.0}, {"hash": "h"},
                        {}, elements)
    images = {"kf0000": gradient(90, 160), "pt0000": gradient(24, 32)}
    return manifest, images


def test_round_trip_preserves_manifest_and_images(tmp_path):
    manifest, images = sample()
    path = tmp_path / "clip.vcf"
    write_vcf(path, manifest, images)
    restored, load_image = read_vcf(path)
    assert restored == manifest
    keyframe = load_image("kf0000")
    assert keyframe.size == (160, 90) and keyframe.mode == "RGB"
    difference = np.abs(np.asarray(keyframe, dtype=np.int16) - images["kf0000"].astype(np.int16))
    assert difference.mean() < 3.0
    assert read_manifest(path) == manifest


def test_archive_layout(tmp_path):
    manifest, images = sample()
    path = tmp_path / "clip.vcf"
    write_vcf(path, manifest, images)
    with zipfile.ZipFile(path) as archive:
        assert sorted(archive.namelist()) == sorted(
            [MANIFEST_NAME, "assets/kf0000.webp", "assets/pt0000.webp"]
        )
    assert not (tmp_path / "clip.vcf.part").exists()


def test_missing_image_is_an_error(tmp_path):
    manifest, images = sample()
    del images["pt0000"]
    with pytest.raises(KeyError, match="pt0000"):
        write_vcf(tmp_path / "clip.vcf", manifest, images)
