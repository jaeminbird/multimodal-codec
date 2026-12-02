"""Shared fixtures: tiny synthetic clips with known ground truth, generated once per session."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest

WINDOWS_FONT = Path(r"C:\Windows\Fonts\arial.ttf")


def run_ffmpeg(arguments: list[str], working_directory: Path) -> None:
    completed = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *arguments],
        capture_output=True,
        text=True,
        cwd=working_directory,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {completed.stderr.strip()}")


@dataclass(frozen=True)
class SyntheticClips:
    cut: Path
    text: Path
    moving_box: Path
    tone: Path


@pytest.fixture(scope="session")
def clips(tmp_path_factory: pytest.TempPathFactory) -> SyntheticClips:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not on PATH")
    if not WINDOWS_FONT.exists():
        pytest.skip(f"font {WINDOWS_FONT} is missing")
    root = tmp_path_factory.mktemp("clips")
    # A relative font path avoids escaping the drive colon inside the filter graph.
    shutil.copyfile(WINDOWS_FONT, root / "font.ttf")
    h264 = ["-c:v", "libx264", "-pix_fmt", "yuv420p"]

    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=red:s=320x240:d=3:r=25",
            "-f", "lavfi", "-i", "color=c=blue:s=320x240:d=5:r=25",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]", "-map", "[v]",
            *h264, "cut.mp4",
        ],
        root,
    )
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=white:s=640x360:d=8:r=25",
            "-vf",
            "drawtext=fontfile=font.ttf:text='HELLO 42':fontsize=64:fontcolor=black"
            ":x=(w-text_w)/2:y=(h-text_h)/2:enable='gte(t,5)'",
            *h264, "text.mp4",
        ],
        root,
    )
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=gray:s=640x360:d=6:r=25",
            "-f", "lavfi", "-i", "color=c=red:s=40x40:d=6:r=25",
            "-filter_complex",
            "[0:v][1:v]overlay=x='480+40*(t-2)':y=40:enable='between(t,2,4)'[v]",
            "-map", "[v]", *h264, "moving_box.mp4",
        ],
        root,
    )
    run_ffmpeg(
        [
            "-f", "lavfi", "-i", "color=c=black:s=320x240:d=4:r=25",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
            *h264, "-c:a", "aac", "-shortest", "tone.mp4",
        ],
        root,
    )
    return SyntheticClips(
        cut=root / "cut.mp4",
        text=root / "text.mp4",
        moving_box=root / "moving_box.mp4",
        tone=root / "tone.mp4",
    )


@dataclass(frozen=True)
class SyntheticVcf:
    path: Path
    manifest: object
    load_image: object


@pytest.fixture
def synthetic_vcf(tmp_path: Path) -> SyntheticVcf:
    import numpy as np

    from codec.container import read_vcf, write_vcf
    from codec.elements import MANIFEST_VERSION, Element, ElementKind, Manifest, asset_name
    from codec.rank import DEFAULT_RANK_RULES, rank

    rng = np.random.default_rng(7)
    elements = []
    images = {}
    for index in range(6):
        element_id = f"kf{index:04d}"
        elements.append(Element(element_id, ElementKind.KEYFRAME, index * 20.0, index * 20.0 + 20.0,
                                0.5 + 0.05 * index, width=640, height=360,
                                asset=asset_name(element_id)))
        images[element_id] = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
    for index in range(4):
        element_id = f"pt{index:04d}"
        elements.append(Element(element_id, ElementKind.PATCH, 10.0 + index * 25, 11.0 + index * 25,
                                0.01, width=64, height=64, bbox=(500, 40, 64, 64),
                                asset=asset_name(element_id)))
        images[element_id] = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    for index in range(5):
        elements.append(Element(f"tx{index:04d}", ElementKind.TEXT, 5.0 + index * 22,
                                9.0 + index * 22, 12.0, text=f"SLIDE {index} TITLE"))
    for index in range(5):
        elements.append(Element(f"sp{index:04d}", ElementKind.SPEECH, 2.0 + index * 23,
                                7.0 + index * 23, 9.0,
                                text=f"speaker sentence number {index} about the topic"))
    manifest = Manifest(
        version=MANIFEST_VERSION,
        source={"file": "synthetic.mp4", "duration_s": 120.0, "fps": 25.0, "width": 640,
                "height": 360, "has_audio": True, "analysis_width": 640, "analysis_height": 360},
        settings={"hash": "synthetic"},
        failures={},
        elements=rank(elements, 120.0, DEFAULT_RANK_RULES),
    )
    path = tmp_path / "synthetic.vcf"
    write_vcf(path, manifest, images)
    restored, load_image = read_vcf(path)
    return SyntheticVcf(path=path, manifest=restored, load_image=load_image)
