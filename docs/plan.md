# codec stage 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the stage 1 codec: an encoder that turns a video into a question-blind, importance-ranked `.vcf` file (keyframes, changed-region patches, OCR text, speech), renderers that cut it to any token budget for Claude and Gemini, and a benchmark harness that measures accuracy against billed tokens on Video-MME against uniform-frame and Gemini-native baselines, within about $50 of API spend.

**Architecture:** A Python package `codec` (src layout) with one module per unit in the spec's component table. Analyzers each produce `Element`s and fail independently; `rank` orders them once at encode time; `container` writes a zip of `manifest.json` plus WebP assets. Everything downstream reads the `.vcf`: renderers select elements in priority order until the budget is spent, then emit them in time order with timestamp labels. `bench` renders, prices, refuses to overspend, calls models (Claude through Message Batches), and logs every request and response so an interrupted run resumes without paying twice. `stats` and `report` turn `results.jsonl` into curves and tables.

**Tech Stack:** Python 3.13 via uv, PyAV, PySceneDetect 0.7.3, imagehash, scikit-image, OpenCV (headless), RapidOCR 3.x on onnxruntime, faster-whisper (CTranslate2), Pillow, anthropic SDK, google-genai (interactions API), openai client (local llama-server, optional), huggingface-hub, pandas, matplotlib, pytest, ruff.

## Global Constraints

- Machine: Windows 11, RTX 2080 8 GB (Turing, sm75): no bf16, no FlashAttention 2. Whisper uses `compute_type="float16"` on CUDA, `"int8"` on CPU fallback.
- Python 3.13 via uv (`requires-python = ">=3.13,<3.14"`); `uv sync` creates `.venv` inside the repo; every command runs as `uv run ...` from `E:\codec`.
- ffmpeg 7.0.2 is on PATH (`C:\Tools\ffmpeg\bin`); PyAV bundles its own FFmpeg for decoding.
- Video-MME file names are YouTube IDs and some start with `-` (e.g. `-ApL8d6tX5U.mp4`). Every path passed to a subprocess (ffmpeg, ffprobe) must be absolute: `str(Path(p).resolve())`, never a bare relative name, or the tool reads it as an option.
- Headline videos are already downloaded and verified (100 files, 11 GB) at `E:\codec-data\videomme\videos\<videoID>.mp4`.
- Repo: `E:\codec`, branch `main`, package name `codec`, import path `src/codec`, console script `codec`.
- Data directory: `E:\codec-data` (env `CODEC_DATA` overrides), outside the repo. Videos, `.vcf` files, previews, frame caches and run outputs live there.
- Licensing: never commit benchmark videos, frames, encoded `.vcf` files or previews of benchmark content. Commit code, question IDs and aggregate results only.
- Video-MME: repo `lmms-eval/Video-MME`, revision `ead1408f75b618502df9a1d8e0950166bf0a2a0b`, 4 options A-D, academic use only.
- Headline slice: 100 videos x 3 questions = 300, list in `docs/research/headline_100videos.csv`, seed `20261201`. Scale slice: 150 videos per duration bucket (450 videos, 1,350 questions), same rule, headline videos forced in. Pilot slice: 20 headline questions (7 short, 7 medium, 6 long).
- Claude image tokens: `ceil(w/28) * ceil(h/28)`; long edge capped at 2,576 px and 4,784 tokens per image (downscaled preserving aspect ratio); more than 20 images in a request requires every side at most 3,000 px; at most 600 images per request.
- Claude models: `claude-haiku-5-5` (grid, Message Batches, effort `low`, thinking `{"type": "disabled"}`), `claude-sonnet-5-5` (spot check, thinking `{"type": "between_tools"}`). Haiku prompts must stay at or below 100,000 input tokens (price cliff: $0.50/$2.50 per MTok above it).
- Claude prices per MTok input/output: Haiku 5.5 $0.10/$0.50 (above 100K prompt tokens $0.50/$2.50); Sonnet 5.5 $2.00/$10.00. Message Batches: 50% off.
- Gemini models: `gemini-3.1-flash-lite` ($0.25/$1.50; static video and codec renders), `gemini-3.5-flash-lite` ($0.30/$2.50; agentic video). Gemini calls are standard (non-batch) interactions calls.
- Gemini token constants (to be verified by the pilot): video 70 tokens/frame at low and medium, 280 at high; audio 25 tokens/s; images 280 low, 560 medium, 1,120 high, 2,240 ultra_high.
- Budget: $50 total API spend; plan for $35 (30% margin). `bench` refuses to start when the estimated cost exceeds the config's `max_usd`, and stops when recorded spend passes it. Set a Claude Console workspace limit of $30 and a Gemini project budget alert at $20 before any live run.
- Every arm that uses speech uses the same transcript: the codec's own faster-whisper speech track, never Video-MME's SRT files.
- Prompt: the lmms-eval Video-MME instruction, "Select the best answer to the following multiple-choice question based on the video. Respond with only the letter (A, B, C, or D) of the correct option."
- Tests: pytest, run with `uv run pytest ...` from `E:\codec`. No network or paid API calls except tests marked `@pytest.mark.live`; model downloads and GPU work are marked `@pytest.mark.slow`. Both are deselected by default (`addopts = "-m 'not live and not slow'"`); run them with `-m live` or `-m slow`.
- Style: YAGNI, fail fast with explicit errors, verbose semantic names, no emoji anywhere (code, comments, logs, docs, commit messages).
- Commits: imperative mood, plain words, no AI attribution and no `Co-Authored-By` trailer.

---

## File Structure

```
E:\codec\
  pyproject.toml                  project metadata, dependencies, pytest markers, ruff config
  .python-version                 3.13 (written by `uv python pin 3.13`)
  .gitignore                      venv, caches, media, encoded files, run outputs
  README.md                       what the project is and how to run it
  docs\
    design.md                     approved spec (copied from E:\resume\reports\2026-12-01-video-codec\design.md)
    plan.md                       this plan
    research\                     research reports, cost.py, headline_100videos.csv
    calibration.md                pilot measurements (Task 22)
    runbook.md                    exact run order for the experiments (Task 23)
  experiments\
    pilot.json                    20-question pilot across arm kinds (Task 22)
    headline.json                 300-question headline arms (Task 23)
    scale_haiku.json              1,350-question Haiku ablation grid (Task 23)
  scripts\
    pilot.py                      live calibration commands (Task 22)
  src\codec\
    __init__.py                   package version
    __main__.py                   `python -m codec`
    cli.py                        argparse entry point; one registrar function per command
    config.py                     data directory and repo root
    elements.py                   ElementKind, Element, Manifest, asset naming
    tokens.py                     Claude and Gemini token accounting
    imaging.py                    resize, array to image, JPEG base64
    video.py                      probe, frame iteration, frames at times, audio extraction
    analyzers\__init__.py         empty
    analyzers\shots.py            shot detection and one keyframe per shot
    analyzers\dedup.py            drop near-duplicate frames
    analyzers\patches.py          changed regions between kept frames
    analyzers\ocr.py              on-screen text merged across time
    analyzers\speech.py           faster-whisper transcript with CPU fallback
    rank.py                       question-blind importance ranking with coverage
    container.py                  write and read the .vcf zip
    encode.py                     encode pipeline, per-analyzer failure capture, caching
    render\__init__.py            empty
    render\common.py              prompts, timestamps, labels, budget selection
    render\claude.py              Claude Messages request builder
    render\gemini.py              Gemini interactions input builder
    render\preview.py             standalone HTML of what the model saw
    baselines.py                  question-only, uniform frames, transcript, Gemini native builders
    data\__init__.py              empty
    data\videomme.py              questions, slices, slice hash
    data\fetch.py                 HTTP range extraction from the remote zips
    models.py                     answer clients (Claude, batches, Gemini, local, fake), letter parsing
    bench.py                      experiment config, pricing, budget guard, resumable runner
    stats.py                      accuracy, McNemar, cluster bootstrap
    report.py                     curves, controls table, paired comparisons, failure list
    calibration.py                helpers for the pilot measurements
  tests\
    conftest.py                   synthetic clips (ffmpeg) and a synthetic .vcf
    test_cli.py, test_elements.py, test_tokens.py, test_video.py, test_shots.py,
    test_dedup.py, test_patches.py, test_ocr.py, test_speech.py, test_rank.py,
    test_container.py, test_encode.py, test_render_claude.py, test_render_gemini.py,
    test_preview.py, test_baselines.py, test_videomme.py, test_fetch.py, test_models.py,
    test_bench.py, test_stats.py, test_report.py, test_calibration.py,
    test_live_apis.py, test_experiments.py
```

---

### Task 1: Scaffold

**Files:**
- Create: `E:\codec\pyproject.toml`, `E:\codec\.gitignore`, `E:\codec\README.md`
- Create: `E:\codec\src\codec\__init__.py`, `E:\codec\src\codec\__main__.py`, `E:\codec\src\codec\cli.py`, `E:\codec\src\codec\config.py`
- Create: `E:\codec\docs\design.md`, `E:\codec\docs\plan.md`, `E:\codec\docs\research\*` (copies)
- Test: `E:\codec\tests\conftest.py`, `E:\codec\tests\test_cli.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `codec.__version__: str = "0.1.0"`
  - `codec.config.DEFAULT_DATA_DIR: Path`, `codec.config.REPO_ROOT: Path`, `codec.config.data_dir() -> Path`, `codec.config.videomme_dir() -> Path`
  - `codec.cli.build_parser() -> argparse.ArgumentParser`, `codec.cli.main(argv: list[str] | None = None) -> int`, `codec.cli.COMMAND_REGISTRARS: list[Callable[[argparse._SubParsersAction], None]]` (each later task adds one registrar)
  - pytest fixture `clips -> SyntheticClips` with fields `cut: Path` (8 s, 320x240, red until 3 s then blue, no audio), `text: Path` (8 s, 640x360 white, black "HELLO 42" from 5 s), `moving_box: Path` (6 s, 640x360 gray, 40x40 red box at y=40 moving right from x=480 during 2-4 s), `tone: Path` (4 s, 320x240 black with a 440 Hz AAC tone)

- [ ] **Step 1: Create the repo, configuration and the failing test**

Run (PowerShell):

```powershell
New-Item -ItemType Directory -Force E:\codec, E:\codec\src\codec, E:\codec\tests, E:\codec\docs, E:\codec-data
cd E:\codec
git init -b main
uv python pin 3.13
Copy-Item E:\resume\reports\2026-12-01-video-codec\design.md E:\codec\docs\design.md
Copy-Item -Recurse E:\resume\reports\2026-12-01-video-codec\research E:\codec\docs\research
Copy-Item E:\resume\reports\2026-12-01-video-codec\plan.md E:\codec\docs\plan.md
```

Create `E:\codec\pyproject.toml`:

```toml
[project]
name = "codec"
version = "0.1.0"
description = "A model-native video format: encode a video once, render it to any token budget for multimodal models."
readme = "README.md"
requires-python = ">=3.13,<3.14"
dependencies = [
  # encoder
  "av>=19.0",
  "numpy>=2.2",
  "pillow>=12.0",
  "opencv-python-headless>=4.10,<6",
  "scenedetect>=0.7.3,<0.8",
  "imagehash>=4.3.2",
  "scikit-image>=0.25",
  "rapidocr>=3.10,<4",
  "onnxruntime>=1.22",
  "faster-whisper>=1.2.1",
  "ctranslate2>=4.7",
  # model clients
  "anthropic>=2.16",
  "google-genai>=3.6",
  "openai>=3.60",
  # data and report
  "huggingface-hub>=1.0",
  "pandas>=2.3",
  "pyarrow>=18",
  "matplotlib>=3.10",
]

[project.optional-dependencies]
# CUDA 12 cuBLAS for CTranslate2 on Windows; only needed if faster-whisper cannot find cublas64_12.dll.
cuda-asr = ["nvidia-cublas-cu12>=12.4"]

[project.scripts]
codec = "codec.cli:main"

[build-system]
requires = ["hatchling>=1.27"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/codec"]

[dependency-groups]
dev = ["pytest>=8.4", "ruff>=0.12"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
  "live: calls a paid API or the network; run with -m live",
  "slow: downloads models or needs the GPU; run with -m slow",
]
addopts = "-m 'not live and not slow'"

[tool.ruff]
line-length = 120
target-version = "py313"

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"]
# zip() over (previous, current) frame pairs is intentionally non-strict.
ignore = ["B905"]
```

Create `E:\codec\.gitignore`:

```gitignore
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
dist/
build/
# media and encoded files never enter the repo (benchmark licensing)
*.mp4
*.mkv
*.webm
*.wav
*.vcf
*.vcf.part
*.jpg
*.jpeg
*.webp
*.preview.html
previews/
data/
runs/
results/
```

Create `E:\codec\README.md`:

```markdown
# codec

A model-native video format. A video is encoded once into a ranked stream of
timestamped elements (shot keyframes, changed-region crops, on-screen text,
speech), and the stream is cut at any token budget and rendered as a request
for Claude or Gemini.

Stage 1 asks how few tokens a multimodal model needs to answer questions about
a video, measured on Video-MME against uniform frames and Gemini's native video
input at matched billed tokens.

Status: in development. See `docs/design.md` for the design and `docs/plan.md`
for the implementation plan.

## Setup

    uv sync
    uv run pytest

Data (videos, encoded files, run outputs) lives outside the repo in
`E:\codec-data`; set `CODEC_DATA` to use another folder.

## License note

Benchmark videos, frames, encoded files and previews of benchmark content are
never committed. Only code, question IDs and aggregate results are published.
```

Create `E:\codec\tests\conftest.py`:

```python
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
```

Create `E:\codec\tests\test_cli.py`:

```python
import subprocess
import sys

import pytest

import codec
from codec import config
from codec.cli import main


def test_package_exposes_version():
    assert codec.__version__ == "0.1.0"


def test_help_exits_cleanly(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    assert "codec" in capsys.readouterr().out


def test_module_entry_point_runs():
    completed = subprocess.run(
        [sys.executable, "-m", "codec", "--help"], capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr


def test_data_dir_defaults_outside_repo(monkeypatch):
    monkeypatch.delenv("CODEC_DATA", raising=False)
    assert config.data_dir() == config.DEFAULT_DATA_DIR
    assert config.REPO_ROOT not in config.data_dir().parents


def test_data_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEC_DATA", str(tmp_path))
    assert config.data_dir() == tmp_path
    assert config.videomme_dir() == tmp_path / "videomme"


def test_repo_root_contains_pyproject():
    assert (config.REPO_ROOT / "pyproject.toml").exists()


def test_synthetic_clips_are_generated(clips):
    for path in (clips.cut, clips.text, clips.moving_box, clips.tone):
        assert path.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv sync` then `uv run pytest tests/test_cli.py -v`
Expected: `uv sync` fails or the test run errors with `ModuleNotFoundError: No module named 'codec'` (hatchling finds no `src/codec` package yet).

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\__init__.py`:

```python
"""codec: a model-native video format, encoded once and rendered to any token budget."""

__version__ = "0.1.0"
```

Create `E:\codec\src\codec\__main__.py`:

```python
from codec.cli import main

raise SystemExit(main())
```

Create `E:\codec\src\codec\config.py`:

```python
"""Paths shared by every command. Data lives outside the repo so media is never committed."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_DATA_DIR = Path(r"E:\codec-data")
REPO_ROOT = Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Root for videos, encoded files and run outputs. Override with the CODEC_DATA variable."""
    return Path(os.environ.get("CODEC_DATA", str(DEFAULT_DATA_DIR)))


def videomme_dir() -> Path:
    return data_dir() / "videomme"
```

Create `E:\codec\src\codec\cli.py`:

```python
"""Command-line entry point. Each command is added by one registrar function listed at the bottom."""

from __future__ import annotations

import argparse

from codec import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codec",
        description="Encode videos into ranked element streams and render them for models.",
    )
    parser.add_argument("--version", action="version", version=f"codec {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    for register_command in COMMAND_REGISTRARS:
        register_command(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    return int(arguments.handler(arguments) or 0)


COMMAND_REGISTRARS: list = []
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv sync` then `uv run pytest tests/test_cli.py -v`
Expected: 7 passed. If `test_synthetic_clips_are_generated` fails with an ffmpeg error, read the stderr in the message; the filter strings are the first suspects.

- [ ] **Step 5: Commit**

```powershell
cd E:\codec
uv run ruff check .
git add .
git commit -m "Scaffold the codec package, CLI entry point, test clips and design docs"
```

---

### Task 2: Elements and manifest

**Files:**
- Create: `E:\codec\src\codec\elements.py`
- Test: `E:\codec\tests\test_elements.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - `MANIFEST_VERSION: int = 1`
  - `class ElementKind(StrEnum)`: `KEYFRAME="keyframe"`, `PATCH="patch"`, `TEXT="text"`, `SPEECH="speech"`; `IMAGE_KINDS: frozenset[ElementKind]`
  - `asset_name(element_id: str) -> str` returns `"assets/<id>.webp"`
  - `@dataclass(frozen=True) class Element(id: str, kind: ElementKind, t_start: float, t_end: float, score: float, width: int | None = None, height: int | None = None, bbox: tuple[int, int, int, int] | None = None, asset: str | None = None, text: str | None = None, priority: float | None = None)` with properties `is_image: bool`, `midpoint: float`, `display_time: float` (midpoint for keyframes, `t_start` otherwise), methods `to_dict() -> dict`, `Element.from_dict(data: dict) -> Element`. `score` is the analyzer's raw importance; `priority` is set by `rank`. `bbox` is `(x, y, width, height)` in analysis-frame pixels.
  - `@dataclass class Manifest(version: int, source: dict, settings: dict, failures: dict[str, str], elements: list[Element], stats: dict = {})` with `to_json() -> str`, `Manifest.from_json(text: str) -> Manifest`, properties `duration_s: float`, method `speech_elements() -> list[Element]` (time order). `source` keys: `file`, `duration_s`, `fps`, `width`, `height`, `has_audio`, `analysis_width`, `analysis_height`.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_elements.py`:

```python
import pytest

from codec.elements import (
    MANIFEST_VERSION,
    Element,
    ElementKind,
    Manifest,
    asset_name,
)


def make_manifest() -> Manifest:
    return Manifest(
        version=MANIFEST_VERSION,
        source={"file": "clip.mp4", "duration_s": 8.0, "fps": 25.0, "width": 320,
                "height": 240, "has_audio": False, "analysis_width": 320, "analysis_height": 240},
        settings={"hash": "abc"},
        failures={"ocr": "RuntimeError: model missing"},
        elements=[
            Element("kf0000", ElementKind.KEYFRAME, 0.0, 3.0, 1.0, width=320, height=240,
                    asset=asset_name("kf0000"), priority=1.0),
            Element("pt0000", ElementKind.PATCH, 2.0, 2.5, 0.01, width=40, height=40,
                    bbox=(280, 40, 40, 40), asset=asset_name("pt0000")),
            Element("tx0000", ElementKind.TEXT, 5.0, 8.0, 8.0, text="HELLO 42"),
            Element("sp0001", ElementKind.SPEECH, 4.0, 5.0, 3.0, text="second part"),
            Element("sp0000", ElementKind.SPEECH, 1.0, 2.0, 3.0, text="first part here"),
        ],
        stats={"encode_seconds": 1.5},
    )


def test_manifest_round_trips_through_json():
    manifest = make_manifest()
    restored = Manifest.from_json(manifest.to_json())
    assert restored == manifest
    assert restored.elements[1].bbox == (280, 40, 40, 40)
    assert restored.elements[0].kind is ElementKind.KEYFRAME


def test_asset_name_and_properties():
    keyframe = make_manifest().elements[0]
    assert asset_name("kf0000") == "assets/kf0000.webp"
    assert keyframe.is_image
    assert keyframe.midpoint == 1.5
    assert keyframe.display_time == 1.5
    text = make_manifest().elements[2]
    assert not text.is_image
    assert text.display_time == 5.0


def test_speech_elements_are_in_time_order():
    speech = make_manifest().speech_elements()
    assert [element.id for element in speech] == ["sp0000", "sp0001"]
    assert make_manifest().duration_s == 8.0


def test_end_before_start_is_rejected():
    with pytest.raises(ValueError, match="before t_start"):
        Element("tx0001", ElementKind.TEXT, 5.0, 4.0, 1.0, text="x")


def test_image_element_without_asset_is_rejected():
    with pytest.raises(ValueError, match="need asset"):
        Element("kf0001", ElementKind.KEYFRAME, 0.0, 1.0, 1.0)


def test_text_element_without_text_is_rejected():
    with pytest.raises(ValueError, match="need text"):
        Element("tx0002", ElementKind.TEXT, 0.0, 1.0, 1.0, text="")


def test_duplicate_ids_are_rejected():
    manifest = make_manifest()
    with pytest.raises(ValueError, match="duplicate"):
        Manifest(manifest.version, manifest.source, manifest.settings, manifest.failures,
                 manifest.elements + [manifest.elements[0]])


def test_unknown_version_is_rejected():
    text = make_manifest().to_json().replace('"version": 1', '"version": 99')
    with pytest.raises(ValueError, match="version"):
        Manifest.from_json(text)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_elements.py -v`
Expected: collection error, `ModuleNotFoundError: No module named 'codec.elements'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\elements.py`:

```python
"""The v1 format's data model: timestamped elements and the manifest that holds them."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from enum import StrEnum

MANIFEST_VERSION = 1


class ElementKind(StrEnum):
    KEYFRAME = "keyframe"
    PATCH = "patch"
    TEXT = "text"
    SPEECH = "speech"


IMAGE_KINDS = frozenset({ElementKind.KEYFRAME, ElementKind.PATCH})


def asset_name(element_id: str) -> str:
    return f"assets/{element_id}.webp"


@dataclass(frozen=True)
class Element:
    id: str
    kind: ElementKind
    t_start: float
    t_end: float
    score: float
    width: int | None = None
    height: int | None = None
    bbox: tuple[int, int, int, int] | None = None
    asset: str | None = None
    text: str | None = None
    priority: float | None = None

    def __post_init__(self) -> None:
        if self.t_end < self.t_start:
            raise ValueError(
                f"element {self.id}: t_end {self.t_end} is before t_start {self.t_start}"
            )
        if self.kind in IMAGE_KINDS:
            if self.asset is None or self.width is None or self.height is None:
                raise ValueError(f"element {self.id}: image elements need asset, width and height")
        elif not self.text:
            raise ValueError(f"element {self.id}: text and speech elements need text")

    @property
    def is_image(self) -> bool:
        return self.kind in IMAGE_KINDS

    @property
    def midpoint(self) -> float:
        return (self.t_start + self.t_end) / 2

    @property
    def display_time(self) -> float:
        """The moment shown in the label: a keyframe is taken at its shot's midpoint."""
        return self.midpoint if self.kind is ElementKind.KEYFRAME else self.t_start

    def to_dict(self) -> dict:
        data = asdict(self)
        data["kind"] = self.kind.value
        data["bbox"] = list(self.bbox) if self.bbox is not None else None
        return data

    @classmethod
    def from_dict(cls, data: dict) -> Element:
        bbox = data.get("bbox")
        return cls(
            id=data["id"],
            kind=ElementKind(data["kind"]),
            t_start=float(data["t_start"]),
            t_end=float(data["t_end"]),
            score=float(data["score"]),
            width=data.get("width"),
            height=data.get("height"),
            bbox=tuple(bbox) if bbox is not None else None,
            asset=data.get("asset"),
            text=data.get("text"),
            priority=data.get("priority"),
        )


@dataclass
class Manifest:
    version: int
    source: dict
    settings: dict
    failures: dict[str, str]
    elements: list[Element]
    stats: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        duplicates = [key for key, count in Counter(e.id for e in self.elements).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate element ids: {duplicates[:5]}")

    @property
    def duration_s(self) -> float:
        return float(self.source["duration_s"])

    def speech_elements(self) -> list[Element]:
        speech = [e for e in self.elements if e.kind is ElementKind.SPEECH]
        return sorted(speech, key=lambda element: (element.t_start, element.id))

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": self.version,
                "source": self.source,
                "settings": self.settings,
                "failures": self.failures,
                "stats": self.stats,
                "elements": [element.to_dict() for element in self.elements],
            },
            indent=2,
            sort_keys=True,
        )

    @classmethod
    def from_json(cls, text: str) -> Manifest:
        data = json.loads(text)
        if data["version"] != MANIFEST_VERSION:
            raise ValueError(
                f"manifest version {data['version']} is not supported (expected {MANIFEST_VERSION})"
            )
        return cls(
            version=data["version"],
            source=data["source"],
            settings=data["settings"],
            failures=data["failures"],
            elements=[Element.from_dict(item) for item in data["elements"]],
            stats=data.get("stats", {}),
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_elements.py -v`
Expected: 8 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/elements.py tests/test_elements.py
git commit -m "Add element and manifest types with JSON round trip"
```

---

### Task 3: Token accounting

**Files:**
- Create: `E:\codec\src\codec\tokens.py`
- Test: `E:\codec\tests\test_tokens.py`

**Interfaces:**
- Consumes: nothing.
- Produces:
  - Constants: `CLAUDE_PATCH_PX = 28`, `CLAUDE_MAX_LONG_EDGE = 2576`, `CLAUDE_MAX_IMAGE_TOKENS = 4784`, `CLAUDE_MAX_IMAGES_PER_REQUEST = 600`, `MANY_IMAGES_THRESHOLD = 20`, `MANY_IMAGES_MAX_SIDE = 3000`, `CHARS_PER_TOKEN = 3.5`
  - `claude_fit(width: int, height: int) -> tuple[int, int]`, `claude_image_tokens(width: int, height: int) -> int`, `text_tokens_estimate(text: str) -> int`
  - Gemini: `GEMINI_IMAGE_TOKENS: dict[str, int]`, `GEMINI_VIDEO_TOKENS_PER_FRAME: dict[str, int]`, `GEMINI_AUDIO_TOKENS_PER_S: int`, `GEMINI_DEFAULT_VIDEO_RESOLUTION = "medium"`, `GEMINI_DEFAULT_VIDEO_FPS = 1.0`, `gemini_image_tokens(resolution: str) -> int`, `gemini_video_tokens(duration_s: float, fps: float | None = None, resolution: str | None = None, include_audio: bool = False) -> int`

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_tokens.py`:

```python
import math

import pytest

from codec import tokens


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (200, 200, 64),
        (1000, 1000, 1296),
        (1092, 1092, 1521),
        (1920, 1080, 2691),
        (2000, 1500, 3888),
        (3840, 2160, 4784),
    ],
)
def test_claude_image_tokens_match_documented_examples(width, height, expected):
    assert tokens.claude_image_tokens(width, height) == expected


def test_claude_fit_keeps_small_images_and_caps_the_long_edge():
    assert tokens.claude_fit(1920, 1080) == (1920, 1080)
    assert tokens.claude_fit(3840, 2160) == (2576, 1449)


def test_claude_fit_caps_tokens_and_keeps_aspect_ratio():
    width, height = tokens.claude_fit(2576, 2576)
    assert width == height
    assert math.ceil(width / 28) * math.ceil(height / 28) <= tokens.CLAUDE_MAX_IMAGE_TOKENS
    assert tokens.claude_image_tokens(2576, 2576) <= tokens.CLAUDE_MAX_IMAGE_TOKENS


def test_claude_fit_rejects_empty_images():
    with pytest.raises(ValueError):
        tokens.claude_fit(0, 10)


def test_text_tokens_estimate_uses_the_calibrated_ratio():
    assert tokens.text_tokens_estimate("") == 0
    text = "x" * 35
    assert tokens.text_tokens_estimate(text) == math.ceil(35 / tokens.CHARS_PER_TOKEN)


def test_gemini_image_levels_are_complete_and_increasing():
    levels = ["low", "medium", "high", "ultra_high"]
    assert list(tokens.GEMINI_IMAGE_TOKENS) == levels
    values = [tokens.gemini_image_tokens(level) for level in levels]
    assert values == sorted(values)
    assert all(value > 0 for value in values)
    with pytest.raises(KeyError):
        tokens.gemini_image_tokens("huge")


def test_gemini_video_tokens_follow_the_constants():
    per_frame = tokens.GEMINI_VIDEO_TOKENS_PER_FRAME["low"]
    assert tokens.gemini_video_tokens(60.0, fps=1.0, resolution="low") == 60 * per_frame
    default = tokens.GEMINI_VIDEO_TOKENS_PER_FRAME[tokens.GEMINI_DEFAULT_VIDEO_RESOLUTION]
    assert tokens.gemini_video_tokens(10.0) == 10 * default
    with_audio = tokens.gemini_video_tokens(10.0, fps=0.5, resolution="high", include_audio=True)
    expected = 5 * tokens.GEMINI_VIDEO_TOKENS_PER_FRAME["high"] + 10 * tokens.GEMINI_AUDIO_TOKENS_PER_S
    assert with_audio == expected
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_tokens.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.tokens'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\tokens.py`:

```python
"""Token accounting by each provider's documented rules.

Claude rules come from platform.claude.com vision docs (verified 2026-12-01). Gemini values
conflict between doc pages (70 vs 66 tokens per frame, 25 vs 32 per second of audio);
the pilot measures them with interaction.usage and updates these constants
(docs/calibration.md). CHARS_PER_TOKEN is an estimate replaced by the pilot's
count_tokens fit.
"""

from __future__ import annotations

import math

CLAUDE_PATCH_PX = 28
CLAUDE_MAX_LONG_EDGE = 2576
CLAUDE_MAX_IMAGE_TOKENS = 4784
CLAUDE_MAX_IMAGES_PER_REQUEST = 600
MANY_IMAGES_THRESHOLD = 20
MANY_IMAGES_MAX_SIDE = 3000

CHARS_PER_TOKEN = 3.5

GEMINI_IMAGE_TOKENS = {"low": 280, "medium": 560, "high": 1120, "ultra_high": 2240}
GEMINI_VIDEO_TOKENS_PER_FRAME = {"low": 70, "medium": 70, "high": 280}
GEMINI_AUDIO_TOKENS_PER_S = 25
GEMINI_DEFAULT_VIDEO_RESOLUTION = "medium"
GEMINI_DEFAULT_VIDEO_FPS = 1.0


def _patch_tokens(width: int, height: int) -> int:
    return math.ceil(width / CLAUDE_PATCH_PX) * math.ceil(height / CLAUDE_PATCH_PX)


def claude_fit(width: int, height: int) -> tuple[int, int]:
    """Size Claude processes an image at: long edge at most 2,576 px, at most 4,784 tokens."""
    if width <= 0 or height <= 0:
        raise ValueError(f"image size must be positive, got {width}x{height}")
    long_edge = max(width, height)
    if long_edge > CLAUDE_MAX_LONG_EDGE:
        scale = CLAUDE_MAX_LONG_EDGE / long_edge
        width, height = max(1, round(width * scale)), max(1, round(height * scale))
    while _patch_tokens(width, height) > CLAUDE_MAX_IMAGE_TOKENS:
        scale = math.sqrt(CLAUDE_MAX_IMAGE_TOKENS / _patch_tokens(width, height))
        new_width = max(1, math.floor(width * scale))
        new_height = max(1, math.floor(height * scale))
        if (new_width, new_height) == (width, height):
            new_width, new_height = max(1, width - 1), max(1, height - 1)
        width, height = new_width, new_height
    return width, height


def claude_image_tokens(width: int, height: int) -> int:
    return _patch_tokens(*claude_fit(width, height))


def text_tokens_estimate(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN) if text else 0


def gemini_image_tokens(resolution: str) -> int:
    return GEMINI_IMAGE_TOKENS[resolution]


def gemini_video_tokens(
    duration_s: float,
    fps: float | None = None,
    resolution: str | None = None,
    include_audio: bool = False,
) -> int:
    frames = math.ceil(duration_s * (fps if fps is not None else GEMINI_DEFAULT_VIDEO_FPS))
    per_frame = GEMINI_VIDEO_TOKENS_PER_FRAME[resolution or GEMINI_DEFAULT_VIDEO_RESOLUTION]
    audio = math.ceil(duration_s * GEMINI_AUDIO_TOKENS_PER_S) if include_audio else 0
    return frames * per_frame + audio
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_tokens.py -v`
Expected: 12 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/tokens.py tests/test_tokens.py
git commit -m "Add Claude and Gemini token accounting"
```

---

### Task 4: Video probe, frame iteration and imaging helpers

**Files:**
- Create: `E:\codec\src\codec\imaging.py`, `E:\codec\src\codec\video.py`
- Test: `E:\codec\tests\test_video.py`

**Interfaces:**
- Consumes: `clips` fixture (Task 1).
- Produces:
  - `codec.imaging.fit_within(width: int, height: int, max_side: int | None) -> tuple[int, int]`, `array_to_image(array: np.ndarray) -> PIL.Image.Image`, `resize_to_max_side(image: Image.Image, max_side: int | None) -> Image.Image`, `jpeg_base64(image: Image.Image, quality: int = 85) -> str`
  - `codec.video.VideoInfo(path: Path, duration_s: float, fps: float, width: int, height: int, has_audio: bool)` (frozen dataclass)
  - `codec.video.probe(path: str | Path) -> VideoInfo`
  - `codec.video.iter_frames(path: str | Path, fps: float, max_side: int | None = None) -> Iterator[tuple[float, np.ndarray]]` (RGB uint8, sampled by timestamp)
  - `codec.video.frames_at(path: str | Path, times: Sequence[float], max_side: int | None = None) -> list[np.ndarray]` (seeks per time)
  - `codec.video.extract_audio_wav(path: str | Path, out_wav: str | Path, sample_rate: int = 16000) -> Path`

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_video.py`:

```python
import base64
import io
import wave

import numpy as np
from PIL import Image

from codec.imaging import array_to_image, fit_within, jpeg_base64, resize_to_max_side
from codec.video import extract_audio_wav, frames_at, iter_frames, probe


def test_fit_within_preserves_aspect_and_leaves_small_sizes():
    assert fit_within(1920, 1080, 512) == (512, 288)
    assert fit_within(320, 240, 512) == (320, 240)
    assert fit_within(320, 240, None) == (320, 240)


def test_jpeg_base64_decodes_to_the_same_size():
    image = array_to_image(np.full((90, 160, 3), 128, dtype=np.uint8))
    decoded = Image.open(io.BytesIO(base64.b64decode(jpeg_base64(image, quality=80))))
    assert decoded.size == (160, 90)
    assert resize_to_max_side(image, 80).size == (80, 45)


def test_probe_reads_duration_size_and_audio(clips):
    info = probe(clips.cut)
    assert abs(info.duration_s - 8.0) < 0.2
    assert (info.width, info.height) == (320, 240)
    assert abs(info.fps - 25.0) < 0.1
    assert not info.has_audio
    assert probe(clips.tone).has_audio


def test_iter_frames_samples_by_time_and_scales(clips):
    frames = list(iter_frames(clips.cut, fps=2.0, max_side=160))
    times = [seconds for seconds, _ in frames]
    assert 15 <= len(frames) <= 17
    assert times == sorted(times)
    assert all(frame.shape == (120, 160, 3) and frame.dtype == np.uint8 for _, frame in frames)


def test_frames_at_returns_the_frame_at_each_time(clips):
    red_frame, blue_frame = frames_at(clips.cut, [1.0, 5.0])
    assert red_frame[..., 0].mean() > 200 and red_frame[..., 2].mean() < 60
    assert blue_frame[..., 2].mean() > 200 and blue_frame[..., 0].mean() < 60


def test_extract_audio_wav_writes_mono_16k(clips, tmp_path):
    wav_path = extract_audio_wav(clips.tone, tmp_path / "audio.wav")
    with wave.open(str(wav_path)) as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getframerate() == 16000
        assert abs(wav_file.getnframes() / 16000 - 4.0) < 0.2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_video.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.imaging'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\imaging.py`:

```python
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
```

Create `E:\codec\src\codec\video.py`:

```python
"""Video access through PyAV (decoding) and the ffmpeg CLI (audio extraction)."""

from __future__ import annotations

import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from codec.imaging import fit_within


@dataclass(frozen=True)
class VideoInfo:
    path: Path
    duration_s: float
    fps: float
    width: int
    height: int
    has_audio: bool


def probe(path: str | Path) -> VideoInfo:
    path = Path(path)
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"{path} has no video stream")
        stream = container.streams.video[0]
        if container.duration is not None:
            duration_s = container.duration / av.time_base
        elif stream.duration is not None:
            duration_s = float(stream.duration * stream.time_base)
        else:
            raise ValueError(f"{path}: duration is unknown")
        fps = float(stream.average_rate) if stream.average_rate else 0.0
        return VideoInfo(
            path=path,
            duration_s=float(duration_s),
            fps=fps,
            width=stream.codec_context.width,
            height=stream.codec_context.height,
            has_audio=len(container.streams.audio) > 0,
        )


def _frame_seconds(frame: av.VideoFrame, stream: av.video.stream.VideoStream) -> float:
    if frame.time is not None:
        return float(frame.time)
    return float(frame.pts * stream.time_base)


def _frame_to_array(frame: av.VideoFrame, max_side: int | None) -> np.ndarray:
    width, height = fit_within(frame.width, frame.height, max_side)
    return frame.reformat(width=width, height=height, format="rgb24").to_ndarray()


def iter_frames(
    path: str | Path, fps: float, max_side: int | None = None
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (seconds, RGB frame) at about `fps` samples per second, by presentation time."""
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    interval = 1.0 / fps
    next_time = 0.0
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for frame in container.decode(stream):
            seconds = _frame_seconds(frame, stream)
            if seconds + 1e-6 < next_time:
                continue
            yield seconds, _frame_to_array(frame, max_side)
            while next_time <= seconds + 1e-6:
                next_time += interval


def frames_at(
    path: str | Path, times: Sequence[float], max_side: int | None = None
) -> list[np.ndarray]:
    """One frame per requested time: the first frame at or after it, or the last frame decoded.

    Seeks to the keyframe before each time, so cost grows with len(times), not video length.
    """
    results: list[np.ndarray] = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for target in times:
            offset = max(0, int(target / stream.time_base)) + (stream.start_time or 0)
            container.seek(offset, stream=stream, backward=True, any_frame=False)
            chosen = None
            for frame in container.decode(stream):
                chosen = frame
                if _frame_seconds(frame, stream) + 1e-6 >= target:
                    break
            if chosen is None:
                raise ValueError(f"{path}: no frame decoded near {target:.2f} s")
            results.append(_frame_to_array(chosen, max_side))
    return results


def extract_audio_wav(path: str | Path, out_wav: str | Path, sample_rate: int = 16000) -> Path:
    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
            "-vn", "-ac", "1", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(out_wav),
        ],
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"ffmpeg could not extract audio from {path}: {completed.stderr.strip()}")
    return out_wav
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_video.py -v`
Expected: 6 passed. If `test_frames_at_returns_the_frame_at_each_time` fails, check whether PyAV reports `frame.time` relative to `stream.start_time` for these clips and adjust the seek offset; that is the most likely mismatch.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/imaging.py src/codec/video.py tests/test_video.py
git commit -m "Add video probing, frame sampling, audio extraction and image helpers"
```

---
### Task 5: Shot analyzer

**Files:**
- Create: `E:\codec\src\codec\analyzers\__init__.py` (empty), `E:\codec\src\codec\analyzers\shots.py`
- Test: `E:\codec\tests\test_shots.py`

**Interfaces:**
- Consumes: `codec.video.probe`, `codec.video.frames_at` (Task 4); `Element`, `ElementKind`, `asset_name` (Task 2).
- Produces:
  - `detect_shots(path: str | Path, threshold: float = 27.0, min_scene_len_frames: int = 15) -> list[tuple[float, float]]` (seconds; whole video as one shot when no cut is found)
  - `keyframes(path: str | Path, shots: list[tuple[float, float]], max_side: int | None = 1280) -> tuple[list[Element], dict[str, np.ndarray]]`: one KEYFRAME element per shot (`id = kf0000...`, `t_start`/`t_end` = shot span, frame taken at the shot midpoint, `score` = visual novelty against the previous keyframe in [0, 1], first keyframe 1.0); the dict maps element id to the RGB frame.

PySceneDetect 0.7 is a breaking release against 0.6 (tooling.md section 3). The code uses `scenedetect.detect(video_path, detector, backend="pyav")` (backend argument since 0.7.1) and converts timecodes through `_seconds`, which prefers a `seconds` property and falls back to `get_seconds()`. The first test exercises the real library so a wrong guess fails at Step 4, not later. `scenedetect` 0.7.3 depends on `opencv-python`, so it installs next to `opencv-python-headless`; the suite passes with both present.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_shots.py`:

```python
from codec.analyzers.shots import detect_shots, keyframes
from codec.elements import ElementKind


def test_detect_shots_finds_the_cut_near_three_seconds(clips):
    shots = detect_shots(clips.cut)
    assert len(shots) == 2
    assert abs(shots[1][0] - 3.0) < 0.2
    assert shots[0][0] == 0.0
    assert abs(shots[-1][1] - 8.0) < 0.2


def test_detect_shots_returns_one_shot_without_cuts(clips):
    shots = detect_shots(clips.moving_box, threshold=90.0)
    assert len(shots) == 1
    assert shots[0][0] == 0.0
    assert abs(shots[0][1] - 6.0) < 0.2


def test_keyframes_takes_one_frame_per_shot(clips):
    shots = detect_shots(clips.cut)
    elements, images = keyframes(clips.cut, shots, max_side=160)
    assert [element.id for element in elements] == ["kf0000", "kf0001"]
    assert all(element.kind is ElementKind.KEYFRAME for element in elements)
    red, blue = images["kf0000"], images["kf0001"]
    assert red.shape == (120, 160, 3)
    assert red[..., 0].mean() > 200 and blue[..., 2].mean() > 200
    assert elements[0].score == 1.0
    assert elements[1].score > 0.3
    assert elements[0].asset == "assets/kf0000.webp"
    assert (elements[0].width, elements[0].height) == (160, 120)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_shots.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.analyzers'`.

- [ ] **Step 3: Write minimal implementation**

Create an empty `E:\codec\src\codec\analyzers\__init__.py`.

Create `E:\codec\src\codec\analyzers\shots.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_shots.py -v`
Expected: 3 passed. If `detect` rejects `backend=`, or timecodes have neither `seconds` nor `get_seconds`, read the installed signature with `uv run python -c "import scenedetect, inspect; print(scenedetect.__version__); print(inspect.signature(scenedetect.detect))"` and fix the call; do not downgrade below 0.7.3.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/analyzers tests/test_shots.py
git commit -m "Add shot detection and per-shot keyframes"
```

---

### Task 6: Dedup

**Files:**
- Create: `E:\codec\src\codec\analyzers\dedup.py`
- Test: `E:\codec\tests\test_dedup.py`

**Interfaces:**
- Consumes: `codec.video.iter_frames` (Task 4).
- Produces:
  - `is_near_duplicate(previous: np.ndarray, current: np.ndarray, max_phash_distance: int = 6, ssim_min: float = 0.95, max_changed_fraction: float = 0.002) -> bool`
  - `dedup(frames: Iterable[tuple[float, np.ndarray]], max_phash_distance: int = 6, ssim_min: float = 0.95, max_changed_fraction: float = 0.002) -> list[tuple[float, np.ndarray]]`: keeps a frame when it is not a near-duplicate of the last kept frame. Near-duplicate means all three hold: perceptual-hash distance at most `max_phash_distance`, SSIM at least `ssim_min`, and at most `max_changed_fraction` of pixels changed by more than 25 gray levels (compared at 256 px wide). The pixel check is what keeps small moving regions that hashes and SSIM miss.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_dedup.py`:

```python
import numpy as np

from codec.analyzers.dedup import dedup, is_near_duplicate
from codec.video import iter_frames


def noisy_gray_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((360, 640, 3), 128, dtype=np.int16)
    return np.clip(base + rng.integers(-2, 3, base.shape), 0, 255).astype(np.uint8)


def test_static_frames_collapse_to_one():
    frames = [(float(index), noisy_gray_frame(index)) for index in range(10)]
    assert len(dedup(frames)) == 1


def test_small_changed_region_is_kept():
    still = noisy_gray_frame(0)
    with_box = still.copy()
    with_box[40:80, 500:540] = (255, 0, 0)
    assert not is_near_duplicate(still, with_box)
    assert len(dedup([(0.0, still), (1.0, with_box)])) == 2


def test_cut_clip_keeps_both_colors(clips):
    kept = dedup(iter_frames(clips.cut, fps=2.0, max_side=160))
    assert 2 <= len(kept) <= 3
    first, last = kept[0][1], kept[-1][1]
    assert first[..., 0].mean() > 200
    assert last[..., 2].mean() > 200


def test_moving_box_frames_are_kept(clips):
    kept = dedup(iter_frames(clips.moving_box, fps=2.0))
    kept_times = [seconds for seconds, _ in kept]
    assert any(2.0 <= seconds <= 4.5 for seconds in kept_times)
    assert len(kept) < 12
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_dedup.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.analyzers.dedup'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\analyzers\dedup.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_dedup.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/analyzers/dedup.py tests/test_dedup.py
git commit -m "Add near-duplicate frame removal"
```

---

### Task 7: Change regions and patches

**Files:**
- Create: `E:\codec\src\codec\analyzers\patches.py`
- Test: `E:\codec\tests\test_patches.py`

**Interfaces:**
- Consumes: `dedup` (Task 6), `iter_frames` (Task 4), `Element`, `ElementKind`, `asset_name` (Task 2).
- Produces:
  - `change_regions(previous: np.ndarray, current: np.ndarray, diff_threshold: int = 25, min_area_fraction: float = 0.001, pad_px: int = 8) -> list[tuple[int, int, int, int]]` (boxes `(x, y, width, height)`, overlapping boxes merged, sorted)
  - `merge_boxes(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]`
  - `patches(kept_frames: list[tuple[float, np.ndarray]], diff_threshold: int = 25, min_area_fraction: float = 0.001, max_area_fraction: float = 0.5) -> tuple[list[Element], dict[str, np.ndarray]]`: one PATCH element per region between consecutive kept frames (`id = pt0000...`, `t_start` = previous kept time, `t_end` = current kept time, `score` = area fraction times mean change magnitude in [0, 1]); regions larger than `max_area_fraction` are scene changes and skipped (keyframes cover them).

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_patches.py`:

```python
import numpy as np

from codec.analyzers.dedup import dedup
from codec.analyzers.patches import change_regions, merge_boxes, patches
from codec.elements import ElementKind
from codec.video import iter_frames


def test_change_regions_finds_one_box_around_the_change():
    previous = np.zeros((360, 640, 3), dtype=np.uint8)
    current = previous.copy()
    current[40:80, 500:540] = 255
    boxes = change_regions(previous, current)
    assert len(boxes) == 1
    x, y, width, height = boxes[0]
    assert x <= 500 and y <= 40 and x + width >= 540 and y + height >= 80
    assert change_regions(previous, previous.copy()) == []


def test_merge_boxes_joins_overlaps_only():
    merged = merge_boxes([(0, 0, 10, 10), (5, 5, 10, 10), (100, 100, 5, 5)])
    assert merged == [(0, 0, 15, 15), (100, 100, 5, 5)]


def test_whole_frame_change_is_not_a_patch():
    red = np.zeros((120, 160, 3), dtype=np.uint8)
    red[..., 0] = 255
    blue = np.zeros((120, 160, 3), dtype=np.uint8)
    blue[..., 2] = 255
    elements, images = patches([(0.0, red), (1.0, blue)])
    assert elements == [] and images == {}


def test_moving_box_patches_are_in_the_top_right_and_seen_between_two_and_five_seconds(clips):
    kept = dedup(iter_frames(clips.moving_box, fps=2.0))
    elements, images = patches(kept)
    assert elements, "expected at least one patch"
    for element in elements:
        x, y, width, height = element.bbox
        assert element.kind is ElementKind.PATCH
        assert x >= 320 and y + height <= 180
        # t_start is the previous kept frame (0 s: dedup collapses the static start).
        assert 2.0 <= element.t_end <= 5.0
        assert images[element.id].shape == (height, width, 3)
        assert 0.0 < element.score <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_patches.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.analyzers.patches'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\analyzers\patches.py`:

```python
"""Regions that changed between consecutive kept frames, cropped at analysis resolution."""

from __future__ import annotations

import cv2
import numpy as np

from codec.elements import Element, ElementKind, asset_name

Box = tuple[int, int, int, int]


def _boxes_overlap(first: Box, second: Box) -> bool:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def _union(first: Box, second: Box) -> Box:
    left = min(first[0], second[0])
    top = min(first[1], second[1])
    right = max(first[0] + first[2], second[0] + second[2])
    bottom = max(first[1] + first[3], second[1] + second[3])
    return left, top, right - left, bottom - top


def merge_boxes(boxes: list[Box]) -> list[Box]:
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        for first_index in range(len(merged)):
            for second_index in range(first_index + 1, len(merged)):
                if _boxes_overlap(merged[first_index], merged[second_index]):
                    merged[first_index] = _union(merged[first_index], merged[second_index])
                    del merged[second_index]
                    changed = True
                    break
            if changed:
                break
    return sorted(merged)


def _pad(box: Box, pad_px: int, frame_width: int, frame_height: int) -> Box:
    x, y, width, height = box
    left, top = max(0, x - pad_px), max(0, y - pad_px)
    right = min(frame_width, x + width + pad_px)
    bottom = min(frame_height, y + height + pad_px)
    return left, top, right - left, bottom - top


def change_regions(
    previous: np.ndarray,
    current: np.ndarray,
    diff_threshold: int = 25,
    min_area_fraction: float = 0.001,
    pad_px: int = 8,
) -> list[Box]:
    if previous.shape != current.shape:
        raise ValueError(f"frames differ in shape: {previous.shape} vs {current.shape}")
    previous_gray = cv2.GaussianBlur(cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    current_gray = cv2.GaussianBlur(cv2.cvtColor(current, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    difference = cv2.absdiff(previous_gray, current_gray)
    _, mask = cv2.threshold(difference, diff_threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_height, frame_width = mask.shape
    min_area = min_area_fraction * frame_width * frame_height
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if width * height >= min_area:
            boxes.append(_pad((x, y, width, height), pad_px, frame_width, frame_height))
    return merge_boxes(boxes)


def patches(
    kept_frames: list[tuple[float, np.ndarray]],
    diff_threshold: int = 25,
    min_area_fraction: float = 0.001,
    max_area_fraction: float = 0.5,
) -> tuple[list[Element], dict[str, np.ndarray]]:
    elements: list[Element] = []
    images: dict[str, np.ndarray] = {}
    for (previous_time, previous), (current_time, current) in zip(kept_frames, kept_frames[1:]):
        if previous.shape != current.shape:
            continue
        frame_area = current.shape[0] * current.shape[1]
        for x, y, width, height in change_regions(
            previous, current, diff_threshold, min_area_fraction
        ):
            area_fraction = width * height / frame_area
            if area_fraction > max_area_fraction:
                continue
            crop = np.ascontiguousarray(current[y : y + height, x : x + width])
            before = previous[y : y + height, x : x + width]
            magnitude = float(np.abs(crop.astype(np.int16) - before.astype(np.int16)).mean()) / 255.0
            element_id = f"pt{len(elements):04d}"
            elements.append(
                Element(
                    id=element_id,
                    kind=ElementKind.PATCH,
                    t_start=previous_time,
                    t_end=current_time,
                    score=area_fraction * magnitude,
                    width=width,
                    height=height,
                    bbox=(x, y, width, height),
                    asset=asset_name(element_id),
                )
            )
            images[element_id] = crop
    return elements, images
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_patches.py -v`
Expected: 4 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/analyzers/patches.py tests/test_patches.py
git commit -m "Add changed-region detection and patch elements"
```

---

### Task 8: OCR

**Files:**
- Create: `E:\codec\src\codec\analyzers\ocr.py`
- Test: `E:\codec\tests\test_ocr.py`

**Interfaces:**
- Consumes: `Element`, `ElementKind` (Task 2); `iter_frames` (Task 4) in the slow test.
- Produces:
  - `normalize_line(text: str) -> str` (collapse whitespace, casefold)
  - `create_ocr_engine() -> object` (a `rapidocr.RapidOCR` instance)
  - `read_lines(engine, frame: np.ndarray, min_confidence: float) -> list[str]`
  - `ocr_text_elements(frames: Iterable[tuple[float, np.ndarray]], min_confidence: float = 0.6, engine: object | None = None, end_time: float | None = None) -> list[Element]`: TEXT elements (`id = tx0000...`). A line seen in consecutive samples is one element; `t_start` is the first sample where it appears, `t_end` the first later sample where it is gone (or `end_time`, else the last sample time). `score` = character count.

RapidOCR 3.x call shape (repo README): `engine = RapidOCR(); result = engine(image)`; `result.txts` and `result.scores` are tuples, or `None` when nothing is found. The fast tests use a fake engine with that shape; the slow test runs the real engine (it downloads its ONNX models on first use).

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_ocr.py`:

```python
from types import SimpleNamespace

import numpy as np
import pytest

from codec.analyzers.ocr import normalize_line, ocr_text_elements
from codec.elements import ElementKind
from codec.video import iter_frames


class ScriptedEngine:
    """Returns a fixed list of lines per call, in the RapidOCR 3.x result shape."""

    def __init__(self, script: list[list[str]]):
        self.script = list(script)

    def __call__(self, image):
        lines = self.script.pop(0)
        if not lines:
            return SimpleNamespace(txts=None, scores=None)
        return SimpleNamespace(txts=tuple(lines), scores=tuple(0.9 for _ in lines))


def blank_frames(count: int):
    return [(float(index), np.zeros((10, 10, 3), dtype=np.uint8)) for index in range(count)]


def test_normalize_line():
    assert normalize_line("  Hello   World ") == "hello world"


def test_lines_are_merged_across_consecutive_samples():
    engine = ScriptedEngine([[], ["EXIT 14"], ["exit  14", "SALE"], ["SALE"], [], ["EXIT 14"]])
    elements = ocr_text_elements(blank_frames(6), engine=engine, end_time=6.0)
    summary = [(element.text, element.t_start, element.t_end) for element in elements]
    assert summary == [
        ("EXIT 14", 1.0, 3.0),
        ("SALE", 2.0, 4.0),
        ("EXIT 14", 5.0, 6.0),
    ]
    assert [element.id for element in elements] == ["tx0000", "tx0001", "tx0002"]
    assert all(element.kind is ElementKind.TEXT for element in elements)
    assert elements[0].score == 7.0


def test_low_confidence_lines_are_dropped():
    class LowConfidenceEngine:
        def __call__(self, image):
            return SimpleNamespace(txts=("blurry",), scores=(0.2,))

    assert ocr_text_elements(blank_frames(2), engine=LowConfidenceEngine()) == []


@pytest.mark.slow
def test_real_ocr_reads_the_text_clip(clips):
    pytest.importorskip("rapidocr")
    elements = ocr_text_elements(iter_frames(clips.text, fps=2.0), end_time=8.0)
    matches = [e for e in elements if "HELLO42" in e.text.replace(" ", "").upper()]
    assert matches, [element.text for element in elements]
    assert 4.5 <= matches[0].t_start <= 6.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ocr.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.analyzers.ocr'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\analyzers\ocr.py`:

```python
"""On-screen text with RapidOCR (ONNX Runtime, CPU), merged across consecutive samples."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from codec.elements import Element, ElementKind


def normalize_line(text: str) -> str:
    return " ".join(text.split()).casefold()


def create_ocr_engine():
    from rapidocr import RapidOCR

    return RapidOCR()


def read_lines(engine, frame: np.ndarray, min_confidence: float) -> list[str]:
    # RapidOCR follows OpenCV's BGR channel order for arrays.
    result = engine(np.ascontiguousarray(frame[:, :, ::-1]))
    texts = result.txts or ()
    scores = result.scores or ()
    return [
        text.strip()
        for text, score in zip(texts, scores, strict=True)
        if text.strip() and float(score) >= min_confidence
    ]


def ocr_text_elements(
    frames: Iterable[tuple[float, np.ndarray]],
    min_confidence: float = 0.6,
    engine=None,
    end_time: float | None = None,
) -> list[Element]:
    engine = engine or create_ocr_engine()
    open_lines: dict[str, tuple[float, str]] = {}
    closed: list[tuple[float, float, str]] = []
    last_time = 0.0
    for seconds, frame in frames:
        last_time = seconds
        current: dict[str, str] = {}
        for text in read_lines(engine, frame, min_confidence):
            current.setdefault(normalize_line(text), text)
        for key in list(open_lines):
            if key not in current:
                start, text = open_lines.pop(key)
                closed.append((start, seconds, text))
        for key, text in current.items():
            if key not in open_lines:
                open_lines[key] = (seconds, text)
    final_time = end_time if end_time is not None else last_time
    for start, text in open_lines.values():
        closed.append((start, max(start, final_time), text))
    closed.sort(key=lambda item: (item[0], item[2]))
    return [
        Element(
            id=f"tx{index:04d}",
            kind=ElementKind.TEXT,
            t_start=start,
            t_end=end,
            score=float(len(text)),
            text=text,
        )
        for index, (start, end, text) in enumerate(closed)
    ]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_ocr.py -v`
Expected: 3 passed, 1 deselected.
Run: `uv run pytest tests/test_ocr.py -m slow -v`
Expected: 1 passed (first run downloads the RapidOCR models). If the result object lacks `txts`/`scores`, print `type(result)` and `dir(result)` from a one-line script and fix `read_lines`; the fake engine then needs the same shape.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/analyzers/ocr.py tests/test_ocr.py
git commit -m "Add OCR text elements merged across samples"
```

---

### Task 9: Speech

**Files:**
- Create: `E:\codec\src\codec\analyzers\speech.py`
- Test: `E:\codec\tests\test_speech.py`

**Interfaces:**
- Consumes: `Element`, `ElementKind` (Task 2).
- Produces:
  - `DEFAULT_WHISPER_MODEL = "large-v3-turbo"`
  - `load_whisper_with_fallback(model_size: str = DEFAULT_WHISPER_MODEL) -> faster_whisper.WhisperModel`: CUDA float16, verified by transcribing one second of silence (which forces the CUDA libraries to load); on `RuntimeError`, `ValueError` or `OSError` falls back to CPU int8 and logs a warning.
  - `segments_to_elements(segments: Iterable) -> list[Element]`: SPEECH elements (`id = sp0000...`), empty segments dropped, `score` = word count.
  - `transcribe(audio_path: str | Path, model=None, model_size: str = DEFAULT_WHISPER_MODEL) -> list[Element]`

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_speech.py`:

```python
import subprocess
import sys
from types import SimpleNamespace

import pytest

from codec.analyzers.speech import segments_to_elements, transcribe
from codec.elements import ElementKind

PHRASE = "the codec test phrase"


def test_segments_become_speech_elements():
    segments = [
        SimpleNamespace(start=0.5, end=1.5, text=" hello there "),
        SimpleNamespace(start=1.5, end=1.6, text="   "),
        SimpleNamespace(start=2.0, end=3.0, text="general kenobi"),
    ]
    elements = segments_to_elements(segments)
    assert [(e.id, e.text, e.t_start, e.t_end, e.score) for e in elements] == [
        ("sp0000", "hello there", 0.5, 1.5, 2.0),
        ("sp0001", "general kenobi", 2.0, 3.0, 2.0),
    ]
    assert all(element.kind is ElementKind.SPEECH for element in elements)


@pytest.fixture(scope="module")
def spoken_wav(tmp_path_factory):
    if sys.platform != "win32":
        pytest.skip("speech fixture uses Windows SAPI")
    wav_path = tmp_path_factory.mktemp("speech") / "phrase.wav"
    command = (
        "Add-Type -AssemblyName System.Speech; "
        "$synthesizer = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$synthesizer.SetOutputToWaveFile('{wav_path}'); "
        f"$synthesizer.Speak('{PHRASE}'); "
        "$synthesizer.Dispose()"
    )
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True
    )
    if completed.returncode != 0 or not wav_path.exists():
        pytest.skip(f"SAPI synthesis unavailable: {completed.stderr.strip()}")
    return wav_path


@pytest.mark.slow
def test_transcribe_recovers_the_spoken_phrase(spoken_wav):
    pytest.importorskip("faster_whisper")
    elements = transcribe(spoken_wav, model_size="tiny.en")
    text = " ".join(element.text for element in elements).lower()
    assert "test" in text and "phrase" in text
    assert elements[0].t_start < 1.5
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_speech.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.analyzers.speech'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\analyzers\speech.py`:

```python
"""Timestamped transcript with faster-whisper: CUDA float16 (Turing has no bf16), CPU int8 fallback."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from codec.elements import Element, ElementKind

logger = logging.getLogger(__name__)

DEFAULT_WHISPER_MODEL = "large-v3-turbo"


def load_whisper_with_fallback(model_size: str = DEFAULT_WHISPER_MODEL):
    from faster_whisper import WhisperModel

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


def transcribe(
    audio_path: str | Path, model=None, model_size: str = DEFAULT_WHISPER_MODEL
) -> list[Element]:
    model = model or load_whisper_with_fallback(model_size)
    segments, _info = model.transcribe(str(audio_path), beam_size=1, vad_filter=True)
    return segments_to_elements(segments)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_speech.py -v`
Expected: 1 passed, 1 deselected.
Run: `uv run pytest tests/test_speech.py -m slow -v`
Expected: 1 passed (downloads `tiny.en`, about 75 MB). A log line "falling back to CPU int8" means CUDA 12 cuBLAS was not found; before encoding at scale, fix it with `uv sync --extra cuda-asr` plus `os.add_dll_directory` on the `nvidia\cublas\bin` folder, or the Purfview DLL bundle on PATH (tooling.md section 3), then re-run and confirm the warning is gone.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/analyzers/speech.py tests/test_speech.py
git commit -m "Add faster-whisper speech elements with CPU fallback"
```

---
### Task 10: Ranking

**Files:**
- Create: `E:\codec\src\codec\rank.py`
- Test: `E:\codec\tests\test_rank.py`

**Interfaces:**
- Consumes: `Element`, `ElementKind`, `asset_name` (Task 2).
- Produces:
  - `ALL_KINDS: frozenset[str]` = `{"keyframe", "patch", "text", "speech"}`
  - `@dataclass(frozen=True) class RankRules(kind_weights: dict[str, float] = {"keyframe": 1.0, "patch": 0.6, "text": 0.8, "speech": 0.9}, enabled_kinds: frozenset[str] = ALL_KINDS, use_features: bool = True, use_coverage: bool = True)`
  - `DEFAULT_RANK_RULES = RankRules()`
  - `feature_value(element: Element) -> float` in [0, 1]
  - `rank(elements: Sequence[Element], duration_s: float, rules: RankRules = DEFAULT_RANK_RULES) -> list[Element]`: elements of enabled kinds in priority order, each a copy with `priority` set to the value at which it was picked; `score` is left unchanged so the manifest can be re-ranked under other rules. Ties break by element id.

Ranking is question-blind. Base value = kind weight times `feature_value` (keyframe: half novelty, half shot length up to 10 s; patch: `min(1, 5 * sqrt(score))`; text: characters up to 40; speech: half words up to 20, half duration up to 10 s). With coverage on, the picker is greedy: each step takes the element maximizing base value times a coverage factor, where the coverage factor is 1.0 for the first element of a kind and otherwise `min(1, 0.01 + d / duration)`, with `d` the distance in seconds from the element's midpoint to the nearest already-picked element of the same kind. Coverage never exceeds 1 and only shrinks as picks accumulate, so picked priorities never increase. A prefix therefore spreads over the whole video (bisection-like order), and kinds interleave. With coverage off, elements sort by base value.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_rank.py`:

```python
import random

from codec.elements import Element, ElementKind, asset_name
from codec.rank import DEFAULT_RANK_RULES, RankRules, feature_value, rank


def keyframe(index: int, start: float, end: float, novelty: float = 0.5) -> Element:
    element_id = f"kf{index:04d}"
    return Element(element_id, ElementKind.KEYFRAME, start, end, novelty, width=64,
                   height=36, asset=asset_name(element_id))


def text(index: int, start: float, content: str) -> Element:
    return Element(f"tx{index:04d}", ElementKind.TEXT, start, start + 2.0,
                   float(len(content)), text=content)


def mixed_elements() -> list[Element]:
    elements = [keyframe(index, index * 10.0, index * 10.0 + 10.0) for index in range(10)]
    elements += [text(index, index * 9.0 + 1.0, f"slide title {index}") for index in range(10)]
    elements.append(Element("sp0000", ElementKind.SPEECH, 3.0, 8.0, 12.0, text="a b c"))
    elements.append(Element("pt0000", ElementKind.PATCH, 40.0, 41.0, 0.02, width=20,
                            height=20, bbox=(0, 0, 20, 20), asset=asset_name("pt0000")))
    return elements


def test_feature_values_are_bounded():
    for element in mixed_elements():
        assert 0.0 <= feature_value(element) <= 1.0


def test_rank_is_deterministic_and_independent_of_input_order():
    elements = mixed_elements()
    shuffled = list(elements)
    random.Random(3).shuffle(shuffled)
    first = rank(elements, 100.0)
    assert [e.id for e in first] == [e.id for e in rank(shuffled, 100.0)]
    assert sorted(e.id for e in first) == sorted(e.id for e in elements)


def test_first_picks_cover_the_timeline():
    elements = [keyframe(index, float(index), float(index) + 1.0) for index in range(100)]
    first_five = sorted(e.midpoint for e in rank(elements, 100.0)[:5])
    gaps = [later - earlier for earlier, later in zip(first_five, first_five[1:])]
    assert max(gaps) <= 26.0
    assert first_five[0] < 5.0 and first_five[-1] > 95.0


def test_priority_is_set_and_never_increases():
    ranked = rank(mixed_elements(), 100.0)
    priorities = [element.priority for element in ranked]
    assert all(priority is not None for priority in priorities)
    assert priorities == sorted(priorities, reverse=True)
    assert ranked[0].score == next(e for e in mixed_elements() if e.id == ranked[0].id).score


def test_disabled_kinds_are_removed():
    rules = RankRules(enabled_kinds=frozenset({"keyframe", "patch"}))
    kinds = {element.kind for element in rank(mixed_elements(), 100.0, rules)}
    assert kinds == {ElementKind.KEYFRAME, ElementKind.PATCH}


def test_without_features_or_coverage_order_follows_kind_weight_then_id():
    rules = RankRules(use_features=False, use_coverage=False)
    ranked = rank(mixed_elements(), 100.0, rules)
    weights = [rules.kind_weights[element.kind.value] for element in ranked]
    assert weights == sorted(weights, reverse=True)
    keyframe_ids = [e.id for e in ranked if e.kind is ElementKind.KEYFRAME]
    assert keyframe_ids == sorted(keyframe_ids)


def test_default_rules_are_exported():
    assert DEFAULT_RANK_RULES == RankRules()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_rank.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.rank'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\rank.py`:

```python
"""Question-blind importance ranking, computed once at encode time.

The weights and feature scales are starting values; ablations switch rules off through
RankRules rather than editing them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from codec.elements import Element, ElementKind

ALL_KINDS = frozenset(kind.value for kind in ElementKind)


def _default_kind_weights() -> dict[str, float]:
    return {"keyframe": 1.0, "patch": 0.6, "text": 0.8, "speech": 0.9}


@dataclass(frozen=True)
class RankRules:
    kind_weights: dict[str, float] = field(default_factory=_default_kind_weights)
    enabled_kinds: frozenset[str] = ALL_KINDS
    use_features: bool = True
    use_coverage: bool = True

    def __post_init__(self) -> None:
        unknown = set(self.enabled_kinds) - ALL_KINDS
        if unknown:
            raise ValueError(f"unknown element kinds: {sorted(unknown)}")
        missing = ALL_KINDS - set(self.kind_weights)
        if missing:
            raise ValueError(f"kind_weights is missing: {sorted(missing)}")


DEFAULT_RANK_RULES = RankRules()


def feature_value(element: Element) -> float:
    duration = element.t_end - element.t_start
    if element.kind is ElementKind.KEYFRAME:
        return 0.5 * min(1.0, max(0.0, element.score)) + 0.5 * min(1.0, duration / 10.0)
    if element.kind is ElementKind.PATCH:
        return min(1.0, 5.0 * math.sqrt(max(0.0, element.score)))
    if element.kind is ElementKind.TEXT:
        return min(1.0, element.score / 40.0)
    return 0.5 * min(1.0, element.score / 20.0) + 0.5 * min(1.0, duration / 10.0)


def rank(
    elements: Sequence[Element], duration_s: float, rules: RankRules = DEFAULT_RANK_RULES
) -> list[Element]:
    candidates = sorted(
        (e for e in elements if e.kind.value in rules.enabled_kinds), key=lambda e: e.id
    )
    base = {
        e.id: rules.kind_weights[e.kind.value] * (feature_value(e) if rules.use_features else 1.0)
        for e in candidates
    }
    if not rules.use_coverage:
        ordered = sorted(candidates, key=lambda e: (-base[e.id], e.id))
        return [replace(e, priority=base[e.id]) for e in ordered]

    span = max(duration_s, 1e-6)
    nearest_picked_distance: dict[str, float | None] = {e.id: None for e in candidates}
    remaining = list(candidates)
    picked: list[Element] = []
    while remaining:
        best_index, best_priority = 0, -1.0
        for index, element in enumerate(remaining):
            distance = nearest_picked_distance[element.id]
            coverage = 1.0 if distance is None else min(1.0, 0.01 + distance / span)
            priority = base[element.id] * coverage
            if priority > best_priority:
                best_index, best_priority = index, priority
        chosen = remaining.pop(best_index)
        picked.append(replace(chosen, priority=best_priority))
        for element in remaining:
            if element.kind is chosen.kind:
                distance = abs(element.midpoint - chosen.midpoint)
                current = nearest_picked_distance[element.id]
                if current is None or distance < current:
                    nearest_picked_distance[element.id] = distance
    return picked
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_rank.py -v`
Expected: 7 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/rank.py tests/test_rank.py
git commit -m "Add question-blind ranking with temporal coverage"
```

---

### Task 11: Container

**Files:**
- Create: `E:\codec\src\codec\container.py`
- Test: `E:\codec\tests\test_container.py`

**Interfaces:**
- Consumes: `Manifest`, `Element`, `MANIFEST_VERSION`, `asset_name` (Task 2); `array_to_image` (Task 4).
- Produces:
  - `MANIFEST_NAME = "manifest.json"`, `WEBP_QUALITY = 90`
  - `ImageLoader = Callable[[str], PIL.Image.Image]` (takes an element id, returns an RGB image)
  - `write_vcf(path: str | Path, manifest: Manifest, images: Mapping[str, np.ndarray]) -> None` (raises `KeyError` naming any image element without an array; writes to `<path>.part` then renames)
  - `read_manifest(path: str | Path) -> Manifest`
  - `read_vcf(path: str | Path) -> tuple[Manifest, ImageLoader]` (images load lazily; the zip is opened per call so no handle stays open on Windows)

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_container.py`:

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_container.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.container'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\container.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_container.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/container.py tests/test_container.py
git commit -m "Add the vcf container writer and lazy reader"
```

---

### Task 12: Encode pipeline and CLI

**Files:**
- Create: `E:\codec\src\codec\encode.py`
- Modify: `E:\codec\src\codec\cli.py`
- Test: `E:\codec\tests\test_encode.py`

**Interfaces:**
- Consumes: `probe`, `iter_frames`, `extract_audio_wav` (Task 4); `fit_within` (Task 4); `detect_shots`, `keyframes` (Task 5); `dedup` (Task 6); `patches` (Task 7); `ocr_text_elements`, `create_ocr_engine` (Task 8); `transcribe`, `load_whisper_with_fallback` (Task 9); `rank`, `DEFAULT_RANK_RULES` (Task 10); `write_vcf`, `read_manifest` (Task 11).
- Produces:
  - `@dataclass(frozen=True) class EncodeSettings(analysis_fps: float = 1.0, analysis_max_side: int = 1280, keyframe_max_side: int = 1280, shot_threshold: float = 27.0, dedup_max_phash_distance: int = 6, dedup_ssim_min: float = 0.95, dedup_max_changed_fraction: float = 0.002, patch_diff_threshold: int = 25, patch_min_area_fraction: float = 0.001, enable_ocr: bool = True, ocr_min_confidence: float = 0.6, enable_speech: bool = True, whisper_model: str = "large-v3-turbo")` with `to_dict() -> dict` and `settings_hash() -> str` (16 hex chars, includes `codec.__version__`)
  - `DEFAULT_ENCODE_SETTINGS = EncodeSettings()`
  - `encode(video_path: str | Path, out_path: str | Path, settings: EncodeSettings = DEFAULT_ENCODE_SETTINGS, *, force: bool = False, speech_model=None, ocr_engine=None) -> Manifest`. Returns the cached manifest without work when `out_path` exists and its `settings["hash"]` matches. Each analyzer runs in its own `try`; a failure is recorded in `manifest.failures[<analyzer>]` as `"<ExceptionType>: <message>"` and the encode continues. Analyzer keys: `shots`, `dedup`, `patches`, `ocr`, `speech`.
  - `encode_directory(videos_dir: str | Path, vcf_dir: str | Path, settings: EncodeSettings = DEFAULT_ENCODE_SETTINGS) -> list[dict]`: encodes every `*.mp4` to `<vcf_dir>/<stem>.vcf`, loading Whisper and OCR once; appends one JSON line per newly encoded video to `<vcf_dir>/encode_stats.jsonl` with keys `video`, `duration_s`, `encode_seconds`, `failures`; returns those rows.
  - CLI: `codec encode <video> <out.vcf> [--no-ocr] [--no-speech] [--force]` and `codec encode-dir <videos_dir> <vcf_dir> [--no-ocr] [--no-speech]`.
  - Manifest content: `source` = `file`, `duration_s`, `fps`, `width`, `height`, `has_audio`, `analysis_width`, `analysis_height`; `settings` = `EncodeSettings.to_dict()` plus `hash` and `encoder_version`; `stats` = `encode_seconds`, `kept_frames`; `elements` in default rank order.

Keyframes are stored at one resolution (`keyframe_max_side`) and renderers downscale per budget; the spec's "few resolution tiers" is deferred because one stored size serves every tier.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_encode.py`:

```python
import json
import shutil

import pytest

from codec import encode as encode_module
from codec.cli import main
from codec.container import read_vcf
from codec.elements import ElementKind
from codec.encode import EncodeSettings, encode, encode_directory

FAST = EncodeSettings(analysis_fps=2.0, analysis_max_side=320, keyframe_max_side=320,
                      enable_ocr=False, enable_speech=False)


def test_encode_cut_clip_produces_ranked_keyframes(clips, tmp_path):
    out_path = tmp_path / "cut.vcf"
    manifest = encode(clips.cut, out_path, FAST)
    assert out_path.exists()
    assert manifest.failures == {}
    keyframes = [e for e in manifest.elements if e.kind is ElementKind.KEYFRAME]
    assert len(keyframes) == 2
    assert all(element.priority is not None for element in manifest.elements)
    assert manifest.source["analysis_width"] == 320
    assert manifest.settings["hash"] == FAST.settings_hash()
    assert manifest.stats["kept_frames"] >= 2
    restored, load_image = read_vcf(out_path)
    assert restored == manifest
    assert load_image(keyframes[0].id).size == (320, 240)


def test_encode_box_clip_has_patches(clips, tmp_path):
    manifest = encode(clips.moving_box, tmp_path / "box.vcf", FAST)
    assert any(e.kind is ElementKind.PATCH for e in manifest.elements)


def test_cached_encode_is_reused_and_force_rewrites(clips, tmp_path):
    out_path = tmp_path / "cut.vcf"
    encode(clips.cut, out_path, FAST)
    first_mtime = out_path.stat().st_mtime_ns
    encode(clips.cut, out_path, FAST)
    assert out_path.stat().st_mtime_ns == first_mtime
    encode(clips.cut, out_path, FAST, force=True)
    assert out_path.stat().st_mtime_ns != first_mtime


def test_settings_hash_changes_with_settings():
    assert FAST.settings_hash() != EncodeSettings().settings_hash()
    assert len(FAST.settings_hash()) == 16


def test_a_failing_analyzer_is_recorded_and_the_encode_succeeds(clips, tmp_path, monkeypatch):
    def broken_detect_shots(*args, **kwargs):
        raise RuntimeError("detector exploded")

    monkeypatch.setattr(encode_module, "detect_shots", broken_detect_shots)
    manifest = encode(clips.cut, tmp_path / "cut.vcf", FAST)
    assert manifest.failures == {"shots": "RuntimeError: detector exploded"}
    assert not any(e.kind is ElementKind.KEYFRAME for e in manifest.elements)


def test_speech_failure_is_recorded(clips, tmp_path, monkeypatch):
    def broken_transcribe(*args, **kwargs):
        raise OSError("no audio device")

    monkeypatch.setattr(encode_module, "transcribe", broken_transcribe)
    settings = EncodeSettings(analysis_fps=2.0, analysis_max_side=320, keyframe_max_side=320,
                              enable_ocr=False, enable_speech=True)
    manifest = encode(clips.tone, tmp_path / "tone.vcf", settings, speech_model=object())
    assert manifest.failures["speech"] == "OSError: no audio device"
    assert manifest.source["has_audio"] is True


def test_encode_directory_writes_stats_once(clips, tmp_path):
    videos = tmp_path / "videos"
    videos.mkdir()
    shutil.copyfile(clips.cut, videos / "vidA.mp4")
    shutil.copyfile(clips.moving_box, videos / "vidB.mp4")
    vcf_dir = tmp_path / "vcf"
    rows = encode_directory(videos, vcf_dir, FAST)
    assert [row["video"] for row in rows] == ["vidA", "vidB"]
    assert (vcf_dir / "vidA.vcf").exists() and (vcf_dir / "vidB.vcf").exists()
    assert encode_directory(videos, vcf_dir, FAST) == []
    lines = (vcf_dir / "encode_stats.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert set(json.loads(lines[0])) == {"video", "duration_s", "encode_seconds", "failures"}


def test_cli_encode(clips, tmp_path, capsys):
    out_path = tmp_path / "cli.vcf"
    assert main(["encode", str(clips.cut), str(out_path), "--no-ocr", "--no-speech"]) == 0
    assert out_path.exists()
    assert "elements" in capsys.readouterr().out


@pytest.mark.slow
def test_full_encode_with_ocr_and_speech(clips, tmp_path):
    manifest = encode(clips.text, tmp_path / "text.vcf", EncodeSettings(whisper_model="tiny"))
    assert "ocr" not in manifest.failures
    assert any(e.kind is ElementKind.TEXT for e in manifest.elements)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_encode.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.encode'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\encode.py`:

```python
"""Encode a video into a .vcf: run every analyzer independently, rank, write, cache by settings."""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from codec import __version__
from codec.analyzers.dedup import dedup
from codec.analyzers.ocr import create_ocr_engine, ocr_text_elements
from codec.analyzers.patches import patches
from codec.analyzers.shots import detect_shots, keyframes
from codec.analyzers.speech import load_whisper_with_fallback, transcribe
from codec.container import read_manifest, write_vcf
from codec.elements import MANIFEST_VERSION, Element, Manifest
from codec.imaging import fit_within
from codec.rank import DEFAULT_RANK_RULES, rank
from codec.video import extract_audio_wav, iter_frames, probe

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EncodeSettings:
    analysis_fps: float = 1.0
    analysis_max_side: int = 1280
    keyframe_max_side: int = 1280
    shot_threshold: float = 27.0
    dedup_max_phash_distance: int = 6
    dedup_ssim_min: float = 0.95
    dedup_max_changed_fraction: float = 0.002
    patch_diff_threshold: int = 25
    patch_min_area_fraction: float = 0.001
    enable_ocr: bool = True
    ocr_min_confidence: float = 0.6
    enable_speech: bool = True
    whisper_model: str = "large-v3-turbo"

    def to_dict(self) -> dict:
        return asdict(self)

    def settings_hash(self) -> str:
        payload = json.dumps({"encoder_version": __version__, **self.to_dict()}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


DEFAULT_ENCODE_SETTINGS = EncodeSettings()


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _cached_manifest(out_path: Path, settings: EncodeSettings) -> Manifest | None:
    if not out_path.exists():
        return None
    cached = read_manifest(out_path)
    return cached if cached.settings.get("hash") == settings.settings_hash() else None


def encode(
    video_path: str | Path,
    out_path: str | Path,
    settings: EncodeSettings = DEFAULT_ENCODE_SETTINGS,
    *,
    force: bool = False,
    speech_model=None,
    ocr_engine=None,
) -> Manifest:
    video_path, out_path = Path(video_path), Path(out_path)
    if not force:
        cached = _cached_manifest(out_path, settings)
        if cached is not None:
            return cached
    started = time.perf_counter()
    info = probe(video_path)
    analysis_width, analysis_height = fit_within(info.width, info.height, settings.analysis_max_side)
    failures: dict[str, str] = {}
    elements: list[Element] = []
    images = {}

    try:
        shots = detect_shots(video_path, settings.shot_threshold)
        keyframe_elements, keyframe_images = keyframes(video_path, shots, settings.keyframe_max_side)
        elements += keyframe_elements
        images.update(keyframe_images)
    except Exception as error:
        failures["shots"] = _describe(error)

    kept = []
    try:
        kept = dedup(
            iter_frames(video_path, settings.analysis_fps, settings.analysis_max_side),
            settings.dedup_max_phash_distance,
            settings.dedup_ssim_min,
            settings.dedup_max_changed_fraction,
        )
    except Exception as error:
        failures["dedup"] = _describe(error)

    if "dedup" in failures:
        failures["patches"] = "skipped: dedup failed"
    else:
        try:
            patch_elements, patch_images = patches(
                kept, settings.patch_diff_threshold, settings.patch_min_area_fraction
            )
            elements += patch_elements
            images.update(patch_images)
        except Exception as error:
            failures["patches"] = _describe(error)

    if settings.enable_ocr:
        if "dedup" in failures:
            failures["ocr"] = "skipped: dedup failed"
        else:
            try:
                elements += ocr_text_elements(
                    kept, settings.ocr_min_confidence, engine=ocr_engine, end_time=info.duration_s
                )
            except Exception as error:
                failures["ocr"] = _describe(error)

    if settings.enable_speech and info.has_audio:
        try:
            with tempfile.TemporaryDirectory() as work_dir:
                wav_path = extract_audio_wav(video_path, Path(work_dir) / "audio.wav")
                elements += transcribe(wav_path, model=speech_model, model_size=settings.whisper_model)
        except Exception as error:
            failures["speech"] = _describe(error)

    for analyzer, message in failures.items():
        logger.warning("%s: analyzer %s failed: %s", video_path.name, analyzer, message)

    manifest = Manifest(
        version=MANIFEST_VERSION,
        source={
            "file": video_path.name,
            "duration_s": info.duration_s,
            "fps": info.fps,
            "width": info.width,
            "height": info.height,
            "has_audio": info.has_audio,
            "analysis_width": analysis_width,
            "analysis_height": analysis_height,
        },
        settings={
            **settings.to_dict(),
            "hash": settings.settings_hash(),
            "encoder_version": __version__,
        },
        failures=failures,
        elements=rank(elements, info.duration_s, DEFAULT_RANK_RULES),
        stats={"encode_seconds": round(time.perf_counter() - started, 3), "kept_frames": len(kept)},
    )
    write_vcf(out_path, manifest, images)
    return manifest


def encode_directory(
    videos_dir: str | Path, vcf_dir: str | Path, settings: EncodeSettings = DEFAULT_ENCODE_SETTINGS
) -> list[dict]:
    videos_dir, vcf_dir = Path(videos_dir), Path(vcf_dir)
    vcf_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        video for video in sorted(videos_dir.glob("*.mp4"))
        if _cached_manifest(vcf_dir / f"{video.stem}.vcf", settings) is None
    ]
    if not pending:
        return []
    speech_model = load_whisper_with_fallback(settings.whisper_model) if settings.enable_speech else None
    ocr_engine = create_ocr_engine() if settings.enable_ocr else None
    rows = []
    stats_path = vcf_dir / "encode_stats.jsonl"
    for index, video in enumerate(pending, start=1):
        manifest = encode(
            video, vcf_dir / f"{video.stem}.vcf", settings,
            speech_model=speech_model, ocr_engine=ocr_engine,
        )
        row = {
            "video": video.stem,
            "duration_s": manifest.duration_s,
            "encode_seconds": manifest.stats["encode_seconds"],
            "failures": sorted(manifest.failures),
        }
        with stats_path.open("a", encoding="utf-8") as stats_file:
            stats_file.write(json.dumps(row) + "\n")
        rows.append(row)
        logger.info("encoded %d/%d %s in %.1f s", index, len(pending), video.stem,
                    row["encode_seconds"])
    return rows
```

Modify `E:\codec\src\codec\cli.py`: insert these functions above the `COMMAND_REGISTRARS` line, and replace that line.

```python
def _encode_settings(arguments: argparse.Namespace):
    from codec.encode import EncodeSettings

    return EncodeSettings(enable_ocr=not arguments.no_ocr, enable_speech=not arguments.no_speech)


def _run_encode(arguments: argparse.Namespace) -> int:
    from codec.encode import encode

    manifest = encode(arguments.video, arguments.out, _encode_settings(arguments), force=arguments.force)
    print(f"{arguments.out}: {len(manifest.elements)} elements, "
          f"{manifest.stats.get('encode_seconds', 0)} s, failures: {manifest.failures or 'none'}")
    return 0


def register_encode(subparsers) -> None:
    parser = subparsers.add_parser("encode", help="encode one video into a .vcf file")
    parser.add_argument("video")
    parser.add_argument("out")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--no-speech", action="store_true")
    parser.add_argument("--force", action="store_true", help="re-encode even if cached")
    parser.set_defaults(handler=_run_encode)


def _run_encode_dir(arguments: argparse.Namespace) -> int:
    from codec.encode import encode_directory

    rows = encode_directory(arguments.videos_dir, arguments.vcf_dir, _encode_settings(arguments))
    print(f"encoded {len(rows)} new videos into {arguments.vcf_dir}")
    return 0


def register_encode_dir(subparsers) -> None:
    parser = subparsers.add_parser("encode-dir", help="encode every .mp4 in a folder")
    parser.add_argument("videos_dir")
    parser.add_argument("vcf_dir")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--no-speech", action="store_true")
    parser.set_defaults(handler=_run_encode_dir)


COMMAND_REGISTRARS: list = [register_encode, register_encode_dir]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_encode.py -v`
Expected: 8 passed, 1 deselected.
Run: `uv run pytest tests/test_encode.py -m slow -v`
Expected: 1 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/encode.py src/codec/cli.py tests/test_encode.py
git commit -m "Add the encode pipeline with per-analyzer failure capture and caching"
```

---
### Task 13: Claude renderer

**Files:**
- Create: `E:\codec\src\codec\render\__init__.py` (empty), `E:\codec\src\codec\render\common.py`, `E:\codec\src\codec\render\claude.py`
- Modify: `E:\codec\tests\conftest.py` (add the `synthetic_vcf` fixture)
- Test: `E:\codec\tests\test_render_claude.py`

**Interfaces:**
- Consumes: `Element`, `ElementKind`, `Manifest`, `MANIFEST_VERSION`, `asset_name` (Task 2); `claude_image_tokens`, `text_tokens_estimate`, `CLAUDE_MAX_LONG_EDGE`, `CLAUDE_MAX_IMAGES_PER_REQUEST`, `MANY_IMAGES_THRESHOLD`, `MANY_IMAGES_MAX_SIDE` (Task 3); `fit_within`, `resize_to_max_side`, `jpeg_base64` (Task 4); `RankRules`, `rank`, `DEFAULT_RANK_RULES` (Task 10); `write_vcf`, `read_vcf`, `ImageLoader` (Task 11).
- Produces in `codec.render.common`:
  - `SYSTEM_PROMPT: str`, `QUESTION_INSTRUCTION: str` (the lmms-eval Video-MME instruction)
  - `format_timestamp(seconds: float) -> str` (`mm:ss`, or `h:mm:ss` from one hour)
  - `format_range(start: float, end: float) -> str`
  - `question_prompt(question: str, options: Sequence[str]) -> str`
  - `prompt_overhead_tokens(question: str, options: Sequence[str]) -> int` (system prompt plus question prompt)
  - `analysis_frame_size(manifest: Manifest) -> tuple[int, int] | None`
  - `element_label(element: Element, frame_size: tuple[int, int] | None = None) -> str` (`[mm:ss] keyframe, shot ...`, `[mm:ss-mm:ss] changed region at x ..%, y ..% of the frame`, `[mm:ss-mm:ss] screen text: "..."`, `[mm:ss-mm:ss] speech: "..."`)
  - `ordered_elements(manifest: Manifest, rules: RankRules | None = None) -> list[Element]` (stored order when `rules` is None, otherwise re-ranked)
  - `select_within_budget(elements: Sequence[Element], budget_tokens: int, cost_of: Callable[[Element], int]) -> list[Element]` (walks priority order, takes each element that still fits, returns the selection in time order by `display_time`, then id)
- Produces in `codec.render.claude`:
  - `@dataclass(frozen=True) class RenderItem(time_s: float, label: str, image: Image.Image | None = None, element_id: str | None = None)`
  - `@dataclass class RenderedRequest(system: str, messages: list[dict], est_input_tokens: int, content_tokens: int, element_ids: list[str])`. `content_tokens` counts labels, element text and images (the budgeted part); `est_input_tokens` adds the system prompt and question.
  - `claude_element_cost(element: Element, image_max_side: int, frame_size: tuple[int, int] | None) -> int`
  - `plan_claude(manifest: Manifest, budget_tokens: int, *, image_max_side: int = 768, rules: RankRules | None = None) -> list[Element]`
  - `estimate_claude_codec_tokens(manifest: Manifest, budget_tokens: int, *, image_max_side: int = 768, rules: RankRules | None = None) -> int` (content tokens only)
  - `assemble_claude_request(items: Sequence[RenderItem], question: str, options: Sequence[str], *, jpeg_quality: int = 85) -> RenderedRequest`
  - `render_claude(manifest: Manifest, load_image: ImageLoader, budget_tokens: int, question: str, options: Sequence[str], *, image_max_side: int = 768, jpeg_quality: int = 85, rules: RankRules | None = None) -> RenderedRequest`
- Test fixture `synthetic_vcf -> SyntheticVcf(path: Path, manifest: Manifest, load_image: ImageLoader)`: 120 s, 6 keyframes 640x360, 4 patches 64x64, 5 text lines, 5 speech segments, default rank order.

Image blocks follow their label; the question is the last block, after all images. Images are resized to at most `min(image_max_side, 2576)` px, which is below the 3,000 px many-image limit, so requests with more than 20 images stay valid; `assemble_claude_request` still checks the 3,000 px and 600-image limits and raises `ValueError` if broken.

- [ ] **Step 1: Write the failing test**

Append to `E:\codec\tests\conftest.py`:

```python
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
```

Create `E:\codec\tests\test_render_claude.py`:

```python
import pytest

from codec.elements import Element, ElementKind
from codec.rank import RankRules
from codec.render.claude import (
    RenderItem,
    assemble_claude_request,
    estimate_claude_codec_tokens,
    render_claude,
)
from codec.render.common import (
    QUESTION_INSTRUCTION,
    element_label,
    format_timestamp,
    question_prompt,
)

QUESTION = "What appears on the first slide?"
OPTIONS = ["A. a cat", "B. a title", "C. a chart", "D. nothing"]


def blocks(rendered):
    return rendered.messages[0]["content"]


def test_format_timestamp():
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65.4) == "01:05"
    assert format_timestamp(3725) == "1:02:05"


def test_question_prompt_uses_the_videomme_instruction():
    prompt = question_prompt(QUESTION, OPTIONS)
    assert prompt.startswith(QUESTION_INSTRUCTION)
    assert prompt.endswith("D. nothing")


def test_labels_carry_timestamps():
    speech = Element("sp0000", ElementKind.SPEECH, 61.0, 65.0, 3.0, text="hello")
    assert element_label(speech) == '[01:01-01:05] speech: "hello"'
    patch = Element("pt0000", ElementKind.PATCH, 10.0, 11.0, 0.1, width=64, height=64,
                    bbox=(480, 36, 64, 64), asset="assets/pt0000.webp")
    assert element_label(patch, (640, 360)) == (
        "[00:10-00:11] changed region at x 75-85%, y 10-28% of the frame"
    )


@pytest.mark.parametrize("budget", [0, 300, 2000, 8000])
def test_rendered_content_stays_within_budget(synthetic_vcf, budget):
    rendered = render_claude(synthetic_vcf.manifest, synthetic_vcf.load_image, budget,
                             QUESTION, OPTIONS)
    assert rendered.content_tokens <= budget
    assert rendered.est_input_tokens > rendered.content_tokens
    assert rendered.content_tokens == estimate_claude_codec_tokens(synthetic_vcf.manifest, budget)


def test_budget_zero_is_question_only(synthetic_vcf):
    rendered = render_claude(synthetic_vcf.manifest, synthetic_vcf.load_image, 0, QUESTION, OPTIONS)
    assert rendered.element_ids == []
    assert len(blocks(rendered)) == 1
    assert blocks(rendered)[0]["text"] == question_prompt(QUESTION, OPTIONS)


def test_elements_are_emitted_in_time_order_with_labels(synthetic_vcf):
    rendered = render_claude(synthetic_vcf.manifest, synthetic_vcf.load_image, 4000,
                             QUESTION, OPTIONS)
    by_id = {element.id: element for element in synthetic_vcf.manifest.elements}
    times = [by_id[element_id].display_time for element_id in rendered.element_ids]
    assert times == sorted(times)
    content = blocks(rendered)
    for index, block in enumerate(content):
        if block["type"] == "image":
            assert content[index - 1]["type"] == "text"
            assert content[index - 1]["text"].startswith("[")
            assert block["source"]["media_type"] == "image/jpeg"
    assert content[-1]["type"] == "text"
    assert QUESTION_INSTRUCTION in content[-1]["text"]
    assert any(block["type"] == "image" for block in content)
    assert rendered.messages[0]["role"] == "user"


def test_text_only_rules_send_no_images(synthetic_vcf):
    rules = RankRules(enabled_kinds=frozenset({"text", "speech"}))
    rendered = render_claude(synthetic_vcf.manifest, synthetic_vcf.load_image, 8000,
                             QUESTION, OPTIONS, rules=rules)
    assert rendered.element_ids
    assert all(block["type"] == "text" for block in blocks(rendered))


def test_assemble_rejects_oversized_images_in_large_requests():
    from PIL import Image

    big = Image.new("RGB", (3100, 100))
    items = [RenderItem(float(index), f"[{index}]", big) for index in range(21)]
    with pytest.raises(ValueError, match="3000"):
        assemble_claude_request(items, QUESTION, OPTIONS)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_render_claude.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.render'`.

- [ ] **Step 3: Write minimal implementation**

Create an empty `E:\codec\src\codec\render\__init__.py`.

Create `E:\codec\src\codec\render\common.py`:

```python
"""Prompt text, timestamp labels and budget selection shared by every renderer."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from codec.elements import Element, ElementKind, Manifest
from codec.rank import RankRules, rank
from codec.tokens import text_tokens_estimate

SYSTEM_PROMPT = (
    "You answer multiple-choice questions about a video. The video is given as timestamped "
    "elements in time order: keyframes, changed regions, on-screen text and speech. "
    "Timestamps are minutes:seconds from the start of the video."
)
QUESTION_INSTRUCTION = (
    "Select the best answer to the following multiple-choice question based on the video. "
    "Respond with only the letter (A, B, C, or D) of the correct option."
)


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def format_range(start: float, end: float) -> str:
    first, last = format_timestamp(start), format_timestamp(end)
    return first if first == last else f"{first}-{last}"


def question_prompt(question: str, options: Sequence[str]) -> str:
    return "\n".join([QUESTION_INSTRUCTION, question.strip(), *(o.strip() for o in options)])


def prompt_overhead_tokens(question: str, options: Sequence[str]) -> int:
    return text_tokens_estimate(SYSTEM_PROMPT) + text_tokens_estimate(question_prompt(question, options))


def analysis_frame_size(manifest: Manifest) -> tuple[int, int] | None:
    width = manifest.source.get("analysis_width")
    height = manifest.source.get("analysis_height")
    return (int(width), int(height)) if width and height else None


def element_label(element: Element, frame_size: tuple[int, int] | None = None) -> str:
    span = format_range(element.t_start, element.t_end)
    if element.kind is ElementKind.KEYFRAME:
        return f"[{format_timestamp(element.display_time)}] keyframe, shot {span}"
    if element.kind is ElementKind.PATCH:
        where = ""
        if element.bbox is not None and frame_size is not None:
            x, y, width, height = element.bbox
            frame_width, frame_height = frame_size
            where = (
                f" at x {100 * x / frame_width:.0f}-{100 * (x + width) / frame_width:.0f}%,"
                f" y {100 * y / frame_height:.0f}-{100 * (y + height) / frame_height:.0f}%"
                " of the frame"
            )
        return f"[{span}] changed region{where}"
    if element.kind is ElementKind.TEXT:
        return f'[{span}] screen text: "{element.text}"'
    return f'[{span}] speech: "{element.text}"'


def ordered_elements(manifest: Manifest, rules: RankRules | None = None) -> list[Element]:
    if rules is None:
        return list(manifest.elements)
    return rank(manifest.elements, manifest.duration_s, rules)


def select_within_budget(
    elements: Sequence[Element], budget_tokens: int, cost_of: Callable[[Element], int]
) -> list[Element]:
    if budget_tokens < 0:
        raise ValueError(f"budget must not be negative, got {budget_tokens}")
    remaining = budget_tokens
    selected = []
    for element in elements:
        cost = cost_of(element)
        if cost <= remaining:
            selected.append(element)
            remaining -= cost
    return sorted(selected, key=lambda element: (element.display_time, element.id))
```

Create `E:\codec\src\codec\render\claude.py`:

```python
"""Build one Claude Messages request: labelled images and text in time order, question last."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from PIL import Image

from codec.container import ImageLoader
from codec.elements import Element, Manifest
from codec.imaging import fit_within, jpeg_base64, resize_to_max_side
from codec.rank import RankRules
from codec.render.common import (
    SYSTEM_PROMPT,
    analysis_frame_size,
    element_label,
    ordered_elements,
    prompt_overhead_tokens,
    question_prompt,
    select_within_budget,
)
from codec.tokens import (
    CLAUDE_MAX_IMAGES_PER_REQUEST,
    CLAUDE_MAX_LONG_EDGE,
    MANY_IMAGES_MAX_SIDE,
    MANY_IMAGES_THRESHOLD,
    claude_image_tokens,
    text_tokens_estimate,
)


@dataclass(frozen=True)
class RenderItem:
    time_s: float
    label: str
    image: Image.Image | None = None
    element_id: str | None = None


@dataclass
class RenderedRequest:
    system: str
    messages: list[dict]
    est_input_tokens: int
    content_tokens: int
    element_ids: list[str]


def _upload_max_side(image_max_side: int) -> int:
    return min(image_max_side, CLAUDE_MAX_LONG_EDGE)


def claude_element_cost(
    element: Element, image_max_side: int, frame_size: tuple[int, int] | None
) -> int:
    cost = text_tokens_estimate(element_label(element, frame_size))
    if element.is_image:
        width, height = fit_within(element.width, element.height, _upload_max_side(image_max_side))
        cost += claude_image_tokens(width, height)
    return cost


def plan_claude(
    manifest: Manifest,
    budget_tokens: int,
    *,
    image_max_side: int = 768,
    rules: RankRules | None = None,
) -> list[Element]:
    frame_size = analysis_frame_size(manifest)
    return select_within_budget(
        ordered_elements(manifest, rules),
        budget_tokens,
        lambda element: claude_element_cost(element, image_max_side, frame_size),
    )


def estimate_claude_codec_tokens(
    manifest: Manifest,
    budget_tokens: int,
    *,
    image_max_side: int = 768,
    rules: RankRules | None = None,
) -> int:
    frame_size = analysis_frame_size(manifest)
    selected = plan_claude(manifest, budget_tokens, image_max_side=image_max_side, rules=rules)
    return sum(claude_element_cost(element, image_max_side, frame_size) for element in selected)


def assemble_claude_request(
    items: Sequence[RenderItem],
    question: str,
    options: Sequence[str],
    *,
    jpeg_quality: int = 85,
) -> RenderedRequest:
    images = [item.image for item in items if item.image is not None]
    if len(images) > CLAUDE_MAX_IMAGES_PER_REQUEST:
        raise ValueError(f"{len(images)} images exceed the {CLAUDE_MAX_IMAGES_PER_REQUEST} limit")
    if len(images) > MANY_IMAGES_THRESHOLD and any(
        max(image.size) > MANY_IMAGES_MAX_SIDE for image in images
    ):
        raise ValueError(
            f"requests with more than {MANY_IMAGES_THRESHOLD} images need every side "
            f"at most {MANY_IMAGES_MAX_SIDE} px"
        )
    content: list[dict] = []
    content_tokens = 0
    for item in items:
        content.append({"type": "text", "text": item.label})
        content_tokens += text_tokens_estimate(item.label)
        if item.image is not None:
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": jpeg_base64(item.image, jpeg_quality),
                },
            })
            content_tokens += claude_image_tokens(item.image.width, item.image.height)
    content.append({"type": "text", "text": question_prompt(question, options)})
    return RenderedRequest(
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
        est_input_tokens=content_tokens + prompt_overhead_tokens(question, options),
        content_tokens=content_tokens,
        element_ids=[item.element_id for item in items if item.element_id is not None],
    )


def render_claude(
    manifest: Manifest,
    load_image: ImageLoader,
    budget_tokens: int,
    question: str,
    options: Sequence[str],
    *,
    image_max_side: int = 768,
    jpeg_quality: int = 85,
    rules: RankRules | None = None,
) -> RenderedRequest:
    frame_size = analysis_frame_size(manifest)
    upload_max_side = _upload_max_side(image_max_side)
    items = []
    for element in plan_claude(manifest, budget_tokens, image_max_side=image_max_side, rules=rules):
        image = (
            resize_to_max_side(load_image(element.id), upload_max_side) if element.is_image else None
        )
        items.append(
            RenderItem(element.display_time, element_label(element, frame_size), image, element.id)
        )
    return assemble_claude_request(items, question, options, jpeg_quality=jpeg_quality)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_render_claude.py -v`
Expected: 11 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/render tests/conftest.py tests/test_render_claude.py
git commit -m "Add the Claude renderer with budgeted selection and timestamp labels"
```

---

### Task 14: Gemini renderer

**Files:**
- Create: `E:\codec\src\codec\render\gemini.py`
- Test: `E:\codec\tests\test_render_gemini.py`

**Interfaces:**
- Consumes: `common` helpers (Task 13); `gemini_image_tokens`, `text_tokens_estimate` (Task 3); `resize_to_max_side`, `jpeg_base64` (Task 4); `ImageLoader` (Task 11); `synthetic_vcf` fixture (Task 13).
- Produces:
  - `@dataclass class GeminiRequest(input: list[dict], est_input_tokens: int, content_tokens: int, element_ids: list[str])`. `input` is the `input=` list for `client.interactions.create`: a system text item first, then per element a text label and, for images, `{"type": "image", "data": <base64>, "mime_type": "image/jpeg", "resolution": <level>}`, then the question text.
  - `gemini_element_cost(element: Element, image_resolution: str, frame_size: tuple[int, int] | None) -> int`
  - `plan_gemini(manifest: Manifest, budget_tokens: int, *, image_resolution: str = "low", rules: RankRules | None = None) -> list[Element]`
  - `estimate_gemini_codec_tokens(manifest: Manifest, budget_tokens: int, *, image_resolution: str = "low", rules: RankRules | None = None) -> int`
  - `render_gemini(manifest: Manifest, load_image: ImageLoader, budget_tokens: int, question: str, options: Sequence[str], *, image_resolution: str = "low", image_max_side: int = 768, jpeg_quality: int = 85, rules: RankRules | None = None) -> GeminiRequest`

Gemini 3 and 4 bill images by resolution level, not pixels, so every image (keyframe or patch) costs the level's tokens.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_render_gemini.py`:

```python
import pytest

from codec.render.common import QUESTION_INSTRUCTION, SYSTEM_PROMPT
from codec.render.gemini import estimate_gemini_codec_tokens, render_gemini
from codec.tokens import gemini_image_tokens

QUESTION = "What appears on the first slide?"
OPTIONS = ["A. a cat", "B. a title", "C. a chart", "D. nothing"]


@pytest.mark.parametrize("budget", [0, 1000, 4000])
def test_gemini_render_stays_within_budget(synthetic_vcf, budget):
    request = render_gemini(synthetic_vcf.manifest, synthetic_vcf.load_image, budget,
                            QUESTION, OPTIONS)
    assert request.content_tokens <= budget
    assert request.content_tokens == estimate_gemini_codec_tokens(synthetic_vcf.manifest, budget)


def test_gemini_input_shape(synthetic_vcf):
    request = render_gemini(synthetic_vcf.manifest, synthetic_vcf.load_image, 4000,
                            QUESTION, OPTIONS, image_resolution="medium")
    assert request.input[0] == {"type": "text", "text": SYSTEM_PROMPT}
    assert request.input[-1]["type"] == "text"
    assert QUESTION_INSTRUCTION in request.input[-1]["text"]
    images = [item for item in request.input if item["type"] == "image"]
    assert images
    for image in images:
        assert set(image) == {"type", "data", "mime_type", "resolution"}
        assert image["mime_type"] == "image/jpeg"
        assert image["resolution"] == "medium"
    image_count = len(images)
    assert request.content_tokens >= image_count * gemini_image_tokens("medium")


def test_gemini_budget_zero_is_question_only(synthetic_vcf):
    request = render_gemini(synthetic_vcf.manifest, synthetic_vcf.load_image, 0, QUESTION, OPTIONS)
    assert request.element_ids == []
    assert len(request.input) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_render_gemini.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.render.gemini'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\render\gemini.py`:

```python
"""Build the Gemini interactions `input` list for the same elements, budgeted by Gemini's rules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from codec.container import ImageLoader
from codec.elements import Element, Manifest
from codec.imaging import jpeg_base64, resize_to_max_side
from codec.rank import RankRules
from codec.render.common import (
    SYSTEM_PROMPT,
    analysis_frame_size,
    element_label,
    ordered_elements,
    prompt_overhead_tokens,
    question_prompt,
    select_within_budget,
)
from codec.tokens import gemini_image_tokens, text_tokens_estimate


@dataclass
class GeminiRequest:
    input: list[dict]
    est_input_tokens: int
    content_tokens: int
    element_ids: list[str]


def gemini_element_cost(
    element: Element, image_resolution: str, frame_size: tuple[int, int] | None
) -> int:
    cost = text_tokens_estimate(element_label(element, frame_size))
    if element.is_image:
        cost += gemini_image_tokens(image_resolution)
    return cost


def plan_gemini(
    manifest: Manifest,
    budget_tokens: int,
    *,
    image_resolution: str = "low",
    rules: RankRules | None = None,
) -> list[Element]:
    frame_size = analysis_frame_size(manifest)
    return select_within_budget(
        ordered_elements(manifest, rules),
        budget_tokens,
        lambda element: gemini_element_cost(element, image_resolution, frame_size),
    )


def estimate_gemini_codec_tokens(
    manifest: Manifest,
    budget_tokens: int,
    *,
    image_resolution: str = "low",
    rules: RankRules | None = None,
) -> int:
    frame_size = analysis_frame_size(manifest)
    selected = plan_gemini(manifest, budget_tokens, image_resolution=image_resolution, rules=rules)
    return sum(gemini_element_cost(element, image_resolution, frame_size) for element in selected)


def render_gemini(
    manifest: Manifest,
    load_image: ImageLoader,
    budget_tokens: int,
    question: str,
    options: Sequence[str],
    *,
    image_resolution: str = "low",
    image_max_side: int = 768,
    jpeg_quality: int = 85,
    rules: RankRules | None = None,
) -> GeminiRequest:
    frame_size = analysis_frame_size(manifest)
    selected = plan_gemini(manifest, budget_tokens, image_resolution=image_resolution, rules=rules)
    items: list[dict] = [{"type": "text", "text": SYSTEM_PROMPT}]
    content_tokens = 0
    for element in selected:
        label = element_label(element, frame_size)
        items.append({"type": "text", "text": label})
        content_tokens += text_tokens_estimate(label)
        if element.is_image:
            image = resize_to_max_side(load_image(element.id), image_max_side)
            items.append({
                "type": "image",
                "data": jpeg_base64(image, jpeg_quality),
                "mime_type": "image/jpeg",
                "resolution": image_resolution,
            })
            content_tokens += gemini_image_tokens(image_resolution)
    items.append({"type": "text", "text": question_prompt(question, options)})
    return GeminiRequest(
        input=items,
        est_input_tokens=content_tokens + prompt_overhead_tokens(question, options),
        content_tokens=content_tokens,
        element_ids=[element.id for element in selected],
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_render_gemini.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/render/gemini.py tests/test_render_gemini.py
git commit -m "Add the Gemini renderer"
```

---

### Task 15: Preview renderer

**Files:**
- Create: `E:\codec\src\codec\render\preview.py`
- Modify: `E:\codec\src\codec\cli.py`
- Test: `E:\codec\tests\test_preview.py`

**Interfaces:**
- Consumes: `plan_claude`, `claude_element_cost` (Task 13); `common` helpers (Task 13); `read_vcf`, `ImageLoader` (Task 11); `jpeg_base64`, `resize_to_max_side` (Task 4); `RankRules` (Task 10).
- Produces:
  - `preview_html(manifest: Manifest, load_image: ImageLoader, budget_tokens: int, *, image_max_side: int = 768, rules: RankRules | None = None, question: str = "", options: Sequence[str] = ()) -> str`: a standalone page (inline base64 images) listing the selected elements in time order with labels and per-element token cost, then a "Not selected" list of every dropped element's label.
  - `write_preview(manifest: Manifest, load_image: ImageLoader, budget_tokens: int, out_path: str | Path, **options) -> Path`
  - CLI: `codec preview <vcf> --budget N --out page.html [--image-max-side 768] [--rules NAME]` where NAME is a key of `codec.render.preview.PREVIEW_RULES` (`default`, `text_only`, `visual_only`).

Preview pages of benchmark videos are local-only (`*.preview.html` and `previews/` are ignored by git).

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_preview.py`:

```python
from codec.cli import main
from codec.render.preview import preview_html, write_preview


def test_preview_lists_selected_and_dropped_elements(synthetic_vcf):
    html = preview_html(synthetic_vcf.manifest, synthetic_vcf.load_image, 1500,
                        question="Q?", options=["A. x", "B. y"])
    assert html.startswith("<!doctype html>")
    assert "<img" in html and "data:image/jpeg;base64," in html
    assert "[00:" in html
    assert "Not selected" in html
    assert "Q?" in html


def test_write_preview_creates_the_file(synthetic_vcf, tmp_path):
    out_path = write_preview(synthetic_vcf.manifest, synthetic_vcf.load_image, 500,
                             tmp_path / "page.preview.html")
    assert out_path.exists()
    assert "keyframe" in out_path.read_text(encoding="utf-8")


def test_cli_preview(synthetic_vcf, tmp_path):
    out_path = tmp_path / "cli.preview.html"
    exit_code = main(["preview", str(synthetic_vcf.path), "--budget", "800",
                      "--out", str(out_path), "--rules", "text_only"])
    assert exit_code == 0
    html = out_path.read_text(encoding="utf-8")
    assert "<img" not in html
    assert "speech" in html
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_preview.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.render.preview'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\render\preview.py`:

```python
"""A standalone HTML page showing exactly what a model receives at a budget, and what was dropped."""

from __future__ import annotations

import html
from collections.abc import Sequence
from pathlib import Path

from codec.container import ImageLoader
from codec.elements import Manifest
from codec.imaging import jpeg_base64, resize_to_max_side
from codec.rank import RankRules
from codec.render.claude import claude_element_cost, plan_claude
from codec.render.common import analysis_frame_size, element_label

PREVIEW_RULES: dict[str, RankRules | None] = {
    "default": None,
    "text_only": RankRules(enabled_kinds=frozenset({"text", "speech"})),
    "visual_only": RankRules(enabled_kinds=frozenset({"keyframe", "patch"})),
}

PAGE_STYLE = """
:root { --ink: #1d1d1f; --muted: #6e6e73; --line: #d2d2d7; --paper: #ffffff; }
@media (prefers-color-scheme: dark) {
  :root { --ink: #f5f5f7; --muted: #a1a1a6; --line: #424245; --paper: #1d1d1f; }
}
body { font-family: system-ui, sans-serif; color: var(--ink); background: var(--paper);
       max-width: 960px; margin: 0 auto; padding: 16px; }
li { margin: 12px 0; padding-bottom: 12px; border-bottom: 1px solid var(--line); }
img { display: block; max-width: 100%; margin-top: 6px; }
.cost, .meta { color: var(--muted); font-size: 0.9em; }
"""


def preview_html(
    manifest: Manifest,
    load_image: ImageLoader,
    budget_tokens: int,
    *,
    image_max_side: int = 768,
    rules: RankRules | None = None,
    question: str = "",
    options: Sequence[str] = (),
) -> str:
    frame_size = analysis_frame_size(manifest)
    selected = plan_claude(manifest, budget_tokens, image_max_side=image_max_side, rules=rules)
    selected_ids = {element.id for element in selected}
    rows = []
    total = 0
    for element in selected:
        cost = claude_element_cost(element, image_max_side, frame_size)
        total += cost
        image_html = ""
        if element.is_image:
            image = resize_to_max_side(load_image(element.id), image_max_side)
            image_html = f'<img alt="{html.escape(element.id)}" src="data:image/jpeg;base64,{jpeg_base64(image)}">'
        rows.append(
            f"<li>{html.escape(element_label(element, frame_size))} "
            f'<span class="cost">{cost} tokens</span>{image_html}</li>'
        )
    dropped = sorted(
        (e for e in manifest.elements if e.id not in selected_ids),
        key=lambda element: (element.display_time, element.id),
    )
    dropped_rows = [f"<li>{html.escape(element_label(e, frame_size))}</li>" for e in dropped]
    question_html = ""
    if question:
        option_items = "".join(f"<li>{html.escape(option)}</li>" for option in options)
        question_html = f"<h2>Question</h2><p>{html.escape(question)}</p><ul>{option_items}</ul>"
    title = html.escape(str(manifest.source.get("file", "video")))
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        f"<title>Preview {title}</title><style>{PAGE_STYLE}</style></head><body>"
        f"<h1>{title}</h1>"
        f"<p class='meta'>Budget {budget_tokens} tokens; selected {len(selected)} of "
        f"{len(manifest.elements)} elements, about {total} content tokens. "
        f"Duration {manifest.duration_s:.0f} s. Failures: "
        f"{html.escape(str(manifest.failures or 'none'))}.</p>"
        f"{question_html}<h2>What the model sees</h2><ol>{''.join(rows)}</ol>"
        f"<h2>Not selected</h2><ul>{''.join(dropped_rows)}</ul></body></html>"
    )


def write_preview(
    manifest: Manifest,
    load_image: ImageLoader,
    budget_tokens: int,
    out_path: str | Path,
    **options,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(preview_html(manifest, load_image, budget_tokens, **options), encoding="utf-8")
    return out_path
```

Modify `E:\codec\src\codec\cli.py`: insert above `COMMAND_REGISTRARS`, and replace that line.

```python
def _run_preview(arguments: argparse.Namespace) -> int:
    from codec.container import read_vcf
    from codec.render.preview import PREVIEW_RULES, write_preview

    manifest, load_image = read_vcf(arguments.vcf)
    out_path = write_preview(manifest, load_image, arguments.budget, arguments.out,
                             image_max_side=arguments.image_max_side,
                             rules=PREVIEW_RULES[arguments.rules])
    print(f"wrote {out_path}")
    return 0


def register_preview(subparsers) -> None:
    parser = subparsers.add_parser("preview", help="write an HTML page of what a model sees")
    parser.add_argument("vcf")
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-max-side", type=int, default=768)
    parser.add_argument("--rules", choices=["default", "text_only", "visual_only"], default="default")
    parser.set_defaults(handler=_run_preview)


COMMAND_REGISTRARS: list = [register_encode, register_encode_dir, register_preview]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_preview.py -v`
Expected: 3 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/render/preview.py src/codec/cli.py tests/test_preview.py
git commit -m "Add the HTML preview of what a model sees at a budget"
```

---
### Task 16: Baselines

**Files:**
- Create: `E:\codec\src\codec\baselines.py`
- Test: `E:\codec\tests\test_baselines.py`

**Interfaces:**
- Consumes: `RenderItem`, `RenderedRequest`, `assemble_claude_request` (Task 13); `SYSTEM_PROMPT`, `element_label`, `format_timestamp`, `question_prompt` (Task 13); `RankRules` (Task 10); `frames_at` (Task 4); `array_to_image`, `fit_within` (Task 4); `claude_image_tokens`, `gemini_video_tokens`, `text_tokens_estimate`, `CLAUDE_MAX_LONG_EDGE` (Task 3); `Element` (Task 2).
- Produces:
  - `RULE_PRESETS: dict[str, RankRules | None]` with keys `default` (stored order), `no_ranking` (features and coverage off), `text_only`, `visual_only`, `keyframes`, `keyframes_patches_text`. The track ladder is `keyframes` -> `visual_only` (keyframes plus patches) -> `keyframes_patches_text` -> `default`.
  - `question_only_request(question: str, options: Sequence[str]) -> RenderedRequest`
  - `uniform_times(duration_s: float, n_frames: int) -> list[float]` (bin centers)
  - `frame_label(time_s: float) -> str` (`[mm:ss] frame`)
  - `uniform_frames_request(video_path: str | Path, duration_s: float, n_frames: int, max_side: int, question: str, options: Sequence[str], *, transcript: Sequence[Element] = (), jpeg_quality: int = 85) -> RenderedRequest` (frames and transcript lines interleaved in time order)
  - `transcript_only_request(transcript: Sequence[Element], question: str, options: Sequence[str]) -> RenderedRequest`
  - `estimate_uniform_tokens(width: int, height: int, duration_s: float, n_frames: int, max_side: int) -> int` (content tokens)
  - `estimate_transcript_tokens(transcript: Sequence[Element]) -> int` (content tokens)
  - `gemini_static_input(video_uri: str, mime_type: str, question: str, options: Sequence[str], *, fps: float | None = None, resolution: str | None = None, content_layers: Sequence[str] = ("frames",)) -> list[dict]`
  - `gemini_agentic_input(video_uri: str, mime_type: str, question: str, options: Sequence[str]) -> list[dict]`
  - `estimate_gemini_static_tokens(duration_s: float, *, fps: float | None = None, resolution: str | None = None, include_audio: bool = False) -> int` (content tokens)

Gemini static arms default to frames only: Gemini's own audio would be a second transcript, and the spec holds text constant across arms. The shapes follow api-facts.md and costs-and-baselines.md section 2; `resolution` on a video item is undocumented and is checked in the pilot (Task 22).

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_baselines.py`:

```python
from codec.baselines import (
    RULE_PRESETS,
    estimate_gemini_static_tokens,
    estimate_transcript_tokens,
    estimate_uniform_tokens,
    frame_label,
    gemini_agentic_input,
    gemini_static_input,
    question_only_request,
    transcript_only_request,
    uniform_frames_request,
    uniform_times,
)
from codec.elements import Element, ElementKind
from codec.render.common import QUESTION_INSTRUCTION, SYSTEM_PROMPT
from codec.tokens import gemini_video_tokens

QUESTION = "Which color comes first?"
OPTIONS = ["A. red", "B. blue", "C. green", "D. black"]
TRANSCRIPT = [
    Element("sp0000", ElementKind.SPEECH, 2.5, 3.0, 2.0, text="look at this"),
    Element("sp0001", ElementKind.SPEECH, 6.0, 7.0, 2.0, text="now blue"),
]


def texts(rendered):
    return [block["text"] for block in rendered.messages[0]["content"] if block["type"] == "text"]


def test_rule_presets_cover_the_ladder_and_controls():
    assert RULE_PRESETS["default"] is None
    assert RULE_PRESETS["text_only"].enabled_kinds == frozenset({"text", "speech"})
    assert RULE_PRESETS["visual_only"].enabled_kinds == frozenset({"keyframe", "patch"})
    assert RULE_PRESETS["keyframes"].enabled_kinds == frozenset({"keyframe"})
    assert RULE_PRESETS["keyframes_patches_text"].enabled_kinds == frozenset(
        {"keyframe", "patch", "text"}
    )
    assert not RULE_PRESETS["no_ranking"].use_coverage


def test_question_only_has_just_the_question():
    rendered = question_only_request(QUESTION, OPTIONS)
    assert len(rendered.messages[0]["content"]) == 1
    assert rendered.content_tokens == 0
    assert rendered.system == SYSTEM_PROMPT


def test_uniform_times_are_bin_centers():
    assert uniform_times(10.0, 4) == [1.25, 3.75, 6.25, 8.75]
    assert frame_label(65.0) == "[01:05] frame"


def test_uniform_frames_request(clips):
    rendered = uniform_frames_request(clips.cut, 8.0, 4, 160, QUESTION, OPTIONS)
    content = rendered.messages[0]["content"]
    assert sum(block["type"] == "image" for block in content) == 4
    assert texts(rendered)[0] == "[00:01] frame"
    assert QUESTION_INSTRUCTION in texts(rendered)[-1]
    assert rendered.content_tokens == estimate_uniform_tokens(320, 240, 8.0, 4, 160)


def test_uniform_frames_with_transcript_interleave_by_time(clips):
    rendered = uniform_frames_request(clips.cut, 8.0, 4, 160, QUESTION, OPTIONS,
                                      transcript=TRANSCRIPT)
    labels = texts(rendered)[:-1]
    assert labels == [
        "[00:01] frame",
        '[00:02-00:03] speech: "look at this"',
        "[00:03] frame",
        "[00:05] frame",
        '[00:06-00:07] speech: "now blue"',
        "[00:07] frame",
    ]
    assert rendered.element_ids == ["sp0000", "sp0001"]


def test_transcript_only_request():
    rendered = transcript_only_request(TRANSCRIPT, QUESTION, OPTIONS)
    assert all(block["type"] == "text" for block in rendered.messages[0]["content"])
    assert rendered.content_tokens == estimate_transcript_tokens(TRANSCRIPT)


def test_gemini_static_input_shape():
    items = gemini_static_input("files/abc", "video/mp4", QUESTION, OPTIONS, fps=0.5,
                                resolution="low")
    assert items[0] == {"type": "text", "text": SYSTEM_PROMPT}
    video = items[1]
    assert video == {
        "type": "video",
        "uri": "files/abc",
        "mime_type": "video/mp4",
        "processing": {"type": "static", "content_layers": ["frames"], "fps": 0.5},
        "resolution": "low",
    }
    assert QUESTION_INSTRUCTION in items[2]["text"]
    default_video = gemini_static_input("files/abc", "video/mp4", QUESTION, OPTIONS)[1]
    assert "resolution" not in default_video
    assert "fps" not in default_video["processing"]


def test_gemini_agentic_input_shape():
    video = gemini_agentic_input("files/abc", "video/mp4", QUESTION, OPTIONS)[1]
    assert video == {"type": "video", "uri": "files/abc", "mime_type": "video/mp4",
                     "processing": "agentic"}


def test_gemini_static_estimate_follows_the_token_constants():
    assert estimate_gemini_static_tokens(60.0, fps=1.0, resolution="low") == gemini_video_tokens(
        60.0, 1.0, "low"
    )
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_baselines.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.baselines'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\baselines.py`:

```python
"""Request builders for baselines and controls, sharing the renderers' prompt and label format."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from codec.elements import Element
from codec.imaging import array_to_image, fit_within
from codec.rank import RankRules
from codec.render.claude import RenderedRequest, RenderItem, assemble_claude_request
from codec.render.common import SYSTEM_PROMPT, element_label, format_timestamp, question_prompt
from codec.tokens import (
    CLAUDE_MAX_LONG_EDGE,
    claude_image_tokens,
    gemini_video_tokens,
    text_tokens_estimate,
)
from codec.video import frames_at

RULE_PRESETS: dict[str, RankRules | None] = {
    "default": None,
    "no_ranking": RankRules(use_features=False, use_coverage=False),
    "text_only": RankRules(enabled_kinds=frozenset({"text", "speech"})),
    "visual_only": RankRules(enabled_kinds=frozenset({"keyframe", "patch"})),
    "keyframes": RankRules(enabled_kinds=frozenset({"keyframe"})),
    "keyframes_patches_text": RankRules(enabled_kinds=frozenset({"keyframe", "patch", "text"})),
}


def question_only_request(question: str, options: Sequence[str]) -> RenderedRequest:
    return assemble_claude_request([], question, options)


def uniform_times(duration_s: float, n_frames: int) -> list[float]:
    if n_frames <= 0:
        raise ValueError(f"n_frames must be positive, got {n_frames}")
    return [(index + 0.5) * duration_s / n_frames for index in range(n_frames)]


def frame_label(time_s: float) -> str:
    return f"[{format_timestamp(time_s)}] frame"


def _check_max_side(max_side: int) -> None:
    if max_side > CLAUDE_MAX_LONG_EDGE:
        raise ValueError(f"max_side {max_side} exceeds Claude's {CLAUDE_MAX_LONG_EDGE} px long edge")


def transcript_items(transcript: Sequence[Element]) -> list[RenderItem]:
    return [RenderItem(e.t_start, element_label(e), None, e.id) for e in transcript]


def uniform_frames_request(
    video_path: str | Path,
    duration_s: float,
    n_frames: int,
    max_side: int,
    question: str,
    options: Sequence[str],
    *,
    transcript: Sequence[Element] = (),
    jpeg_quality: int = 85,
) -> RenderedRequest:
    _check_max_side(max_side)
    times = uniform_times(duration_s, n_frames)
    frames = frames_at(video_path, times, max_side)
    items = [
        RenderItem(time_s, frame_label(time_s), array_to_image(frame))
        for time_s, frame in zip(times, frames, strict=True)
    ]
    items += transcript_items(transcript)
    items.sort(key=lambda item: item.time_s)
    return assemble_claude_request(items, question, options, jpeg_quality=jpeg_quality)


def transcript_only_request(
    transcript: Sequence[Element], question: str, options: Sequence[str]
) -> RenderedRequest:
    return assemble_claude_request(transcript_items(transcript), question, options)


def estimate_uniform_tokens(
    width: int, height: int, duration_s: float, n_frames: int, max_side: int
) -> int:
    _check_max_side(max_side)
    per_frame = claude_image_tokens(*fit_within(width, height, max_side))
    labels = sum(text_tokens_estimate(frame_label(t)) for t in uniform_times(duration_s, n_frames))
    return n_frames * per_frame + labels


def estimate_transcript_tokens(transcript: Sequence[Element]) -> int:
    return sum(text_tokens_estimate(element_label(element)) for element in transcript)


def gemini_static_input(
    video_uri: str,
    mime_type: str,
    question: str,
    options: Sequence[str],
    *,
    fps: float | None = None,
    resolution: str | None = None,
    content_layers: Sequence[str] = ("frames",),
) -> list[dict]:
    processing: dict = {"type": "static", "content_layers": list(content_layers)}
    if fps is not None:
        processing["fps"] = fps
    video: dict = {"type": "video", "uri": video_uri, "mime_type": mime_type, "processing": processing}
    if resolution is not None:
        video["resolution"] = resolution
    return [
        {"type": "text", "text": SYSTEM_PROMPT},
        video,
        {"type": "text", "text": question_prompt(question, options)},
    ]


def gemini_agentic_input(
    video_uri: str, mime_type: str, question: str, options: Sequence[str]
) -> list[dict]:
    return [
        {"type": "text", "text": SYSTEM_PROMPT},
        {"type": "video", "uri": video_uri, "mime_type": mime_type, "processing": "agentic"},
        {"type": "text", "text": question_prompt(question, options)},
    ]


def estimate_gemini_static_tokens(
    duration_s: float,
    *,
    fps: float | None = None,
    resolution: str | None = None,
    include_audio: bool = False,
) -> int:
    return gemini_video_tokens(duration_s, fps, resolution, include_audio)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_baselines.py -v`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/baselines.py tests/test_baselines.py
git commit -m "Add baseline and control request builders"
```

---

### Task 17: Video-MME data

**Files:**
- Create: `E:\codec\src\codec\data\__init__.py` (empty), `E:\codec\src\codec\data\videomme.py`, `E:\codec\src\codec\data\fetch.py`
- Modify: `E:\codec\src\codec\cli.py`
- Test: `E:\codec\tests\test_videomme.py`, `E:\codec\tests\test_fetch.py`

**Interfaces:**
- Consumes: `REPO_ROOT`, `videomme_dir` (Task 1).
- Produces in `codec.data.videomme`:
  - `VIDEOMME_REPO = "lmms-eval/Video-MME"`, `VIDEOMME_REVISION = "ead1408f75b618502df9a1d8e0950166bf0a2a0b"`, `QUESTIONS_FILE`, `SLICE_SEED = 20261201`, `HEADLINE_CSV: Path` (`docs/research/headline_100videos.csv`), `DURATION_ORDER = ("short", "medium", "long")`, `SLICE_NAMES = ("pilot", "headline", "scale")`
  - `load_questions(revision: str = VIDEOMME_REVISION) -> pd.DataFrame` (columns `video_id`, `duration`, `domain`, `sub_category`, `url`, `videoID`, `question_id`, `task_type`, `question`, `options` as a list of 4 strings prefixed "A. ", `answer`)
  - `headline_video_ids(csv_path: Path = HEADLINE_CSV) -> list[str]` (YouTube ids, the `videoID` column)
  - `stratified_videos(questions: pd.DataFrame, per_bucket: Mapping[str, int], seed: int = SLICE_SEED, include: Collection[str] = ()) -> pd.DataFrame` (benchmarks.md 5.3 sampler; `include` videos are always taken and count toward their domain's allocation)
  - `questions_for_videos(questions: pd.DataFrame, video_ids: Iterable[str]) -> pd.DataFrame` (sorted by `question_id`)
  - `load_slice(name: str, questions: pd.DataFrame) -> pd.DataFrame`
  - `slice_hash(questions: pd.DataFrame) -> str` (16 hex chars over sorted `question_id:answer`)
- Produces in `codec.data.fetch`:
  - `VIDEOMME_BASE_URL` (pinned to the revision), `VIDEOMME_CHUNKS` (20 zip names), `VIDEOMME_MEMBER_TEMPLATE = "data/{video_id}.mp4"`
  - `class RangeFile(io.RawIOBase)` (seekable read-only file over HTTP Range requests; raises `OSError` if the server ignores Range)
  - `index_chunks(base_url: str, chunk_names: Sequence[str]) -> dict[str, str]` (video id to chunk name)
  - `load_or_build_chunk_index(index_path: Path, base_url: str, chunk_names: Sequence[str]) -> dict[str, str]` (cached as JSON)
  - `fetch(video_ids: Iterable[str], out_dir: str | Path, where: Mapping[str, str], base_url: str, member_template: str = VIDEOMME_MEMBER_TEMPLATE) -> list[Path]` (skips existing files, writes `.part` then renames, reopens each chunk because signed CDN URLs expire)
  - CLI: `codec data fetch --slice pilot|headline|scale` (writes to `E:\codec-data\videomme\videos`, index cached at `E:\codec-data\videomme\chunk_index.json`)

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_videomme.py`:

```python
import pandas as pd
import pytest

from codec.data import videomme
from codec.data.videomme import (
    HEADLINE_CSV,
    load_slice,
    questions_for_videos,
    slice_hash,
    stratified_videos,
)

DOMAINS = {"Knowledge": 9, "Life Record": 7, "Sports Competition": 5,
           "Film & Television": 4, "Multilingual": 1}


def fake_questions() -> pd.DataFrame:
    rows = []
    counter = 0
    for duration in ("short", "medium", "long"):
        for domain, count in DOMAINS.items():
            for index in range(count):
                counter += 1
                for number in range(1, 4):
                    rows.append({
                        "video_id": f"{counter:03d}", "duration": duration, "domain": domain,
                        "sub_category": f"{domain} {index % 2}", "url": "",
                        "videoID": f"yt{counter:03d}", "question_id": f"{counter:03d}-{number}",
                        "task_type": "Counting", "question": f"question {number}",
                        "options": ["A. a", "B. b", "C. c", "D. d"],
                        "answer": "ABCD"[(counter + number) % 4],
                    })
    return pd.DataFrame(rows)


def test_stratified_videos_allocates_by_domain_and_is_deterministic():
    questions = fake_questions()
    first = stratified_videos(questions, {"short": 10, "medium": 10, "long": 10}, seed=1)
    second = stratified_videos(questions, {"short": 10, "medium": 10, "long": 10}, seed=1)
    assert list(first.videoID) == list(second.videoID)
    assert first.groupby("duration").size().to_dict() == {"long": 10, "medium": 10, "short": 10}
    short_domains = first[first.duration == "short"].domain.value_counts().to_dict()
    assert short_domains == {"Knowledge": 3, "Life Record": 3, "Sports Competition": 2,
                             "Film & Television": 2}


def test_included_videos_are_forced_in():
    questions = fake_questions()
    chosen = stratified_videos(questions, {"short": 10}, seed=1, include=["yt026", "yt001"])
    assert {"yt026", "yt001"} <= set(chosen.videoID)
    assert (chosen.domain == "Knowledge").sum() == 3


def test_questions_for_videos_and_slice_hash():
    questions = fake_questions()
    selected = questions_for_videos(questions, ["yt002", "yt001"])
    assert list(selected.question_id) == ["001-1", "001-2", "001-3", "002-1", "002-2", "002-3"]
    assert slice_hash(selected) == slice_hash(selected.iloc[::-1])
    changed = selected.copy()
    changed.loc[0, "answer"] = "D" if changed.loc[0, "answer"] != "D" else "A"
    assert slice_hash(changed) != slice_hash(selected)
    assert len(slice_hash(selected)) == 16


def test_load_slice_pilot_and_headline(monkeypatch):
    questions = fake_questions()
    monkeypatch.setattr(videomme, "headline_video_ids",
                        lambda csv_path=HEADLINE_CSV: ["yt001", "yt002", "yt003", "yt027",
                                                       "yt028", "yt029", "yt053", "yt054", "yt055"])
    headline = load_slice("headline", questions)
    assert len(headline) == 27
    pilot = load_slice("pilot", questions)
    assert pilot.groupby("duration").size().to_dict() == {"long": 6, "medium": 7, "short": 7}
    with pytest.raises(ValueError, match="unknown slice"):
        load_slice("everything", questions)


def test_headline_csv_is_in_the_repo():
    frame = pd.read_csv(HEADLINE_CSV, dtype=str)
    assert len(frame) == 100
    assert frame.duration.value_counts().to_dict() == {"short": 34, "medium": 33, "long": 33}


@pytest.mark.live
def test_headline_csv_matches_the_sampler_on_real_questions():
    questions = videomme.load_questions()
    assert len(questions) == 2700
    chosen = stratified_videos(questions, {"short": 34, "medium": 33, "long": 33})
    assert set(chosen.videoID) == set(videomme.headline_video_ids())
```

Create `E:\codec\tests\test_fetch.py`:

```python
import threading
import zipfile
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from codec.data.fetch import RangeFile, fetch, index_chunks, load_or_build_chunk_index


class RangeRequestHandler(SimpleHTTPRequestHandler):
    """Static files with HTTP Range support, which the standard handler lacks."""

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        header = self.headers.get("Range")
        if header is None:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        start_text, end_text = header.removeprefix("bytes=").split("-")
        start = int(start_text)
        end = int(end_text) if end_text else len(data) - 1
        chunk = data[start : end + 1]
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)


@pytest.fixture
def zip_server(tmp_path):
    root = tmp_path / "served"
    root.mkdir()
    payloads = {"alpha": b"a" * 70_000 + b"end-alpha", "beta": bytes(range(256)) * 300}
    with zipfile.ZipFile(root / "chunk_01.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, payload in payloads.items():
            archive.writestr(f"data/{name}.mp4", payload)
        archive.writestr("data/readme.txt", b"not a video")
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeRequestHandler, directory=str(root)))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/", payloads
    server.shutdown()


def test_range_file_reads_slices(zip_server):
    base_url, _ = zip_server
    remote = RangeFile(base_url + "chunk_01.zip")
    assert remote.size > 0
    remote.seek(-4, 2)
    assert len(remote.read(10)) == 4
    remote.seek(0)
    assert remote.read(2) == b"PK"


def test_index_and_fetch_extract_single_members(zip_server, tmp_path):
    base_url, payloads = zip_server
    where = index_chunks(base_url, ["chunk_01.zip"])
    assert where == {"alpha": "chunk_01.zip", "beta": "chunk_01.zip"}
    out_dir = tmp_path / "videos"
    written = fetch(["beta", "alpha"], out_dir, where, base_url)
    assert sorted(path.name for path in written) == ["alpha.mp4", "beta.mp4"]
    assert (out_dir / "alpha.mp4").read_bytes() == payloads["alpha"]
    assert fetch(["alpha"], out_dir, where, base_url) == []
    assert not list(out_dir.glob("*.part"))


def test_unknown_video_is_an_error(zip_server, tmp_path):
    base_url, _ = zip_server
    with pytest.raises(KeyError, match="gamma"):
        fetch(["gamma"], tmp_path, {"alpha": "chunk_01.zip"}, base_url)


def test_chunk_index_is_cached(zip_server, tmp_path):
    base_url, _ = zip_server
    index_path = tmp_path / "index.json"
    first = load_or_build_chunk_index(index_path, base_url, ["chunk_01.zip"])
    assert index_path.exists()
    assert load_or_build_chunk_index(index_path, "http://127.0.0.1:9/", ["x.zip"]) == first
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_videomme.py tests/test_fetch.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.data'`.

- [ ] **Step 3: Write minimal implementation**

Create an empty `E:\codec\src\codec\data\__init__.py`.

Create `E:\codec\src\codec\data\videomme.py`:

```python
"""Video-MME questions and the frozen slices (headline, scale, pilot)."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path

import pandas as pd

from codec.config import REPO_ROOT

VIDEOMME_REPO = "lmms-eval/Video-MME"
VIDEOMME_REVISION = "ead1408f75b618502df9a1d8e0950166bf0a2a0b"
QUESTIONS_FILE = "videomme/test-00000-of-00001.parquet"
SLICE_SEED = 20261201
HEADLINE_CSV = REPO_ROOT / "docs" / "research" / "headline_100videos.csv"
DURATION_ORDER = ("short", "medium", "long")
SLICE_NAMES = ("pilot", "headline", "scale")
SCALE_VIDEOS_PER_BUCKET = 150
PILOT_QUESTIONS_PER_BUCKET = {"short": 7, "medium": 7, "long": 6}


def load_questions(revision: str = VIDEOMME_REVISION) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(VIDEOMME_REPO, QUESTIONS_FILE, repo_type="dataset", revision=revision)
    questions = pd.read_parquet(path)
    questions["options"] = questions["options"].map(list)
    return questions


def headline_video_ids(csv_path: Path = HEADLINE_CSV) -> list[str]:
    return pd.read_csv(csv_path, dtype=str)["videoID"].tolist()


def stratified_videos(
    questions: pd.DataFrame,
    per_bucket: Mapping[str, int],
    seed: int = SLICE_SEED,
    include: Collection[str] = (),
) -> pd.DataFrame:
    """Sampler from benchmarks.md 5.3: proportional by domain (largest remainder),
    round-robin over subcategories, extended so `include` videos are always taken."""
    videos = questions.drop_duplicates("videoID")[["videoID", "duration", "domain", "sub_category"]]
    share = videos[videos.duration == "short"].domain.value_counts(normalize=True)
    included = set(include)
    picks = []
    for duration, count in per_bucket.items():
        raw = share * count
        allocation = raw.astype(int)
        for domain in (raw - allocation).sort_values(ascending=False).index[: count - allocation.sum()]:
            allocation[domain] += 1
        for domain, wanted in allocation.items():
            bucket = videos[(videos.duration == duration) & (videos.domain == domain)]
            forced = bucket[bucket.videoID.isin(included)]
            pool = bucket[~bucket.videoID.isin(included)].sample(frac=1, random_state=seed)
            pool = pool.assign(r=pool.groupby("sub_category").cumcount()).sort_values("r")
            picks.append(forced)
            picks.append(pool.drop(columns="r").head(max(0, wanted - len(forced))))
    return pd.concat(picks, ignore_index=True)


def questions_for_videos(questions: pd.DataFrame, video_ids: Iterable[str]) -> pd.DataFrame:
    wanted = set(video_ids)
    selected = questions[questions.videoID.isin(wanted)]
    return selected.sort_values("question_id").reset_index(drop=True)


def load_slice(name: str, questions: pd.DataFrame) -> pd.DataFrame:
    if name not in SLICE_NAMES:
        raise ValueError(f"unknown slice {name!r}; expected one of {SLICE_NAMES}")
    headline = headline_video_ids()
    if name == "scale":
        per_bucket = {duration: SCALE_VIDEOS_PER_BUCKET for duration in DURATION_ORDER}
        videos = stratified_videos(questions, per_bucket, include=headline)
        return questions_for_videos(questions, videos.videoID)
    headline_questions = questions_for_videos(questions, headline)
    if name == "headline":
        return headline_questions
    parts = [
        headline_questions[headline_questions.duration == duration].head(count)
        for duration, count in PILOT_QUESTIONS_PER_BUCKET.items()
    ]
    return pd.concat(parts).sort_values("question_id").reset_index(drop=True)


def slice_hash(questions: pd.DataFrame) -> str:
    pairs = sorted(f"{qid}:{answer}" for qid, answer in zip(questions.question_id, questions.answer))
    return hashlib.sha256("\n".join(pairs).encode("utf-8")).hexdigest()[:16]
```

Create `E:\codec\src\codec\data\fetch.py`:

```python
"""Pull single videos out of the remote Video-MME zips with HTTP Range requests.

Tested approach from docs/research/benchmarks.md section 5.2: read the zip central
directory, then stream one member, so a slice costs only its own bytes.
"""

from __future__ import annotations

import io
import json
import logging
import shutil
import urllib.request
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from codec.data.videomme import VIDEOMME_REPO, VIDEOMME_REVISION

logger = logging.getLogger(__name__)

VIDEOMME_BASE_URL = (
    f"https://huggingface.co/datasets/{VIDEOMME_REPO}/resolve/{VIDEOMME_REVISION}/"
)
VIDEOMME_CHUNKS = tuple(f"videos_chunked_{index:02d}.zip" for index in range(1, 21))
VIDEOMME_MEMBER_TEMPLATE = "data/{video_id}.mp4"
COPY_BLOCK_BYTES = 16 << 20


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (follows the HF to CDN redirect once)."""

    def __init__(self, url: str):
        super().__init__()
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as response:
            self.url = response.geturl()
            self.size = int(response.headers["Content-Length"])
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.position = offset
        elif whence == io.SEEK_CUR:
            self.position += offset
        elif whence == io.SEEK_END:
            self.position = self.size + offset
        else:
            raise ValueError(f"invalid whence {whence}")
        return self.position

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.size - self.position
        if size == 0 or self.position >= self.size:
            return b""
        end = min(self.position + size, self.size) - 1
        request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.position}-{end}"})
        with urllib.request.urlopen(request) as response:
            if response.status != 206:
                raise OSError(f"{self.url}: server ignored the Range header (HTTP {response.status})")
            data = response.read()
        self.position += len(data)
        return data

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def index_chunks(base_url: str, chunk_names: Sequence[str]) -> dict[str, str]:
    where: dict[str, str] = {}
    for chunk_name in chunk_names:
        with zipfile.ZipFile(RangeFile(base_url + chunk_name)) as archive:
            for info in archive.infolist():
                if info.filename.endswith(".mp4"):
                    where[Path(info.filename).stem] = chunk_name
    return where


def load_or_build_chunk_index(
    index_path: Path, base_url: str, chunk_names: Sequence[str]
) -> dict[str, str]:
    index_path = Path(index_path)
    if index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8"))
    where = index_chunks(base_url, chunk_names)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(where, indent=1, sort_keys=True), encoding="utf-8")
    return where


def fetch(
    video_ids: Iterable[str],
    out_dir: str | Path,
    where: Mapping[str, str],
    base_url: str,
    member_template: str = VIDEOMME_MEMBER_TEMPLATE,
) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video_ids = list(video_ids)
    missing = [video_id for video_id in video_ids if video_id not in where]
    if missing:
        raise KeyError(f"videos not found in any chunk: {missing[:5]}")
    by_chunk: dict[str, list[str]] = {}
    for video_id in video_ids:
        if not (out_dir / f"{video_id}.mp4").exists():
            by_chunk.setdefault(where[video_id], []).append(video_id)
    written: list[Path] = []
    for chunk_name, chunk_video_ids in sorted(by_chunk.items()):
        # Reopen per chunk: the signed CDN URL behind the redirect expires.
        with zipfile.ZipFile(RangeFile(base_url + chunk_name)) as archive:
            for video_id in chunk_video_ids:
                destination = out_dir / f"{video_id}.mp4"
                partial = destination.with_suffix(".part")
                member = member_template.format(video_id=video_id)
                with archive.open(member) as source, partial.open("wb") as target:
                    shutil.copyfileobj(source, target, COPY_BLOCK_BYTES)
                partial.replace(destination)
                written.append(destination)
                logger.info("fetched %s (%d bytes)", destination.name, destination.stat().st_size)
    return written
```

Modify `E:\codec\src\codec\cli.py`: insert above `COMMAND_REGISTRARS`, and replace that line.

```python
def _run_data_fetch(arguments: argparse.Namespace) -> int:
    from codec.config import videomme_dir
    from codec.data.fetch import (
        VIDEOMME_BASE_URL,
        VIDEOMME_CHUNKS,
        fetch,
        load_or_build_chunk_index,
    )
    from codec.data.videomme import load_questions, load_slice

    questions = load_slice(arguments.slice, load_questions())
    video_ids = sorted(questions.videoID.unique())
    where = load_or_build_chunk_index(
        videomme_dir() / "chunk_index.json", VIDEOMME_BASE_URL, VIDEOMME_CHUNKS
    )
    written = fetch(video_ids, videomme_dir() / "videos", where, VIDEOMME_BASE_URL)
    print(f"slice {arguments.slice}: {len(video_ids)} videos, {len(questions)} questions; "
          f"fetched {len(written)} new into {videomme_dir() / 'videos'}")
    return 0


def register_data(subparsers) -> None:
    parser = subparsers.add_parser("data", help="download benchmark questions and videos")
    data_commands = parser.add_subparsers(dest="data_command", required=True, metavar="command")
    fetch_parser = data_commands.add_parser("fetch", help="fetch the videos of a slice")
    fetch_parser.add_argument("--slice", choices=["pilot", "headline", "scale"], required=True)
    fetch_parser.set_defaults(handler=_run_data_fetch)


COMMAND_REGISTRARS: list = [register_encode, register_encode_dir, register_preview, register_data]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_videomme.py tests/test_fetch.py -v`
Expected: 9 passed, 1 deselected.
Run: `uv run pytest tests/test_videomme.py -m live -v`
Expected: 1 passed (downloads the 405 KB question parquet). If the video sets differ, the sampler's sort or pandas version changed the draw; keep the committed CSV as the frozen headline slice (it is the source of truth) and note the difference in `docs/calibration.md`.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/data src/codec/cli.py tests/test_videomme.py tests/test_fetch.py
git commit -m "Add Video-MME slices and range-request video fetching"
```

---
### Task 18: Model clients

**Files:**
- Create: `E:\codec\src\codec\models.py`
- Test: `E:\codec\tests\test_models.py`

**Interfaces:**
- Consumes: `RenderedRequest` (Task 13).
- Produces:
  - `@dataclass(frozen=True) class ModelReply(text: str, input_tokens: int, output_tokens: int, raw: dict)`. For Gemini, `output_tokens` includes thought and tool-use tokens (all billed at the output rate).
  - `class AnswerClient(Protocol)`: `answer(request: dict) -> ModelReply`
  - `class BatchRunner(Protocol)`: `submit(requests: list[tuple[str, dict]]) -> str`, `wait(batch_id: str) -> None`, `results(batch_id: str) -> dict[str, ModelReply | str]` (a `str` value is an error description)
  - `ANSWER_LETTERS`, `ANSWER_SCHEMA` (JSON schema with an `answer` enum A-D), `THINKING_OFF = {"claude-haiku-5-5": {"type": "disabled"}, "claude-sonnet-5-5": {"type": "between_tools"}}`, `ANSWER_MAX_TOKENS = 64`, `THINKING_MAX_TOKENS = 4096`, `LOCAL_MODEL = "local"`
  - `parse_letter(text: str | None) -> str | None` (JSON `{"answer": "B"}` first, then the first standalone A-D)
  - `claude_params(rendered: RenderedRequest, model: str, *, thinking: bool = False, effort: str = "low") -> dict` (Messages API params: `model`, `max_tokens`, `system`, `messages`, `output_config={"effort": ..., "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}}`, and `thinking` from `THINKING_OFF` unless `thinking=True`, in which case the parameter is omitted so the model's adaptive default applies)
  - `local_params(rendered: RenderedRequest) -> dict`
  - `call_with_retries[T](function: Callable[[], T], *, attempts: int = 4, first_delay_s: float = 2.0, sleep: Callable[[float], None] = time.sleep) -> T` (exponential backoff)
  - `ClaudeClient(client=None)` with `answer(request) -> ModelReply` and `count_tokens(request) -> int`
  - `ClaudeBatchRunner(client=None, poll_seconds: float = 60.0, sleep=time.sleep)` implementing `BatchRunner`
  - `GeminiClient(client=None, poll_seconds: float = 5.0, sleep=time.sleep)` with `answer(request) -> ModelReply` (request keys: `model`, `input`, `generation_config`, optional `background`) and `upload_video(path: str | Path) -> tuple[str, str]` (uri, mime type)
  - `claude_to_openai_messages(params: dict) -> list[dict]`, `LocalClient(base_url: str = "http://127.0.0.1:8080/v1", client=None)`
  - `FakeClient(reply_text: str | Callable[[dict], str] = "A", input_tokens: int = 100, output_tokens: int = 5)` with `requests: list[dict]`; `FakeBatchRunner(client: FakeClient)` with `batches: dict[str, dict[str, ModelReply]]`
  - `default_clients(providers: Iterable[str], local_base_url: str = "http://127.0.0.1:8080/v1") -> dict[str, AnswerClient]`, `default_batch_runner() -> ClaudeBatchRunner`

SDK shapes come from the Claude API skill (Python `batches.md`: `Request` and `MessageCreateParamsNonStreaming` imports, `processing_status == "ended"`, results keyed by `custom_id`) and api-facts.md for Gemini (`client.interactions.create`, `interaction.output_text`, `interaction.usage.total_*`, `client.files.upload`/`get` until `state.name == "ACTIVE"`). Polling a background interaction with `client.interactions.get(id)` and the status names are unverified; the stubs below pin the assumed shape and the live tests in Task 22 confirm it. Haiku 5.5 rejects non-default `temperature`, so no sampling parameters are sent.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_models.py`:

```python
from types import SimpleNamespace

import pytest

from codec.models import (
    ANSWER_SCHEMA,
    ClaudeBatchRunner,
    ClaudeClient,
    FakeBatchRunner,
    FakeClient,
    GeminiClient,
    ModelReply,
    call_with_retries,
    claude_params,
    claude_to_openai_messages,
    local_params,
    parse_letter,
)
from codec.render.claude import RenderedRequest

RENDERED = RenderedRequest(
    system="system text",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "[00:01] frame"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
        {"type": "text", "text": "question"},
    ]}],
    est_input_tokens=50,
    content_tokens=40,
    element_ids=[],
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("B", "B"),
        ('{"answer": "D"}', "D"),
        ("The answer is C.", "C"),
        ("(A) because", "A"),
        ("none of these", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_letter(text, expected):
    assert parse_letter(text) == expected


def test_claude_params_for_haiku_disable_thinking_and_constrain_the_answer():
    params = claude_params(RENDERED, "claude-haiku-5-5")
    assert params["thinking"] == {"type": "disabled"}
    assert params["max_tokens"] == 64
    assert params["output_config"] == {
        "effort": "low", "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}
    }
    assert params["system"] == "system text"
    assert params["messages"] is RENDERED.messages
    assert "temperature" not in params


def test_claude_params_for_sonnet_and_thinking_arms():
    assert claude_params(RENDERED, "claude-sonnet-5-5")["thinking"] == {"type": "between_tools"}
    thinking = claude_params(RENDERED, "claude-haiku-5-5", thinking=True)
    assert "thinking" not in thinking
    assert thinking["max_tokens"] == 4096
    with pytest.raises(ValueError, match="THINKING_OFF"):
        claude_params(RENDERED, "claude-opus-5-5")


def test_local_params_and_openai_conversion():
    params = local_params(RENDERED)
    messages = claude_to_openai_messages(params)
    assert messages[0] == {"role": "system", "content": "system text"}
    parts = messages[1]["content"]
    assert parts[1] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}
    assert parts[2] == {"type": "text", "text": "question"}


def test_call_with_retries_backs_off_then_succeeds():
    attempts, delays = [], []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("try again")
        return "ok"

    assert call_with_retries(flaky, sleep=delays.append) == "ok"
    assert delays == [2.0, 4.0]
    with pytest.raises(ConnectionError):
        call_with_retries(lambda: (_ for _ in ()).throw(ConnectionError("down")),
                          attempts=2, sleep=delays.append)


def fake_message(text: str):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=120, output_tokens=7),
    )


def test_claude_client_passes_params_and_reads_usage():
    calls = []
    stub = SimpleNamespace(messages=SimpleNamespace(
        create=lambda **params: calls.append(params) or fake_message('{"answer": "C"}'),
        count_tokens=lambda **params: SimpleNamespace(input_tokens=99),
    ))
    client = ClaudeClient(client=stub)
    params = claude_params(RENDERED, "claude-haiku-5-5")
    reply = client.answer(params)
    assert calls == [params]
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ('{"answer": "C"}', 120, 7)
    assert client.count_tokens(params) == 99


def test_claude_batch_runner_submits_polls_and_collects():
    created, statuses, sleeps = [], ["in_progress", "ended"], []
    results = [
        SimpleNamespace(custom_id="001-1-r0",
                        result=SimpleNamespace(type="succeeded", message=fake_message("A"))),
        SimpleNamespace(custom_id="002-1-r0",
                        result=SimpleNamespace(type="errored", error={"message": "bad"})),
    ]
    batches = SimpleNamespace(
        create=lambda requests: created.append(requests) or SimpleNamespace(id="batch_1"),
        retrieve=lambda batch_id: SimpleNamespace(processing_status=statuses.pop(0)),
        results=lambda batch_id: iter(results),
    )
    runner = ClaudeBatchRunner(client=SimpleNamespace(messages=SimpleNamespace(batches=batches)),
                               poll_seconds=1.0, sleep=sleeps.append)
    params = claude_params(RENDERED, "claude-haiku-5-5")
    assert runner.submit([("001-1-r0", params)]) == "batch_1"
    assert created[0][0]["custom_id"] == "001-1-r0"
    assert created[0][0]["params"]["model"] == "claude-haiku-5-5"
    runner.wait("batch_1")
    assert sleeps == [1.0]
    outcomes = runner.results("batch_1")
    assert isinstance(outcomes["001-1-r0"], ModelReply)
    assert outcomes["002-1-r0"].startswith("errored")


def test_gemini_client_polls_background_interactions_and_sums_output_tokens():
    usage = SimpleNamespace(total_input_tokens=500, total_output_tokens=2,
                            total_thought_tokens=10, total_tool_use_tokens=3)
    pending = SimpleNamespace(id="i1", status="in_progress", output_text="", usage=None)
    finished = SimpleNamespace(id="i1", status="completed", output_text="B", usage=usage)
    stub = SimpleNamespace(interactions=SimpleNamespace(
        create=lambda **request: pending, get=lambda interaction_id: finished))
    client = GeminiClient(client=stub, poll_seconds=0.0, sleep=lambda seconds: None)
    reply = client.answer({"model": "gemini-3.5-flash-lite", "input": [], "background": True})
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("B", 500, 15)


def test_gemini_upload_waits_for_active():
    processing = SimpleNamespace(name="files/1", state=SimpleNamespace(name="PROCESSING"))
    active = SimpleNamespace(name="files/1", state=SimpleNamespace(name="ACTIVE"),
                             uri="https://files/1", mime_type="video/mp4")
    stub = SimpleNamespace(files=SimpleNamespace(upload=lambda file: processing,
                                                 get=lambda name: active))
    client = GeminiClient(client=stub, poll_seconds=0.0, sleep=lambda seconds: None)
    assert client.upload_video("video.mp4") == ("https://files/1", "video/mp4")


def test_fake_clients_record_requests():
    fake = FakeClient(lambda request: "D" if request.get("flag") else "A")
    runner = FakeBatchRunner(fake)
    batch_id = runner.submit([("x", {"flag": True}), ("y", {})])
    runner.wait(batch_id)
    outcomes = runner.results(batch_id)
    assert outcomes["x"].text == "D" and outcomes["y"].text == "A"
    assert len(fake.requests) == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_models.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.models'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\models.py`:

```python
"""Answer clients behind one interface: answer(request) -> ModelReply."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from codec.render.claude import RenderedRequest

logger = logging.getLogger(__name__)

ANSWER_LETTERS = ("A", "B", "C", "D")
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": list(ANSWER_LETTERS)}},
    "required": ["answer"],
    "additionalProperties": False,
}
THINKING_OFF = {
    "claude-haiku-5-5": {"type": "disabled"},
    "claude-sonnet-5-5": {"type": "between_tools"},
}
ANSWER_MAX_TOKENS = 64
THINKING_MAX_TOKENS = 4096
LOCAL_MODEL = "local"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"
GEMINI_FINISHED_STATUSES = ("completed", "failed", "cancelled")
_LETTER_PATTERN = re.compile(r"\b([A-D])\b")


@dataclass(frozen=True)
class ModelReply:
    text: str
    input_tokens: int
    output_tokens: int
    raw: dict


class AnswerClient(Protocol):
    def answer(self, request: dict) -> ModelReply: ...


class BatchRunner(Protocol):
    def submit(self, requests: list[tuple[str, dict]]) -> str: ...

    def wait(self, batch_id: str) -> None: ...

    def results(self, batch_id: str) -> dict[str, ModelReply | str]: ...


def parse_letter(text: str | None) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict) and data.get("answer") in ANSWER_LETTERS:
        return data["answer"]
    match = _LETTER_PATTERN.search(stripped)
    return match.group(1) if match else None


def claude_params(
    rendered: RenderedRequest, model: str, *, thinking: bool = False, effort: str = "low"
) -> dict:
    params = {
        "model": model,
        "max_tokens": THINKING_MAX_TOKENS if thinking else ANSWER_MAX_TOKENS,
        "system": rendered.system,
        "messages": rendered.messages,
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
        },
    }
    if not thinking:
        if model not in THINKING_OFF:
            raise ValueError(f"no thinking-off setting is known for {model}; add it to THINKING_OFF")
        params["thinking"] = THINKING_OFF[model]
    return params


def local_params(rendered: RenderedRequest) -> dict:
    return {"model": LOCAL_MODEL, "system": rendered.system, "messages": rendered.messages}


def call_with_retries[T](
    function: Callable[[], T],
    *,
    attempts: int = 4,
    first_delay_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    for attempt in range(1, attempts + 1):
        try:
            return function()
        except Exception as error:
            if attempt == attempts:
                raise
            delay = first_delay_s * 2 ** (attempt - 1)
            logger.warning("attempt %d/%d failed (%s); retrying in %.0f s",
                           attempt, attempts, error, delay)
            sleep(delay)
    raise AssertionError("unreachable")


def _to_dict(value) -> dict:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return {"repr": repr(value)}


def _claude_reply(message) -> ModelReply:
    text = "".join(block.text for block in message.content if block.type == "text")
    return ModelReply(text, message.usage.input_tokens, message.usage.output_tokens,
                      _to_dict(message))


class ClaudeClient:
    def __init__(self, client=None):
        if client is None:
            import anthropic

            client = anthropic.Anthropic(max_retries=5)
        self._client = client

    def answer(self, request: dict) -> ModelReply:
        return _claude_reply(self._client.messages.create(**request))

    def count_tokens(self, request: dict) -> int:
        return self._client.messages.count_tokens(
            model=request["model"], system=request["system"], messages=request["messages"]
        ).input_tokens


class ClaudeBatchRunner:
    def __init__(self, client=None, poll_seconds: float = 60.0, sleep=time.sleep):
        if client is None:
            import anthropic

            client = anthropic.Anthropic(max_retries=5)
        self._client = client
        self._poll_seconds = poll_seconds
        self._sleep = sleep

    def submit(self, requests: list[tuple[str, dict]]) -> str:
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request

        batch = self._client.messages.batches.create(
            requests=[
                Request(custom_id=custom_id, params=MessageCreateParamsNonStreaming(**params))
                for custom_id, params in requests
            ]
        )
        logger.info("submitted batch %s with %d requests", batch.id, len(requests))
        return batch.id

    def wait(self, batch_id: str) -> None:
        while self._client.messages.batches.retrieve(batch_id).processing_status != "ended":
            self._sleep(self._poll_seconds)

    def results(self, batch_id: str) -> dict[str, ModelReply | str]:
        outcomes: dict[str, ModelReply | str] = {}
        for result in self._client.messages.batches.results(batch_id):
            if result.result.type == "succeeded":
                outcomes[result.custom_id] = _claude_reply(result.result.message)
            else:
                error = getattr(result.result, "error", None)
                outcomes[result.custom_id] = f"{result.result.type}: {_to_dict(error)}"
        return outcomes


class GeminiClient:
    def __init__(self, client=None, poll_seconds: float = 5.0, sleep=time.sleep):
        if client is None:
            from google import genai

            client = genai.Client()
        self._client = client
        self._poll_seconds = poll_seconds
        self._sleep = sleep

    def answer(self, request: dict) -> ModelReply:
        interaction = self._client.interactions.create(**request)
        if request.get("background"):
            while interaction.status not in GEMINI_FINISHED_STATUSES:
                self._sleep(self._poll_seconds)
                interaction = self._client.interactions.get(interaction.id)
        status = getattr(interaction, "status", "completed")
        if status not in (None, "completed"):
            raise RuntimeError(f"Gemini interaction {interaction.id} ended with status {status}")
        usage = interaction.usage
        output_tokens = (
            (usage.total_output_tokens or 0)
            + (usage.total_thought_tokens or 0)
            + (usage.total_tool_use_tokens or 0)
        )
        return ModelReply(interaction.output_text or "", usage.total_input_tokens or 0,
                          output_tokens, _to_dict(interaction))

    def upload_video(self, path: str | Path) -> tuple[str, str]:
        uploaded = self._client.files.upload(file=str(path))
        while uploaded.state.name != "ACTIVE":
            if uploaded.state.name == "FAILED":
                raise RuntimeError(f"Gemini could not process {path}")
            self._sleep(self._poll_seconds)
            uploaded = self._client.files.get(name=uploaded.name)
        return uploaded.uri, uploaded.mime_type


def claude_to_openai_messages(params: dict) -> list[dict]:
    messages = [{"role": "system", "content": params["system"]}]
    for message in params["messages"]:
        parts = []
        for block in message["content"]:
            if block["type"] == "text":
                parts.append({"type": "text", "text": block["text"]})
            elif block["type"] == "image":
                source = block["source"]
                url = f"data:{source['media_type']};base64,{source['data']}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                raise ValueError(f"unsupported content block type {block['type']!r}")
        messages.append({"role": message["role"], "content": parts})
    return messages


class LocalClient:
    """llama.cpp llama-server through its OpenAI-compatible endpoint (optional local tier)."""

    def __init__(self, base_url: str = DEFAULT_LOCAL_BASE_URL, client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key="local")
        self._client = client

    def answer(self, request: dict) -> ModelReply:
        response = self._client.chat.completions.create(
            model=LOCAL_MODEL, messages=claude_to_openai_messages(request),
            temperature=0, max_tokens=8,
        )
        usage = response.usage
        return ModelReply(
            response.choices[0].message.content or "",
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
            _to_dict(response),
        )


@dataclass
class FakeClient:
    reply_text: str | Callable[[dict], str] = "A"
    input_tokens: int = 100
    output_tokens: int = 5
    requests: list[dict] = field(default_factory=list)

    def answer(self, request: dict) -> ModelReply:
        self.requests.append(request)
        text = self.reply_text(request) if callable(self.reply_text) else self.reply_text
        return ModelReply(text, self.input_tokens, self.output_tokens, {"fake": True})


@dataclass
class FakeBatchRunner:
    client: FakeClient
    batches: dict[str, dict[str, ModelReply]] = field(default_factory=dict)

    def submit(self, requests: list[tuple[str, dict]]) -> str:
        batch_id = f"fakebatch{len(self.batches)}"
        self.batches[batch_id] = {cid: self.client.answer(params) for cid, params in requests}
        return batch_id

    def wait(self, batch_id: str) -> None:
        return None

    def results(self, batch_id: str) -> dict[str, ModelReply | str]:
        return dict(self.batches[batch_id])


def default_clients(
    providers: Iterable[str], local_base_url: str = DEFAULT_LOCAL_BASE_URL
) -> dict[str, AnswerClient]:
    factories = {
        "claude": ClaudeClient,
        "gemini": GeminiClient,
        "local": lambda: LocalClient(local_base_url),
    }
    providers = set(providers)
    unknown = providers - set(factories)
    if unknown:
        raise ValueError(f"unknown providers: {sorted(unknown)}")
    return {provider: factories[provider]() for provider in sorted(providers)}


def default_batch_runner() -> ClaudeBatchRunner:
    return ClaudeBatchRunner()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_models.py -v`
Expected: 16 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/models.py tests/test_models.py
git commit -m "Add Claude, batch, Gemini, local and fake answer clients"
```

---
### Task 19: Bench runner

**Files:**
- Create: `E:\codec\src\codec\bench.py`
- Modify: `E:\codec\src\codec\cli.py`
- Test: `E:\codec\tests\test_bench.py`

**Interfaces:**
- Consumes: `EncodeSettings`, `encode` (Task 12, in tests); `read_vcf`, `ImageLoader` (Task 11); `render_claude`, `estimate_claude_codec_tokens`, `RenderedRequest` (Task 13); `prompt_overhead_tokens` (Task 13); `render_gemini`, `estimate_gemini_codec_tokens` (Task 14); everything in `codec.baselines` (Task 16); `SLICE_NAMES`, `SLICE_SEED`, `slice_hash`, `load_questions`, `load_slice` (Task 17); `ModelReply`, `AnswerClient`, `BatchRunner`, `call_with_retries`, `claude_params`, `local_params`, `parse_letter`, `FakeClient`, `FakeBatchRunner`, `default_clients`, `default_batch_runner` (Task 18); `probe`, `VideoInfo` (Task 4).
- Produces:
  - `@dataclass(frozen=True) class Price(input_per_mtok: float, output_per_mtok: float, long_prompt_threshold: int | None = None, long_input_per_mtok: float | None = None, long_output_per_mtok: float | None = None)`; `PRICES: dict[str, Price]` for `claude-haiku-5-5`, `claude-sonnet-5-5`, `gemini-3.1-flash-lite`, `gemini-3.5-flash-lite`, `local`; `BATCH_DISCOUNT = 0.5`
  - `request_usd(model: str, input_tokens: int, output_tokens: int, *, batch: bool) -> float`
  - `@dataclass(frozen=True) class ArmConfig(name, kind, provider, model, family, budget_tokens=0, rules="default", n_frames=0, max_side=512, image_max_side=768, fps=None, resolution=None, batch=False, thinking=False, repeats=1, max_questions=None, durations=("short", "medium", "long"), est_output_tokens=30, est_usd_per_question=None, notes="")` with `ArmConfig.from_dict(data: dict) -> ArmConfig` (validates; raises `ValueError` listing every problem)
  - `ARM_KINDS = {"question_only", "codec", "uniform_frames", "uniform_frames_transcript", "transcript_only", "gemini_static", "gemini_agentic"}`
  - `@dataclass(frozen=True) class BenchConfig(name: str, slice: str, max_usd: float, arms: tuple[ArmConfig, ...])`; `load_config(path: str | Path) -> BenchConfig`
  - `@dataclass(frozen=True) class RunPaths(vcf_dir: Path, video_dir: Path)` (files named `<videoID>.vcf` and `<videoID>.mp4`)
  - `SliceChangedError(RuntimeError)`, `BudgetExceededError(RuntimeError)`
  - `arm_rows(arm: ArmConfig, questions: pd.DataFrame) -> list[dict]`
  - `redact_images(value) -> object` (replaces base64 strings over 256 chars under a `data` key with `sha256:<hex> chars:<n>`)
  - `@dataclass class RunSummary(estimated_usd: float, per_arm_usd: dict[str, float], pending_requests: int, completed_now: int = 0, errors_now: int = 0)`
  - `run(config: BenchConfig, questions: pd.DataFrame, out_dir: str | Path, *, paths: RunPaths, clients: Mapping[str, AnswerClient] | None = None, batch_runner: BatchRunner | None = None, gemini_uploader: Callable[[Path], tuple[str, str]] | None = None, dry_run: bool = False, sleep=time.sleep) -> RunSummary`
  - Output layout in `out_dir`: `slice.json` (`{"slice", "hash", "questions"}`), `results.jsonl`, `errors.jsonl`, `raw/<arm>/<custom_id>.request.json` (images redacted), `raw/<arm>/<custom_id>.response.json`, `batches/<arm>.json` (ledger of submitted batch ids).
  - Results row keys: `question_id`, `custom_id`, `repeat`, `video_id`, `videoID`, `duration`, `domain`, `task_type`, `answer`, `arm`, `family`, `kind`, `provider`, `model`, `budget_tokens`, `rules`, `letter`, `correct`, `input_tokens`, `output_tokens`, `est_input_tokens`, `usd`, `latency_s` (null for batch).
  - CLI: `codec bench run <config.json> [--dry-run] [--out DIR] [--local-base-url URL]` (default out dir `E:\codec-data\runs\<config name>`).

Rules enforced, in order: the slice hash must match `slice.json` (else `SliceChangedError`); every Haiku request must estimate at or below 100,000 input tokens (else `ValueError`); recorded spend plus the estimate for pending requests must not exceed `max_usd` (else `BudgetExceededError` before any call); during the run, recorded spend passing `max_usd` stops it. `custom_id` is `<question_id>-r<repeat>`. Claude arms with `batch: true` go through the batch runner in chunks of at most 10,000 requests and 200 MB; each submitted batch id is written to the ledger before waiting, and on resume uncollected batches are collected first, so nothing is paid twice. Errors go to `errors.jsonl` and are retried on the next run. Gemini agentic arms are priced with `est_usd_per_question` (set from the pilot) because their token use is model-driven.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_bench.py`:

```python
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from codec.bench import (
    ArmConfig,
    BudgetExceededError,
    RunPaths,
    SliceChangedError,
    arm_rows,
    load_config,
    redact_images,
    request_usd,
    run,
)
from codec.cli import main
from codec.encode import EncodeSettings, encode
from codec.models import FakeBatchRunner, FakeClient

FAST = EncodeSettings(analysis_fps=2.0, analysis_max_side=320, keyframe_max_side=320,
                      enable_ocr=False, enable_speech=False)
HAIKU = "claude-haiku-5-5"
FLASH_LITE = "gemini-3.1-flash-lite"
ARMS = [
    {"name": "question_only", "kind": "question_only", "provider": "claude", "model": HAIKU,
     "family": "question_only"},
    {"name": "codec_2k", "kind": "codec", "provider": "claude", "model": HAIKU,
     "family": "codec", "budget_tokens": 2000, "batch": True},
    {"name": "uniform_4x160", "kind": "uniform_frames", "provider": "claude", "model": HAIKU,
     "family": "uniform_160", "n_frames": 4, "max_side": 160},
    {"name": "transcript_only", "kind": "transcript_only", "provider": "claude", "model": HAIKU,
     "family": "transcript_only"},
    {"name": "gemini_static_low", "kind": "gemini_static", "provider": "gemini",
     "model": FLASH_LITE, "family": "gemini_static", "fps": 1.0, "resolution": "low"},
    {"name": "gemini_codec_2k", "kind": "codec", "provider": "gemini", "model": FLASH_LITE,
     "family": "gemini_codec", "budget_tokens": 2000, "resolution": "low"},
]


def make_questions(second_answer: str = "B") -> pd.DataFrame:
    base = {"duration": "short", "domain": "Knowledge", "task_type": "Counting",
            "options": ["A. red", "B. blue", "C. green", "D. black"]}
    return pd.DataFrame([
        {**base, "video_id": "001", "videoID": "vidA", "question_id": "001-1",
         "question": "Which color comes first?", "answer": "A"},
        {**base, "video_id": "002", "videoID": "vidB", "question_id": "002-1",
         "question": "What is on screen?", "answer": second_answer},
    ])


def write_config(directory: Path, max_usd: float = 1.0, arms=ARMS, name: str = "test") -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps({"name": name, "slice": "pilot", "max_usd": max_usd,
                                "arms": arms}), encoding="utf-8")
    return path


@pytest.fixture
def bench_paths(clips, tmp_path) -> RunPaths:
    paths = RunPaths(vcf_dir=tmp_path / "vcf", video_dir=tmp_path / "videos")
    paths.video_dir.mkdir()
    for key, clip in (("vidA", clips.cut), ("vidB", clips.tone)):
        shutil.copyfile(clip, paths.video_dir / f"{key}.mp4")
        encode(clip, paths.vcf_dir / f"{key}.vcf", FAST)
    return paths


def uploader(path: Path) -> tuple[str, str]:
    return f"files/{path.stem}", "video/mp4"


def read_results(out_dir: Path) -> list[dict]:
    lines = (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_request_usd_applies_batch_discount_and_haiku_cliff():
    assert request_usd(HAIKU, 50_000, 0, batch=False) == pytest.approx(0.005)
    assert request_usd(HAIKU, 50_000, 0, batch=True) == pytest.approx(0.0025)
    assert request_usd(HAIKU, 100_001, 0, batch=False) == pytest.approx(100_001 * 0.50 / 1e6)
    assert request_usd("claude-sonnet-5-5", 0, 1_000_000, batch=True) == pytest.approx(5.0)


def test_config_validation(tmp_path):
    config = load_config(write_config(tmp_path))
    assert [arm.name for arm in config.arms] == [arm["name"] for arm in ARMS]
    bad_arms = [
        ({**ARMS[0], "kind": "telepathy"}, "kind"),
        ({**ARMS[4], "batch": True}, "batch"),
        ({**ARMS[4], "kind": "gemini_agentic", "model": "gemini-3.5-flash-lite"},
         "est_usd_per_question"),
        ({**ARMS[0], "colour": "red"}, "unknown keys"),
        ({**ARMS[2], "n_frames": 0}, "n_frames"),
    ]
    for arm, message in bad_arms:
        with pytest.raises(ValueError, match=message):
            ArmConfig.from_dict(arm)
    with pytest.raises(ValueError, match="duplicate"):
        load_config(write_config(tmp_path, arms=[ARMS[0], ARMS[0]], name="dupes"))


def test_arm_rows_filters_by_duration_and_caps_whole_videos():
    rows = []
    for video in range(10):
        for number in range(1, 4):
            rows.append({"videoID": f"v{video}", "question_id": f"{video:03d}-{number}",
                         "duration": "short" if video < 6 else "long"})
    questions = pd.DataFrame(rows)
    arm = ArmConfig.from_dict({**ARMS[0], "max_questions": 7, "durations": ["short"]})
    selected = arm_rows(arm, questions)
    assert len(selected) == 9
    assert {row["duration"] for row in selected} == {"short"}
    assert selected == arm_rows(arm, questions)


def test_redact_images_replaces_long_data_strings():
    request = {"messages": [{"content": [{"source": {"data": "x" * 300}}, {"text": "keep"}]}],
               "input": [{"type": "image", "data": "short"}]}
    redacted = redact_images(request)
    assert redacted["messages"][0]["content"][0]["source"]["data"].startswith("sha256:")
    assert redacted["messages"][0]["content"][1] == {"text": "keep"}
    assert redacted["input"][0]["data"] == "short"


def test_end_to_end_run_scores_logs_and_resumes(bench_paths, tmp_path):
    config = load_config(write_config(tmp_path))
    claude = FakeClient("A")
    gemini = FakeClient('{"answer": "B"}')
    batch_runner = FakeBatchRunner(claude)
    out_dir = tmp_path / "run"
    summary = run(config, make_questions(), out_dir, paths=bench_paths,
                  clients={"claude": claude, "gemini": gemini}, batch_runner=batch_runner,
                  gemini_uploader=uploader)
    rows = read_results(out_dir)
    assert len(rows) == 12 and summary.completed_now == 12 and summary.errors_now == 0
    assert {row["arm"] for row in rows} == {arm["name"] for arm in ARMS}
    for row in rows:
        expected_letter = "B" if row["provider"] == "gemini" else "A"
        assert row["letter"] == expected_letter
        assert row["correct"] == (row["answer"] == expected_letter)
        assert row["usd"] > 0
    assert len(claude.requests) == 8 and len(gemini.requests) == 4
    assert len(batch_runner.batches) == 1
    request_text = (out_dir / "raw" / "codec_2k" / "001-1-r0.request.json").read_text(
        encoding="utf-8")
    assert "sha256:" in request_text
    assert (out_dir / "raw" / "codec_2k" / "001-1-r0.response.json").exists()
    ledger = json.loads((out_dir / "batches" / "codec_2k.json").read_text(encoding="utf-8"))
    assert ledger[0]["collected"] is True

    again = run(config, make_questions(), out_dir, paths=bench_paths,
                clients={"claude": claude, "gemini": gemini}, batch_runner=batch_runner,
                gemini_uploader=uploader)
    assert again.pending_requests == 0 and again.completed_now == 0
    assert len(claude.requests) == 8 and len(read_results(out_dir)) == 12

    with pytest.raises(SliceChangedError):
        run(config, make_questions(second_answer="C"), out_dir, paths=bench_paths,
            clients={"claude": claude, "gemini": gemini}, batch_runner=batch_runner,
            gemini_uploader=uploader)


def test_budget_guard_refuses_before_any_call(bench_paths, tmp_path):
    config = load_config(write_config(tmp_path, max_usd=1e-9))
    claude = FakeClient("A")
    with pytest.raises(BudgetExceededError):
        run(config, make_questions(), tmp_path / "run", paths=bench_paths,
            clients={"claude": claude, "gemini": FakeClient()},
            batch_runner=FakeBatchRunner(claude), gemini_uploader=uploader)
    assert claude.requests == []


def test_dry_run_estimates_without_calling(bench_paths, tmp_path):
    config = load_config(write_config(tmp_path))
    summary = run(config, make_questions(), tmp_path / "run", paths=bench_paths, dry_run=True)
    assert summary.pending_requests == 12
    assert summary.estimated_usd > 0
    assert set(summary.per_arm_usd) == {arm["name"] for arm in ARMS}
    assert not (tmp_path / "run" / "results.jsonl").exists()


def test_haiku_requests_over_the_price_cliff_are_refused(bench_paths, tmp_path):
    huge = {**ARMS[2], "name": "uniform_huge", "n_frames": 1000, "max_side": 2576}
    config = load_config(write_config(tmp_path, arms=[huge], name="huge"))
    with pytest.raises(ValueError, match="price cliff"):
        run(config, make_questions(), tmp_path / "run", paths=bench_paths, dry_run=True)


def test_cli_bench_dry_run(bench_paths, tmp_path, monkeypatch, capsys):
    from codec.data import videomme

    data_root = tmp_path / "data"
    shutil.copytree(bench_paths.vcf_dir, data_root / "videomme" / "vcf")
    shutil.copytree(bench_paths.video_dir, data_root / "videomme" / "videos")
    monkeypatch.setenv("CODEC_DATA", str(data_root))
    monkeypatch.setattr(videomme, "load_questions", lambda revision=None: make_questions())
    monkeypatch.setattr(videomme, "load_slice", lambda name, questions: questions)
    exit_code = main(["bench", "run", str(write_config(tmp_path)), "--dry-run",
                      "--out", str(tmp_path / "cli_run")])
    assert exit_code == 0
    assert "pending requests: 12" in capsys.readouterr().out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_bench.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.bench'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\bench.py`:

```python
"""Experiment runner: render each arm's requests, price them, refuse to overspend, call models,
score the answers, and log every request and response so a rerun resumes without paying twice."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path

import pandas as pd

from codec.baselines import (
    RULE_PRESETS,
    estimate_gemini_static_tokens,
    estimate_transcript_tokens,
    estimate_uniform_tokens,
    gemini_agentic_input,
    gemini_static_input,
    question_only_request,
    transcript_only_request,
    uniform_frames_request,
)
from codec.container import ImageLoader, read_vcf
from codec.data.videomme import SLICE_NAMES, SLICE_SEED, slice_hash
from codec.elements import Manifest
from codec.models import (
    AnswerClient,
    BatchRunner,
    ModelReply,
    call_with_retries,
    claude_params,
    local_params,
    parse_letter,
)
from codec.render.claude import RenderedRequest, estimate_claude_codec_tokens, render_claude
from codec.render.common import prompt_overhead_tokens
from codec.render.gemini import estimate_gemini_codec_tokens, render_gemini
from codec.video import VideoInfo, probe

logger = logging.getLogger(__name__)

ARM_KINDS = frozenset({
    "question_only", "codec", "uniform_frames", "uniform_frames_transcript",
    "transcript_only", "gemini_static", "gemini_agentic",
})
GEMINI_NATIVE_KINDS = frozenset({"gemini_static", "gemini_agentic"})
CLAUDE_FORMAT_ONLY_KINDS = frozenset({
    "question_only", "uniform_frames", "uniform_frames_transcript", "transcript_only",
})
UNIFORM_KINDS = frozenset({"uniform_frames", "uniform_frames_transcript"})
PROVIDERS = frozenset({"claude", "gemini", "local"})
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,48}$")
HAIKU_MODEL = "claude-haiku-5-5"
HAIKU_PROMPT_LIMIT = 100_000
MAX_BATCH_REQUESTS = 10_000
MAX_BATCH_BYTES = 200 * 1024 * 1024
GEMINI_GENERATION_CONFIG = {"thinking_level": "minimal"}
REDACT_MIN_CHARS = 256


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float
    long_prompt_threshold: int | None = None
    long_input_per_mtok: float | None = None
    long_output_per_mtok: float | None = None


# Per million tokens, standard (non-batch) rates, from docs/research/api-facts.md and
# costs-and-baselines.md (2026-12-01). Gemini audio input on 3.1-flash-lite is $0.50;
# the static arms send frames only.
PRICES = {
    "claude-haiku-5-5": Price(0.10, 0.50, 100_000, 0.50, 2.50),
    "claude-sonnet-5-5": Price(2.00, 10.00),
    "gemini-3.1-flash-lite": Price(0.25, 1.50),
    "gemini-3.5-flash-lite": Price(0.30, 2.50),
    "local": Price(0.0, 0.0),
}
BATCH_DISCOUNT = 0.5


def request_usd(model: str, input_tokens: int, output_tokens: int, *, batch: bool) -> float:
    price = PRICES[model]
    input_rate, output_rate = price.input_per_mtok, price.output_per_mtok
    if price.long_prompt_threshold is not None and input_tokens > price.long_prompt_threshold:
        input_rate, output_rate = price.long_input_per_mtok, price.long_output_per_mtok
    usd = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    return usd * BATCH_DISCOUNT if batch else usd


@dataclass(frozen=True)
class ArmConfig:
    name: str
    kind: str
    provider: str
    model: str
    family: str
    budget_tokens: int = 0
    rules: str = "default"
    n_frames: int = 0
    max_side: int = 512
    image_max_side: int = 768
    fps: float | None = None
    resolution: str | None = None
    batch: bool = False
    thinking: bool = False
    repeats: int = 1
    max_questions: int | None = None
    durations: tuple[str, ...] = ("short", "medium", "long")
    est_output_tokens: int = 30
    est_usd_per_question: float | None = None
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> ArmConfig:
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"arm {data.get('name')!r}: unknown keys {sorted(unknown)}")
        values = dict(data)
        if "durations" in values:
            values["durations"] = tuple(values["durations"])
        arm = cls(**values)
        arm.validate()
        return arm

    def validate(self) -> None:
        problems = []
        if not NAME_PATTERN.match(self.name):
            problems.append("name must match [A-Za-z0-9_-]{1,48}")
        if self.kind not in ARM_KINDS:
            problems.append(f"kind {self.kind!r} is not one of {sorted(ARM_KINDS)}")
        if self.provider not in PROVIDERS:
            problems.append(f"provider {self.provider!r} is not one of {sorted(PROVIDERS)}")
        if self.model not in PRICES:
            problems.append(f"no price for model {self.model!r}")
        if self.kind in GEMINI_NATIVE_KINDS and self.provider != "gemini":
            problems.append(f"kind {self.kind} needs provider gemini")
        if self.kind in CLAUDE_FORMAT_ONLY_KINDS and self.provider == "gemini":
            problems.append(f"kind {self.kind} is built for claude or local")
        if self.batch and self.provider != "claude":
            problems.append("batch is only supported for provider claude")
        if self.thinking and self.provider != "claude":
            problems.append("thinking is only supported for provider claude")
        if self.kind == "gemini_agentic" and self.est_usd_per_question is None:
            problems.append("gemini_agentic needs est_usd_per_question (set it from the pilot)")
        if self.kind in UNIFORM_KINDS and self.n_frames <= 0:
            problems.append("uniform arms need n_frames > 0")
        if self.kind == "codec" and self.rules not in RULE_PRESETS:
            problems.append(f"rules {self.rules!r} is not one of {sorted(RULE_PRESETS)}")
        if self.repeats < 1:
            problems.append("repeats must be at least 1")
        if problems:
            raise ValueError(f"arm {self.name!r}: " + "; ".join(problems))


@dataclass(frozen=True)
class BenchConfig:
    name: str
    slice: str
    max_usd: float
    arms: tuple[ArmConfig, ...]


def load_config(path: str | Path) -> BenchConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    arms = tuple(ArmConfig.from_dict(arm) for arm in data["arms"])
    names = [arm.name for arm in arms]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate arm names: {duplicates}")
    if data["slice"] not in SLICE_NAMES:
        raise ValueError(f"slice {data['slice']!r} is not one of {SLICE_NAMES}")
    if not NAME_PATTERN.match(data["name"]):
        raise ValueError("config name must match [A-Za-z0-9_-]{1,48}")
    max_usd = float(data["max_usd"])
    if max_usd <= 0:
        raise ValueError("max_usd must be positive")
    return BenchConfig(name=data["name"], slice=data["slice"], max_usd=max_usd, arms=arms)


@dataclass(frozen=True)
class RunPaths:
    vcf_dir: Path
    video_dir: Path


class SliceChangedError(RuntimeError):
    pass


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class RunSummary:
    estimated_usd: float
    per_arm_usd: dict[str, float]
    pending_requests: int
    completed_now: int = 0
    errors_now: int = 0


@dataclass(frozen=True)
class PendingRequest:
    custom_id: str
    repeat: int
    row: dict
    est_input_tokens: int


def check_slice(out_dir: Path, slice_name: str, questions: pd.DataFrame) -> None:
    record_path = out_dir / "slice.json"
    current = {"slice": slice_name, "hash": slice_hash(questions), "questions": len(questions)}
    if record_path.exists():
        recorded = json.loads(record_path.read_text(encoding="utf-8"))
        if recorded != current:
            raise SliceChangedError(
                f"{out_dir} holds results for {recorded}, but the current slice is {current}; "
                "use a new output directory"
            )
        return
    record_path.write_text(json.dumps(current, indent=1), encoding="utf-8")


def arm_rows(arm: ArmConfig, questions: pd.DataFrame) -> list[dict]:
    rows = questions[questions.duration.isin(arm.durations)]
    if arm.max_questions is not None and len(rows) > arm.max_questions:
        videos = sorted(rows.videoID.unique())
        random.Random(SLICE_SEED).shuffle(videos)
        questions_per_video = rows.groupby("videoID").size()
        chosen, count = [], 0
        for video in videos:
            if count >= arm.max_questions:
                break
            chosen.append(video)
            count += int(questions_per_video[video])
        rows = rows[rows.videoID.isin(chosen)]
    return rows.sort_values("question_id").to_dict("records")


def redact_images(value):
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if key == "data" and isinstance(item, str) and len(item) > REDACT_MIN_CHARS:
                digest = hashlib.sha256(item.encode("ascii")).hexdigest()
                redacted[key] = f"sha256:{digest} chars:{len(item)}"
            else:
                redacted[key] = redact_images(item)
        return redacted
    if isinstance(value, list):
        return [redact_images(item) for item in value]
    return value


def estimate_request_usd(arm: ArmConfig, est_input_tokens: int) -> float:
    if arm.kind == "gemini_agentic":
        return float(arm.est_usd_per_question)
    return request_usd(arm.model, est_input_tokens, arm.est_output_tokens, batch=arm.batch)


class RequestFactory:
    """Builds and estimates provider requests for one (arm, question) pair, caching per video."""

    def __init__(self, paths: RunPaths, gemini_uploader=None):
        self.paths = paths
        self.gemini_uploader = gemini_uploader
        self._encoded: dict[str, tuple[Manifest, ImageLoader]] = {}
        self._info: dict[str, VideoInfo] = {}
        self._uploads: dict[str, tuple[str, str]] = {}

    def video_path(self, video_key: str) -> Path:
        path = self.paths.video_dir / f"{video_key}.mp4"
        if not path.exists():
            raise FileNotFoundError(f"missing video {path}; run `codec data fetch`")
        return path

    def encoded(self, video_key: str) -> tuple[Manifest, ImageLoader]:
        if video_key not in self._encoded:
            path = self.paths.vcf_dir / f"{video_key}.vcf"
            if not path.exists():
                raise FileNotFoundError(f"missing encode {path}; run `codec encode-dir`")
            self._encoded[video_key] = read_vcf(path)
        return self._encoded[video_key]

    def info(self, video_key: str) -> VideoInfo:
        if video_key not in self._info:
            self._info[video_key] = probe(self.video_path(video_key))
        return self._info[video_key]

    def upload(self, video_key: str) -> tuple[str, str]:
        if self.gemini_uploader is None:
            raise RuntimeError("Gemini native arms need a gemini_uploader")
        if video_key not in self._uploads:
            self._uploads[video_key] = self.gemini_uploader(self.video_path(video_key))
        return self._uploads[video_key]

    def estimate_tokens(self, arm: ArmConfig, row: dict) -> int:
        video_key, question, options = row["videoID"], row["question"], list(row["options"])
        overhead = prompt_overhead_tokens(question, options)
        rules = RULE_PRESETS.get(arm.rules)
        if arm.kind == "question_only":
            return overhead
        if arm.kind == "codec":
            manifest, _ = self.encoded(video_key)
            if arm.provider == "gemini":
                content = estimate_gemini_codec_tokens(
                    manifest, arm.budget_tokens, image_resolution=arm.resolution or "low",
                    rules=rules,
                )
            else:
                content = estimate_claude_codec_tokens(
                    manifest, arm.budget_tokens, image_max_side=arm.image_max_side, rules=rules
                )
            return content + overhead
        if arm.kind in UNIFORM_KINDS:
            info = self.info(video_key)
            content = estimate_uniform_tokens(info.width, info.height, info.duration_s,
                                              arm.n_frames, arm.max_side)
            if arm.kind == "uniform_frames_transcript":
                content += estimate_transcript_tokens(self.encoded(video_key)[0].speech_elements())
            return content + overhead
        if arm.kind == "transcript_only":
            transcript = self.encoded(video_key)[0].speech_elements()
            return estimate_transcript_tokens(transcript) + overhead
        if arm.kind == "gemini_static":
            duration = self.info(video_key).duration_s
            return estimate_gemini_static_tokens(duration, fps=arm.fps,
                                                 resolution=arm.resolution) + overhead
        return 0  # gemini_agentic: priced per question from the pilot

    def build(self, arm: ArmConfig, row: dict) -> dict:
        video_key, question, options = row["videoID"], row["question"], list(row["options"])
        if arm.kind in GEMINI_NATIVE_KINDS:
            uri, mime_type = self.upload(video_key)
            if arm.kind == "gemini_static":
                items = gemini_static_input(uri, mime_type, question, options, fps=arm.fps,
                                            resolution=arm.resolution)
            else:
                items = gemini_agentic_input(uri, mime_type, question, options)
            return self._gemini_request(arm, items)
        if arm.kind == "codec" and arm.provider == "gemini":
            manifest, load_image = self.encoded(video_key)
            rendered = render_gemini(
                manifest, load_image, arm.budget_tokens, question, options,
                image_resolution=arm.resolution or "low", image_max_side=arm.image_max_side,
                rules=RULE_PRESETS[arm.rules],
            )
            return self._gemini_request(arm, rendered.input)
        rendered = self._render_claude_format(arm, video_key, question, options)
        if arm.provider == "local":
            return local_params(rendered)
        return claude_params(rendered, arm.model, thinking=arm.thinking)

    def _render_claude_format(
        self, arm: ArmConfig, video_key: str, question: str, options: list[str]
    ) -> RenderedRequest:
        if arm.kind == "question_only":
            return question_only_request(question, options)
        if arm.kind == "codec":
            manifest, load_image = self.encoded(video_key)
            return render_claude(manifest, load_image, arm.budget_tokens, question, options,
                                 image_max_side=arm.image_max_side,
                                 rules=RULE_PRESETS[arm.rules])
        if arm.kind in UNIFORM_KINDS:
            info = self.info(video_key)
            transcript = (
                self.encoded(video_key)[0].speech_elements()
                if arm.kind == "uniform_frames_transcript" else ()
            )
            return uniform_frames_request(self.video_path(video_key), info.duration_s,
                                          arm.n_frames, arm.max_side, question, options,
                                          transcript=transcript)
        if arm.kind == "transcript_only":
            return transcript_only_request(self.encoded(video_key)[0].speech_elements(),
                                           question, options)
        raise ValueError(f"arm kind {arm.kind} has no Claude-format renderer")

    @staticmethod
    def _gemini_request(arm: ArmConfig, items: list[dict]) -> dict:
        request = {"model": arm.model, "input": items,
                   "generation_config": dict(GEMINI_GENERATION_CONFIG)}
        if arm.kind == "gemini_agentic":
            request["background"] = True
        return request


class ResultStore:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.results_path = out_dir / "results.jsonl"
        self.errors_path = out_dir / "errors.jsonl"
        self.raw_dir = out_dir / "raw"
        self.spent_usd = sum(row["usd"] for row in self.rows())

    def rows(self) -> list[dict]:
        if not self.results_path.exists():
            return []
        lines = self.results_path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def completed(self) -> set[tuple[str, str]]:
        return {(row["arm"], row["custom_id"]) for row in self.rows()}

    def _write_raw(self, arm_name: str, custom_id: str, suffix: str, payload: dict) -> None:
        path = self.raw_dir / arm_name / f"{custom_id}.{suffix}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")

    def write_request(self, arm_name: str, custom_id: str, request: dict) -> None:
        self._write_raw(arm_name, custom_id, "request", redact_images(request))

    def record(self, arm: ArmConfig, item: PendingRequest, reply: ModelReply,
               latency_s: float | None) -> dict:
        self._write_raw(arm.name, item.custom_id, "response", {"text": reply.text, "raw": reply.raw})
        row = item.row
        letter = parse_letter(reply.text)
        usd = request_usd(arm.model, reply.input_tokens, reply.output_tokens, batch=arm.batch)
        result = {
            "question_id": row["question_id"], "custom_id": item.custom_id,
            "repeat": item.repeat, "video_id": row["video_id"], "videoID": row["videoID"],
            "duration": row["duration"], "domain": row["domain"], "task_type": row["task_type"],
            "answer": row["answer"], "arm": arm.name, "family": arm.family, "kind": arm.kind,
            "provider": arm.provider, "model": arm.model, "budget_tokens": arm.budget_tokens,
            "rules": arm.rules, "letter": letter, "correct": letter == row["answer"],
            "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
            "est_input_tokens": item.est_input_tokens, "usd": round(usd, 8),
            "latency_s": latency_s,
        }
        with self.results_path.open("a", encoding="utf-8") as results_file:
            results_file.write(json.dumps(result) + "\n")
        self.spent_usd += result["usd"]
        return result

    def record_error(self, arm_name: str, custom_id: str, message: str) -> None:
        entry = {"arm": arm_name, "custom_id": custom_id, "error": message, "time": time.time()}
        with self.errors_path.open("a", encoding="utf-8") as errors_file:
            errors_file.write(json.dumps(entry) + "\n")
        logger.warning("%s %s failed: %s", arm_name, custom_id, message)


class BatchLedger:
    """Submitted batch ids per arm, written before waiting so a crash never pays twice."""

    def __init__(self, path: Path):
        self.path = path
        self.entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def uncollected(self) -> list[dict]:
        return [entry for entry in self.entries if not entry["collected"]]

    def add(self, batch_id: str, custom_ids: list[str]) -> None:
        self.entries.append({"batch_id": batch_id, "custom_ids": custom_ids,
                             "collected": False, "submitted_at": time.time()})
        self._save()

    def mark_collected(self, batch_id: str) -> None:
        for entry in self.entries:
            if entry["batch_id"] == batch_id:
                entry["collected"] = True
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=1), encoding="utf-8")


def _stop_if_over_budget(store: ResultStore, max_usd: float) -> None:
    if store.spent_usd > max_usd:
        raise BudgetExceededError(
            f"recorded spend ${store.spent_usd:.2f} passed max_usd ${max_usd:.2f}; stopping"
        )


def _run_sequential(arm, pending, factory, store, client, max_usd, summary, sleep) -> None:
    for item in pending:
        request = factory.build(arm, item.row)
        store.write_request(arm.name, item.custom_id, request)
        started = time.perf_counter()
        try:
            reply = call_with_retries(partial(client.answer, request), sleep=sleep)
        except Exception as error:
            store.record_error(arm.name, item.custom_id, f"{type(error).__name__}: {error}")
            summary.errors_now += 1
            continue
        store.record(arm, item, reply, latency_s=round(time.perf_counter() - started, 3))
        summary.completed_now += 1
        _stop_if_over_budget(store, max_usd)


def _collect(arm, batch_id, by_id, store, batch_runner, summary) -> set[str]:
    recorded = set()
    for custom_id, outcome in batch_runner.results(batch_id).items():
        item = by_id.get(custom_id)
        if item is None:
            logger.info("batch %s: %s is already recorded or no longer pending", batch_id, custom_id)
            continue
        if isinstance(outcome, ModelReply):
            store.record(arm, item, outcome, latency_s=None)
            recorded.add(custom_id)
            summary.completed_now += 1
        else:
            store.record_error(arm.name, custom_id, outcome)
            summary.errors_now += 1
    return recorded


def _run_batched(arm, pending, factory, store, batch_runner, max_usd, summary) -> None:
    ledger = BatchLedger(store.out_dir / "batches" / f"{arm.name}.json")
    by_id = {item.custom_id: item for item in pending}
    recorded: set[str] = set()
    for entry in ledger.uncollected():
        batch_runner.wait(entry["batch_id"])
        recorded |= _collect(arm, entry["batch_id"], by_id, store, batch_runner, summary)
        ledger.mark_collected(entry["batch_id"])

    def submit_and_collect(chunk: list[tuple[str, dict]]) -> None:
        batch_id = batch_runner.submit(chunk)
        ledger.add(batch_id, [custom_id for custom_id, _ in chunk])
        batch_runner.wait(batch_id)
        _collect(arm, batch_id, by_id, store, batch_runner, summary)
        ledger.mark_collected(batch_id)
        _stop_if_over_budget(store, max_usd)

    chunk: list[tuple[str, dict]] = []
    chunk_bytes = 0
    for item in pending:
        if item.custom_id in recorded:
            continue
        request = factory.build(arm, item.row)
        store.write_request(arm.name, item.custom_id, request)
        size = len(json.dumps(request))
        if chunk and (len(chunk) >= MAX_BATCH_REQUESTS or chunk_bytes + size > MAX_BATCH_BYTES):
            submit_and_collect(chunk)
            chunk, chunk_bytes = [], 0
        chunk.append((item.custom_id, request))
        chunk_bytes += size
    if chunk:
        submit_and_collect(chunk)


def _check_clients(config: BenchConfig, clients, batch_runner) -> None:
    for arm in config.arms:
        if arm.batch and batch_runner is None:
            raise ValueError(f"arm {arm.name} uses batches but no batch_runner was given")
        if not arm.batch and arm.provider not in (clients or {}):
            raise ValueError(f"arm {arm.name} needs a {arm.provider} client")


def run(
    config: BenchConfig,
    questions: pd.DataFrame,
    out_dir: str | Path,
    *,
    paths: RunPaths,
    clients: Mapping[str, AnswerClient] | None = None,
    batch_runner: BatchRunner | None = None,
    gemini_uploader: Callable[[Path], tuple[str, str]] | None = None,
    dry_run: bool = False,
    sleep=time.sleep,
) -> RunSummary:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_slice(out_dir, config.slice, questions)
    store = ResultStore(out_dir)
    done = store.completed()
    factory = RequestFactory(paths, gemini_uploader)

    plan: list[tuple[ArmConfig, list[PendingRequest]]] = []
    per_arm_usd: dict[str, float] = {}
    for arm in config.arms:
        pending: list[PendingRequest] = []
        arm_usd = 0.0
        for row in arm_rows(arm, questions):
            for repeat in range(arm.repeats):
                custom_id = f"{row['question_id']}-r{repeat}"
                if (arm.name, custom_id) in done:
                    continue
                est_input_tokens = factory.estimate_tokens(arm, row)
                if arm.model == HAIKU_MODEL and est_input_tokens > HAIKU_PROMPT_LIMIT:
                    raise ValueError(
                        f"arm {arm.name} {custom_id}: about {est_input_tokens} input tokens is "
                        f"over Haiku's {HAIKU_PROMPT_LIMIT}-token price cliff"
                    )
                arm_usd += estimate_request_usd(arm, est_input_tokens)
                pending.append(PendingRequest(custom_id, repeat, row, est_input_tokens))
        per_arm_usd[arm.name] = round(arm_usd, 4)
        plan.append((arm, pending))

    estimated = sum(per_arm_usd.values())
    summary = RunSummary(estimated, per_arm_usd, sum(len(pending) for _, pending in plan))
    if store.spent_usd + estimated > config.max_usd:
        raise BudgetExceededError(
            f"already spent ${store.spent_usd:.2f} plus estimated ${estimated:.2f} exceeds "
            f"max_usd ${config.max_usd:.2f}; per arm: {per_arm_usd}"
        )
    if dry_run:
        return summary
    _check_clients(config, clients, batch_runner)
    for arm, pending in plan:
        if not pending:
            continue
        logger.info("arm %s: %d requests, estimated $%.3f", arm.name, len(pending),
                    per_arm_usd[arm.name])
        if arm.batch:
            _run_batched(arm, pending, factory, store, batch_runner, config.max_usd, summary)
        else:
            _run_sequential(arm, pending, factory, store, clients[arm.provider],
                            config.max_usd, summary, sleep)
    return summary
```

Modify `E:\codec\src\codec\cli.py`: add `from pathlib import Path` to the imports at the top, insert above `COMMAND_REGISTRARS`, and replace that line.

```python
def _run_bench(arguments: argparse.Namespace) -> int:
    from codec.bench import RunPaths, load_config, run
    from codec.config import data_dir, videomme_dir
    from codec.data import videomme
    from codec.models import default_batch_runner, default_clients

    config = load_config(arguments.config)
    questions = videomme.load_slice(config.slice, videomme.load_questions())
    out_dir = Path(arguments.out) if arguments.out else data_dir() / "runs" / config.name
    paths = RunPaths(vcf_dir=videomme_dir() / "vcf", video_dir=videomme_dir() / "videos")
    clients, batch_runner, uploader = {}, None, None
    if not arguments.dry_run:
        clients = default_clients({arm.provider for arm in config.arms if not arm.batch},
                                  arguments.local_base_url)
        if any(arm.batch for arm in config.arms):
            batch_runner = default_batch_runner()
        if any(arm.kind.startswith("gemini_") for arm in config.arms):
            uploader = clients["gemini"].upload_video
    summary = run(config, questions, out_dir, paths=paths, clients=clients,
                  batch_runner=batch_runner, gemini_uploader=uploader,
                  dry_run=arguments.dry_run)
    for arm_name, usd in summary.per_arm_usd.items():
        print(f"{arm_name:40s} ${usd:9.3f}")
    print(f"pending requests: {summary.pending_requests}; estimated ${summary.estimated_usd:.2f} "
          f"of max ${config.max_usd:.2f}")
    if not arguments.dry_run:
        print(f"completed {summary.completed_now}, errors {summary.errors_now}; "
              f"results in {out_dir}")
    return 0


def register_bench(subparsers) -> None:
    parser = subparsers.add_parser("bench", help="run benchmark experiments")
    bench_commands = parser.add_subparsers(dest="bench_command", required=True, metavar="command")
    run_parser = bench_commands.add_parser("run", help="run (or price) an experiment config")
    run_parser.add_argument("config")
    run_parser.add_argument("--dry-run", action="store_true",
                            help="estimate cost and check inputs without calling any model")
    run_parser.add_argument("--out", help="output folder (default: CODEC_DATA/runs/<name>)")
    run_parser.add_argument("--local-base-url", default="http://127.0.0.1:8080/v1")
    run_parser.set_defaults(handler=_run_bench)


COMMAND_REGISTRARS: list = [
    register_encode, register_encode_dir, register_preview, register_data, register_bench,
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_bench.py -v`
Expected: 9 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/bench.py src/codec/cli.py tests/test_bench.py
git commit -m "Add the resumable bench runner with pricing and a spend guard"
```

---
### Task 20: Statistics

**Files:**
- Create: `E:\codec\src\codec\stats.py`
- Test: `E:\codec\tests\test_stats.py`

**Interfaces:**
- Consumes: nothing from earlier tasks.
- Produces:
  - `accuracy(correct: Iterable[bool]) -> float` (raises `ValueError` when empty)
  - `mcnemar(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> tuple[int, int, float]`: `(b01, b10, p)` where `b01` counts questions A got wrong and B got right, `b10` the reverse, and `p` is the exact two-sided binomial p-value (1.0 when there are no discordant pairs)
  - `cluster_bootstrap_ci(frame: pd.DataFrame, value: str = "correct", cluster: str = "video_id", n_resamples: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]`: `(point, low, high)` for the mean of `value`, resampling whole clusters (questions from one video are correlated)

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_stats.py`:

```python
import pandas as pd
import pytest

from codec.stats import accuracy, cluster_bootstrap_ci, mcnemar


def test_accuracy():
    assert accuracy([True, False, True, True]) == 0.75
    with pytest.raises(ValueError):
        accuracy([])


def test_mcnemar_exact_values():
    a = [True] * 2 + [False] * 10 + [True] * 5
    b = [False] * 2 + [True] * 10 + [True] * 5
    b01, b10, p_value = mcnemar(a, b)
    assert (b01, b10) == (10, 2)
    assert p_value == pytest.approx(2 * 79 / 4096)


def test_mcnemar_without_discordant_pairs_and_balanced():
    assert mcnemar([True, False], [True, False]) == (0, 0, 1.0)
    assert mcnemar([True] * 5 + [False] * 5, [False] * 5 + [True] * 5)[2] == 1.0
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])


def test_cluster_bootstrap_is_deterministic_and_brackets_the_point():
    frame = pd.DataFrame({
        "video_id": [f"v{index // 3}" for index in range(60)],
        "correct": [index % 2 == 0 for index in range(60)],
    })
    first = cluster_bootstrap_ci(frame, n_resamples=500, seed=1)
    assert first == cluster_bootstrap_ci(frame, n_resamples=500, seed=1)
    point, low, high = first
    assert point == 0.5
    assert low <= point <= high
    assert high - low < 0.4


def test_cluster_bootstrap_extremes():
    all_right = pd.DataFrame({"video_id": ["a", "a", "b"], "correct": [True, True, True]})
    assert cluster_bootstrap_ci(all_right, n_resamples=100) == (1.0, 1.0, 1.0)
    split = pd.DataFrame({"video_id": ["a"] * 3 + ["b"] * 3, "correct": [True] * 3 + [False] * 3})
    point, low, high = cluster_bootstrap_ci(split, n_resamples=400)
    assert point == 0.5 and low == 0.0 and high == 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_stats.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.stats'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\stats.py`:

```python
"""Accuracy, paired McNemar test and a video-clustered bootstrap."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd


def accuracy(correct: Iterable[bool]) -> float:
    values = [bool(value) for value in correct]
    if not values:
        raise ValueError("accuracy of an empty set is undefined")
    return sum(values) / len(values)


def mcnemar(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> tuple[int, int, float]:
    a_values, b_values = [bool(v) for v in a_correct], [bool(v) for v in b_correct]
    if len(a_values) != len(b_values):
        raise ValueError(f"paired lists differ in length: {len(a_values)} vs {len(b_values)}")
    b01 = sum(1 for a, b in zip(a_values, b_values) if not a and b)
    b10 = sum(1 for a, b in zip(a_values, b_values) if a and not b)
    discordant = b01 + b10
    if discordant == 0:
        return b01, b10, 1.0
    smaller = min(b01, b10)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / 2**discordant
    return b01, b10, min(1.0, 2 * tail)


def cluster_bootstrap_ci(
    frame: pd.DataFrame,
    value: str = "correct",
    cluster: str = "video_id",
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    grouped = frame.assign(_value=frame[value].astype(float)).groupby(cluster)["_value"]
    sums = grouped.sum().to_numpy(dtype=float)
    counts = grouped.count().to_numpy(dtype=float)
    if len(sums) == 0:
        raise ValueError("no rows to bootstrap")
    point = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(n_resamples, len(sums)))
    estimates = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return point, float(low), float(high)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_stats.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/stats.py tests/test_stats.py
git commit -m "Add accuracy, McNemar and clustered bootstrap statistics"
```

---

### Task 21: Report

**Files:**
- Create: `E:\codec\src\codec\report.py`
- Modify: `E:\codec\src\codec\cli.py`
- Test: `E:\codec\tests\test_report.py`

**Interfaces:**
- Consumes: `cluster_bootstrap_ci`, `mcnemar` (Task 20); `videomme_dir` (Task 1); results rows written by `bench.run` (Task 19).
- Produces:
  - `load_results(results_dir: str | Path) -> pd.DataFrame`
  - `blind_letter_accuracy(results: pd.DataFrame) -> tuple[str, float]` (most common answer letter in the slice and its accuracy)
  - `arm_summary(results: pd.DataFrame) -> pd.DataFrame` (one row per arm: `arm`, `family`, `kind`, `rules`, `model`, `budget_tokens`, `questions`, `requests`, `accuracy`, `ci_low`, `ci_high`, `mean_input_tokens`, `mean_usd`, `total_usd`)
  - `paired_comparisons(results: pd.DataFrame, summary: pd.DataFrame, tolerance: float = 0.33) -> pd.DataFrame`: for every codec arm, the most accurate `uniform_frames` arm on the same model whose mean billed input tokens is within the tolerance; columns `codec_arm`, `baseline_arm`, `questions`, `codec_accuracy`, `baseline_accuracy`, `difference`, `difference_low`, `difference_high`, `codec_only_correct`, `baseline_only_correct`, `mcnemar_p` (repeat 0 only)
  - `failure_gallery(results: pd.DataFrame, codec_arm: str, baseline_arm: str, limit: int = 20) -> pd.DataFrame` (questions the codec got wrong and the baseline got right, with a `codec preview` command)
  - `markdown_table(frame: pd.DataFrame, float_digits: int = 3) -> str`
  - `write_report(results_dir: str | Path, out_dir: str | Path | None = None, encode_stats_path: str | Path | None = None) -> list[Path]`: writes `report.md`, `arm_summary.csv`, `paired.csv`, `failures.md`, `accuracy_vs_tokens.png`, `accuracy_by_duration.png` (default out dir `<results_dir>/report`)
  - CLI: `codec report <results_dir> [--out DIR] [--encode-stats PATH]`

The x axis is mean billed input tokens from the API's `usage`, not estimates. Reference lines mark the blind-letter and question-only accuracies. Per-domain cells are left out of the figures (descriptive only, per the spec amendment); `arm_summary.csv` keeps everything needed to cut them later.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_report.py`:

```python
import json

import numpy as np
import pandas as pd

from codec.cli import main
from codec.report import (
    arm_summary,
    blind_letter_accuracy,
    load_results,
    markdown_table,
    paired_comparisons,
    write_report,
)

HAIKU = "claude-haiku-5-5"
ARMS = [
    ("question_only", "question_only", "question_only", 0, 300, 0.35),
    ("codec_2k", "codec", "codec", 2000, 2300, 0.55),
    ("codec_8k", "codec", "codec", 8000, 8300, 0.65),
    ("uniform_8x512", "uniform_512", "uniform_frames", 0, 2500, 0.50),
    ("uniform_32x512", "uniform_512", "uniform_frames", 0, 7800, 0.60),
]


def write_synthetic_results(directory):
    rng = np.random.default_rng(5)
    rows = []
    for video in range(10):
        for number in range(1, 4):
            answer = "ABCD"[(video + number) % 4] if video % 3 else "B"
            for arm, family, kind, budget, tokens, rate in ARMS:
                correct = bool(rng.random() < rate)
                rows.append({
                    "question_id": f"{video:03d}-{number}", "custom_id": f"{video:03d}-{number}-r0",
                    "repeat": 0, "video_id": f"{video:03d}", "videoID": f"yt{video:03d}",
                    "duration": ["short", "medium", "long"][video % 3], "domain": "Knowledge",
                    "task_type": "Counting", "answer": answer, "arm": arm, "family": family,
                    "kind": kind, "provider": "claude", "model": HAIKU, "budget_tokens": budget,
                    "rules": "default", "letter": answer if correct else "A" if answer != "A" else "B",
                    "correct": correct, "input_tokens": tokens + int(rng.integers(-50, 50)),
                    "output_tokens": 8, "est_input_tokens": tokens, "usd": tokens * 5e-8,
                    "latency_s": None,
                })
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "results.jsonl").open("w", encoding="utf-8") as results_file:
        for row in rows:
            results_file.write(json.dumps(row) + "\n")
    return directory


def test_summary_and_blind_letter(tmp_path):
    results = load_results(write_synthetic_results(tmp_path / "run"))
    summary = arm_summary(results)
    assert set(summary.arm) == {arm[0] for arm in ARMS}
    assert (summary.questions == 30).all()
    assert ((summary.ci_low <= summary.accuracy) & (summary.accuracy <= summary.ci_high)).all()
    letter, blind = blind_letter_accuracy(results)
    assert letter in "ABCD" and 0.25 <= blind <= 1.0


def test_paired_comparisons_match_on_tokens(tmp_path):
    results = load_results(write_synthetic_results(tmp_path / "run"))
    paired = paired_comparisons(results, arm_summary(results))
    pairs = dict(zip(paired.codec_arm, paired.baseline_arm))
    assert pairs == {"codec_2k": "uniform_8x512", "codec_8k": "uniform_32x512"}
    assert (paired.questions == 30).all()
    assert paired.mcnemar_p.between(0, 1).all()


def test_markdown_table():
    table = markdown_table(pd.DataFrame({"arm": ["a"], "accuracy": [0.51234]}))
    assert table.splitlines() == ["| arm | accuracy |", "| --- | --- |", "| a | 0.512 |"]


def test_write_report_creates_every_output(tmp_path):
    results_dir = write_synthetic_results(tmp_path / "run")
    stats_path = tmp_path / "encode_stats.jsonl"
    stats_path.write_text(json.dumps({"video": "x", "duration_s": 120.0, "encode_seconds": 30.0,
                                      "failures": []}) + "\n", encoding="utf-8")
    written = write_report(results_dir, encode_stats_path=stats_path)
    names = sorted(path.name for path in written)
    assert names == sorted(["report.md", "arm_summary.csv", "paired.csv", "failures.md",
                            "accuracy_vs_tokens.png", "accuracy_by_duration.png"])
    report = (results_dir / "report" / "report.md").read_text(encoding="utf-8")
    assert "Blind letter" in report and "Paired comparisons" in report
    assert "15.0 s of encoding per minute of video" in report
    assert all(path.stat().st_size > 0 for path in written)


def test_cli_report(tmp_path, capsys):
    results_dir = write_synthetic_results(tmp_path / "run")
    assert main(["report", str(results_dir), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "report.md").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_report.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.report'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\report.py`:

```python
"""Turn results.jsonl into accuracy-vs-tokens curves, a controls table, paired comparisons
and a failure list for the write-up."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from codec.config import videomme_dir  # noqa: E402
from codec.stats import cluster_bootstrap_ci, mcnemar  # noqa: E402

DURATION_ORDER = ("short", "medium", "long")
MATCH_TOLERANCE = 0.33
FAILURE_LIMIT = 20
PAIRED_COLUMNS = [
    "codec_arm", "baseline_arm", "questions", "codec_accuracy", "baseline_accuracy",
    "difference", "difference_low", "difference_high", "codec_only_correct",
    "baseline_only_correct", "mcnemar_p",
]
SUMMARY_COLUMNS = [
    "arm", "family", "model", "budget_tokens", "questions", "requests", "accuracy", "ci_low",
    "ci_high", "mean_input_tokens", "mean_usd",
]


def load_results(results_dir: str | Path) -> pd.DataFrame:
    path = Path(results_dir) / "results.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no results at {path}")
    results = pd.read_json(path, lines=True,
                           dtype={"question_id": str, "video_id": str, "videoID": str})
    if results.empty:
        raise ValueError(f"{path} is empty")
    return results


def blind_letter_accuracy(results: pd.DataFrame) -> tuple[str, float]:
    questions = results.drop_duplicates("question_id")
    letter = str(questions.answer.value_counts().idxmax())
    return letter, float((questions.answer == letter).mean())


def arm_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm, group in results.groupby("arm", sort=True):
        first = group.iloc[0]
        point, low, high = cluster_bootstrap_ci(group, "correct", "video_id")
        rows.append({
            "arm": arm, "family": first.family, "kind": first.kind, "rules": first.rules,
            "model": first.model, "budget_tokens": int(first.budget_tokens),
            "questions": int(group.question_id.nunique()), "requests": len(group),
            "accuracy": point, "ci_low": low, "ci_high": high,
            "mean_input_tokens": float(group.input_tokens.mean()),
            "mean_usd": float(group.usd.mean()), "total_usd": float(group.usd.sum()),
        })
    return pd.DataFrame(rows).sort_values(["family", "mean_input_tokens"]).reset_index(drop=True)


def paired_comparisons(
    results: pd.DataFrame, summary: pd.DataFrame, tolerance: float = MATCH_TOLERANCE
) -> pd.DataFrame:
    first_repeat = results[results["repeat"] == 0]
    rows = []
    for codec in summary[summary.kind == "codec"].itertuples():
        candidates = summary[(summary.kind == "uniform_frames") & (summary.model == codec.model)]
        low = codec.mean_input_tokens / (1 + tolerance)
        high = codec.mean_input_tokens * (1 + tolerance)
        matched = candidates[candidates.mean_input_tokens.between(low, high)]
        if matched.empty:
            continue
        baseline = matched.sort_values(["accuracy", "arm"], ascending=[False, True]).iloc[0]
        joined = first_repeat[first_repeat.arm == codec.arm][
            ["question_id", "video_id", "correct"]
        ].merge(
            first_repeat[first_repeat.arm == baseline.arm][["question_id", "correct"]],
            on="question_id", suffixes=("_codec", "_baseline"),
        )
        if joined.empty:
            continue
        codec_only, baseline_only, p_value = mcnemar(joined.correct_baseline, joined.correct_codec)
        differences = joined.assign(
            difference=joined.correct_codec.astype(float) - joined.correct_baseline.astype(float)
        )
        difference, difference_low, difference_high = cluster_bootstrap_ci(
            differences, "difference", "video_id"
        )
        rows.append({
            "codec_arm": codec.arm, "baseline_arm": baseline.arm, "questions": len(joined),
            "codec_accuracy": float(joined.correct_codec.mean()),
            "baseline_accuracy": float(joined.correct_baseline.mean()),
            "difference": difference, "difference_low": difference_low,
            "difference_high": difference_high, "codec_only_correct": codec_only,
            "baseline_only_correct": baseline_only, "mcnemar_p": p_value,
        })
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def failure_gallery(
    results: pd.DataFrame, codec_arm: str, baseline_arm: str, limit: int = FAILURE_LIMIT
) -> pd.DataFrame:
    first_repeat = results[results["repeat"] == 0]
    codec_rows = first_repeat[first_repeat.arm == codec_arm]
    budget = int(codec_rows.budget_tokens.iloc[0]) if len(codec_rows) else 0
    joined = codec_rows[
        ["question_id", "videoID", "duration", "task_type", "answer", "letter", "correct"]
    ].merge(
        first_repeat[first_repeat.arm == baseline_arm][["question_id", "letter", "correct"]],
        on="question_id", suffixes=("_codec", "_baseline"),
    )
    failures = joined[~joined.correct_codec & joined.correct_baseline].head(limit).copy()
    vcf_dir = videomme_dir() / "vcf"
    failures["preview_command"] = [
        f"codec preview {vcf_dir / f'{video}.vcf'} --budget {budget} "
        f"--out previews/{question_id}.preview.html"
        for video, question_id in zip(failures.videoID, failures.question_id)
    ]
    return failures.drop(columns=["correct_codec", "correct_baseline"]).reset_index(drop=True)


def markdown_table(frame: pd.DataFrame, float_digits: int = 3) -> str:
    def cell(value) -> str:
        if isinstance(value, float):
            return f"{value:.{float_digits}f}"
        return str(value)

    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |",
             "| " + " | ".join("---" for _ in frame.columns) + " |"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def plot_accuracy_vs_tokens(summary: pd.DataFrame, references: dict[str, float],
                            out_path: Path) -> Path:
    figure, axis = plt.subplots(figsize=(8, 5))
    for (family, model), group in summary.groupby(["family", "model"]):
        group = group.sort_values("mean_input_tokens")
        lower = (group.accuracy - group.ci_low).clip(lower=0)
        upper = (group.ci_high - group.accuracy).clip(lower=0)
        axis.errorbar(group.mean_input_tokens, group.accuracy, yerr=[lower, upper], marker="o",
                      capsize=3, label=f"{family} ({model})")
    for label, value in references.items():
        axis.axhline(value, linestyle="--", linewidth=1, color="gray")
        axis.annotate(label, (summary.mean_input_tokens.min(), value), fontsize=8,
                      xytext=(2, 2), textcoords="offset points")
    axis.set_xscale("log")
    axis.set_xlabel("mean billed input tokens per question")
    axis.set_ylabel("accuracy")
    axis.grid(alpha=0.3)
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    return out_path


def plot_accuracy_by_duration(results: pd.DataFrame, out_path: Path) -> Path:
    durations = [d for d in DURATION_ORDER if d in set(results.duration)]
    figure, axes = plt.subplots(1, len(durations), figsize=(5 * len(durations), 4),
                                sharey=True, squeeze=False)
    for axis, duration in zip(axes[0], durations):
        subset = results[results.duration == duration]
        per_arm = subset.groupby(["family", "model", "arm"]).agg(
            accuracy=("correct", "mean"), tokens=("input_tokens", "mean")
        ).reset_index()
        for (family, model), group in per_arm.groupby(["family", "model"]):
            group = group.sort_values("tokens")
            axis.plot(group.tokens, group.accuracy, marker="o", label=f"{family} ({model})")
        axis.set_title(duration)
        axis.set_xscale("log")
        axis.set_xlabel("mean billed input tokens")
        axis.grid(alpha=0.3)
    axes[0][0].set_ylabel("accuracy")
    axes[0][-1].legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    return out_path


def _encode_time_line(encode_stats_path: Path) -> str:
    lines = encode_stats_path.read_text(encoding="utf-8").splitlines()
    stats = pd.DataFrame([json.loads(line) for line in lines if line.strip()])
    per_minute = stats.encode_seconds / (stats.duration_s / 60.0)
    return (f"Median {per_minute.median():.1f} s of encoding per minute of video "
            f"over {len(stats)} videos.")


def write_report(
    results_dir: str | Path,
    out_dir: str | Path | None = None,
    encode_stats_path: str | Path | None = None,
) -> list[Path]:
    results_dir = Path(results_dir)
    out_dir = Path(out_dir) if out_dir else results_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(results_dir)
    summary = arm_summary(results)
    paired = paired_comparisons(results, summary)
    blind_letter, blind_accuracy = blind_letter_accuracy(results)
    references = {f"blind letter {blind_letter}": blind_accuracy}
    for row in summary[summary.kind == "question_only"].itertuples():
        references[f"question only ({row.model})"] = row.accuracy

    written = []
    summary_path = out_dir / "arm_summary.csv"
    summary.to_csv(summary_path, index=False)
    paired_path = out_dir / "paired.csv"
    paired.to_csv(paired_path, index=False)
    written += [summary_path, paired_path]
    written.append(plot_accuracy_vs_tokens(summary, references, out_dir / "accuracy_vs_tokens.png"))
    written.append(plot_accuracy_by_duration(results, out_dir / "accuracy_by_duration.png"))

    failure_sections = ["# Failure gallery", ""]
    for pair in paired.itertuples():
        gallery = failure_gallery(results, pair.codec_arm, pair.baseline_arm)
        failure_sections += [f"## {pair.codec_arm} wrong, {pair.baseline_arm} right", "",
                             markdown_table(gallery) if len(gallery) else "None.", ""]
    failures_path = out_dir / "failures.md"
    failures_path.write_text("\n".join(failure_sections), encoding="utf-8")
    written.append(failures_path)

    report_lines = [
        f"# Results: {results_dir.name}",
        "",
        f"{results.question_id.nunique()} questions, {len(results)} requests, "
        f"${results.usd.sum():.2f} recorded spend.",
        "",
        "## Arms and controls",
        "",
        markdown_table(summary[SUMMARY_COLUMNS]),
        "",
        f"Blind letter baseline (always answer {blind_letter}): {blind_accuracy:.3f}.",
        "",
        "## Paired comparisons at matched tokens",
        "",
        markdown_table(paired) if len(paired) else
        "No codec arm had a uniform-frames arm within 33% of its mean billed tokens.",
        "",
    ]
    if encode_stats_path is not None:
        report_lines += ["## Encode time", "", _encode_time_line(Path(encode_stats_path)), ""]
    report_lines += [
        "## Figures",
        "",
        "![Accuracy against billed tokens](accuracy_vs_tokens.png)",
        "",
        "![Accuracy by duration](accuracy_by_duration.png)",
        "",
    ]
    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    written.append(report_path)
    return written
```

Modify `E:\codec\src\codec\cli.py`: insert above `COMMAND_REGISTRARS`, and replace that line.

```python
def _run_report(arguments: argparse.Namespace) -> int:
    from codec.report import write_report

    written = write_report(arguments.results_dir, arguments.out, arguments.encode_stats)
    for path in written:
        print(f"wrote {path}")
    return 0


def register_report(subparsers) -> None:
    parser = subparsers.add_parser("report", help="build figures and tables from a run")
    parser.add_argument("results_dir")
    parser.add_argument("--out", help="output folder (default: <results_dir>/report)")
    parser.add_argument("--encode-stats", help="encode_stats.jsonl from `codec encode-dir`")
    parser.set_defaults(handler=_run_report)


COMMAND_REGISTRARS: list = [
    register_encode, register_encode_dir, register_preview, register_data, register_bench,
    register_report,
]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_report.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit**

```powershell
git add src/codec/report.py src/codec/cli.py tests/test_report.py
git commit -m "Add the report: curves, controls table, paired comparisons and failure list"
```

---
### Task 22: Pilot and calibration (live, manual)

**Files:**
- Create: `E:\codec\src\codec\calibration.py`, `E:\codec\scripts\pilot.py`, `E:\codec\experiments\pilot.json`, `E:\codec\docs\calibration.md` (written by the script)
- Modify: `E:\codec\src\codec\tokens.py` (constants, from the measurements)
- Test: `E:\codec\tests\test_calibration.py`, `E:\codec\tests\test_live_apis.py`

**Interfaces:**
- Consumes: `ClaudeClient`, `ClaudeBatchRunner`, `GeminiClient`, `claude_params`, `parse_letter`, `ModelReply` (Task 18); `ArmConfig`, `RequestFactory`, `RunPaths`, `load_config` (Task 19); `RenderItem`, `assemble_claude_request` (Task 13); `question_only_request`, `gemini_static_input`, `gemini_agentic_input` (Task 16); `markdown_table` (Task 21); `load_questions`, `load_slice` (Task 17); token functions (Task 3); `probe` (Task 4).
- Produces:
  - `codec.calibration.fit_chars_per_token(samples: Sequence[tuple[int, int]]) -> float` (characters per measured token)
  - `codec.calibration.relative_error(estimate: float, measured: float) -> float`
  - `codec.calibration.single_image_claude_request(size: tuple[int, int] | None, model: str = "claude-haiku-5-5") -> dict` (one labelled flat-color image, or the label alone when `size` is None, plus a fixed question)
  - `codec.calibration.append_calibration(path: Path, title: str, rows: Sequence[Mapping], notes: str = "") -> None` (appends a dated Markdown section)
  - `scripts/pilot.py claude-tokens [--count 5]`, `scripts/pilot.py gemini-usage --video PATH`
  - `experiments/pilot.json` (20 pilot questions, `max_usd` 2.0)

This task answers the open checks in costs-and-baselines.md: Claude's `count_tokens` against the 28 px formula and the text estimate; Gemini tokens per frame (70 vs 66 vs 258), per second of audio (25 vs 32), per image level, and whether `resolution` on a video item is honored; agentic tokens per question; the batch path end to end. Total live spend is under $2.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_calibration.py`:

```python
import pytest

from codec.calibration import (
    append_calibration,
    fit_chars_per_token,
    relative_error,
    single_image_claude_request,
)


def test_fit_chars_per_token():
    assert fit_chars_per_token([(350, 100), (700, 200)]) == 3.5
    with pytest.raises(ValueError):
        fit_chars_per_token([])


def test_relative_error():
    assert relative_error(110, 100) == pytest.approx(0.10)


def test_single_image_request_shape():
    with_image = single_image_claude_request((512, 288))
    content = with_image["messages"][0]["content"]
    assert [block["type"] for block in content] == ["text", "image", "text"]
    without_image = single_image_claude_request(None)
    assert [block["type"] for block in without_image["messages"][0]["content"]] == ["text", "text"]
    assert with_image["thinking"] == {"type": "disabled"}


def test_append_calibration_writes_a_dated_table(tmp_path):
    path = tmp_path / "calibration.md"
    append_calibration(path, "Claude images", [{"size": "512x288", "estimate": 209,
                                                "measured": 211}], notes="Haiku 5.5.")
    append_calibration(path, "Second", [{"a": 1}])
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Calibration")
    assert "## Claude images (" in text and "| size | estimate | measured |" in text
    assert "## Second (" in text
```

Create `E:\codec\tests\test_live_apis.py`:

```python
"""Live checks against the paid APIs (a few cents). Run with: uv run pytest -m live -v"""

import pytest

from codec.baselines import question_only_request
from codec.calibration import single_image_claude_request
from codec.models import ClaudeBatchRunner, ClaudeClient, GeminiClient, claude_params, parse_letter
from codec.render.common import question_prompt

HAIKU = "claude-haiku-5-5"
QUESTION = "What is 2 + 2?"
OPTIONS = ["A. 3", "B. 4", "C. 5", "D. 22"]

pytestmark = pytest.mark.live


def test_claude_image_tokens_match_the_formula():
    client = ClaudeClient()
    base = client.count_tokens(single_image_claude_request(None))
    with_image = client.count_tokens(single_image_claude_request((1000, 1000)))
    assert abs((with_image - base) - 1296) / 1296 < 0.05


def test_haiku_answers_with_one_letter():
    reply = ClaudeClient().answer(claude_params(question_only_request(QUESTION, OPTIONS), HAIKU))
    assert parse_letter(reply.text) == "B"
    assert reply.output_tokens < 64


def test_claude_batch_round_trip():
    runner = ClaudeBatchRunner(poll_seconds=30.0)
    params = claude_params(question_only_request(QUESTION, OPTIONS), HAIKU)
    batch_id = runner.submit([("live-check-r0", params)])
    runner.wait(batch_id)
    outcome = runner.results(batch_id)["live-check-r0"]
    assert parse_letter(outcome.text) == "B"


def test_gemini_text_interaction_reports_usage():
    reply = GeminiClient().answer({
        "model": "gemini-3.1-flash-lite",
        "input": [{"type": "text", "text": question_prompt(QUESTION, OPTIONS)}],
        "generation_config": {"thinking_level": "minimal"},
    })
    assert parse_letter(reply.text) == "B"
    assert reply.input_tokens > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_calibration.py -v`
Expected: `ModuleNotFoundError: No module named 'codec.calibration'`.

- [ ] **Step 3: Write minimal implementation**

Create `E:\codec\src\codec\calibration.py`:

```python
"""Helpers for the pilot: fit token estimates to what the APIs report."""

from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd
from PIL import Image

from codec.models import claude_params
from codec.render.claude import RenderItem, assemble_claude_request
from codec.report import markdown_table

CALIBRATION_QUESTION = "Which option is a color?"
CALIBRATION_OPTIONS = ["A. blue", "B. seven", "C. north", "D. loud"]


def fit_chars_per_token(samples: Sequence[tuple[int, int]]) -> float:
    total_characters = sum(characters for characters, _ in samples)
    total_tokens = sum(tokens for _, tokens in samples)
    if not samples or total_tokens <= 0:
        raise ValueError("need at least one sample with measured tokens")
    return total_characters / total_tokens


def relative_error(estimate: float, measured: float) -> float:
    return (estimate - measured) / measured


def single_image_claude_request(
    size: tuple[int, int] | None, model: str = "claude-haiku-5-5"
) -> dict:
    image = Image.new("RGB", size, (90, 120, 150)) if size is not None else None
    rendered = assemble_claude_request(
        [RenderItem(0.0, "[00:00] frame", image)], CALIBRATION_QUESTION, CALIBRATION_OPTIONS
    )
    return claude_params(rendered, model)


def append_calibration(
    path: Path, title: str, rows: Sequence[Mapping], notes: str = ""
) -> None:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "# Calibration\n\nMeasured by scripts/pilot.py against the live APIs.\n",
            encoding="utf-8",
        )
    stamp = datetime.date.today().isoformat()
    section = [f"\n## {title} ({stamp})\n"]
    if notes:
        section.append(notes + "\n")
    section.append(markdown_table(pd.DataFrame(list(rows))) + "\n")
    with path.open("a", encoding="utf-8") as calibration_file:
        calibration_file.write("\n".join(section))
```

Create `E:\codec\scripts\pilot.py`:

```python
"""Live calibration for the pilot. Costs a few cents per command.

Run from E:\\codec:
    uv run python scripts/pilot.py claude-tokens --count 5
    uv run python scripts/pilot.py gemini-usage --video E:\\codec-data\\videomme\\videos\\<id>.mp4
Results are appended to docs/calibration.md.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image

from codec.baselines import gemini_agentic_input, gemini_static_input
from codec.bench import ArmConfig, RequestFactory, RunPaths
from codec.calibration import (
    append_calibration,
    fit_chars_per_token,
    relative_error,
    single_image_claude_request,
)
from codec.config import REPO_ROOT, videomme_dir
from codec.data.videomme import load_questions, load_slice
from codec.imaging import jpeg_base64
from codec.models import ClaudeClient, GeminiClient
from codec.render.common import SYSTEM_PROMPT, question_prompt
from codec.tokens import (
    CHARS_PER_TOKEN,
    GEMINI_IMAGE_TOKENS,
    claude_image_tokens,
    gemini_image_tokens,
    gemini_video_tokens,
)
from codec.video import probe

CALIBRATION_PATH = REPO_ROOT / "docs" / "calibration.md"
HAIKU = "claude-haiku-5-5"
FLASH_LITE = "gemini-3.1-flash-lite"
AGENTIC_MODEL = "gemini-3.5-flash-lite"
IMAGE_SIZES = [(512, 288), (768, 432), (1280, 720), (1000, 1000)]
QUESTION = "What happens in this video?"
OPTIONS = ["A. a person speaks", "B. a car drives", "C. text appears", "D. nothing"]
GENERATION_CONFIG = {"thinking_level": "minimal"}


def claude_tokens(arguments: argparse.Namespace) -> None:
    client = ClaudeClient()
    questions = load_slice("pilot", load_questions()).head(arguments.count)
    factory = RequestFactory(RunPaths(videomme_dir() / "vcf", videomme_dir() / "videos"))
    arms = [
        ArmConfig.from_dict({"name": "transcript_only", "kind": "transcript_only",
                             "provider": "claude", "model": HAIKU, "family": "transcript"}),
        ArmConfig.from_dict({"name": "codec_8k", "kind": "codec", "provider": "claude",
                             "model": HAIKU, "family": "codec", "budget_tokens": 8000}),
        ArmConfig.from_dict({"name": "uniform_32x512", "kind": "uniform_frames",
                             "provider": "claude", "model": HAIKU, "family": "uniform",
                             "n_frames": 32, "max_side": 512}),
    ]
    rows, text_samples = [], []
    for row in questions.to_dict("records"):
        for arm in arms:
            request = factory.build(arm, row)
            estimate = factory.estimate_tokens(arm, row)
            measured = client.count_tokens(request)
            rows.append({"item": row["question_id"], "arm": arm.name, "estimate": estimate,
                         "measured": measured,
                         "error": f"{relative_error(estimate, measured):+.1%}"})
            if arm.kind == "transcript_only":
                characters = len(request["system"]) + sum(
                    len(block["text"]) for block in request["messages"][0]["content"]
                )
                text_samples.append((characters, measured))
    base = client.count_tokens(single_image_claude_request(None))
    for width, height in IMAGE_SIZES:
        measured = client.count_tokens(single_image_claude_request((width, height))) - base
        estimate = claude_image_tokens(width, height)
        rows.append({"item": f"image {width}x{height}", "arm": "-", "estimate": estimate,
                     "measured": measured,
                     "error": f"{relative_error(estimate, measured):+.1%}"})
    ratio = fit_chars_per_token(text_samples)
    notes = (f"Model {HAIKU}. Fitted characters per token on transcript-only requests: "
             f"{ratio:.2f} (tokens.CHARS_PER_TOKEN is {CHARS_PER_TOKEN}).")
    append_calibration(CALIBRATION_PATH, "Claude count_tokens against estimates", rows, notes)
    print(notes)
    for item in rows:
        print(item)


def gemini_usage(arguments: argparse.Namespace) -> None:
    client = GeminiClient()
    video = Path(arguments.video)
    duration = probe(video).duration_s
    uri, mime_type = client.upload_video(video)
    text_only_input = [{"type": "text", "text": SYSTEM_PROMPT},
                       {"type": "text", "text": question_prompt(QUESTION, OPTIONS)}]
    text_tokens = client.answer({"model": FLASH_LITE, "input": text_only_input,
                                 "generation_config": GENERATION_CONFIG}).input_tokens
    cases = [
        ("static default", FLASH_LITE,
         gemini_static_input(uri, mime_type, QUESTION, OPTIONS), False,
         gemini_video_tokens(duration)),
        ("static low", FLASH_LITE,
         gemini_static_input(uri, mime_type, QUESTION, OPTIONS, resolution="low"), False,
         gemini_video_tokens(duration, resolution="low")),
        ("static high", FLASH_LITE,
         gemini_static_input(uri, mime_type, QUESTION, OPTIONS, resolution="high"), False,
         gemini_video_tokens(duration, resolution="high")),
        ("static default with audio", FLASH_LITE,
         gemini_static_input(uri, mime_type, QUESTION, OPTIONS,
                             content_layers=("frames", "audio")), False,
         gemini_video_tokens(duration, include_audio=True)),
        ("agentic", AGENTIC_MODEL, gemini_agentic_input(uri, mime_type, QUESTION, OPTIONS),
         True, None),
    ]
    rows = []
    for name, model, items, background, estimate in cases:
        request = {"model": model, "input": items, "generation_config": GENERATION_CONFIG}
        if background:
            request["background"] = True
        reply = client.answer(request)
        media_tokens = reply.input_tokens - text_tokens
        rows.append({
            "case": name, "model": model, "estimate": estimate if estimate is not None else "-",
            "measured_media_tokens": media_tokens,
            "tokens_per_second": f"{media_tokens / duration:.1f}",
            "output_tokens_incl_thought_and_tools": reply.output_tokens,
            "frames_at_1fps": math.ceil(duration),
        })
    image = Image.new("RGB", (768, 432), (90, 120, 150))
    for level in GEMINI_IMAGE_TOKENS:
        items = [{"type": "image", "data": jpeg_base64(image), "mime_type": "image/jpeg",
                  "resolution": level}, *text_only_input]
        reply = client.answer({"model": FLASH_LITE, "input": items,
                               "generation_config": GENERATION_CONFIG})
        rows.append({"case": f"image {level}", "model": FLASH_LITE,
                     "estimate": gemini_image_tokens(level),
                     "measured_media_tokens": reply.input_tokens - text_tokens,
                     "tokens_per_second": "-", "output_tokens_incl_thought_and_tools":
                     reply.output_tokens, "frames_at_1fps": "-"})
    notes = (f"Video {video.name}, {duration:.1f} s. Text-only request: {text_tokens} input "
             "tokens, subtracted from every row. Per-frame tokens = measured_media_tokens / "
             "frames_at_1fps for the frames-only static rows.")
    append_calibration(CALIBRATION_PATH, "Gemini usage against estimates", rows, notes)
    print(notes)
    for item in rows:
        print(item)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    claude_parser = commands.add_parser("claude-tokens")
    claude_parser.add_argument("--count", type=int, default=5)
    claude_parser.set_defaults(handler=claude_tokens)
    gemini_parser = commands.add_parser("gemini-usage")
    gemini_parser.add_argument("--video", required=True)
    gemini_parser.set_defaults(handler=gemini_usage)
    arguments = parser.parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
```

Create `E:\codec\experiments\pilot.json` (expected cost about $1.40: Gemini static arms about $0.37 each on this mix of durations, agentic priced at a cautious $0.03 per question, Claude arms a few cents):

```json
{
  "name": "pilot",
  "slice": "pilot",
  "max_usd": 2.0,
  "arms": [
    {"name": "question_only", "kind": "question_only", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "question_only"},
    {"name": "uniform_32x512", "kind": "uniform_frames", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "uniform_512", "n_frames": 32, "max_side": 512},
    {"name": "codec_8k", "kind": "codec", "provider": "claude", "model": "claude-haiku-5-5",
     "family": "codec", "budget_tokens": 8000},
    {"name": "codec_8k_batch", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "codec_batch_check", "budget_tokens": 8000,
     "batch": true},
    {"name": "transcript_only", "kind": "transcript_only", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "transcript_only"},
    {"name": "gemini_static_default", "kind": "gemini_static", "provider": "gemini",
     "model": "gemini-3.1-flash-lite", "family": "gemini_static_default"},
    {"name": "gemini_static_low", "kind": "gemini_static", "provider": "gemini",
     "model": "gemini-3.1-flash-lite", "family": "gemini_static_low", "resolution": "low"},
    {"name": "gemini_codec_8k", "kind": "codec", "provider": "gemini",
     "model": "gemini-3.1-flash-lite", "family": "gemini_codec", "budget_tokens": 8000,
     "resolution": "low"},
    {"name": "gemini_agentic", "kind": "gemini_agentic", "provider": "gemini",
     "model": "gemini-3.5-flash-lite", "family": "gemini_agentic",
     "est_usd_per_question": 0.03,
     "notes": "Cautious placeholder; replace with the pilot's measured mean."}
  ]
}
```

- [ ] **Step 4: Run test to verify it passes, then run the pilot**

Run: `uv run pytest tests/test_calibration.py -v`
Expected: 4 passed.

Then the live part, in order (needs `ANTHROPIC_API_KEY` and `GEMINI_API_KEY`, the spend limits from the Global Constraints, and the pilot videos fetched and encoded: `uv run codec data fetch --slice pilot` then `uv run codec encode-dir E:\codec-data\videomme\videos E:\codec-data\videomme\vcf`):

1. `uv run pytest -m live -v`
   Expected: all live tests pass (the batch test can take minutes to an hour). A failure here means an API shape in Task 18 is wrong; fix it before spending more.
2. `uv run python scripts/pilot.py claude-tokens --count 5`
   Expected: 15 request rows plus 4 image rows printed, appended to `docs/calibration.md`, and a line like `Fitted characters per token on transcript-only requests: 3.9 (tokens.CHARS_PER_TOKEN is 3.5)`. Image rows should be within a few percent of 209, 448, 1196 and 1296.
3. `uv run python scripts/pilot.py gemini-usage --video E:\codec-data\videomme\videos\<one short pilot videoID>.mp4`
   Expected: rows for static default, low, high, with audio, agentic and the four image levels, each with `measured_media_tokens`. Divide the frames-only rows by `frames_at_1fps` to get tokens per frame; compare "static default with audio" minus "static default" over the duration to get audio tokens per second. If "static low" and "static high" measure the same, the `resolution` key on a video item is ignored: record that and drop `gemini_static_low` from `headline.json`, since it would duplicate the default arm.
4. `uv run codec bench run experiments/pilot.json --dry-run`, then `uv run codec bench run experiments/pilot.json`
   Expected: dry run prints per-arm estimates under $2.00 in total; the real run completes 180 requests with 0 errors, results in `E:\codec-data\runs\pilot\results.jsonl`.
5. `uv run codec report E:\codec-data\runs\pilot`
   Expected: `report.md` and both figures. Check in `arm_summary.csv` that `mean_input_tokens` for each Claude arm is within 10% of its `est_input_tokens` mean, and read the agentic arm's `mean_usd`.

- [ ] **Step 5: Update the constants from the measurements and commit**

Edit `E:\codec\src\codec\tokens.py` with the measured values (keep the module docstring's reference to `docs/calibration.md`):
- `CHARS_PER_TOKEN` = the fitted ratio from step 2, rounded to one decimal.
- `GEMINI_VIDEO_TOKENS_PER_FRAME` = the measured tokens per frame for `low`, `medium` (the default rows) and `high`.
- `GEMINI_AUDIO_TOKENS_PER_S` = the measured audio rate.
- `GEMINI_IMAGE_TOKENS` = the measured image rows.

Append one line to `docs/calibration.md` with the pilot's `gemini_agentic` measured `mean_usd`. Task 23 (or runbook step 2, if Task 23 is already done) sets `gemini_agentic.est_usd_per_question` in `experiments/headline.json` to 1.25 times that value.

Run: `uv run pytest -v`
Expected: every non-live test passes with the new constants (tests read the constants, so only a wrong edit fails).

```powershell
git add src/codec/calibration.py scripts/pilot.py experiments/pilot.json docs/calibration.md src/codec/tokens.py tests/test_calibration.py tests/test_live_apis.py
git commit -m "Add pilot calibration and update token constants from measured usage"
```

---

### Task 23: Experiment configs and run book

**Files:**
- Create: `E:\codec\experiments\headline.json`, `E:\codec\experiments\scale_haiku.json`, `E:\codec\docs\runbook.md`
- Test: `E:\codec\tests\test_experiments.py`

**Interfaces:**
- Consumes: `load_config`, `PRICES` (Task 19).
- Produces: the two experiment configs and the run order. Planned spend (estimated with the research cost model, 30 output tokens per answer, Claude on Message Batches, Gemini standard calls):

| Config | Questions | Expected cost | `max_usd` |
|---|---|---|---|
| `pilot.json` (Task 22) | 20 | about $1.40 | 2.00 |
| `headline.json` | 300 | about $24.40: Haiku arms $3.10, Sonnet spot check $4.80, Gemini static default $5.40, static low $5.40, Gemini codec $0.65, Gemini agentic $5.00 (pilot sets it) | 25.00 |
| `scale_haiku.json` | 1,350 | about $6.80 | 8.00 |
| Total | | about $32.60 | 35.00 (30% margin on $50) |

The headline config holds the spec's mandatory baselines and controls on the same 300 questions: question-only, uniform frames swept by count and resolution, uniform frames plus the shared transcript, transcript only, codec at three budgets, codec text-only, codec visual-only at three budgets, Gemini static default and low, Gemini codec, Gemini agentic, and the Sonnet spot check. Repeats (3 runs) on the three 8K-scale arms give run-to-run variance. The scale config carries the track ladder, ranking on and off, and the thinking arms on 1,350 questions, where per-arm cost is a few dimes.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_experiments.py`:

```python
from pathlib import Path

import pytest

from codec.bench import load_config
from codec.config import REPO_ROOT

EXPERIMENTS = REPO_ROOT / "experiments"
PLANNED_TOTAL_USD = 35.0


def experiment_paths() -> list[Path]:
    return sorted(EXPERIMENTS.glob("*.json"))


def test_expected_configs_exist():
    assert {path.stem for path in experiment_paths()} >= {"pilot", "headline", "scale_haiku"}


@pytest.mark.parametrize("path", experiment_paths(), ids=lambda path: path.stem)
def test_config_loads_and_claude_grid_arms_use_batches(path):
    config = load_config(path)
    for arm in config.arms:
        if config.name != "pilot" and arm.provider == "claude":
            assert arm.batch, f"{arm.name} should use Message Batches"


def test_caps_fit_the_planned_budget():
    caps = [load_config(path).max_usd for path in experiment_paths()
            if path.stem in {"pilot", "headline", "scale_haiku"}]
    assert sum(caps) <= PLANNED_TOTAL_USD


def test_headline_has_every_mandatory_control():
    kinds_and_rules = {(arm.kind, arm.rules, arm.provider)
                       for arm in load_config(EXPERIMENTS / "headline.json").arms}
    for required in [
        ("question_only", "default", "claude"),
        ("uniform_frames", "default", "claude"),
        ("uniform_frames_transcript", "default", "claude"),
        ("transcript_only", "default", "claude"),
        ("codec", "default", "claude"),
        ("codec", "text_only", "claude"),
        ("codec", "visual_only", "claude"),
        ("gemini_static", "default", "gemini"),
        ("gemini_agentic", "default", "gemini"),
        ("codec", "default", "gemini"),
    ]:
        assert required in kinds_and_rules, required
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_experiments.py -v`
Expected: FAIL in `test_expected_configs_exist` (only `pilot.json` exists) and `FileNotFoundError` for `headline.json`.

- [ ] **Step 3: Write the configs and the run book**

Create `E:\codec\experiments\headline.json`. If the pilot has already run, replace the `gemini_agentic` placeholder `est_usd_per_question` with 1.25 times the measured mean recorded in `docs/calibration.md`; otherwise keep the placeholder and update it in runbook step 2.

```json
{
  "name": "headline",
  "slice": "headline",
  "max_usd": 25.0,
  "arms": [
    {"name": "question_only", "kind": "question_only", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "question_only", "batch": true},
    {"name": "uniform_8x512", "kind": "uniform_frames", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "uniform_512", "n_frames": 8, "max_side": 512,
     "batch": true},
    {"name": "uniform_32x512", "kind": "uniform_frames", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "uniform_512", "n_frames": 32, "max_side": 512,
     "batch": true, "repeats": 3},
    {"name": "uniform_16x768", "kind": "uniform_frames", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "uniform_768", "n_frames": 16, "max_side": 768,
     "batch": true},
    {"name": "uniform_64x768", "kind": "uniform_frames", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "uniform_768", "n_frames": 64, "max_side": 768,
     "batch": true},
    {"name": "uniform_32x512_transcript", "kind": "uniform_frames_transcript",
     "provider": "claude", "model": "claude-haiku-5-5", "family": "uniform_512_transcript",
     "n_frames": 32, "max_side": 512, "batch": true},
    {"name": "transcript_only", "kind": "transcript_only", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "transcript_only", "batch": true},
    {"name": "codec_2k", "kind": "codec", "provider": "claude", "model": "claude-haiku-5-5",
     "family": "codec", "budget_tokens": 2000, "batch": true},
    {"name": "codec_8k", "kind": "codec", "provider": "claude", "model": "claude-haiku-5-5",
     "family": "codec", "budget_tokens": 8000, "batch": true, "repeats": 3},
    {"name": "codec_32k", "kind": "codec", "provider": "claude", "model": "claude-haiku-5-5",
     "family": "codec", "budget_tokens": 32000, "batch": true},
    {"name": "codec_text_only_8k", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "codec_text_only", "budget_tokens": 8000,
     "rules": "text_only", "batch": true},
    {"name": "codec_visual_2k", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "codec_visual_only", "budget_tokens": 2000,
     "rules": "visual_only", "batch": true},
    {"name": "codec_visual_8k", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "codec_visual_only", "budget_tokens": 8000,
     "rules": "visual_only", "batch": true, "repeats": 3},
    {"name": "codec_visual_32k", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "codec_visual_only", "budget_tokens": 32000,
     "rules": "visual_only", "batch": true},
    {"name": "sonnet_uniform_32x512", "kind": "uniform_frames", "provider": "claude",
     "model": "claude-sonnet-5-5", "family": "uniform_512", "n_frames": 32, "max_side": 512,
     "batch": true},
    {"name": "sonnet_codec_8k", "kind": "codec", "provider": "claude",
     "model": "claude-sonnet-5-5", "family": "codec", "budget_tokens": 8000, "batch": true},
    {"name": "gemini_static_default", "kind": "gemini_static", "provider": "gemini",
     "model": "gemini-3.1-flash-lite", "family": "gemini_static_default",
     "notes": "1 fps default, frames only; about 72K tokens per question on this mix."},
    {"name": "gemini_static_low", "kind": "gemini_static", "provider": "gemini",
     "model": "gemini-3.1-flash-lite", "family": "gemini_static_low", "resolution": "low",
     "notes": "Drop if the pilot shows resolution is ignored on video items."},
    {"name": "gemini_codec_8k", "kind": "codec", "provider": "gemini",
     "model": "gemini-3.1-flash-lite", "family": "gemini_codec", "budget_tokens": 8000,
     "resolution": "low"},
    {"name": "gemini_agentic", "kind": "gemini_agentic", "provider": "gemini",
     "model": "gemini-3.5-flash-lite", "family": "gemini_agentic",
     "est_usd_per_question": 0.0167,
     "notes": "Placeholder ($5 per 300); replace with 1.25x the pilot's measured mean_usd."}
  ]
}
```

Create `E:\codec\experiments\scale_haiku.json`:

```json
{
  "name": "scale_haiku",
  "slice": "scale",
  "max_usd": 8.0,
  "arms": [
    {"name": "question_only", "kind": "question_only", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "question_only", "batch": true},
    {"name": "uniform_8x512", "kind": "uniform_frames", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "uniform_512", "n_frames": 8, "max_side": 512,
     "batch": true},
    {"name": "uniform_32x512", "kind": "uniform_frames", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "uniform_512", "n_frames": 32, "max_side": 512,
     "batch": true},
    {"name": "uniform_32x512_transcript", "kind": "uniform_frames_transcript",
     "provider": "claude", "model": "claude-haiku-5-5", "family": "uniform_512_transcript",
     "n_frames": 32, "max_side": 512, "batch": true},
    {"name": "transcript_only", "kind": "transcript_only", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "transcript_only", "batch": true},
    {"name": "codec_2k", "kind": "codec", "provider": "claude", "model": "claude-haiku-5-5",
     "family": "codec", "budget_tokens": 2000, "batch": true},
    {"name": "codec_8k", "kind": "codec", "provider": "claude", "model": "claude-haiku-5-5",
     "family": "codec", "budget_tokens": 8000, "batch": true},
    {"name": "codec_visual_2k", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "codec_visual_only", "budget_tokens": 2000,
     "rules": "visual_only", "batch": true},
    {"name": "codec_visual_8k", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "codec_visual_only", "budget_tokens": 8000,
     "rules": "visual_only", "batch": true},
    {"name": "codec_text_only_8k", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "codec_text_only", "budget_tokens": 8000,
     "rules": "text_only", "batch": true},
    {"name": "ladder_keyframes_8k", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "ladder", "budget_tokens": 8000,
     "rules": "keyframes", "batch": true,
     "notes": "Track ladder: keyframes, then codec_visual_8k, then this plus text, then codec_8k."},
    {"name": "ladder_keyframes_patches_text_8k", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "ladder", "budget_tokens": 8000,
     "rules": "keyframes_patches_text", "batch": true},
    {"name": "codec_no_ranking_8k", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "codec_no_ranking", "budget_tokens": 8000,
     "rules": "no_ranking", "batch": true},
    {"name": "codec_8k_thinking", "kind": "codec", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "codec_thinking", "budget_tokens": 8000,
     "batch": true, "thinking": true, "est_output_tokens": 300},
    {"name": "uniform_32x512_thinking", "kind": "uniform_frames", "provider": "claude",
     "model": "claude-haiku-5-5", "family": "uniform_512_thinking", "n_frames": 32,
     "max_side": 512, "batch": true, "thinking": true, "est_output_tokens": 300}
  ]
}
```

Create `E:\codec\docs\runbook.md`:

```markdown
# Run book

The exact order for stage 1 runs. Every command runs from `E:\codec` in PowerShell.
Nothing under `E:\codec-data` is ever committed.

## 0. Once per machine

    $env:CODEC_DATA = "E:\codec-data"
    $env:HF_HOME = "E:\hf-cache"
    # API keys: ANTHROPIC_API_KEY and GEMINI_API_KEY in the user environment.
    uv sync
    uv run pytest

Set a Claude Console workspace spend limit of $30 and a Gemini project budget alert
at $20 before the first live command. Close Steam and the NVIDIA overlay before
encoding (Whisper needs the GPU memory).

Check Whisper runs on CUDA: `uv run pytest tests/test_speech.py -m slow -v` must not
log "falling back to CPU int8". If it does, install the CUDA 12 cuBLAS route from
docs/research/tooling.md section 3 first; CPU transcription of the scale slice would
take days.

## 1. Headline slice: fetch and encode (about 11.5 GB)

    uv run codec data fetch --slice headline
    uv run codec encode-dir E:\codec-data\videomme\videos E:\codec-data\videomme\vcf

Check `E:\codec-data\videomme\vcf\encode_stats.jsonl`: any video with failures needs a
look before running models. Spot-check two previews (local only, never committed):

    uv run codec preview E:\codec-data\videomme\vcf\<videoID>.vcf --budget 8000 --out E:\codec-data\previews\<videoID>.preview.html

## 2. Pilot (under $2)

Follow Task 22 Step 4 in docs/plan.md: live tests, `scripts/pilot.py claude-tokens`,
`scripts/pilot.py gemini-usage`, then:

    uv run codec bench run experiments/pilot.json --dry-run
    uv run codec bench run experiments/pilot.json
    uv run codec report E:\codec-data\runs\pilot

Update `src/codec/tokens.py` and `gemini_agentic.est_usd_per_question` in
`experiments/headline.json` from `docs/calibration.md`, and commit.

## 3. Headline run (cap $25)

    uv run codec bench run experiments/headline.json --dry-run

Read the per-arm estimates. If the total is above $25, cut `gemini_static_low` first
(if the pilot showed it equals the default), then the Sonnet arms to fewer questions
with `"max_questions": 150`. Then:

    uv run codec bench run experiments/headline.json

Interrupted runs resume with the same command; submitted batches are collected, not
re-sent. Errors are listed in `errors.jsonl` and retried on the next run.

## 4. Scale slice: fetch and encode (about 40 GB more)

Check free space on E: first (`Get-PSDrive E`); the scale slice needs about 51 GB in
total including the headline videos.

    uv run codec data fetch --slice scale
    uv run codec encode-dir E:\codec-data\videomme\videos E:\codec-data\videomme\vcf

## 5. Scale run (cap $8)

    uv run codec bench run experiments/scale_haiku.json --dry-run
    uv run codec bench run experiments/scale_haiku.json

## 6. Report

    uv run codec report E:\codec-data\runs\headline --encode-stats E:\codec-data\videomme\vcf\encode_stats.jsonl
    uv run codec report E:\codec-data\runs\scale_haiku

`failures.md` lists questions the codec got wrong and the matched uniform baseline got
right, with the `codec preview` command for each; pick 10 to 20 for the write-up's
failure analysis. Only aggregate tables and figures are published; benchmark frames
in figures or previews stay local.
```

- [ ] **Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_experiments.py -v`
Expected: 6 passed (one parametrized case per config file; 7 once Task 24 adds `local_smoke.json`).
Run: `uv run pytest -v`
Expected: the whole non-live, non-slow suite passes.

- [ ] **Step 5: Commit**

```powershell
git add experiments docs/runbook.md tests/test_experiments.py
git commit -m "Add headline and scale experiment configs and the run book"
```

---

### Task 24 (optional): Local VLM tier

Optional per the spec amendment: free iteration while tuning ranking rules and renders, not the reported grid. Skip it if the Haiku scale run covers the ablations.

**Files:**
- Create: `E:\codec\experiments\local_smoke.json`
- Test: `E:\codec\tests\test_local_live.py`

**Interfaces:**
- Consumes: `LocalClient`, `claude_to_openai_messages` (Task 18); `local_params` path in `RequestFactory.build` (Task 19).
- Produces: a 5-question smoke config on the local server (the spec's "smoke bench of 5 questions on the local model") and a live test that skips when no server is listening.

- [ ] **Step 1: Write the failing test**

Create `E:\codec\tests\test_local_live.py`:

```python
import socket

import pytest

from codec.baselines import question_only_request
from codec.models import LocalClient, local_params, parse_letter

pytestmark = pytest.mark.live


def server_is_listening(host: str = "127.0.0.1", port: int = 8080) -> bool:
    with socket.socket() as probe_socket:
        probe_socket.settimeout(0.5)
        return probe_socket.connect_ex((host, port)) == 0


def test_local_server_answers_with_a_letter():
    if not server_is_listening():
        pytest.skip("llama-server is not running on 127.0.0.1:8080")
    request = local_params(question_only_request("What is 2 + 2?",
                                                 ["A. 3", "B. 4", "C. 5", "D. 22"]))
    assert parse_letter(LocalClient().answer(request).text) == "B"
```

Create `E:\codec\experiments\local_smoke.json`:

```json
{
  "name": "local_smoke",
  "slice": "pilot",
  "max_usd": 0.01,
  "arms": [
    {"name": "local_uniform_16x448", "kind": "uniform_frames", "provider": "local",
     "model": "local", "family": "local_uniform", "n_frames": 16, "max_side": 448,
     "max_questions": 5},
    {"name": "local_codec_4k", "kind": "codec", "provider": "local", "model": "local",
     "family": "local_codec", "budget_tokens": 4000, "max_questions": 5}
  ]
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_local_live.py -m live -v`
Expected: SKIPPED ("llama-server is not running") until the server below is up. This step verifies the skip path; the pass path follows in Step 4.

- [ ] **Step 3: Set up the server (manual)**

1. Download `llama-<tag>-bin-win-cuda-12.4-x64.zip` and `cudart-llama-bin-win-cuda-12.4-x64.zip` from https://github.com/ggml-org/llama.cpp/releases into `E:\tools\llama.cpp` (use the CUDA 12.4 build; the driver supports CUDA up to 13.3).
2. Confirm the binary and flag names: `E:\tools\llama.cpp\llama-server.exe --help`.
3. Start it (first run downloads about 5.1 GB: `Qwen3VL-4B-Instruct-Q8_0.gguf` plus `mmproj-Qwen3VL-4B-Instruct-F16.gguf`):

```powershell
$env:HF_HOME = "E:\hf-cache"
E:\tools\llama.cpp\llama-server.exe `
  -hf Qwen/Qwen3-VL-4B-Instruct-GGUF:Q8_0 `
  -ngl 99 -c 16384 -fa on -ctk q8_0 -ctv q8_0 `
  --image-max-tokens 256 `
  --host 127.0.0.1 --port 8080 -np 1
```

Do not run Whisper encodes while the server holds the GPU.

- [ ] **Step 4: Run the test and the smoke bench**

Run: `uv run pytest tests/test_local_live.py -m live -v`
Expected: 1 passed.
Run: `uv run codec bench run experiments/local_smoke.json`
Expected: 10 requests completed, 0 errors, `$0.00` recorded; results in `E:\codec-data\runs\local_smoke`. Note prompt tokens per second from the server log in `docs/calibration.md` to size any larger local run.

- [ ] **Step 5: Commit**

```powershell
git add experiments/local_smoke.json tests/test_local_live.py docs/calibration.md
git commit -m "Add the optional local VLM smoke bench"
```

---

## Verification of this plan

On 2026-12-01 the code in this plan was extracted into a scratch repo (Python 3.13, anthropic 2.16.0, av 19.0.2, scenedetect 0.7.3, opencv 5.1.0.95, pandas 3.1.2, Pillow 13.0.0) and run: the full fast suite passed (149 tests; live and slow tests deselected), `ruff check .` passed, and the live sampler test reproduced `headline_100videos.csv` exactly from the pinned Video-MME revision. Not run: the slow RapidOCR and faster-whisper tests and every paid-API live test; Tasks 8, 9 and 22 tell the executor what to check if those shapes differ.

## Deferred from the spec, with reasons

- **LVBench (secondary stress test) and its evidence-retention check.** The amendment schedules LVBench "later"; the bench, renderers and data layer are benchmark-agnostic, so it needs only a loader and a fetch base URL once Video-MME results exist. EgoSchema is replaced by LVBench per the research.
- **Smoke bench in CI.** There is no CI runner with a GPU. Task 24 provides the 5-question local smoke config to run by hand, and the FakeClient end-to-end test in Task 19 covers the pipeline in every test run.
- **Keyframes at several resolution tiers.** One stored size (1,280 px) serves every render tier by downscaling; a second stored tier would only save decode time.
- **Query-aware selector baseline (AKS or Q-Frame style) and Video-RAG-style retrieval.** Listed in prior-art.md as reviewer requests, not in the spec's mandatory set; they belong with the stage 3 question-aware model.
- **Gemini Message Batch path.** The Gemini Batch API uses the generateContent shape and does not document `processing` or agentic mode; Gemini arms run as standard calls and are priced that way.
- **Prompt caching across the 3 questions per video.** Not worth it at headline scale (costs-and-baselines.md section 3); one question per request keeps results comparable.
- **Latency for batch arms.** Batch requests have no per-request latency; latency is recorded for the synchronous arms (pilot, Gemini) only.
