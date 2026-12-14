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
