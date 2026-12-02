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
