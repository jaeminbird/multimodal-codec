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
