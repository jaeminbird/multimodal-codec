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
    CLAUDE_MAX_IMAGES_PER_REQUEST,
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


def _check_limits(max_side: int, n_frames: int) -> None:
    if max_side <= 0:
        raise ValueError(f"max_side must be positive, got {max_side}")
    if n_frames > CLAUDE_MAX_IMAGES_PER_REQUEST:
        raise ValueError(
            f"{n_frames} frames exceed Claude's {CLAUDE_MAX_IMAGES_PER_REQUEST} images per request"
        )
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
    _check_limits(max_side, n_frames)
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
    _check_limits(max_side, n_frames)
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
