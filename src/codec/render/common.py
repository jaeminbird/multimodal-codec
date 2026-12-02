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
    elements: Sequence[Element],
    budget_tokens: int,
    cost_of: Callable[[Element], int],
    max_images: int | None = None,
) -> list[Element]:
    if budget_tokens < 0:
        raise ValueError(f"budget must not be negative, got {budget_tokens}")
    remaining = budget_tokens
    selected = []
    image_count = 0
    for element in elements:
        if max_images is not None and element.is_image and image_count >= max_images:
            continue
        cost = cost_of(element)
        if cost <= remaining:
            selected.append(element)
            image_count += element.is_image
            remaining -= cost
    return sorted(selected, key=lambda element: (element.display_time, element.id))
