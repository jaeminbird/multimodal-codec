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

GEMINI_MAX_IMAGES_PER_REQUEST = 3600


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
        max_images=GEMINI_MAX_IMAGES_PER_REQUEST,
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
