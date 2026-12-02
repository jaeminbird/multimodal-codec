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
    if image_max_side <= 0:
        raise ValueError(f"image_max_side must be positive, got {image_max_side}")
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
    _upload_max_side(image_max_side)
    frame_size = analysis_frame_size(manifest)
    return select_within_budget(
        ordered_elements(manifest, rules),
        budget_tokens,
        lambda element: claude_element_cost(element, image_max_side, frame_size),
        max_images=CLAUDE_MAX_IMAGES_PER_REQUEST,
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
        image = None
        if element.is_image:
            loaded = load_image(element.id)
            if loaded.size != (element.width, element.height):
                raise ValueError(
                    f"element {element.id}: image is {loaded.size}, "
                    f"declared {(element.width, element.height)}"
                )
            image = resize_to_max_side(loaded, upload_max_side)
        items.append(
            RenderItem(element.display_time, element_label(element, frame_size), image, element.id)
        )
    return assemble_claude_request(items, question, options, jpeg_quality=jpeg_quality)
