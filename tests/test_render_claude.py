import base64
import io

import pytest
from PIL import Image

from codec.elements import MANIFEST_VERSION, Element, ElementKind, Manifest
from codec.rank import RankRules
from codec.render.claude import (
    RenderItem,
    assemble_claude_request,
    estimate_claude_codec_tokens,
    plan_claude,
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


def synthetic_manifest(elements):
    return Manifest(
        version=MANIFEST_VERSION,
        source={"file": "s.mp4", "duration_s": 1000.0, "analysis_width": 640,
                "analysis_height": 360},
        settings={}, failures={}, elements=list(elements),
    )


def image_element(element_id, kind, start, width, height):
    return Element(element_id, kind, start, start + 1.0, 0.1, width=width, height=height,
                   bbox=(0, 0, width, height) if kind is ElementKind.PATCH else None,
                   asset=f"assets/{element_id}.webp")


@pytest.mark.parametrize("image_max_side", [768, 300, 128])
@pytest.mark.parametrize("budget", [0, 300, 2000, 8000])
def test_rendered_content_stays_within_budget(synthetic_vcf, budget, image_max_side):
    rendered = render_claude(synthetic_vcf.manifest, synthetic_vcf.load_image, budget,
                             QUESTION, OPTIONS, image_max_side=image_max_side)
    assert rendered.content_tokens <= budget
    assert rendered.est_input_tokens > rendered.content_tokens
    assert rendered.content_tokens == estimate_claude_codec_tokens(
        synthetic_vcf.manifest, budget, image_max_side=image_max_side)


def test_selection_respects_the_image_cap():
    elements = [image_element(f"pt{i:04d}", ElementKind.PATCH, float(i), 8, 8) for i in range(650)]
    elements += [Element(f"tx{i:04d}", ElementKind.TEXT, 700.0 + i, 701.0 + i, 1.0, text=f"T{i}")
                 for i in range(3)]
    manifest = synthetic_manifest(elements)
    budget = 10_000_000
    plan = plan_claude(manifest, budget)
    assert sum(e.is_image for e in plan) == 600
    assert sum(e.kind is ElementKind.TEXT for e in plan) == 3
    rendered = render_claude(manifest, lambda _id: Image.new("RGB", (8, 8)), budget,
                             QUESTION, OPTIONS)
    assert sum(block["type"] == "image" for block in blocks(rendered)) == 600
    assert rendered.content_tokens == estimate_claude_codec_tokens(manifest, budget)


def test_render_rejects_an_image_that_differs_from_its_declared_size():
    manifest = synthetic_manifest([image_element("kf0000", ElementKind.KEYFRAME, 0.0, 640, 360)])
    with pytest.raises(ValueError, match="kf0000"):
        render_claude(manifest, lambda _id: Image.new("RGB", (320, 180)), 10_000, QUESTION, OPTIONS)


def test_non_positive_image_max_side_is_rejected(synthetic_vcf):
    with pytest.raises(ValueError, match="image_max_side"):
        render_claude(synthetic_vcf.manifest, synthetic_vcf.load_image, 1000, QUESTION, OPTIONS,
                      image_max_side=0)
    with pytest.raises(ValueError, match="image_max_side"):
        plan_claude(synthetic_vcf.manifest, 0, image_max_side=-5)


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


def test_assemble_allows_large_images_up_to_twenty():
    from PIL import Image

    big = Image.new("RGB", (3100, 100))
    items = [RenderItem(float(index), f"[{index}]", big) for index in range(20)]
    assert assemble_claude_request(items, QUESTION, OPTIONS).content_tokens > 0


def test_assemble_rejects_more_than_600_images():
    from PIL import Image

    tiny = Image.new("RGB", (8, 8))
    items = [RenderItem(float(index), "[x]", tiny) for index in range(601)]
    with pytest.raises(ValueError, match="600"):
        assemble_claude_request(items, QUESTION, OPTIONS)


def test_render_caps_emitted_image_side_at_the_claude_long_edge():
    elements = [image_element(f"kf{i:04d}", ElementKind.KEYFRAME, float(i), 3500, 2000)
                for i in range(3)]
    manifest = synthetic_manifest(elements)
    rendered = render_claude(manifest, lambda _id: Image.new("RGB", (3500, 2000)), 1_000_000,
                             QUESTION, OPTIONS, image_max_side=5000)
    images = [b for b in blocks(rendered) if b["type"] == "image"]
    assert len(images) == 3
    for block in images:
        decoded = Image.open(io.BytesIO(base64.b64decode(block["source"]["data"])))
        assert max(decoded.size) <= 2576
