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


def test_render_caps_image_side_below_the_many_image_limit(synthetic_vcf):
    rendered = render_claude(synthetic_vcf.manifest, synthetic_vcf.load_image, 20000,
                             QUESTION, OPTIONS, image_max_side=5000)
    assert rendered.element_ids
