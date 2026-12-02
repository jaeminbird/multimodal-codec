import pytest

import codec.render.gemini as gemini_module
from codec.render.common import QUESTION_INSTRUCTION, SYSTEM_PROMPT
from codec.render.gemini import estimate_gemini_codec_tokens, plan_gemini, render_gemini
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


def test_gemini_plan_never_exceeds_per_request_image_cap(synthetic_vcf, monkeypatch):
    monkeypatch.setattr(gemini_module, "GEMINI_MAX_IMAGES_PER_REQUEST", 5)
    selected = plan_gemini(synthetic_vcf.manifest, 10_000_000)
    image_count = sum(element.is_image for element in selected)
    assert image_count == 5
    assert len(selected) > image_count
