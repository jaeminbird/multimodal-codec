import math

import pytest

from codec import tokens


@pytest.mark.parametrize(
    ("width", "height", "expected"),
    [
        (200, 200, 64),
        (1000, 1000, 1296),
        (1092, 1092, 1521),
        (1920, 1080, 2691),
        (2000, 1500, 3888),
        (3840, 2160, 4784),
    ],
)
def test_claude_image_tokens_match_documented_examples(width, height, expected):
    assert tokens.claude_image_tokens(width, height) == expected


def test_claude_fit_keeps_small_images_and_caps_the_long_edge():
    assert tokens.claude_fit(1920, 1080) == (1920, 1080)
    assert tokens.claude_fit(3840, 2160) == (2576, 1449)


def test_claude_fit_caps_tokens_and_keeps_aspect_ratio():
    width, height = tokens.claude_fit(2576, 2576)
    assert width == height
    assert math.ceil(width / 28) * math.ceil(height / 28) <= tokens.CLAUDE_MAX_IMAGE_TOKENS
    assert tokens.claude_image_tokens(2576, 2576) <= tokens.CLAUDE_MAX_IMAGE_TOKENS


def test_claude_fit_rejects_empty_images():
    with pytest.raises(ValueError):
        tokens.claude_fit(0, 10)


def test_text_tokens_estimate_uses_the_calibrated_ratio():
    assert tokens.text_tokens_estimate("") == 0
    text = "x" * 35
    assert tokens.text_tokens_estimate(text) == math.ceil(35 / tokens.CHARS_PER_TOKEN)


def test_gemini_image_levels_are_complete_and_increasing():
    levels = ["low", "medium", "high", "ultra_high"]
    assert list(tokens.GEMINI_IMAGE_TOKENS) == levels
    values = [tokens.gemini_image_tokens(level) for level in levels]
    assert values == sorted(values)
    assert all(value > 0 for value in values)
    with pytest.raises(KeyError):
        tokens.gemini_image_tokens("huge")


def test_gemini_video_tokens_follow_the_constants():
    per_frame = tokens.GEMINI_VIDEO_TOKENS_PER_FRAME["low"]
    assert tokens.gemini_video_tokens(60.0, fps=1.0, resolution="low") == 60 * per_frame
    default = tokens.GEMINI_VIDEO_TOKENS_PER_FRAME[tokens.GEMINI_DEFAULT_VIDEO_RESOLUTION]
    assert tokens.gemini_video_tokens(10.0) == 10 * default
    with_audio = tokens.gemini_video_tokens(10.0, fps=0.5, resolution="high", include_audio=True)
    expected = 5 * tokens.GEMINI_VIDEO_TOKENS_PER_FRAME["high"] + 10 * tokens.GEMINI_AUDIO_TOKENS_PER_S
    assert with_audio == expected
