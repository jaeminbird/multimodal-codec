import pytest

from codec.baselines import (
    RULE_PRESETS,
    estimate_gemini_static_tokens,
    estimate_transcript_tokens,
    estimate_uniform_tokens,
    frame_label,
    gemini_agentic_input,
    gemini_static_input,
    question_only_request,
    transcript_only_request,
    uniform_frames_request,
    uniform_times,
)
from codec.elements import Element, ElementKind
from codec.render.common import QUESTION_INSTRUCTION, SYSTEM_PROMPT
from codec.tokens import gemini_video_tokens

QUESTION = "Which color comes first?"
OPTIONS = ["A. red", "B. blue", "C. green", "D. black"]
TRANSCRIPT = [
    Element("sp0000", ElementKind.SPEECH, 2.5, 3.0, 2.0, text="look at this"),
    Element("sp0001", ElementKind.SPEECH, 6.0, 7.0, 2.0, text="now blue"),
]


def texts(rendered):
    return [block["text"] for block in rendered.messages[0]["content"] if block["type"] == "text"]


def test_rule_presets_cover_the_ladder_and_controls():
    assert RULE_PRESETS["default"] is None
    assert RULE_PRESETS["text_only"].enabled_kinds == frozenset({"text", "speech"})
    assert RULE_PRESETS["visual_only"].enabled_kinds == frozenset({"keyframe", "patch"})
    assert RULE_PRESETS["keyframes"].enabled_kinds == frozenset({"keyframe"})
    assert RULE_PRESETS["keyframes_patches_text"].enabled_kinds == frozenset(
        {"keyframe", "patch", "text"}
    )
    assert not RULE_PRESETS["no_ranking"].use_coverage


def test_question_only_has_just_the_question():
    rendered = question_only_request(QUESTION, OPTIONS)
    assert len(rendered.messages[0]["content"]) == 1
    assert rendered.content_tokens == 0
    assert rendered.system == SYSTEM_PROMPT


def test_uniform_times_are_bin_centers():
    assert uniform_times(10.0, 4) == [1.25, 3.75, 6.25, 8.75]
    assert frame_label(65.0) == "[01:05] frame"


def test_uniform_frames_request(clips):
    rendered = uniform_frames_request(clips.cut, 8.0, 4, 160, QUESTION, OPTIONS)
    content = rendered.messages[0]["content"]
    assert sum(block["type"] == "image" for block in content) == 4
    assert texts(rendered)[0] == "[00:01] frame"
    assert QUESTION_INSTRUCTION in texts(rendered)[-1]
    assert rendered.content_tokens == estimate_uniform_tokens(320, 240, 8.0, 4, 160)


def test_uniform_frames_with_transcript_interleave_by_time(clips):
    rendered = uniform_frames_request(clips.cut, 8.0, 4, 160, QUESTION, OPTIONS,
                                      transcript=TRANSCRIPT)
    labels = texts(rendered)[:-1]
    assert labels == [
        "[00:01] frame",
        '[00:02-00:03] speech: "look at this"',
        "[00:03] frame",
        "[00:05] frame",
        '[00:06-00:07] speech: "now blue"',
        "[00:07] frame",
    ]
    assert rendered.element_ids == ["sp0000", "sp0001"]


def test_transcript_only_request():
    rendered = transcript_only_request(TRANSCRIPT, QUESTION, OPTIONS)
    assert all(block["type"] == "text" for block in rendered.messages[0]["content"])
    assert rendered.content_tokens == estimate_transcript_tokens(TRANSCRIPT)


def test_gemini_static_input_shape():
    items = gemini_static_input("files/abc", "video/mp4", QUESTION, OPTIONS, fps=0.5,
                                resolution="low")
    assert items[0] == {"type": "text", "text": SYSTEM_PROMPT}
    video = items[1]
    assert video == {
        "type": "video",
        "uri": "files/abc",
        "mime_type": "video/mp4",
        "processing": {"type": "static", "content_layers": ["frames"], "fps": 0.5},
        "resolution": "low",
    }
    assert QUESTION_INSTRUCTION in items[2]["text"]
    default_video = gemini_static_input("files/abc", "video/mp4", QUESTION, OPTIONS)[1]
    assert "resolution" not in default_video
    assert "fps" not in default_video["processing"]


def test_gemini_agentic_input_shape():
    video = gemini_agentic_input("files/abc", "video/mp4", QUESTION, OPTIONS)[1]
    assert video == {"type": "video", "uri": "files/abc", "mime_type": "video/mp4",
                     "processing": "agentic"}


def test_gemini_static_estimate_follows_the_token_constants():
    assert estimate_gemini_static_tokens(60.0, fps=1.0, resolution="low") == gemini_video_tokens(
        60.0, 1.0, "low"
    )


def test_uniform_frames_fail_fast_beyond_claude_limits(clips):
    with pytest.raises(ValueError, match="600"):
        uniform_frames_request(clips.cut, 8.0, 601, 160, QUESTION, OPTIONS)
    with pytest.raises(ValueError, match="long edge"):
        uniform_frames_request(clips.cut, 8.0, 4, 3000, QUESTION, OPTIONS)
    with pytest.raises(ValueError, match="positive"):
        uniform_frames_request(clips.cut, 8.0, 4, 0, QUESTION, OPTIONS)
    with pytest.raises(ValueError, match="600"):
        estimate_uniform_tokens(320, 240, 8.0, 601, 160)
