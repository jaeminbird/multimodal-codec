import pytest

from codec.calibration import (
    append_calibration,
    fit_chars_per_token,
    relative_error,
    single_image_claude_request,
)


def test_fit_chars_per_token():
    assert fit_chars_per_token([(350, 100), (700, 200)]) == 3.5
    with pytest.raises(ValueError):
        fit_chars_per_token([])


def test_relative_error():
    assert relative_error(110, 100) == pytest.approx(0.10)


def test_single_image_request_shape():
    with_image = single_image_claude_request((512, 288))
    content = with_image["messages"][0]["content"]
    assert [block["type"] for block in content] == ["text", "image", "text"]
    without_image = single_image_claude_request(None)
    assert [block["type"] for block in without_image["messages"][0]["content"]] == ["text", "text"]
    assert with_image["thinking"] == {"type": "disabled"}


def test_append_calibration_writes_a_dated_table(tmp_path):
    path = tmp_path / "calibration.md"
    append_calibration(path, "Claude images", [{"size": "512x288", "estimate": 209,
                                                "measured": 211}], notes="Haiku 5.5.")
    append_calibration(path, "Second", [{"a": 1}])
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Calibration")
    assert "## Claude images (" in text and "| size | estimate | measured |" in text
    assert "## Second (" in text
