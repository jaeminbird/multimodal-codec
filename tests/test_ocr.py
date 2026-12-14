from types import SimpleNamespace

import numpy as np
import pytest

from codec.analyzers import ocr as ocr_module
from codec.analyzers.ocr import normalize_line, ocr_text_elements
from codec.elements import ElementKind
from codec.video import iter_frames


class ScriptedEngine:
    """Returns a fixed list of lines per call, in the RapidOCR 3.x result shape."""

    def __init__(self, script: list[list[str]]):
        self.script = list(script)

    def __call__(self, image):
        lines = self.script.pop(0)
        if not lines:
            return SimpleNamespace(txts=None, scores=None)
        return SimpleNamespace(txts=tuple(lines), scores=tuple(0.9 for _ in lines))


def blank_frames(count: int):
    return [(float(index), np.zeros((10, 10, 3), dtype=np.uint8)) for index in range(count)]


def test_normalize_line():
    assert normalize_line("  Hello   World ") == "hello world"


def test_lines_are_merged_across_consecutive_samples():
    engine = ScriptedEngine([[], ["EXIT 14"], ["exit  14", "SALE"], ["SALE"], [], ["EXIT 14"]])
    elements = ocr_text_elements(blank_frames(6), engine=engine, end_time=6.0)
    summary = [(element.text, element.t_start, element.t_end) for element in elements]
    assert summary == [
        ("EXIT 14", 1.0, 3.0),
        ("SALE", 2.0, 4.0),
        ("EXIT 14", 5.0, 6.0),
    ]
    assert [element.id for element in elements] == ["tx0000", "tx0001", "tx0002"]
    assert all(element.kind is ElementKind.TEXT for element in elements)
    assert elements[0].score == 7.0


def test_low_confidence_lines_are_dropped():
    class LowConfidenceEngine:
        def __call__(self, image):
            return SimpleNamespace(txts=("blurry",), scores=(0.2,))

    assert ocr_text_elements(blank_frames(2), engine=LowConfidenceEngine()) == []


def _capture_rapidocr_params(monkeypatch, **kwargs):
    import rapidocr

    seen = {}

    class FakeRapidOCR:
        def __init__(self, params=None):
            seen["params"] = params

    monkeypatch.setattr(rapidocr, "RapidOCR", FakeRapidOCR)
    ocr_module.create_ocr_engine(**kwargs)
    return seen["params"]


def test_engine_bounds_detection_size_by_default(monkeypatch):
    params = _capture_rapidocr_params(monkeypatch)
    assert params["Det.limit_type"] == "max"
    assert params["Det.limit_side_len"] == 960
    assert "EngineConfig.onnxruntime.intra_op_num_threads" not in params


def test_engine_accepts_custom_detection_size_and_threads(monkeypatch):
    params = _capture_rapidocr_params(monkeypatch, det_max_side=640, threads=3)
    assert params["Det.limit_side_len"] == 640
    assert params["EngineConfig.onnxruntime.intra_op_num_threads"] == 3


@pytest.mark.slow
def test_real_ocr_reads_the_text_clip(clips):
    pytest.importorskip("rapidocr")
    elements = ocr_text_elements(iter_frames(clips.text, fps=2.0), end_time=8.0)
    matches = [e for e in elements if "HELLO42" in e.text.replace(" ", "").upper()]
    assert matches, [element.text for element in elements]
    assert 4.5 <= matches[0].t_start <= 6.0


def test_junk_lines_without_enough_alphanumerics_are_dropped():
    engine = ScriptedEngine([["★", "0", "B", "1.4 BILLION"]])
    elements = ocr_text_elements(blank_frames(1), engine=engine, end_time=1.0)
    assert [element.text for element in elements] == ["1.4 BILLION"]


def test_min_alnum_is_configurable():
    engine = ScriptedEngine([["B", "0", "★"]])
    elements = ocr_text_elements(blank_frames(1), engine=engine, end_time=1.0, min_alnum=1)
    assert sorted(element.text for element in elements) == ["0", "B"]


def test_engine_silences_rapidocr_warnings_but_not_errors(monkeypatch):
    import logging

    logger = logging.getLogger("RapidOCR")
    monkeypatch.setattr(logger, "level", logging.WARNING)
    params = _capture_rapidocr_params(monkeypatch)
    assert params["Global.log_level"] == "error"
    assert not logger.isEnabledFor(logging.WARNING)
    assert logger.isEnabledFor(logging.ERROR)
