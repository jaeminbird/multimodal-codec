"""On-screen text with RapidOCR (ONNX Runtime, CPU), merged across consecutive samples."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import numpy as np

from codec.elements import Element, ElementKind


def normalize_line(text: str) -> str:
    return " ".join(text.split()).casefold()


def create_ocr_engine(det_max_side: int = 960, threads: int | None = None):
    """RapidOCR with detection bounded to det_max_side (the default config upscales to 736 minimum)."""
    from rapidocr import RapidOCR

    params: dict[str, object] = {
        "Global.log_level": "error",
        "Det.limit_type": "max",
        "Det.limit_side_len": det_max_side,
    }
    if threads is not None:
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
    engine = RapidOCR(params=params)
    # "The text detection result is empty" is logged at WARNING for every blank frame; keep errors.
    logging.getLogger("RapidOCR").setLevel(logging.ERROR)
    return engine


def read_lines(engine, frame: np.ndarray, min_confidence: float) -> list[str]:
    # RapidOCR follows OpenCV's BGR channel order for arrays.
    result = engine(np.ascontiguousarray(frame[:, :, ::-1]))
    texts = result.txts or ()
    scores = result.scores or ()
    return [
        text.strip()
        for text, score in zip(texts, scores, strict=True)
        if text.strip() and float(score) >= min_confidence
    ]


def ocr_text_elements(
    frames: Iterable[tuple[float, np.ndarray]],
    min_confidence: float = 0.6,
    engine=None,
    end_time: float | None = None,
    min_alnum: int = 2,
) -> list[Element]:
    engine = engine or create_ocr_engine()
    open_lines: dict[str, tuple[float, str]] = {}
    closed: list[tuple[float, float, str]] = []
    last_time = 0.0
    for seconds, frame in frames:
        last_time = seconds
        current: dict[str, str] = {}
        for text in read_lines(engine, frame, min_confidence):
            if sum(ch.isalnum() for ch in text) < min_alnum:
                continue
            current.setdefault(normalize_line(text), text)
        for key in list(open_lines):
            if key not in current:
                start, text = open_lines.pop(key)
                closed.append((start, seconds, text))
        for key, text in current.items():
            if key not in open_lines:
                open_lines[key] = (seconds, text)
    final_time = end_time if end_time is not None else last_time
    for start, text in open_lines.values():
        closed.append((start, max(start, final_time), text))
    closed.sort(key=lambda item: (item[0], item[2]))
    return [
        Element(
            id=f"tx{index:04d}",
            kind=ElementKind.TEXT,
            t_start=start,
            t_end=end,
            score=float(len(text)),
            text=text,
        )
        for index, (start, end, text) in enumerate(closed)
    ]
