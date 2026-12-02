"""Regions that changed between consecutive kept frames, cropped at analysis resolution."""

from __future__ import annotations

import cv2
import numpy as np

from codec.elements import Element, ElementKind, asset_name

Box = tuple[int, int, int, int]


def _boxes_overlap(first: Box, second: Box) -> bool:
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def _union(first: Box, second: Box) -> Box:
    left = min(first[0], second[0])
    top = min(first[1], second[1])
    right = max(first[0] + first[2], second[0] + second[2])
    bottom = max(first[1] + first[3], second[1] + second[3])
    return left, top, right - left, bottom - top


def merge_boxes(boxes: list[Box]) -> list[Box]:
    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        for first_index in range(len(merged)):
            for second_index in range(first_index + 1, len(merged)):
                if _boxes_overlap(merged[first_index], merged[second_index]):
                    merged[first_index] = _union(merged[first_index], merged[second_index])
                    del merged[second_index]
                    changed = True
                    break
            if changed:
                break
    return sorted(merged)


def _pad(box: Box, pad_px: int, frame_width: int, frame_height: int) -> Box:
    x, y, width, height = box
    left, top = max(0, x - pad_px), max(0, y - pad_px)
    right = min(frame_width, x + width + pad_px)
    bottom = min(frame_height, y + height + pad_px)
    return left, top, right - left, bottom - top


def change_regions(
    previous: np.ndarray,
    current: np.ndarray,
    diff_threshold: int = 25,
    min_area_fraction: float = 0.001,
    pad_px: int = 8,
) -> list[Box]:
    if previous.shape != current.shape:
        raise ValueError(f"frames differ in shape: {previous.shape} vs {current.shape}")
    previous_gray = cv2.GaussianBlur(cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    current_gray = cv2.GaussianBlur(cv2.cvtColor(current, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    difference = cv2.absdiff(previous_gray, current_gray)
    _, mask = cv2.threshold(difference, diff_threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    frame_height, frame_width = mask.shape
    min_area = min_area_fraction * frame_width * frame_height
    boxes = []
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        if width * height >= min_area:
            boxes.append(_pad((x, y, width, height), pad_px, frame_width, frame_height))
    return merge_boxes(boxes)


def patches(
    kept_frames: list[tuple[float, np.ndarray]],
    diff_threshold: int = 25,
    min_area_fraction: float = 0.001,
    max_area_fraction: float = 0.5,
) -> tuple[list[Element], dict[str, np.ndarray]]:
    elements: list[Element] = []
    images: dict[str, np.ndarray] = {}
    for (previous_time, previous), (current_time, current) in zip(kept_frames, kept_frames[1:]):
        if previous.shape != current.shape:
            raise ValueError(
                f"frames at {previous_time:.2f}s and {current_time:.2f}s "
                f"differ in shape: {previous.shape} vs {current.shape}"
            )
        frame_area = current.shape[0] * current.shape[1]
        for x, y, width, height in change_regions(
            previous, current, diff_threshold, min_area_fraction
        ):
            area_fraction = width * height / frame_area
            if area_fraction > max_area_fraction:
                continue
            crop = np.ascontiguousarray(current[y : y + height, x : x + width])
            before = previous[y : y + height, x : x + width]
            magnitude = float(np.abs(crop.astype(np.int16) - before.astype(np.int16)).mean()) / 255.0
            element_id = f"pt{len(elements):04d}"
            elements.append(
                Element(
                    id=element_id,
                    kind=ElementKind.PATCH,
                    t_start=previous_time,
                    t_end=current_time,
                    score=area_fraction * magnitude,
                    width=width,
                    height=height,
                    bbox=(x, y, width, height),
                    asset=asset_name(element_id),
                )
            )
            images[element_id] = crop
    return elements, images
