import numpy as np
import pytest

from codec.analyzers.dedup import dedup
from codec.analyzers.patches import change_regions, merge_boxes, patches
from codec.elements import ElementKind
from codec.video import iter_frames


def test_change_regions_finds_one_box_around_the_change():
    previous = np.zeros((360, 640, 3), dtype=np.uint8)
    current = previous.copy()
    current[40:80, 500:540] = 255
    boxes = change_regions(previous, current)
    assert len(boxes) == 1
    x, y, width, height = boxes[0]
    assert x <= 500 and y <= 40 and x + width >= 540 and y + height >= 80
    assert change_regions(previous, previous.copy()) == []


def test_merge_boxes_joins_overlaps_only():
    merged = merge_boxes([(0, 0, 10, 10), (5, 5, 10, 10), (100, 100, 5, 5)])
    assert merged == [(0, 0, 15, 15), (100, 100, 5, 5)]


def test_whole_frame_change_is_not_a_patch():
    red = np.zeros((120, 160, 3), dtype=np.uint8)
    red[..., 0] = 255
    blue = np.zeros((120, 160, 3), dtype=np.uint8)
    blue[..., 2] = 255
    elements, images = patches([(0.0, red), (1.0, blue)])
    assert elements == [] and images == {}


def test_moving_box_patches_are_in_the_top_right_and_seen_between_two_and_five_seconds(clips):
    kept = dedup(iter_frames(clips.moving_box, fps=2.0))
    elements, images = patches(kept)
    assert elements, "expected at least one patch"
    for element in elements:
        x, y, width, height = element.bbox
        assert element.kind is ElementKind.PATCH
        assert x >= 320 and y + height <= 180
        # t_start is the previous kept frame (0 s: dedup collapses the static start).
        assert 2.0 <= element.t_end <= 5.0
        assert images[element.id].shape == (height, width, 3)
        assert 0.0 < element.score <= 1.0


def test_patches_fails_on_frame_shape_mismatch():
    a = np.zeros((64, 64, 3), dtype=np.uint8)
    b = np.zeros((32, 64, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="differ in shape"):
        patches([(0.0, a), (1.0, b)])
