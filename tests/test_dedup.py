import numpy as np

from codec.analyzers.dedup import dedup, is_near_duplicate
from codec.video import iter_frames


def noisy_gray_frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = np.full((360, 640, 3), 128, dtype=np.int16)
    return np.clip(base + rng.integers(-2, 3, base.shape), 0, 255).astype(np.uint8)


def test_static_frames_collapse_to_one():
    frames = [(float(index), noisy_gray_frame(index)) for index in range(10)]
    assert len(dedup(frames)) == 1


def test_small_changed_region_is_kept():
    still = noisy_gray_frame(0)
    with_box = still.copy()
    with_box[40:80, 500:540] = (255, 0, 0)
    assert not is_near_duplicate(still, with_box)
    assert len(dedup([(0.0, still), (1.0, with_box)])) == 2


def test_cut_clip_keeps_both_colors(clips):
    kept = dedup(iter_frames(clips.cut, fps=2.0, max_side=160))
    assert 2 <= len(kept) <= 3
    first, last = kept[0][1], kept[-1][1]
    assert first[..., 0].mean() > 200
    assert last[..., 2].mean() > 200


def test_moving_box_frames_are_kept(clips):
    kept = dedup(iter_frames(clips.moving_box, fps=2.0))
    kept_times = [seconds for seconds, _ in kept]
    assert any(2.0 <= seconds <= 4.5 for seconds in kept_times)
    assert len(kept) < 12
