from codec.analyzers.shots import detect_shots, keyframes
from codec.elements import ElementKind


def test_detect_shots_finds_the_cut_near_three_seconds(clips):
    shots = detect_shots(clips.cut)
    assert len(shots) == 2
    assert abs(shots[1][0] - 3.0) < 0.2
    assert shots[0][0] == 0.0
    assert abs(shots[-1][1] - 8.0) < 0.2


def test_detect_shots_returns_one_shot_without_cuts(clips):
    shots = detect_shots(clips.moving_box, threshold=90.0)
    assert len(shots) == 1
    assert shots[0][0] == 0.0
    assert abs(shots[0][1] - 6.0) < 0.2


def test_keyframes_takes_one_frame_per_shot(clips):
    shots = detect_shots(clips.cut)
    elements, images = keyframes(clips.cut, shots, max_side=160)
    assert [element.id for element in elements] == ["kf0000", "kf0001"]
    assert all(element.kind is ElementKind.KEYFRAME for element in elements)
    red, blue = images["kf0000"], images["kf0001"]
    assert red.shape == (120, 160, 3)
    assert red[..., 0].mean() > 200 and blue[..., 2].mean() > 200
    assert elements[0].score == 1.0
    assert elements[1].score > 0.3
    assert elements[0].asset == "assets/kf0000.webp"
    assert (elements[0].width, elements[0].height) == (160, 120)
