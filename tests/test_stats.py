import pandas as pd
import pytest

from codec.stats import accuracy, cluster_bootstrap_ci, mcnemar


def test_accuracy():
    assert accuracy([True, False, True, True]) == 0.75
    with pytest.raises(ValueError):
        accuracy([])


def test_mcnemar_exact_values():
    a = [True] * 2 + [False] * 10 + [True] * 5
    b = [False] * 2 + [True] * 10 + [True] * 5
    b01, b10, p_value = mcnemar(a, b)
    assert (b01, b10) == (10, 2)
    assert p_value == pytest.approx(2 * 79 / 4096)


def test_mcnemar_without_discordant_pairs_and_balanced():
    assert mcnemar([True, False], [True, False]) == (0, 0, 1.0)
    assert mcnemar([True] * 5 + [False] * 5, [False] * 5 + [True] * 5)[2] == 1.0
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])


def test_cluster_bootstrap_is_deterministic_and_brackets_the_point():
    frame = pd.DataFrame({
        "video_id": [f"v{index // 3}" for index in range(60)],
        "correct": [index % 2 == 0 for index in range(60)],
    })
    first = cluster_bootstrap_ci(frame, n_resamples=500, seed=1)
    assert first == cluster_bootstrap_ci(frame, n_resamples=500, seed=1)
    point, low, high = first
    assert point == 0.5
    assert low <= point <= high
    assert high - low < 0.4


def test_cluster_bootstrap_extremes():
    all_right = pd.DataFrame({"video_id": ["a", "a", "b"], "correct": [True, True, True]})
    assert cluster_bootstrap_ci(all_right, n_resamples=100) == (1.0, 1.0, 1.0)
    split = pd.DataFrame({"video_id": ["a"] * 3 + ["b"] * 3, "correct": [True] * 3 + [False] * 3})
    point, low, high = cluster_bootstrap_ci(split, n_resamples=400)
    assert point == 0.5 and low == 0.0 and high == 1.0
