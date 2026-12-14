"""Accuracy, paired McNemar test and a video-clustered bootstrap."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd


def accuracy(correct: Iterable[bool]) -> float:
    values = [bool(value) for value in correct]
    if not values:
        raise ValueError("accuracy of an empty set is undefined")
    return sum(values) / len(values)


def mcnemar(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> tuple[int, int, float]:
    a_values, b_values = [bool(v) for v in a_correct], [bool(v) for v in b_correct]
    if len(a_values) != len(b_values):
        raise ValueError(f"paired lists differ in length: {len(a_values)} vs {len(b_values)}")
    b01 = sum(1 for a, b in zip(a_values, b_values) if not a and b)
    b10 = sum(1 for a, b in zip(a_values, b_values) if a and not b)
    discordant = b01 + b10
    if discordant == 0:
        return b01, b10, 1.0
    smaller = min(b01, b10)
    tail = sum(math.comb(discordant, k) for k in range(smaller + 1)) / 2**discordant
    return b01, b10, min(1.0, 2 * tail)


def cluster_bootstrap_ci(
    frame: pd.DataFrame,
    value: str = "correct",
    cluster: str = "video_id",
    n_resamples: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    grouped = frame.assign(_value=frame[value].astype(float)).groupby(cluster)["_value"]
    sums = grouped.sum().to_numpy(dtype=float)
    counts = grouped.count().to_numpy(dtype=float)
    if len(sums) == 0:
        raise ValueError("no rows to bootstrap")
    point = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(sums), size=(n_resamples, len(sums)))
    estimates = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    low, high = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return point, float(low), float(high)
