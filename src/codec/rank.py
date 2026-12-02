"""Question-blind importance ranking, computed once at encode time.

The weights and feature scales are starting values; ablations switch rules off through
RankRules rather than editing them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from codec.elements import Element, ElementKind

ALL_KINDS = frozenset(kind.value for kind in ElementKind)


def _default_kind_weights() -> dict[str, float]:
    return {"keyframe": 1.0, "patch": 0.6, "text": 0.8, "speech": 0.9}


@dataclass(frozen=True)
class RankRules:
    kind_weights: dict[str, float] = field(default_factory=_default_kind_weights)
    enabled_kinds: frozenset[str] = ALL_KINDS
    use_features: bool = True
    use_coverage: bool = True

    def __post_init__(self) -> None:
        unknown = set(self.enabled_kinds) - ALL_KINDS
        if unknown:
            raise ValueError(f"unknown element kinds: {sorted(unknown)}")
        missing = ALL_KINDS - set(self.kind_weights)
        if missing:
            raise ValueError(f"kind_weights is missing: {sorted(missing)}")


DEFAULT_RANK_RULES = RankRules()


def feature_value(element: Element) -> float:
    duration = element.t_end - element.t_start
    if element.kind is ElementKind.KEYFRAME:
        return 0.5 * min(1.0, max(0.0, element.score)) + 0.5 * min(1.0, duration / 10.0)
    if element.kind is ElementKind.PATCH:
        return min(1.0, 5.0 * math.sqrt(max(0.0, element.score)))
    if element.kind is ElementKind.TEXT:
        return min(1.0, element.score / 40.0)
    return 0.5 * min(1.0, element.score / 20.0) + 0.5 * min(1.0, duration / 10.0)


def rank(
    elements: Sequence[Element], duration_s: float, rules: RankRules = DEFAULT_RANK_RULES
) -> list[Element]:
    candidates = sorted(
        (e for e in elements if e.kind.value in rules.enabled_kinds), key=lambda e: e.id
    )
    base = {
        e.id: rules.kind_weights[e.kind.value] * (feature_value(e) if rules.use_features else 1.0)
        for e in candidates
    }
    if not rules.use_coverage:
        ordered = sorted(candidates, key=lambda e: (-base[e.id], e.id))
        return [replace(e, priority=base[e.id]) for e in ordered]

    span = max(duration_s, 1e-6)
    nearest_picked_distance: dict[str, float | None] = {e.id: None for e in candidates}
    remaining = list(candidates)
    picked: list[Element] = []
    while remaining:
        best_index, best_priority = 0, -1.0
        for index, element in enumerate(remaining):
            distance = nearest_picked_distance[element.id]
            coverage = 1.0 if distance is None else min(1.0, 0.01 + distance / span)
            priority = base[element.id] * coverage
            if priority > best_priority:
                best_index, best_priority = index, priority
        chosen = remaining.pop(best_index)
        picked.append(replace(chosen, priority=best_priority))
        for element in remaining:
            if element.kind is chosen.kind:
                distance = abs(element.midpoint - chosen.midpoint)
                current = nearest_picked_distance[element.id]
                if current is None or distance < current:
                    nearest_picked_distance[element.id] = distance
    return picked
