import random

from codec.elements import Element, ElementKind, asset_name
from codec.rank import DEFAULT_RANK_RULES, RankRules, feature_value, rank


def keyframe(index: int, start: float, end: float, novelty: float = 0.5) -> Element:
    element_id = f"kf{index:04d}"
    return Element(element_id, ElementKind.KEYFRAME, start, end, novelty, width=64,
                   height=36, asset=asset_name(element_id))


def text(index: int, start: float, content: str) -> Element:
    return Element(f"tx{index:04d}", ElementKind.TEXT, start, start + 2.0,
                   float(len(content)), text=content)


def mixed_elements() -> list[Element]:
    elements = [keyframe(index, index * 10.0, index * 10.0 + 10.0) for index in range(10)]
    elements += [text(index, index * 9.0 + 1.0, f"slide title {index}") for index in range(10)]
    elements.append(Element("sp0000", ElementKind.SPEECH, 3.0, 8.0, 12.0, text="a b c"))
    elements.append(Element("pt0000", ElementKind.PATCH, 40.0, 41.0, 0.02, width=20,
                            height=20, bbox=(0, 0, 20, 20), asset=asset_name("pt0000")))
    return elements


def test_feature_values_are_bounded():
    for element in mixed_elements():
        assert 0.0 <= feature_value(element) <= 1.0


def test_rank_is_deterministic_and_independent_of_input_order():
    elements = mixed_elements()
    shuffled = list(elements)
    random.Random(3).shuffle(shuffled)
    first = rank(elements, 100.0)
    assert [e.id for e in first] == [e.id for e in rank(shuffled, 100.0)]
    assert sorted(e.id for e in first) == sorted(e.id for e in elements)


def test_first_picks_cover_the_timeline():
    elements = [keyframe(index, float(index), float(index) + 1.0) for index in range(100)]
    first_five = sorted(e.midpoint for e in rank(elements, 100.0)[:5])
    gaps = [later - earlier for earlier, later in zip(first_five, first_five[1:])]
    assert max(gaps) <= 26.0
    assert first_five[0] < 5.0 and first_five[-1] > 95.0


def test_priority_is_set_and_never_increases():
    ranked = rank(mixed_elements(), 100.0)
    priorities = [element.priority for element in ranked]
    assert all(priority is not None for priority in priorities)
    assert priorities == sorted(priorities, reverse=True)
    assert ranked[0].score == next(e for e in mixed_elements() if e.id == ranked[0].id).score


def test_disabled_kinds_are_removed():
    rules = RankRules(enabled_kinds=frozenset({"keyframe", "patch"}))
    kinds = {element.kind for element in rank(mixed_elements(), 100.0, rules)}
    assert kinds == {ElementKind.KEYFRAME, ElementKind.PATCH}


def test_without_features_or_coverage_order_follows_kind_weight_then_id():
    rules = RankRules(use_features=False, use_coverage=False)
    ranked = rank(mixed_elements(), 100.0, rules)
    weights = [rules.kind_weights[element.kind.value] for element in ranked]
    assert weights == sorted(weights, reverse=True)
    keyframe_ids = [e.id for e in ranked if e.kind is ElementKind.KEYFRAME]
    assert keyframe_ids == sorted(keyframe_ids)


def test_default_rules_are_exported():
    assert DEFAULT_RANK_RULES == RankRules()
