from pathlib import Path

import pytest

from codec.bench import load_config
from codec.config import REPO_ROOT

EXPERIMENTS = REPO_ROOT / "experiments"
PLANNED_TOTAL_USD = 35.0


def experiment_paths() -> list[Path]:
    return sorted(EXPERIMENTS.glob("*.json"))


def test_expected_configs_exist():
    assert {path.stem for path in experiment_paths()} >= {"pilot", "headline", "scale_haiku"}


@pytest.mark.parametrize("path", experiment_paths(), ids=lambda path: path.stem)
def test_config_loads_and_claude_grid_arms_use_batches(path):
    config = load_config(path)
    for arm in config.arms:
        if config.name != "pilot" and arm.provider == "claude":
            assert arm.batch, f"{arm.name} should use Message Batches"


def test_caps_fit_the_planned_budget():
    caps = [load_config(path).max_usd for path in experiment_paths()
            if path.stem in {"pilot", "headline", "scale_haiku"}]
    assert sum(caps) <= PLANNED_TOTAL_USD


def test_headline_has_every_mandatory_control():
    kinds_and_rules = {(arm.kind, arm.rules, arm.provider)
                       for arm in load_config(EXPERIMENTS / "headline.json").arms}
    for required in [
        ("question_only", "default", "claude"),
        ("uniform_frames", "default", "claude"),
        ("uniform_frames_transcript", "default", "claude"),
        ("transcript_only", "default", "claude"),
        ("codec", "default", "claude"),
        ("codec", "text_only", "claude"),
        ("codec", "visual_only", "claude"),
        ("gemini_static", "default", "gemini"),
        ("gemini_agentic", "default", "gemini"),
        ("codec", "default", "gemini"),
    ]:
        assert required in kinds_and_rules, required
