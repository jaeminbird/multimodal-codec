"""Live checks against the paid APIs (a few cents). Run with: uv run pytest -m live -v"""

import pytest

from codec.baselines import question_only_request
from codec.calibration import single_image_claude_request
from codec.models import ClaudeBatchRunner, ClaudeClient, GeminiClient, claude_params, parse_letter
from codec.render.common import question_prompt

HAIKU = "claude-haiku-5-5"
QUESTION = "What is 2 + 2?"
OPTIONS = ["A. 3", "B. 4", "C. 5", "D. 22"]

pytestmark = pytest.mark.live


def test_claude_image_tokens_match_the_formula():
    client = ClaudeClient()
    base = client.count_tokens(single_image_claude_request(None))
    with_image = client.count_tokens(single_image_claude_request((1000, 1000)))
    assert abs((with_image - base) - 1296) / 1296 < 0.05


def test_haiku_answers_with_one_letter():
    reply = ClaudeClient().answer(claude_params(question_only_request(QUESTION, OPTIONS), HAIKU))
    assert parse_letter(reply.text) == "B"
    assert reply.output_tokens < 64


def test_claude_batch_round_trip():
    runner = ClaudeBatchRunner(poll_seconds=30.0)
    params = claude_params(question_only_request(QUESTION, OPTIONS), HAIKU)
    batch_id = runner.submit([("live-check-r0", params)])
    runner.wait(batch_id)
    outcome = runner.results(batch_id)["live-check-r0"]
    assert parse_letter(outcome.text) == "B"


def test_gemini_text_interaction_reports_usage():
    reply = GeminiClient().answer({
        "model": "gemini-3.1-flash-lite",
        "input": [{"type": "text", "text": question_prompt(QUESTION, OPTIONS)}],
        "generation_config": {"thinking_level": "minimal"},
    })
    assert parse_letter(reply.text) == "B"
    assert reply.input_tokens > 0
