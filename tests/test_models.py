from types import SimpleNamespace

import pytest

from codec.models import (
    ANSWER_SCHEMA,
    ClaudeBatchRunner,
    ClaudeClient,
    FakeBatchRunner,
    FakeClient,
    GeminiClient,
    ModelReply,
    call_with_retries,
    claude_params,
    claude_to_openai_messages,
    local_params,
    parse_letter,
)
from codec.render.claude import RenderedRequest

RENDERED = RenderedRequest(
    system="system text",
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "[00:01] frame"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": "QUJD"}},
        {"type": "text", "text": "question"},
    ]}],
    est_input_tokens=50,
    content_tokens=40,
    element_ids=[],
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("B", "B"),
        ('{"answer": "D"}', "D"),
        ("The answer is C.", "C"),
        ("(A) because", "A"),
        ("none of these", None),
        ("", None),
        (None, None),
    ],
)
def test_parse_letter(text, expected):
    assert parse_letter(text) == expected


def test_claude_params_for_haiku_disable_thinking_and_constrain_the_answer():
    params = claude_params(RENDERED, "claude-haiku-5-5")
    assert params["thinking"] == {"type": "disabled"}
    assert params["max_tokens"] == 64
    assert params["output_config"] == {
        "effort": "low", "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}
    }
    assert params["system"] == "system text"
    assert params["messages"] is RENDERED.messages
    assert "temperature" not in params


def test_claude_params_for_sonnet_and_thinking_arms():
    assert claude_params(RENDERED, "claude-sonnet-5-5")["thinking"] == {"type": "between_tools"}
    thinking = claude_params(RENDERED, "claude-haiku-5-5", thinking=True)
    assert "thinking" not in thinking
    assert thinking["max_tokens"] == 4096
    with pytest.raises(ValueError, match="THINKING_OFF"):
        claude_params(RENDERED, "claude-opus-5-5")


def test_local_params_and_openai_conversion():
    params = local_params(RENDERED)
    messages = claude_to_openai_messages(params)
    assert messages[0] == {"role": "system", "content": "system text"}
    parts = messages[1]["content"]
    assert parts[1] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}
    assert parts[2] == {"type": "text", "text": "question"}


def test_call_with_retries_backs_off_then_succeeds():
    attempts, delays = [], []

    def flaky():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("try again")
        return "ok"

    assert call_with_retries(flaky, sleep=delays.append) == "ok"
    assert delays == [2.0, 4.0]
    with pytest.raises(ConnectionError):
        call_with_retries(lambda: (_ for _ in ()).throw(ConnectionError("down")),
                          attempts=2, sleep=delays.append)


def fake_message(text: str):
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        usage=SimpleNamespace(input_tokens=120, output_tokens=7),
    )


def test_claude_client_passes_params_and_reads_usage():
    calls = []
    stub = SimpleNamespace(messages=SimpleNamespace(
        create=lambda **params: calls.append(params) or fake_message('{"answer": "C"}'),
        count_tokens=lambda **params: SimpleNamespace(input_tokens=99),
    ))
    client = ClaudeClient(client=stub)
    params = claude_params(RENDERED, "claude-haiku-5-5")
    reply = client.answer(params)
    assert calls == [params]
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ('{"answer": "C"}', 120, 7)
    assert client.count_tokens(params) == 99


def test_claude_batch_runner_submits_polls_and_collects():
    created, statuses, sleeps = [], ["in_progress", "ended"], []
    results = [
        SimpleNamespace(custom_id="001-1-r0",
                        result=SimpleNamespace(type="succeeded", message=fake_message("A"))),
        SimpleNamespace(custom_id="002-1-r0",
                        result=SimpleNamespace(type="errored", error={"message": "bad"})),
    ]
    batches = SimpleNamespace(
        create=lambda requests: created.append(requests) or SimpleNamespace(id="batch_1"),
        retrieve=lambda batch_id: SimpleNamespace(processing_status=statuses.pop(0)),
        results=lambda batch_id: iter(results),
    )
    runner = ClaudeBatchRunner(client=SimpleNamespace(messages=SimpleNamespace(batches=batches)),
                               poll_seconds=1.0, sleep=sleeps.append)
    params = claude_params(RENDERED, "claude-haiku-5-5")
    assert runner.submit([("001-1-r0", params)]) == "batch_1"
    assert created[0][0]["custom_id"] == "001-1-r0"
    assert created[0][0]["params"]["model"] == "claude-haiku-5-5"
    runner.wait("batch_1")
    assert sleeps == [1.0]
    outcomes = runner.results("batch_1")
    assert isinstance(outcomes["001-1-r0"], ModelReply)
    assert outcomes["002-1-r0"].startswith("errored")


def test_gemini_client_polls_background_interactions_and_sums_output_tokens():
    usage = SimpleNamespace(total_input_tokens=500, total_output_tokens=2,
                            total_thought_tokens=10, total_tool_use_tokens=3)
    pending = SimpleNamespace(id="i1", status="in_progress", output_text="", usage=None)
    finished = SimpleNamespace(id="i1", status="completed", output_text="B", usage=usage)
    stub = SimpleNamespace(interactions=SimpleNamespace(
        create=lambda **request: pending, get=lambda interaction_id: finished))
    client = GeminiClient(client=stub, poll_seconds=0.0, sleep=lambda seconds: None)
    reply = client.answer({"model": "gemini-3.5-flash-lite", "input": [], "background": True})
    assert (reply.text, reply.input_tokens, reply.output_tokens) == ("B", 500, 15)


@pytest.mark.parametrize(
    "status", ["failed", "cancelled", "incomplete", "budget_exceeded", "requires_action"]
)
def test_gemini_terminal_non_completed_status_raises_naming_the_status(status):
    pending = SimpleNamespace(id="i1", status="in_progress", output_text="", usage=None)
    ended = SimpleNamespace(id="i1", status=status, output_text="", usage=None)
    stub = SimpleNamespace(interactions=SimpleNamespace(
        create=lambda **request: pending, get=lambda interaction_id: ended))
    client = GeminiClient(client=stub, poll_seconds=0.0, sleep=lambda seconds: None)
    with pytest.raises(RuntimeError, match=status):
        client.answer({"model": "m", "input": [], "background": True})


def test_gemini_poll_times_out_when_the_interaction_never_finishes(monkeypatch):
    import codec.models as models

    pending = SimpleNamespace(id="i1", status="in_progress", output_text="", usage=None)
    stub = SimpleNamespace(interactions=SimpleNamespace(
        create=lambda **request: pending, get=lambda interaction_id: pending))
    clock = {"now": 0.0}
    monkeypatch.setattr(models.time, "monotonic", lambda: clock["now"])

    def advance(seconds):
        clock["now"] += 100.0

    client = GeminiClient(client=stub, poll_seconds=1.0, sleep=advance)
    with pytest.raises(TimeoutError, match="i1"):
        client.answer({"model": "m", "input": [], "background": True})


def test_gemini_upload_waits_for_active():
    processing = SimpleNamespace(name="files/1", state=SimpleNamespace(name="PROCESSING"))
    active = SimpleNamespace(name="files/1", state=SimpleNamespace(name="ACTIVE"),
                             uri="https://files/1", mime_type="video/mp4")
    stub = SimpleNamespace(files=SimpleNamespace(upload=lambda file: processing,
                                                 get=lambda name: active))
    client = GeminiClient(client=stub, poll_seconds=0.0, sleep=lambda seconds: None)
    assert client.upload_video("video.mp4") == ("https://files/1", "video/mp4")


def test_fake_clients_record_requests():
    fake = FakeClient(lambda request: "D" if request.get("flag") else "A")
    runner = FakeBatchRunner(fake)
    batch_id = runner.submit([("x", {"flag": True}), ("y", {})])
    runner.wait(batch_id)
    outcomes = runner.results(batch_id)
    assert outcomes["x"].text == "D" and outcomes["y"].text == "A"
    assert len(fake.requests) == 2
