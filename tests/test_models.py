from types import SimpleNamespace

import pytest

from codec.models import (
    ANSWER_SCHEMA,
    ClaudeBatchRunner,
    ClaudeClient,
    FakeBatchRunner,
    FakeClient,
    GeminiClient,
    InteractionFailedError,
    ModelReply,
    call_with_retries,
    claude_params,
    claude_to_openai_messages,
    is_transient_error,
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

    created = []
    stub.interactions.create = lambda **request: created.append(request) or pending
    client = GeminiClient(client=stub, poll_seconds=1.0, sleep=advance)
    with pytest.raises(InteractionFailedError, match="i1") as raised:
        client.answer({"model": "m", "input": [], "background": True})
    assert raised.value.interaction_id == "i1"
    assert len(created) == 1
    assert not is_transient_error(raised.value)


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


class StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class APIConnectionError(Exception):
    pass


def test_is_transient_error_classifies_by_status_and_type():
    assert is_transient_error(ConnectionError("reset"))
    assert is_transient_error(TimeoutError("connect timed out"))
    assert is_transient_error(APIConnectionError("no route"))
    assert is_transient_error(StatusError(429))
    assert is_transient_error(StatusError(503))
    assert not is_transient_error(StatusError(400))
    assert not is_transient_error(ValueError("bad request body"))
    assert not is_transient_error(InteractionFailedError("i1", "incomplete", 10, 0, "ended"))


def test_call_with_retries_does_not_retry_non_transient_errors():
    calls, delays = [], []

    def broken():
        calls.append(1)
        raise StatusError(400)

    with pytest.raises(StatusError):
        call_with_retries(broken, sleep=delays.append)
    assert len(calls) == 1 and delays == []


def gemini_usage(input_tokens=500):
    return SimpleNamespace(total_input_tokens=input_tokens, total_output_tokens=2,
                           total_thought_tokens=0, total_tool_use_tokens=0)


def test_gemini_non_completed_status_is_created_once_and_carries_usage():
    created = []
    pending = SimpleNamespace(id="i7", status="in_progress", output_text="", usage=None)
    ended = SimpleNamespace(id="i7", status="incomplete", output_text="",
                            usage=gemini_usage(400))
    stub = SimpleNamespace(interactions=SimpleNamespace(
        create=lambda **request: created.append(request) or pending,
        get=lambda interaction_id: ended))
    client = GeminiClient(client=stub, poll_seconds=0.0, sleep=lambda seconds: None)
    with pytest.raises(InteractionFailedError, match="incomplete") as raised:
        client.answer({"model": "m", "input": [], "background": True})
    assert len(created) == 1
    error = raised.value
    assert (error.interaction_id, error.status) == ("i7", "incomplete")
    assert (error.input_tokens, error.output_tokens) == (400, 2)


def test_gemini_transient_create_error_is_retried_but_a_client_error_is_not():
    attempts, delays = [], []
    finished = SimpleNamespace(id="i2", status="completed", output_text="C", usage=gemini_usage())

    def flaky_create(**request):
        attempts.append(1)
        if len(attempts) == 1:
            raise StatusError(503)
        return finished

    stub = SimpleNamespace(interactions=SimpleNamespace(create=flaky_create))
    client = GeminiClient(client=stub, poll_seconds=0.0, sleep=delays.append)
    assert client.answer({"model": "m", "input": []}).text == "C"
    assert len(attempts) == 2 and len(delays) == 1

    rejected = []
    stub.interactions.create = lambda **request: rejected.append(1) or (_ for _ in ()).throw(
        StatusError(400))
    with pytest.raises(StatusError):
        client.answer({"model": "m", "input": []})
    assert len(rejected) == 1


VIDEO_INPUT = [{"type": "video", "uri": "files/1", "mime_type": "video/mp4"},
               {"type": "text", "text": "question"}]


@pytest.mark.parametrize("usage", [None, gemini_usage(0)])
def test_gemini_completed_media_request_without_billed_input_is_an_error(usage):
    finished = SimpleNamespace(id="i3", status="completed", output_text="A", usage=usage)
    stub = SimpleNamespace(interactions=SimpleNamespace(create=lambda **request: finished))
    client = GeminiClient(client=stub, poll_seconds=0.0, sleep=lambda seconds: None)
    with pytest.raises(InteractionFailedError, match="i3"):
        client.answer({"model": "m", "input": VIDEO_INPUT})


def test_gemini_upload_gives_up_after_the_processing_deadline(monkeypatch):
    import codec.models as models

    processing = SimpleNamespace(name="files/1", state=SimpleNamespace(name="PROCESSING"))
    stub = SimpleNamespace(files=SimpleNamespace(upload=lambda file: processing,
                                                 get=lambda name: processing))
    clock = {"now": 0.0}
    monkeypatch.setattr(models.time, "monotonic", lambda: clock["now"])

    def advance(seconds):
        clock["now"] += 100.0

    client = GeminiClient(client=stub, poll_seconds=1.0, sleep=advance)
    with pytest.raises(TimeoutError, match="files/1"):
        client.upload_video("video.mp4")
    assert clock["now"] <= models.GEMINI_UPLOAD_TIMEOUT_S + 100.0


def test_genai_client_has_an_http_timeout_and_no_sdk_retries(monkeypatch):
    import codec.models as models

    for name in ("GOOGLE_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_CLOUD_PROJECT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-used")
    client = models._genai_client()
    # The interactions client is built from the parent's HttpOptions; inspect what it got.
    configuration = client.interactions.sdk_configuration
    assert configuration.timeout_ms == models.GEMINI_HTTP_TIMEOUT_MS == 120_000
    assert configuration.retry_config.max_retries == 0
    assert models.GEMINI_POLL_TIMEOUT_S == 1800.0


class TransportError(Exception):
    pass


class ReadTimeout(TransportError):
    pass


class ConnectTimeout(TransportError):
    pass


class APITimeoutError(APIConnectionError):
    pass


def test_a_read_timeout_after_the_request_was_sent_is_not_retried():
    # Named like the httpx2 and google-genai classes; classification goes by class name.
    def wrapped(cause):
        error = APITimeoutError("timed out")
        error.__cause__ = cause
        return error

    assert not is_transient_error(ReadTimeout("read timed out"))
    assert not is_transient_error(wrapped(ReadTimeout("read timed out")))
    assert not is_transient_error(APITimeoutError("timed out, cause unknown"))
    assert is_transient_error(wrapped(ConnectTimeout("connect timed out")))
    assert is_transient_error(TransportError("connection refused"))


def test_gemini_poll_error_keeps_the_interaction_id_and_never_re_creates():
    created = []
    pending = SimpleNamespace(id="i9", status="in_progress", output_text="", usage=None)

    def broken_get(interaction_id):
        raise StatusError(404)

    stub = SimpleNamespace(interactions=SimpleNamespace(
        create=lambda **request: created.append(request) or pending, get=broken_get))
    client = GeminiClient(client=stub, poll_seconds=0.0, sleep=lambda seconds: None)
    with pytest.raises(InteractionFailedError, match="i9") as raised:
        client.answer({"model": "m", "input": [], "background": True})
    assert raised.value.interaction_id == "i9" and len(created) == 1


def test_gemini_poll_timeout_cancels_the_interaction_and_swallows_a_cancel_failure(
        monkeypatch, caplog):
    import codec.models as models

    pending = SimpleNamespace(id="i5", status="in_progress", output_text="", usage=None)
    cancelled = []
    stub = SimpleNamespace(interactions=SimpleNamespace(
        create=lambda **request: pending, get=lambda interaction_id: pending,
        cancel=lambda interaction_id: cancelled.append(interaction_id)))
    clock = {"now": 0.0}
    monkeypatch.setattr(models.time, "monotonic", lambda: clock["now"])

    def advance(seconds):
        clock["now"] += 1000.0

    client = GeminiClient(client=stub, poll_seconds=1.0, sleep=advance)
    with pytest.raises(InteractionFailedError, match="i5"):
        client.answer({"model": "m", "input": [], "background": True})
    assert cancelled == ["i5"]

    def broken_cancel(interaction_id):
        raise StatusError(500)

    stub.interactions.cancel = broken_cancel
    clock["now"] = 0.0
    with caplog.at_level("WARNING"), pytest.raises(InteractionFailedError, match="i5"):
        client.answer({"model": "m", "input": [], "background": True})
    assert "cancel" in caplog.text and "i5" in caplog.text


def test_gemini_client_always_creates_background_interactions():
    created = []
    finished = SimpleNamespace(id="i6", status="completed", output_text="A", usage=gemini_usage())
    stub = SimpleNamespace(interactions=SimpleNamespace(
        create=lambda **request: created.append(request) or finished))
    client = GeminiClient(client=stub, poll_seconds=0.0, sleep=lambda seconds: None)
    client.answer({"model": "m", "input": VIDEO_INPUT})
    assert created[0]["background"] is True
