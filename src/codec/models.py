"""Answer clients behind one interface: answer(request) -> ModelReply."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Protocol

from codec.render.claude import RenderedRequest

logger = logging.getLogger(__name__)

ANSWER_LETTERS = ("A", "B", "C", "D")
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": list(ANSWER_LETTERS)}},
    "required": ["answer"],
    "additionalProperties": False,
}
THINKING_OFF = {
    "claude-haiku-5-5": {"type": "disabled"},
    "claude-sonnet-5-5": {"type": "between_tools"},
}
ANSWER_MAX_TOKENS = 64
THINKING_MAX_TOKENS = 4096
LOCAL_MODEL = "local"
DEFAULT_LOCAL_BASE_URL = "http://127.0.0.1:8080/v1"
# Statuses that mean "keep polling"; every other status is terminal (google-genai 3.6.1 also
# has incomplete, budget_exceeded, requires_action, idle and requires_continuation).
GEMINI_PENDING_STATUSES = ("in_progress", "queued")
# Every Gemini request runs as a background interaction and this poll does the waiting. A static
# or agentic pass over a 30-60 min Video-MME video can take well over 10 min of server time under
# load; 30 min still bounds a stuck item while leaving room for the longest videos.
GEMINI_POLL_TIMEOUT_S = 1800.0
# google-genai 3.6.1 sets no read timeout on the interactions client unless HttpOptions has one.
GEMINI_HTTP_TIMEOUT_MS = 120_000
# One attempt means no SDK-level retries (google-genai turns attempts into max_retries =
# attempts - 1, and by default retries read timeouts, which could re-send a billed request).
# call_with_retries with is_transient_error is the only retry policy.
GEMINI_SDK_ATTEMPTS = 1
GEMINI_UPLOAD_TIMEOUT_S = 600.0
GEMINI_MEDIA_TYPES = frozenset({"video", "image", "audio", "document"})
TRANSIENT_STATUS_CODES = frozenset({408, 429})
TRANSIENT_ERROR_NAMES = frozenset({"APIConnectionError", "TransportError"})
# A read timeout means the request was sent and may have been accepted and billed.
SENT_TIMEOUT_NAMES = frozenset({"ReadTimeout"})
UNSENT_TIMEOUT_NAMES = frozenset({"ConnectTimeout", "PoolTimeout", "WriteTimeout"})
CLAUDE_MAX_RETRIES = 5
_LETTER_PATTERN = re.compile(r"\b([A-D])\b")


@dataclass(frozen=True)
class ModelReply:
    text: str
    input_tokens: int
    output_tokens: int
    raw: dict


class AnswerClient(Protocol):
    def answer(self, request: dict) -> ModelReply: ...


class BatchRunner(Protocol):
    def submit(self, requests: list[tuple[str, dict]]) -> str: ...

    def wait(self, batch_id: str) -> None: ...

    def results(self, batch_id: str) -> dict[str, ModelReply | str]: ...


def parse_letter(text: str | None) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict) and data.get("answer") in ANSWER_LETTERS:
        return data["answer"]
    match = _LETTER_PATTERN.search(stripped)
    return match.group(1) if match else None


def claude_params(
    rendered: RenderedRequest, model: str, *, thinking: bool = False, effort: str = "low"
) -> dict:
    params = {
        "model": model,
        "max_tokens": THINKING_MAX_TOKENS if thinking else ANSWER_MAX_TOKENS,
        "system": rendered.system,
        "messages": rendered.messages,
        "output_config": {
            "effort": effort,
            "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
        },
    }
    if not thinking:
        if model not in THINKING_OFF:
            raise ValueError(f"no thinking-off setting is known for {model}; add it to THINKING_OFF")
        params["thinking"] = THINKING_OFF[model]
    return params


def local_params(rendered: RenderedRequest) -> dict:
    return {"model": LOCAL_MODEL, "system": rendered.system, "messages": rendered.messages}


class InteractionFailedError(RuntimeError):
    """A Gemini interaction that was accepted (and may be billed) but gave no usable answer.

    Never retried: retrying would create, and pay for, a new interaction. Carries the
    interaction id and whatever usage the API reported so the caller can book the cost.
    """

    def __init__(self, interaction_id: str, status: str | None, input_tokens: int,
                 output_tokens: int, message: str):
        super().__init__(f"Gemini interaction {interaction_id}: {message}")
        self.interaction_id = interaction_id
        self.status = status
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


def is_transient_error(error: BaseException) -> bool:
    """True for errors raised before a request was accepted that are worth retrying:
    connection failures, connect timeouts, HTTP 408, 429 and 5xx. A read timeout (or an SDK
    timeout whose cause is unknown) is not: the request may already have been billed."""
    if isinstance(error, InteractionFailedError):
        return False
    chain, cause = [], error
    while cause is not None and len(chain) < 8:
        chain.append(cause)
        cause = cause.__cause__
    names = {cls.__name__ for link in chain for cls in type(link).__mro__}
    if names & SENT_TIMEOUT_NAMES:
        return False
    if "APITimeoutError" in names and not names & UNSENT_TIMEOUT_NAMES:
        return False
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "code", None)
    if isinstance(status, int):
        return status in TRANSIENT_STATUS_CODES or status >= 500
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    return any(cls.__name__ in TRANSIENT_ERROR_NAMES for cls in type(error).__mro__)


def call_with_retries[T](
    function: Callable[[], T],
    *,
    attempts: int = 4,
    first_delay_s: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call function, retrying only transient errors (is_transient_error) with backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return function()
        except Exception as error:
            if attempt == attempts or not is_transient_error(error):
                raise
            delay = first_delay_s * 2 ** (attempt - 1)
            logger.warning("attempt %d/%d failed (%s); retrying in %.0f s",
                           attempt, attempts, error, delay)
            sleep(delay)
    raise AssertionError("unreachable")


def _to_dict(value) -> dict:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return {"repr": repr(value)}


def _claude_reply(message) -> ModelReply:
    text = "".join(block.text for block in message.content if block.type == "text")
    return ModelReply(text, message.usage.input_tokens, message.usage.output_tokens,
                      _to_dict(message))


def _anthropic_client():
    import anthropic

    return anthropic.Anthropic(max_retries=CLAUDE_MAX_RETRIES)


class ClaudeClient:
    def __init__(self, client=None):
        self._client = client if client is not None else _anthropic_client()

    def answer(self, request: dict) -> ModelReply:
        return _claude_reply(self._client.messages.create(**request))

    def count_tokens(self, request: dict) -> int:
        return self._client.messages.count_tokens(
            model=request["model"], system=request["system"], messages=request["messages"]
        ).input_tokens


class ClaudeBatchRunner:
    def __init__(self, client=None, poll_seconds: float = 60.0, sleep=time.sleep):
        self._client = client if client is not None else _anthropic_client()
        self._poll_seconds = poll_seconds
        self._sleep = sleep

    def submit(self, requests: list[tuple[str, dict]]) -> str:
        from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
        from anthropic.types.messages.batch_create_params import Request

        batch = self._client.messages.batches.create(
            requests=[
                Request(custom_id=custom_id, params=MessageCreateParamsNonStreaming(**params))
                for custom_id, params in requests
            ]
        )
        logger.info("submitted batch %s with %d requests", batch.id, len(requests))
        return batch.id

    def wait(self, batch_id: str) -> None:
        while self._client.messages.batches.retrieve(batch_id).processing_status != "ended":
            self._sleep(self._poll_seconds)

    def results(self, batch_id: str) -> dict[str, ModelReply | str]:
        outcomes: dict[str, ModelReply | str] = {}
        for result in self._client.messages.batches.results(batch_id):
            if result.result.type == "succeeded":
                outcomes[result.custom_id] = _claude_reply(result.result.message)
            else:
                error = getattr(result.result, "error", None)
                outcomes[result.custom_id] = f"{result.result.type}: {_to_dict(error)}"
        return outcomes


def _gemini_usage_tokens(usage) -> tuple[int, int]:
    if usage is None:
        return 0, 0
    output_tokens = (
        (usage.total_output_tokens or 0)
        + (usage.total_thought_tokens or 0)
        + (usage.total_tool_use_tokens or 0)
    )
    return usage.total_input_tokens or 0, output_tokens


def _has_media(request: dict) -> bool:
    return any(isinstance(item, dict) and item.get("type") in GEMINI_MEDIA_TYPES
               for item in request.get("input") or ())


def _genai_client():
    from google import genai
    from google.genai import types

    return genai.Client(http_options=types.HttpOptions(
        timeout=GEMINI_HTTP_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=GEMINI_SDK_ATTEMPTS),
    ))


class GeminiClient:
    def __init__(self, client=None, poll_seconds: float = 5.0, sleep=time.sleep):
        self._client = client if client is not None else _genai_client()
        self._poll_seconds = poll_seconds
        self._sleep = sleep

    def answer(self, request: dict) -> ModelReply:
        """Create one interaction (retrying only transient errors before it is accepted), then
        poll it. Once created it is never re-created: a poll timeout (after a best-effort
        cancel), a non-completed status or a completed media request without billed input
        raises InteractionFailedError. Every request is sent with background=True so create
        returns fast and this bounded poll does the waiting (a synchronous call could outlast the
        HTTP timeout, and google-genai splits synchronous calls into hops that each bill input)."""
        request = {**request, "background": True}
        interaction = call_with_retries(partial(self._client.interactions.create, **request),
                                        sleep=self._sleep)
        if interaction.status in GEMINI_PENDING_STATUSES:
            deadline = time.monotonic() + GEMINI_POLL_TIMEOUT_S
            while interaction.status in GEMINI_PENDING_STATUSES:
                if time.monotonic() > deadline:
                    self._cancel(interaction.id)
                    raise InteractionFailedError(
                        interaction.id, interaction.status,
                        *_gemini_usage_tokens(getattr(interaction, "usage", None)),
                        f"still {interaction.status} after {GEMINI_POLL_TIMEOUT_S:.0f} s",
                    )
                self._sleep(self._poll_seconds)
                try:
                    interaction = call_with_retries(
                        partial(self._client.interactions.get, interaction.id), sleep=self._sleep)
                except Exception as error:
                    raise InteractionFailedError(
                        interaction.id, interaction.status, 0, 0,
                        f"polling failed: {type(error).__name__}: {error}",
                    ) from error
        status = getattr(interaction, "status", "completed")
        usage = getattr(interaction, "usage", None)
        input_tokens, output_tokens = _gemini_usage_tokens(usage)
        if status not in (None, "completed"):
            raise InteractionFailedError(interaction.id, status, input_tokens, output_tokens,
                                         f"ended with status {status}")
        if usage is None or (input_tokens == 0 and _has_media(request)):
            raise InteractionFailedError(interaction.id, status, input_tokens, output_tokens,
                                         "completed without billed input tokens; cost unknown")
        return ModelReply(interaction.output_text or "", input_tokens, output_tokens,
                          _to_dict(interaction))

    def _cancel(self, interaction_id: str) -> None:
        try:
            self._client.interactions.cancel(interaction_id)
        except Exception as error:
            logger.warning("could not cancel Gemini interaction %s: %s: %s", interaction_id,
                           type(error).__name__, error)

    def upload_video(self, path: str | Path) -> tuple[str, str]:
        uploaded = self._client.files.upload(file=str(path))
        deadline = time.monotonic() + GEMINI_UPLOAD_TIMEOUT_S
        while uploaded.state.name != "ACTIVE":
            if uploaded.state.name == "FAILED":
                raise RuntimeError(f"Gemini could not process {path}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"Gemini file {uploaded.name} for {path} still "
                                   f"{uploaded.state.name} after {GEMINI_UPLOAD_TIMEOUT_S:.0f} s")
            self._sleep(self._poll_seconds)
            uploaded = self._client.files.get(name=uploaded.name)
        return uploaded.uri, uploaded.mime_type


def claude_to_openai_messages(params: dict) -> list[dict]:
    messages = [{"role": "system", "content": params["system"]}]
    for message in params["messages"]:
        parts = []
        for block in message["content"]:
            if block["type"] == "text":
                parts.append({"type": "text", "text": block["text"]})
            elif block["type"] == "image":
                source = block["source"]
                url = f"data:{source['media_type']};base64,{source['data']}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            else:
                raise ValueError(f"unsupported content block type {block['type']!r}")
        messages.append({"role": message["role"], "content": parts})
    return messages


class LocalClient:
    """llama.cpp llama-server through its OpenAI-compatible endpoint (optional local tier)."""

    def __init__(self, base_url: str = DEFAULT_LOCAL_BASE_URL, client=None):
        if client is None:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key="local")
        self._client = client

    def answer(self, request: dict) -> ModelReply:
        response = self._client.chat.completions.create(
            model=LOCAL_MODEL, messages=claude_to_openai_messages(request),
            temperature=0, max_tokens=8,
        )
        usage = response.usage
        return ModelReply(
            response.choices[0].message.content or "",
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
            _to_dict(response),
        )


@dataclass
class FakeClient:
    reply_text: str | Callable[[dict], str] = "A"
    input_tokens: int = 100
    output_tokens: int = 5
    requests: list[dict] = field(default_factory=list)

    def answer(self, request: dict) -> ModelReply:
        self.requests.append(request)
        text = self.reply_text(request) if callable(self.reply_text) else self.reply_text
        return ModelReply(text, self.input_tokens, self.output_tokens, {"fake": True})


@dataclass
class FakeBatchRunner:
    client: FakeClient
    batches: dict[str, dict[str, ModelReply]] = field(default_factory=dict)

    def submit(self, requests: list[tuple[str, dict]]) -> str:
        batch_id = f"fakebatch{len(self.batches)}"
        self.batches[batch_id] = {cid: self.client.answer(params) for cid, params in requests}
        return batch_id

    def wait(self, batch_id: str) -> None:
        return None

    def results(self, batch_id: str) -> dict[str, ModelReply | str]:
        return dict(self.batches[batch_id])


def default_clients(
    providers: Iterable[str], local_base_url: str = DEFAULT_LOCAL_BASE_URL
) -> dict[str, AnswerClient]:
    factories = {
        "claude": ClaudeClient,
        "gemini": GeminiClient,
        "local": lambda: LocalClient(local_base_url),
    }
    providers = set(providers)
    unknown = providers - set(factories)
    if unknown:
        raise ValueError(f"unknown providers: {sorted(unknown)}")
    return {provider: factories[provider]() for provider in sorted(providers)}


def default_batch_runner() -> ClaudeBatchRunner:
    return ClaudeBatchRunner()
