"""Experiment runner: render each arm's requests, price them, refuse to overspend, call models,
score the answers, and log every request and response so a rerun resumes without paying twice."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import pandas as pd

from codec.baselines import (
    RULE_PRESETS,
    estimate_gemini_static_tokens,
    estimate_transcript_tokens,
    estimate_uniform_tokens,
    gemini_agentic_input,
    gemini_static_input,
    question_only_request,
    transcript_only_request,
    uniform_frames_request,
)
from codec.container import ImageLoader, read_vcf
from codec.data.videomme import SLICE_NAMES, SLICE_SEED, slice_hash
from codec.elements import Manifest
from codec.models import (
    AnswerClient,
    BatchRunner,
    InteractionFailedError,
    ModelReply,
    claude_params,
    local_params,
    parse_letter,
)
from codec.render.claude import RenderedRequest, estimate_claude_codec_tokens, render_claude
from codec.render.common import prompt_overhead_tokens
from codec.render.gemini import estimate_gemini_codec_tokens, render_gemini
from codec.video import VideoInfo, probe

logger = logging.getLogger(__name__)

ARM_KINDS = frozenset({
    "question_only", "codec", "uniform_frames", "uniform_frames_transcript",
    "transcript_only", "gemini_static", "gemini_agentic",
})
GEMINI_NATIVE_KINDS = frozenset({"gemini_static", "gemini_agentic"})
CLAUDE_FORMAT_ONLY_KINDS = frozenset({
    "question_only", "uniform_frames", "uniform_frames_transcript", "transcript_only",
})
UNIFORM_KINDS = frozenset({"uniform_frames", "uniform_frames_transcript"})
PROVIDERS = frozenset({"claude", "gemini", "local"})
NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,48}$")
HAIKU_MODEL = "claude-haiku-5-5"
HAIKU_PROMPT_LIMIT = 100_000
MAX_BATCH_REQUESTS = 10_000
MAX_BATCH_BYTES = 200 * 1024 * 1024
GEMINI_GENERATION_CONFIG = {"thinking_level": "minimal"}
REDACT_MIN_CHARS = 256
GEMINI_UPLOAD_CACHE_NAME = "gemini_uploads.json"
PLAN_NAME = "plan.json"
# Gemini deletes uploaded files after 48 h; reuse one only while 2 h of that lifetime remain.
GEMINI_UPLOAD_REUSE_S = 46 * 3600


@dataclass(frozen=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float
    long_prompt_threshold: int | None = None
    long_input_per_mtok: float | None = None
    long_output_per_mtok: float | None = None


# Per million tokens, standard (non-batch) rates, from docs/research/api-facts.md and
# costs-and-baselines.md (2026-12-01). Gemini audio input on 3.1-flash-lite is $0.50;
# the static arms send frames only.
PRICES = {
    "claude-haiku-5-5": Price(0.10, 0.50, 100_000, 0.50, 2.50),
    "claude-sonnet-5-5": Price(2.00, 10.00),
    "gemini-3.1-flash-lite": Price(0.25, 1.50),
    "gemini-3.5-flash-lite": Price(0.30, 2.50),
    "local": Price(0.0, 0.0),
}
BATCH_DISCOUNT = 0.5


def request_usd(model: str, input_tokens: int, output_tokens: int, *, batch: bool) -> float:
    price = PRICES[model]
    input_rate, output_rate = price.input_per_mtok, price.output_per_mtok
    if price.long_prompt_threshold is not None and input_tokens > price.long_prompt_threshold:
        input_rate, output_rate = price.long_input_per_mtok, price.long_output_per_mtok
    usd = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
    return usd * BATCH_DISCOUNT if batch else usd


@dataclass(frozen=True)
class ArmConfig:
    name: str
    kind: str
    provider: str
    model: str
    family: str
    budget_tokens: int = 0
    rules: str = "default"
    n_frames: int = 0
    max_side: int = 512
    image_max_side: int = 768
    fps: float | None = None
    resolution: str | None = None
    batch: bool = False
    thinking: bool = False
    repeats: int = 1
    max_questions: int | None = None
    durations: tuple[str, ...] = ("short", "medium", "long")
    est_output_tokens: int = 30
    est_usd_per_question: float | None = None
    notes: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> ArmConfig:
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"arm {data.get('name')!r}: unknown keys {sorted(unknown)}")
        values = dict(data)
        if "durations" in values:
            values["durations"] = tuple(values["durations"])
        arm = cls(**values)
        arm.validate()
        return arm

    def validate(self) -> None:
        problems = []
        if not NAME_PATTERN.match(self.name):
            problems.append("name must match [A-Za-z0-9_-]{1,48}")
        if self.kind not in ARM_KINDS:
            problems.append(f"kind {self.kind!r} is not one of {sorted(ARM_KINDS)}")
        if self.provider not in PROVIDERS:
            problems.append(f"provider {self.provider!r} is not one of {sorted(PROVIDERS)}")
        if self.model not in PRICES:
            problems.append(f"no price for model {self.model!r}")
        if self.kind in GEMINI_NATIVE_KINDS and self.provider != "gemini":
            problems.append(f"kind {self.kind} needs provider gemini")
        if self.kind in CLAUDE_FORMAT_ONLY_KINDS and self.provider == "gemini":
            problems.append(f"kind {self.kind} is built for claude or local")
        if self.batch and self.provider != "claude":
            problems.append("batch is only supported for provider claude")
        if self.thinking and self.provider != "claude":
            problems.append("thinking is only supported for provider claude")
        if self.kind == "gemini_agentic" and self.est_usd_per_question is None:
            problems.append("gemini_agentic needs est_usd_per_question (set it from the pilot)")
        if self.kind in UNIFORM_KINDS and self.n_frames <= 0:
            problems.append("uniform arms need n_frames > 0")
        if self.kind == "codec" and self.rules not in RULE_PRESETS:
            problems.append(f"rules {self.rules!r} is not one of {sorted(RULE_PRESETS)}")
        if self.repeats < 1:
            problems.append("repeats must be at least 1")
        if problems:
            raise ValueError(f"arm {self.name!r}: " + "; ".join(problems))


@dataclass(frozen=True)
class BenchConfig:
    name: str
    slice: str
    max_usd: float
    arms: tuple[ArmConfig, ...]


def load_config(path: str | Path) -> BenchConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    arms = tuple(ArmConfig.from_dict(arm) for arm in data["arms"])
    names = [arm.name for arm in arms]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate arm names: {duplicates}")
    if data["slice"] not in SLICE_NAMES:
        raise ValueError(f"slice {data['slice']!r} is not one of {SLICE_NAMES}")
    if not NAME_PATTERN.match(data["name"]):
        raise ValueError("config name must match [A-Za-z0-9_-]{1,48}")
    max_usd = float(data["max_usd"])
    if max_usd <= 0:
        raise ValueError("max_usd must be positive")
    return BenchConfig(name=data["name"], slice=data["slice"], max_usd=max_usd, arms=arms)


@dataclass(frozen=True)
class RunPaths:
    vcf_dir: Path
    video_dir: Path


class SliceChangedError(RuntimeError):
    pass


class BudgetExceededError(RuntimeError):
    pass


@dataclass
class RunSummary:
    estimated_usd: float
    per_arm_usd: dict[str, float]
    pending_requests: int
    completed_now: int = 0
    errors_now: int = 0


@dataclass(frozen=True)
class PendingRequest:
    custom_id: str
    repeat: int
    row: dict
    est_input_tokens: int


def check_slice(out_dir: Path, slice_name: str, questions: pd.DataFrame) -> None:
    record_path = out_dir / "slice.json"
    current = {"slice": slice_name, "hash": slice_hash(questions), "questions": len(questions)}
    if record_path.exists():
        recorded = json.loads(record_path.read_text(encoding="utf-8"))
        if recorded != current:
            raise SliceChangedError(
                f"{out_dir} holds results for {recorded}, but the current slice is {current}; "
                "use a new output directory"
            )
        return
    record_path.write_text(json.dumps(current, indent=1), encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    """Parse a JSON-lines log. A truncated last line (a crash mid-write) is skipped with a
    warning; an unparseable line anywhere else raises json.JSONDecodeError."""
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for number, line in enumerate(lines, start=1):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if number != len(lines):
                raise
            logger.warning("%s: skipping truncated last line %d: %.80s", path, number, line)
    return rows


def _repair_truncated_tail(path: Path) -> None:
    """Cut an unparseable, unterminated last line so appended rows start on a fresh line."""
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    if not text or text.endswith("\n"):
        return
    head, _, tail = text.rpartition("\n")
    try:
        json.loads(tail)
    except json.JSONDecodeError:
        logger.warning("%s: removing truncated last line: %.80s", path, tail)
        path.write_text(head + "\n" if head else "", encoding="utf-8")
        return
    path.write_text(text + "\n", encoding="utf-8")


def _write_json_atomically(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def write_plan(out_dir: Path, config: BenchConfig, questions: pd.DataFrame) -> None:
    """Record each arm's expected request count and settings in plan.json for the report.
    Arms from earlier configs in the same run directory are kept; this config's arms replace
    their entries."""
    path = out_dir / PLAN_NAME
    plan = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for arm in config.arms:
        plan[arm.name] = {"expected_requests": len(arm_rows(arm, questions)) * arm.repeats,
                          "config": asdict(arm)}
    _write_json_atomically(path, plan)


def arm_rows(arm: ArmConfig, questions: pd.DataFrame) -> list[dict]:
    rows = questions[questions.duration.isin(arm.durations)]
    if arm.max_questions is not None and len(rows) > arm.max_questions:
        videos = sorted(rows.videoID.unique())
        random.Random(SLICE_SEED).shuffle(videos)
        questions_per_video = rows.groupby("videoID").size()
        chosen, count = [], 0
        for video in videos:
            if count >= arm.max_questions:
                break
            chosen.append(video)
            count += int(questions_per_video[video])
        rows = rows[rows.videoID.isin(chosen)]
    return rows.sort_values("question_id").to_dict("records")


def redact_images(value):
    if isinstance(value, dict):
        redacted = {}
        for key, item in value.items():
            if key == "data" and isinstance(item, str) and len(item) > REDACT_MIN_CHARS:
                digest = hashlib.sha256(item.encode("ascii")).hexdigest()
                redacted[key] = f"sha256:{digest} chars:{len(item)}"
            else:
                redacted[key] = redact_images(item)
        return redacted
    if isinstance(value, list):
        return [redact_images(item) for item in value]
    return value


def estimate_request_usd(arm: ArmConfig, est_input_tokens: int) -> float:
    if arm.kind == "gemini_agentic":
        return float(arm.est_usd_per_question)
    return request_usd(arm.model, est_input_tokens, arm.est_output_tokens, batch=arm.batch)


class RequestFactory:
    """Builds and estimates provider requests for one (arm, question) pair, caching per video."""

    def __init__(self, paths: RunPaths, gemini_uploader=None,
                 upload_cache_path: Path | None = None):
        self.paths = paths
        self.gemini_uploader = gemini_uploader
        self.upload_cache_path = upload_cache_path
        self._encoded: dict[str, tuple[Manifest, ImageLoader]] = {}
        self._info: dict[str, VideoInfo] = {}
        self._uploads: dict[str, dict] = {}
        if upload_cache_path is not None and upload_cache_path.exists():
            self._uploads = json.loads(upload_cache_path.read_text(encoding="utf-8"))

    def video_path(self, video_key: str) -> Path:
        path = self.paths.video_dir / f"{video_key}.mp4"
        if not path.exists():
            raise FileNotFoundError(f"missing video {path}; run `codec data fetch`")
        return path

    def encoded(self, video_key: str) -> tuple[Manifest, ImageLoader]:
        if video_key not in self._encoded:
            path = self.paths.vcf_dir / f"{video_key}.vcf"
            if not path.exists():
                raise FileNotFoundError(f"missing encode {path}; run `codec encode-dir`")
            self._encoded[video_key] = read_vcf(path)
        return self._encoded[video_key]

    def info(self, video_key: str) -> VideoInfo:
        if video_key not in self._info:
            self._info[video_key] = probe(self.video_path(video_key))
        return self._info[video_key]

    def upload(self, video_key: str) -> tuple[str, str]:
        if self.gemini_uploader is None:
            raise RuntimeError("Gemini native arms need a gemini_uploader")
        cached = self._uploads.get(video_key)
        if cached is None or cached["expires_at"] <= time.time():
            uri, mime_type = self.gemini_uploader(self.video_path(video_key))
            uploaded_at = time.time()
            cached = {"uri": uri, "mime_type": mime_type, "uploaded_at": uploaded_at,
                      "expires_at": uploaded_at + GEMINI_UPLOAD_REUSE_S}
            self._uploads[video_key] = cached
            self._save_uploads()
        return cached["uri"], cached["mime_type"]

    def forget_upload_if_named(self, video_key: str, message: str) -> None:
        """Drop the cached upload of video_key when an error message names its file, so a
        file the server already deleted is uploaded again on the next run."""
        cached = self._uploads.get(video_key)
        if cached is None:
            return
        uri = cached["uri"]
        file_name = "files/" + uri.rsplit("files/", 1)[1] if "files/" in uri else uri
        if uri in message or file_name in message:
            logger.warning("dropping cached Gemini upload %s for %s", uri, video_key)
            del self._uploads[video_key]
            self._save_uploads()

    def _save_uploads(self) -> None:
        if self.upload_cache_path is not None:
            _write_json_atomically(self.upload_cache_path, self._uploads)

    def estimate_tokens(self, arm: ArmConfig, row: dict) -> int:
        video_key, question, options = row["videoID"], row["question"], list(row["options"])
        overhead = prompt_overhead_tokens(question, options)
        rules = RULE_PRESETS.get(arm.rules)
        if arm.kind == "question_only":
            return overhead
        if arm.kind == "codec":
            manifest, _ = self.encoded(video_key)
            if arm.provider == "gemini":
                content = estimate_gemini_codec_tokens(
                    manifest, arm.budget_tokens, image_resolution=arm.resolution or "low",
                    rules=rules,
                )
            else:
                content = estimate_claude_codec_tokens(
                    manifest, arm.budget_tokens, image_max_side=arm.image_max_side, rules=rules
                )
            return content + overhead
        if arm.kind in UNIFORM_KINDS:
            info = self.info(video_key)
            content = estimate_uniform_tokens(info.width, info.height, info.duration_s,
                                              arm.n_frames, arm.max_side)
            if arm.kind == "uniform_frames_transcript":
                content += estimate_transcript_tokens(self.encoded(video_key)[0].speech_elements())
            return content + overhead
        if arm.kind == "transcript_only":
            transcript = self.encoded(video_key)[0].speech_elements()
            return estimate_transcript_tokens(transcript) + overhead
        if arm.kind == "gemini_static":
            duration = self.info(video_key).duration_s
            return estimate_gemini_static_tokens(duration, fps=arm.fps,
                                                 resolution=arm.resolution) + overhead
        self.video_path(video_key)  # gemini_agentic: fail fast on a missing video
        return 0  # gemini_agentic: priced per question from the pilot

    def build(self, arm: ArmConfig, row: dict) -> dict:
        video_key, question, options = row["videoID"], row["question"], list(row["options"])
        if arm.kind in GEMINI_NATIVE_KINDS:
            uri, mime_type = self.upload(video_key)
            if arm.kind == "gemini_static":
                items = gemini_static_input(uri, mime_type, question, options, fps=arm.fps,
                                            resolution=arm.resolution)
            else:
                items = gemini_agentic_input(uri, mime_type, question, options)
            return self._gemini_request(arm, items)
        if arm.kind == "codec" and arm.provider == "gemini":
            manifest, load_image = self.encoded(video_key)
            rendered = render_gemini(
                manifest, load_image, arm.budget_tokens, question, options,
                image_resolution=arm.resolution or "low", image_max_side=arm.image_max_side,
                rules=RULE_PRESETS[arm.rules],
            )
            return self._gemini_request(arm, rendered.input)
        rendered = self._render_claude_format(arm, video_key, question, options)
        if arm.provider == "local":
            return local_params(rendered)
        return claude_params(rendered, arm.model, thinking=arm.thinking)

    def _render_claude_format(
        self, arm: ArmConfig, video_key: str, question: str, options: list[str]
    ) -> RenderedRequest:
        if arm.kind == "question_only":
            return question_only_request(question, options)
        if arm.kind == "codec":
            manifest, load_image = self.encoded(video_key)
            return render_claude(manifest, load_image, arm.budget_tokens, question, options,
                                 image_max_side=arm.image_max_side,
                                 rules=RULE_PRESETS[arm.rules])
        if arm.kind in UNIFORM_KINDS:
            info = self.info(video_key)
            transcript = (
                self.encoded(video_key)[0].speech_elements()
                if arm.kind == "uniform_frames_transcript" else ()
            )
            return uniform_frames_request(self.video_path(video_key), info.duration_s,
                                          arm.n_frames, arm.max_side, question, options,
                                          transcript=transcript)
        if arm.kind == "transcript_only":
            return transcript_only_request(self.encoded(video_key)[0].speech_elements(),
                                           question, options)
        raise ValueError(f"arm kind {arm.kind} has no Claude-format renderer")

    @staticmethod
    def _gemini_request(arm: ArmConfig, items: list[dict]) -> dict:
        # Always background: create returns at once and GeminiClient's bounded poll waits, so
        # a slow request never hits the HTTP timeout and the SDK never re-sends a paid call.
        return {"model": arm.model, "input": items,
                "generation_config": dict(GEMINI_GENERATION_CONFIG), "background": True}


class ResultStore:
    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.results_path = out_dir / "results.jsonl"
        self.errors_path = out_dir / "errors.jsonl"
        self.raw_dir = out_dir / "raw"
        _repair_truncated_tail(self.results_path)
        _repair_truncated_tail(self.errors_path)
        # Failed interactions that the API billed carry a "usd" too, so they count as spend.
        self.spent_usd = (sum(row["usd"] for row in self.rows())
                          + sum(entry.get("usd", 0.0) for entry in read_jsonl(self.errors_path)))

    def rows(self) -> list[dict]:
        return read_jsonl(self.results_path)

    def completed(self) -> set[tuple[str, str]]:
        return {(row["arm"], row["custom_id"]) for row in self.rows()}

    def _write_raw(self, arm_name: str, custom_id: str, suffix: str, payload: dict) -> None:
        path = self.raw_dir / arm_name / f"{custom_id}.{suffix}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=1, default=str), encoding="utf-8")

    def write_request(self, arm_name: str, custom_id: str, request: dict) -> None:
        self._write_raw(arm_name, custom_id, "request", redact_images(request))

    def record(self, arm: ArmConfig, item: PendingRequest, reply: ModelReply,
               latency_s: float | None) -> dict:
        self._write_raw(arm.name, item.custom_id, "response", {"text": reply.text, "raw": reply.raw})
        row = item.row
        letter = parse_letter(reply.text)
        usd = request_usd(arm.model, reply.input_tokens, reply.output_tokens, batch=arm.batch)
        result = {
            "question_id": row["question_id"], "custom_id": item.custom_id,
            "repeat": item.repeat, "video_id": row["video_id"], "videoID": row["videoID"],
            "duration": row["duration"], "domain": row["domain"], "task_type": row["task_type"],
            "answer": row["answer"], "arm": arm.name, "family": arm.family, "kind": arm.kind,
            "provider": arm.provider, "model": arm.model, "budget_tokens": arm.budget_tokens,
            "rules": arm.rules, "image_max_side": arm.image_max_side,
            "letter": letter, "correct": letter == row["answer"],
            "input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
            "est_input_tokens": item.est_input_tokens, "usd": round(usd, 8),
            "latency_s": latency_s,
        }
        with self.results_path.open("a", encoding="utf-8") as results_file:
            results_file.write(json.dumps(result) + "\n")
        self.spent_usd += result["usd"]
        return result

    def record_error(self, arm_name: str, custom_id: str, message: str, **details) -> None:
        entry = {"arm": arm_name, "custom_id": custom_id, "error": message, "time": time.time(),
                 **details}
        with self.errors_path.open("a", encoding="utf-8") as errors_file:
            errors_file.write(json.dumps(entry) + "\n")
        self.spent_usd += entry.get("usd", 0.0)
        logger.warning("%s %s failed: %s", arm_name, custom_id, message)

    def record_failed_interaction(self, arm: ArmConfig, item: PendingRequest,
                                  error: InteractionFailedError) -> None:
        """Book a failed interaction's cost: the reported usage, or, when the API reported no
        input tokens (usage unknown), the arm's estimate with usd_estimated true."""
        usage_known = error.input_tokens > 0
        if usage_known:
            usd = request_usd(arm.model, error.input_tokens, error.output_tokens, batch=arm.batch)
        else:
            usd = estimate_request_usd(arm, item.est_input_tokens)
        self.record_error(arm.name, item.custom_id, f"{type(error).__name__}: {error}",
                          interaction_id=error.interaction_id, status=error.status,
                          input_tokens=error.input_tokens, output_tokens=error.output_tokens,
                          usd=round(usd, 8), usd_estimated=not usage_known)


class BatchLedger:
    """Submitted batch ids per arm, written before waiting so a crash never pays twice."""

    def __init__(self, path: Path):
        self.path = path
        self.entries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []

    def uncollected(self) -> list[dict]:
        return [entry for entry in self.entries if not entry["collected"]]

    def add(self, batch_id: str, custom_ids: list[str]) -> None:
        self.entries.append({"batch_id": batch_id, "custom_ids": custom_ids,
                             "collected": False, "submitted_at": time.time()})
        self._save()

    def mark_collected(self, batch_id: str) -> None:
        for entry in self.entries:
            if entry["batch_id"] == batch_id:
                entry["collected"] = True
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.entries, indent=1), encoding="utf-8")


def _stop_if_over_budget(store: ResultStore, max_usd: float) -> None:
    if store.spent_usd > max_usd:
        raise BudgetExceededError(
            f"recorded spend ${store.spent_usd:.2f} passed max_usd ${max_usd:.2f}; stopping"
        )


def _build_or_record(arm, item, factory, store, summary) -> dict | None:
    """Build and log one request; on failure record an error row and return None."""
    try:
        request = factory.build(arm, item.row)
        store.write_request(arm.name, item.custom_id, request)
    except Exception as error:
        message = f"building the request failed: {type(error).__name__}: {error}"
        store.record_error(arm.name, item.custom_id, message)
        factory.forget_upload_if_named(item.row["videoID"], message)
        summary.errors_now += 1
        return None
    return request


def _run_sequential(arm, pending, factory, store, client, max_usd, summary) -> None:
    # No retry here: the clients retry transient errors themselves (the Anthropic and OpenAI
    # SDKs internally, GeminiClient around interactions.create only), so a retry at this level
    # could pay twice for a request the API already accepted.
    for item in pending:
        request = _build_or_record(arm, item, factory, store, summary)
        if request is None:
            continue
        started = time.perf_counter()
        try:
            reply = client.answer(request)
        except InteractionFailedError as error:
            store.record_failed_interaction(arm, item, error)
            summary.errors_now += 1
            _stop_if_over_budget(store, max_usd)
            continue
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            store.record_error(arm.name, item.custom_id, message)
            factory.forget_upload_if_named(item.row["videoID"], message)
            summary.errors_now += 1
            continue
        store.record(arm, item, reply, latency_s=round(time.perf_counter() - started, 3))
        summary.completed_now += 1
        _stop_if_over_budget(store, max_usd)


def _collect(arm, batch_id, by_id, store, batch_runner, summary) -> set[str]:
    recorded = set()
    for custom_id, outcome in batch_runner.results(batch_id).items():
        item = by_id.get(custom_id)
        if item is None:
            logger.info("batch %s: %s is already recorded or no longer pending", batch_id, custom_id)
            continue
        if isinstance(outcome, ModelReply):
            store.record(arm, item, outcome, latency_s=None)
            recorded.add(custom_id)
            summary.completed_now += 1
        else:
            store.record_error(arm.name, custom_id, outcome)
            summary.errors_now += 1
    return recorded


def _run_batched(arm, pending, factory, store, batch_runner, max_usd, summary) -> None:
    ledger = BatchLedger(store.out_dir / "batches" / f"{arm.name}.json")
    by_id = {item.custom_id: item for item in pending}
    recorded: set[str] = set()
    for entry in ledger.uncollected():
        batch_runner.wait(entry["batch_id"])
        recorded |= _collect(arm, entry["batch_id"], by_id, store, batch_runner, summary)
        ledger.mark_collected(entry["batch_id"])

    def submit_and_collect(chunk: list[tuple[str, dict]]) -> None:
        batch_id = batch_runner.submit(chunk)
        ledger.add(batch_id, [custom_id for custom_id, _ in chunk])
        batch_runner.wait(batch_id)
        _collect(arm, batch_id, by_id, store, batch_runner, summary)
        ledger.mark_collected(batch_id)
        _stop_if_over_budget(store, max_usd)

    chunk: list[tuple[str, dict]] = []
    chunk_bytes = 0
    for item in pending:
        if item.custom_id in recorded:
            continue
        request = _build_or_record(arm, item, factory, store, summary)
        if request is None:
            continue
        size = len(json.dumps(request))
        if chunk and (len(chunk) >= MAX_BATCH_REQUESTS or chunk_bytes + size > MAX_BATCH_BYTES):
            submit_and_collect(chunk)
            chunk, chunk_bytes = [], 0
        chunk.append((item.custom_id, request))
        chunk_bytes += size
    if chunk:
        submit_and_collect(chunk)


def _check_clients(config: BenchConfig, clients, batch_runner) -> None:
    for arm in config.arms:
        if arm.batch and batch_runner is None:
            raise ValueError(f"arm {arm.name} uses batches but no batch_runner was given")
        if not arm.batch and arm.provider not in (clients or {}):
            raise ValueError(f"arm {arm.name} needs a {arm.provider} client")


def run(
    config: BenchConfig,
    questions: pd.DataFrame,
    out_dir: str | Path,
    *,
    paths: RunPaths,
    clients: Mapping[str, AnswerClient] | None = None,
    batch_runner: BatchRunner | None = None,
    gemini_uploader: Callable[[Path], tuple[str, str]] | None = None,
    dry_run: bool = False,
) -> RunSummary:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    check_slice(out_dir, config.slice, questions)
    write_plan(out_dir, config, questions)
    store = ResultStore(out_dir)
    done = store.completed()
    factory = RequestFactory(paths, gemini_uploader, out_dir / GEMINI_UPLOAD_CACHE_NAME)

    plan: list[tuple[ArmConfig, list[PendingRequest]]] = []
    per_arm_usd: dict[str, float] = {}
    for arm in config.arms:
        pending: list[PendingRequest] = []
        arm_usd = 0.0
        for row in arm_rows(arm, questions):
            for repeat in range(arm.repeats):
                custom_id = f"{row['question_id']}-r{repeat}"
                if (arm.name, custom_id) in done:
                    continue
                est_input_tokens = factory.estimate_tokens(arm, row)
                if arm.model == HAIKU_MODEL and est_input_tokens > HAIKU_PROMPT_LIMIT:
                    raise ValueError(
                        f"arm {arm.name} {custom_id}: about {est_input_tokens} input tokens is "
                        f"over Haiku's {HAIKU_PROMPT_LIMIT}-token price cliff"
                    )
                arm_usd += estimate_request_usd(arm, est_input_tokens)
                pending.append(PendingRequest(custom_id, repeat, row, est_input_tokens))
        per_arm_usd[arm.name] = round(arm_usd, 4)
        plan.append((arm, pending))

    estimated = sum(per_arm_usd.values())
    summary = RunSummary(estimated, per_arm_usd, sum(len(pending) for _, pending in plan))
    if store.spent_usd + estimated > config.max_usd:
        raise BudgetExceededError(
            f"already spent ${store.spent_usd:.2f} plus estimated ${estimated:.2f} exceeds "
            f"max_usd ${config.max_usd:.2f}; per arm: {per_arm_usd}"
        )
    if dry_run:
        return summary
    _check_clients(config, clients, batch_runner)
    for arm, pending in plan:
        if not pending:
            continue
        logger.info("arm %s: %d requests, estimated $%.3f", arm.name, len(pending),
                    per_arm_usd[arm.name])
        if arm.batch:
            _run_batched(arm, pending, factory, store, batch_runner, config.max_usd, summary)
        else:
            _run_sequential(arm, pending, factory, store, clients[arm.provider],
                            config.max_usd, summary)
    return summary
