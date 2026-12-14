import json
import shutil
import time
from pathlib import Path

import pandas as pd
import pytest

from codec.bench import (
    ArmConfig,
    BudgetExceededError,
    RequestFactory,
    RunPaths,
    SliceChangedError,
    arm_rows,
    load_config,
    redact_images,
    request_usd,
    run,
)
from codec.cli import main
from codec.encode import EncodeSettings, encode
from codec.models import FakeBatchRunner, FakeClient

FAST = EncodeSettings(analysis_fps=2.0, analysis_max_side=320, keyframe_max_side=320,
                      enable_ocr=False, enable_speech=False)
HAIKU = "claude-haiku-5-5"
FLASH_LITE = "gemini-3.1-flash-lite"
ARMS = [
    {"name": "question_only", "kind": "question_only", "provider": "claude", "model": HAIKU,
     "family": "question_only"},
    {"name": "codec_2k", "kind": "codec", "provider": "claude", "model": HAIKU,
     "family": "codec", "budget_tokens": 2000, "batch": True},
    {"name": "uniform_4x160", "kind": "uniform_frames", "provider": "claude", "model": HAIKU,
     "family": "uniform_160", "n_frames": 4, "max_side": 160},
    {"name": "transcript_only", "kind": "transcript_only", "provider": "claude", "model": HAIKU,
     "family": "transcript_only"},
    {"name": "gemini_static_low", "kind": "gemini_static", "provider": "gemini",
     "model": FLASH_LITE, "family": "gemini_static", "fps": 1.0, "resolution": "low"},
    {"name": "gemini_codec_2k", "kind": "codec", "provider": "gemini", "model": FLASH_LITE,
     "family": "gemini_codec", "budget_tokens": 2000, "resolution": "low"},
]


def make_questions(second_answer: str = "B") -> pd.DataFrame:
    base = {"duration": "short", "domain": "Knowledge", "task_type": "Counting",
            "options": ["A. red", "B. blue", "C. green", "D. black"]}
    return pd.DataFrame([
        {**base, "video_id": "001", "videoID": "vidA", "question_id": "001-1",
         "question": "Which color comes first?", "answer": "A"},
        {**base, "video_id": "002", "videoID": "vidB", "question_id": "002-1",
         "question": "What is on screen?", "answer": second_answer},
    ])


def write_config(directory: Path, max_usd: float = 1.0, arms=ARMS, name: str = "test") -> Path:
    path = directory / f"{name}.json"
    path.write_text(json.dumps({"name": name, "slice": "pilot", "max_usd": max_usd,
                                "arms": arms}), encoding="utf-8")
    return path


@pytest.fixture
def bench_paths(clips, tmp_path) -> RunPaths:
    paths = RunPaths(vcf_dir=tmp_path / "vcf", video_dir=tmp_path / "videos")
    paths.video_dir.mkdir()
    for key, clip in (("vidA", clips.cut), ("vidB", clips.tone)):
        shutil.copyfile(clip, paths.video_dir / f"{key}.mp4")
        encode(clip, paths.vcf_dir / f"{key}.vcf", FAST)
    return paths


def uploader(path: Path) -> tuple[str, str]:
    return f"files/{path.stem}", "video/mp4"


def read_results(out_dir: Path) -> list[dict]:
    lines = (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_request_usd_applies_batch_discount_and_haiku_cliff():
    assert request_usd(HAIKU, 50_000, 0, batch=False) == pytest.approx(0.005)
    assert request_usd(HAIKU, 50_000, 0, batch=True) == pytest.approx(0.0025)
    assert request_usd(HAIKU, 100_001, 0, batch=False) == pytest.approx(100_001 * 0.50 / 1e6)
    assert request_usd("claude-sonnet-5-5", 0, 1_000_000, batch=True) == pytest.approx(5.0)


def test_config_validation(tmp_path):
    config = load_config(write_config(tmp_path))
    assert [arm.name for arm in config.arms] == [arm["name"] for arm in ARMS]
    bad_arms = [
        ({**ARMS[0], "kind": "telepathy"}, "kind"),
        ({**ARMS[4], "batch": True}, "batch"),
        ({**ARMS[4], "kind": "gemini_agentic", "model": "gemini-3.5-flash-lite"},
         "est_usd_per_question"),
        ({**ARMS[0], "colour": "red"}, "unknown keys"),
        ({**ARMS[2], "n_frames": 0}, "n_frames"),
    ]
    for arm, message in bad_arms:
        with pytest.raises(ValueError, match=message):
            ArmConfig.from_dict(arm)
    with pytest.raises(ValueError, match="duplicate"):
        load_config(write_config(tmp_path, arms=[ARMS[0], ARMS[0]], name="dupes"))


def test_arm_rows_filters_by_duration_and_caps_whole_videos():
    rows = []
    for video in range(10):
        for number in range(1, 4):
            rows.append({"videoID": f"v{video}", "question_id": f"{video:03d}-{number}",
                         "duration": "short" if video < 6 else "long"})
    questions = pd.DataFrame(rows)
    arm = ArmConfig.from_dict({**ARMS[0], "max_questions": 7, "durations": ["short"]})
    selected = arm_rows(arm, questions)
    assert len(selected) == 9
    assert {row["duration"] for row in selected} == {"short"}
    assert selected == arm_rows(arm, questions)


def test_redact_images_replaces_long_data_strings():
    request = {"messages": [{"content": [{"source": {"data": "x" * 300}}, {"text": "keep"}]}],
               "input": [{"type": "image", "data": "short"}]}
    redacted = redact_images(request)
    assert redacted["messages"][0]["content"][0]["source"]["data"].startswith("sha256:")
    assert redacted["messages"][0]["content"][1] == {"text": "keep"}
    assert redacted["input"][0]["data"] == "short"


def test_end_to_end_run_scores_logs_and_resumes(bench_paths, tmp_path):
    config = load_config(write_config(tmp_path))
    claude = FakeClient("A")
    gemini = FakeClient('{"answer": "B"}')
    batch_runner = FakeBatchRunner(claude)
    out_dir = tmp_path / "run"
    summary = run(config, make_questions(), out_dir, paths=bench_paths,
                  clients={"claude": claude, "gemini": gemini}, batch_runner=batch_runner,
                  gemini_uploader=uploader)
    rows = read_results(out_dir)
    assert len(rows) == 12 and summary.completed_now == 12 and summary.errors_now == 0
    assert {row["arm"] for row in rows} == {arm["name"] for arm in ARMS}
    for row in rows:
        expected_letter = "B" if row["provider"] == "gemini" else "A"
        assert row["letter"] == expected_letter
        assert row["correct"] == (row["answer"] == expected_letter)
        assert row["usd"] > 0
    assert len(claude.requests) == 8 and len(gemini.requests) == 4
    assert len(batch_runner.batches) == 1
    request_text = (out_dir / "raw" / "codec_2k" / "001-1-r0.request.json").read_text(
        encoding="utf-8")
    assert "sha256:" in request_text
    assert (out_dir / "raw" / "codec_2k" / "001-1-r0.response.json").exists()
    ledger = json.loads((out_dir / "batches" / "codec_2k.json").read_text(encoding="utf-8"))
    assert ledger[0]["collected"] is True

    again = run(config, make_questions(), out_dir, paths=bench_paths,
                clients={"claude": claude, "gemini": gemini}, batch_runner=batch_runner,
                gemini_uploader=uploader)
    assert again.pending_requests == 0 and again.completed_now == 0
    assert len(claude.requests) == 8 and len(read_results(out_dir)) == 12

    with pytest.raises(SliceChangedError):
        run(config, make_questions(second_answer="C"), out_dir, paths=bench_paths,
            clients={"claude": claude, "gemini": gemini}, batch_runner=batch_runner,
            gemini_uploader=uploader)


def test_budget_guard_refuses_before_any_call(bench_paths, tmp_path):
    config = load_config(write_config(tmp_path, max_usd=1e-9))
    claude = FakeClient("A")
    with pytest.raises(BudgetExceededError):
        run(config, make_questions(), tmp_path / "run", paths=bench_paths,
            clients={"claude": claude, "gemini": FakeClient()},
            batch_runner=FakeBatchRunner(claude), gemini_uploader=uploader)
    assert claude.requests == []


def test_dry_run_estimates_without_calling(bench_paths, tmp_path):
    config = load_config(write_config(tmp_path))
    summary = run(config, make_questions(), tmp_path / "run", paths=bench_paths, dry_run=True)
    assert summary.pending_requests == 12
    assert summary.estimated_usd > 0
    assert set(summary.per_arm_usd) == {arm["name"] for arm in ARMS}
    assert not (tmp_path / "run" / "results.jsonl").exists()


def test_haiku_requests_over_the_price_cliff_are_refused(bench_paths, tmp_path, monkeypatch):
    monkeypatch.setattr(RequestFactory, "estimate_tokens", lambda self, arm, row: 100_001)
    config = load_config(write_config(tmp_path, arms=[ARMS[2]], name="huge"))
    with pytest.raises(ValueError, match="price cliff"):
        run(config, make_questions(), tmp_path / "run", paths=bench_paths, dry_run=True)


def test_cli_bench_dry_run(bench_paths, tmp_path, monkeypatch, capsys):
    from codec.data import videomme

    data_root = tmp_path / "data"
    shutil.copytree(bench_paths.vcf_dir, data_root / "videomme" / "vcf")
    shutil.copytree(bench_paths.video_dir, data_root / "videomme" / "videos")
    monkeypatch.setenv("CODEC_DATA", str(data_root))
    monkeypatch.setattr(videomme, "load_questions", lambda revision=None: make_questions())
    monkeypatch.setattr(videomme, "load_slice", lambda name, questions: questions)
    exit_code = main(["bench", "run", str(write_config(tmp_path)), "--dry-run",
                      "--out", str(tmp_path / "cli_run")])
    assert exit_code == 0
    assert "pending requests: 12" in capsys.readouterr().out


AGENTIC_ARM = {"name": "gemini_agentic", "kind": "gemini_agentic", "provider": "gemini",
               "model": "gemini-3.5-flash-lite", "family": "gemini_agentic",
               "est_usd_per_question": 0.01}


def read_errors(out_dir: Path) -> list[dict]:
    lines = (out_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


class FailingGeminiClient:
    """Accepts every request, then fails it after the API reported some usage."""

    def __init__(self):
        self.requests = []

    def answer(self, request):
        from codec.models import InteractionFailedError

        self.requests.append(request)
        raise InteractionFailedError(f"int{len(self.requests)}", "incomplete", 40_000, 100,
                                     "ended with status incomplete")


def test_failed_interaction_is_recorded_once_with_its_id_and_cost(bench_paths, tmp_path):
    from codec.bench import ResultStore

    config = load_config(write_config(tmp_path, arms=[ARMS[4]], name="failing"))
    gemini = FailingGeminiClient()
    out_dir = tmp_path / "run"
    summary = run(config, make_questions(), out_dir, paths=bench_paths,
                  clients={"gemini": gemini}, gemini_uploader=uploader)
    assert len(gemini.requests) == 2 and summary.errors_now == 2
    errors = read_errors(out_dir)
    assert {error["interaction_id"] for error in errors} == {"int1", "int2"}
    expected_usd = request_usd(FLASH_LITE, 40_000, 100, batch=False)
    assert all(error["usd"] == pytest.approx(expected_usd) for error in errors)
    assert ResultStore(out_dir).spent_usd == pytest.approx(2 * expected_usd)


def test_bench_does_not_retry_a_failed_answer_call(bench_paths, tmp_path):
    calls = []

    class DownClient:
        def answer(self, request):
            calls.append(request)
            raise ConnectionError("connection reset")

    config = load_config(write_config(tmp_path, arms=[ARMS[0]], name="down"))
    summary = run(config, make_questions(), tmp_path / "run", paths=bench_paths,
                  clients={"claude": DownClient()})
    assert len(calls) == 2 and summary.errors_now == 2


def test_one_item_whose_build_fails_does_not_block_the_others(bench_paths, tmp_path,
                                                              monkeypatch):
    real_build = RequestFactory.build

    def build(self, arm, row):
        if row["videoID"] == "vidA":
            raise RuntimeError("Gemini could not process vidA.mp4")
        return real_build(self, arm, row)

    monkeypatch.setattr(RequestFactory, "build", build)
    config = load_config(write_config(tmp_path, arms=[ARMS[0], ARMS[1]], name="buildfail"))
    claude = FakeClient("A")
    out_dir = tmp_path / "run"
    summary = run(config, make_questions(), out_dir, paths=bench_paths,
                  clients={"claude": claude}, batch_runner=FakeBatchRunner(claude))
    assert summary.completed_now == 2 and summary.errors_now == 2
    assert {(row["arm"], row["videoID"]) for row in read_results(out_dir)} == {
        ("question_only", "vidB"), ("codec_2k", "vidB")}
    errors = read_errors(out_dir)
    assert {(error["arm"], error["custom_id"]) for error in errors} == {
        ("question_only", "001-1-r0"), ("codec_2k", "001-1-r0")}
    assert all("could not process vidA" in error["error"] for error in errors)


def test_dry_run_fails_fast_on_a_missing_agentic_video(bench_paths, tmp_path):
    (bench_paths.video_dir / "vidA.mp4").unlink()
    config = load_config(write_config(tmp_path, arms=[AGENTIC_ARM], name="agentic"))
    with pytest.raises(FileNotFoundError, match="vidA"):
        run(config, make_questions(), tmp_path / "run", paths=bench_paths, dry_run=True)


def test_truncated_last_results_line_is_skipped_but_a_bad_middle_line_raises(
        bench_paths, tmp_path, caplog):
    from codec.bench import ResultStore

    config = load_config(write_config(tmp_path, arms=[ARMS[0]], name="trunc"))
    claude = FakeClient("A")
    out_dir = tmp_path / "run"
    run(config, make_questions(), out_dir, paths=bench_paths, clients={"claude": claude})
    results_path = out_dir / "results.jsonl"
    lines = results_path.read_text(encoding="utf-8").splitlines()
    results_path.write_text(lines[0] + "\n" + lines[1][:20], encoding="utf-8")
    with caplog.at_level("WARNING"):
        again = run(config, make_questions(), out_dir, paths=bench_paths,
                    clients={"claude": claude})
    assert "truncated" in caplog.text
    assert again.completed_now == 1
    rows = read_results(out_dir)
    assert sorted(row["custom_id"] for row in rows) == ["001-1-r0", "002-1-r0"]

    results_path.write_text(lines[0][:20] + "\n" + lines[1] + "\n", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        ResultStore(out_dir)


def test_gemini_uploads_are_reused_across_runs_until_they_expire(bench_paths, tmp_path,
                                                                 monkeypatch):
    import codec.bench as bench

    uploads = []

    def counting_uploader(path: Path) -> tuple[str, str]:
        uploads.append(path.stem)
        return uploader(path)

    out_dir = tmp_path / "run"
    first = load_config(write_config(tmp_path, arms=[ARMS[4]], name="first"))
    run(first, make_questions(), out_dir, paths=bench_paths, clients={"gemini": FakeClient("B")},
        gemini_uploader=counting_uploader)
    assert sorted(uploads) == ["vidA", "vidB"]
    assert (out_dir / "gemini_uploads.json").exists()

    second_arm = {**ARMS[4], "name": "gemini_static_again"}
    second = load_config(write_config(tmp_path, arms=[ARMS[4], second_arm], name="second"))
    run(second, make_questions(), out_dir, paths=bench_paths, clients={"gemini": FakeClient("B")},
        gemini_uploader=counting_uploader)
    assert sorted(uploads) == ["vidA", "vidB"]

    real_time = time.time
    monkeypatch.setattr(bench.time, "time", lambda: real_time() + 48 * 3600)
    third_arm = {**ARMS[4], "name": "gemini_static_later"}
    third = load_config(write_config(tmp_path, arms=[ARMS[4], second_arm, third_arm],
                                     name="third"))
    run(third, make_questions(), out_dir, paths=bench_paths, clients={"gemini": FakeClient("B")},
        gemini_uploader=counting_uploader)
    assert sorted(uploads) == ["vidA", "vidA", "vidB", "vidB"]


def test_every_gemini_arm_creates_background_interactions(bench_paths, tmp_path):
    config = load_config(write_config(tmp_path, arms=[ARMS[4], ARMS[5], AGENTIC_ARM],
                                      name="gemini"))
    gemini = FakeClient("B")
    run(config, make_questions(), tmp_path / "run", paths=bench_paths,
        clients={"gemini": gemini}, gemini_uploader=uploader)
    assert len(gemini.requests) == 6
    assert all(request["background"] is True for request in gemini.requests)


def test_failed_interaction_with_unknown_usage_books_the_estimate(bench_paths, tmp_path):
    from codec.bench import ResultStore, estimate_request_usd
    from codec.models import InteractionFailedError

    class TimedOutClient:
        def answer(self, request):
            raise InteractionFailedError("int9", "in_progress", 0, 0, "still in_progress")

    config = load_config(write_config(tmp_path, arms=[AGENTIC_ARM], name="unknown"))
    out_dir = tmp_path / "run"
    run(config, make_questions(), out_dir, paths=bench_paths,
        clients={"gemini": TimedOutClient()}, gemini_uploader=uploader)
    errors = read_errors(out_dir)
    expected = estimate_request_usd(config.arms[0], 0)
    assert all(error["usd"] == pytest.approx(expected) for error in errors)
    assert all(error["usd_estimated"] is True for error in errors)
    assert ResultStore(out_dir).spent_usd == pytest.approx(2 * expected)


def test_run_writes_the_plan_even_on_a_dry_run(bench_paths, tmp_path):
    capped = {**ARMS[0], "name": "capped", "max_questions": 1}
    repeated = {**ARMS[2], "repeats": 3}
    config = load_config(write_config(tmp_path, arms=[capped, repeated], name="plan"))
    out_dir = tmp_path / "run"
    run(config, make_questions(), out_dir, paths=bench_paths, dry_run=True)
    plan = json.loads((out_dir / "plan.json").read_text(encoding="utf-8"))
    assert plan["capped"]["expected_requests"] == 1
    assert plan["uniform_4x160"]["expected_requests"] == 6
    assert plan["uniform_4x160"]["config"]["repeats"] == 3
    assert plan["capped"]["config"]["durations"] == ["short", "medium", "long"]


def test_a_create_error_naming_an_uploaded_file_drops_it_from_the_cache(bench_paths,
                                                                       tmp_path):
    uploads = []

    def counting_uploader(path: Path) -> tuple[str, str]:
        uploads.append(path.stem)
        return uploader(path)

    class ExpiredFileClient:
        def answer(self, request):
            uris = [item.get("uri") for item in request["input"] if item.get("type") == "video"]
            if uris == ["files/vidA"]:
                raise RuntimeError("400 INVALID_ARGUMENT: File files/vidA is not found")
            return FakeClient("B").answer(request)

    config = load_config(write_config(tmp_path, arms=[ARMS[4]], name="expired"))
    out_dir = tmp_path / "run"
    run(config, make_questions(), out_dir, paths=bench_paths,
        clients={"gemini": ExpiredFileClient()}, gemini_uploader=counting_uploader)
    cache = json.loads((out_dir / "gemini_uploads.json").read_text(encoding="utf-8"))
    assert set(cache) == {"vidB"}
    assert [path.name for path in out_dir.iterdir() if path.name.endswith(".tmp")] == []
    run(config, make_questions(), out_dir, paths=bench_paths,
        clients={"gemini": FakeClient("B")}, gemini_uploader=counting_uploader)
    assert sorted(uploads) == ["vidA", "vidA", "vidB"]
