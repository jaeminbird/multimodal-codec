import json

import numpy as np
import pandas as pd

from codec.cli import main
from codec.report import (
    _encode_time_line,
    _paired_first_repeat,
    arm_summary,
    blind_letter_accuracy,
    load_results,
    markdown_table,
    paired_comparisons,
    write_report,
)
from codec.stats import mcnemar

HAIKU = "claude-haiku-5-5"
ARMS = [
    ("question_only", "question_only", "question_only", 0, 300, 0.35),
    ("codec_2k", "codec", "codec", 2000, 2300, 0.55),
    ("codec_8k", "codec", "codec", 8000, 8300, 0.65),
    ("uniform_8x512", "uniform_512", "uniform_frames", 0, 2500, 0.50),
    ("uniform_32x512", "uniform_512", "uniform_frames", 0, 7800, 0.60),
]


def write_synthetic_results(directory):
    rng = np.random.default_rng(5)
    rows = []
    for video in range(10):
        for number in range(1, 4):
            answer = "ABCD"[(video + number) % 4] if video % 3 else "B"
            for arm, family, kind, budget, tokens, rate in ARMS:
                correct = bool(rng.random() < rate)
                rows.append({
                    "question_id": f"{video:03d}-{number}", "custom_id": f"{video:03d}-{number}-r0",
                    "repeat": 0, "video_id": f"{video:03d}", "videoID": f"yt{video:03d}",
                    "duration": ["short", "medium", "long"][video % 3], "domain": "Knowledge",
                    "task_type": "Counting", "answer": answer, "arm": arm, "family": family,
                    "kind": kind, "provider": "claude", "model": HAIKU, "budget_tokens": budget,
                    "rules": "default", "letter": answer if correct else "A" if answer != "A" else "B",
                    "correct": correct, "input_tokens": tokens + int(rng.integers(-50, 50)),
                    "output_tokens": 8, "est_input_tokens": tokens, "usd": tokens * 5e-8,
                    "latency_s": None,
                })
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "results.jsonl").open("w", encoding="utf-8") as results_file:
        for row in rows:
            results_file.write(json.dumps(row) + "\n")
    return directory


def test_summary_and_blind_letter(tmp_path):
    results = load_results(write_synthetic_results(tmp_path / "run"))
    summary = arm_summary(results)
    assert set(summary.arm) == {arm[0] for arm in ARMS}
    assert (summary.questions == 30).all()
    assert ((summary.ci_low <= summary.accuracy) & (summary.accuracy <= summary.ci_high)).all()
    letter, blind = blind_letter_accuracy(results)
    assert letter in "ABCD" and 0.25 <= blind <= 1.0


def test_paired_comparisons_match_on_tokens(tmp_path):
    results = load_results(write_synthetic_results(tmp_path / "run"))
    paired = paired_comparisons(results, arm_summary(results))
    pairs = dict(zip(paired.codec_arm, paired.baseline_arm))
    assert pairs == {"codec_2k": "uniform_8x512", "codec_8k": "uniform_32x512"}
    assert (paired.questions == 30).all()
    assert paired.mcnemar_p.between(0, 1).all()


def test_markdown_table():
    table = markdown_table(pd.DataFrame({"arm": ["a"], "accuracy": [0.51234]}))
    assert table.splitlines() == ["| arm | accuracy |", "| --- | --- |", "| a | 0.512 |"]


def test_write_report_creates_every_output(tmp_path):
    results_dir = write_synthetic_results(tmp_path / "run")
    stats_path = tmp_path / "encode_stats.jsonl"
    stats_path.write_text(json.dumps({"video": "yt000", "duration_s": 120.0, "encode_seconds": 30.0,
                                      "failures": []}) + "\n", encoding="utf-8")
    written = write_report(results_dir, encode_stats_path=stats_path)
    names = sorted(path.name for path in written)
    assert names == sorted(["report.md", "arm_summary.csv", "paired.csv", "failures.md",
                            "accuracy_vs_tokens.png", "accuracy_by_duration.png"])
    report = (results_dir / "report" / "report.md").read_text(encoding="utf-8")
    assert "Blind letter" in report and "Paired comparisons" in report
    assert "15.0 s of encoding per minute of video" in report
    assert all(path.stat().st_size > 0 for path in written)


def test_cli_report(tmp_path, capsys):
    results_dir = write_synthetic_results(tmp_path / "run")
    assert main(["report", str(results_dir), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "report.md").exists()


def test_encode_time_line_skips_error_rows(tmp_path):
    from codec.report import _encode_time_line

    path = tmp_path / "stats.jsonl"
    rows = [
        {"video": "a", "duration_s": 60.0, "encode_seconds": 10.0, "failures": {}},
        {"video": "b", "duration_s": 120.0, "encode_seconds": 60.0, "failures": {}},
        {"video": "c", "duration_s": None, "encode_seconds": None, "failures": {}, "error": "boom"},
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    assert _encode_time_line(path) == "Median 20.0 s of encoding per minute of video over 2 videos."
    path.write_text(json.dumps(rows[2]) + "\n", encoding="utf-8")
    assert "No successfully encoded videos" in _encode_time_line(path)


def test_unparsed_reply_counts_as_wrong_everywhere(tmp_path):
    results = load_results(write_synthetic_results(tmp_path / "run"))
    mask = (results.arm == "codec_2k") & (results.question_id == "000-1")
    results.loc[mask, "letter"] = None
    results.loc[mask, "correct"] = True  # a stale stored value must not be trusted
    summary = arm_summary(results)
    paired = paired_comparisons(results, summary).set_index("codec_arm")
    by_arm = summary.set_index("arm")
    assert by_arm.loc["codec_2k", "unparsed"] == 1
    assert by_arm.loc["uniform_8x512", "unparsed"] == 0
    assert paired.loc["codec_2k", "questions"] == 30
    codec_rows = results[results.arm == "codec_2k"]
    expected = float((codec_rows.letter == codec_rows.answer).mean())
    assert abs(by_arm.loc["codec_2k", "accuracy"] - expected) < 1e-9
    assert abs(paired.loc["codec_2k", "codec_accuracy"] - expected) < 1e-9


def test_error_rows_are_excluded_but_unparsed_are_not(tmp_path):
    results = load_results(write_synthetic_results(tmp_path / "run"))
    results["error"] = None
    results.loc[(results.arm == "codec_2k") & (results.question_id == "000-1"), "error"] = "boom"
    paired = paired_comparisons(results, arm_summary(results))
    assert paired.set_index("codec_arm").loc["codec_2k", "questions"] == 29


def test_pairing_follows_question_id_not_row_order():
    def row(arm, qid, correct):
        return {"arm": arm, "question_id": qid, "repeat": 0, "video_id": qid, "letter": "A",
                "correct": correct}

    codec_truth = {"q1": True, "q2": True, "q3": False, "q4": False, "q5": True}
    base_truth = {"q1": True, "q2": False, "q3": True, "q4": False, "q5": False}
    codec_rows = [row("c", q, v) for q, v in codec_truth.items() if q != "q4"]
    base_rows = [row("b", q, v) for q, v in base_truth.items() if q != "q5"]
    base_rows.reverse()
    results = pd.DataFrame(codec_rows + base_rows)
    joined = _paired_first_repeat(results, "c", "b", ["question_id", "video_id", "letter", "correct"])
    # Intersection of {q1,q2,q3,q5} and {q1,q2,q3,q4} is q1..q3.
    assert sorted(joined.question_id) == ["q1", "q2", "q3"]
    codec_only, baseline_only, _ = mcnemar(joined.correct_baseline, joined.correct_codec)
    assert (codec_only, baseline_only) == (1, 1)  # q2 codec only, q3 baseline only
    summary = pd.DataFrame([
        {"arm": "c", "kind": "codec", "model": "m", "mean_input_tokens": 100.0, "accuracy": 0.5},
        {"arm": "b", "kind": "uniform_frames", "model": "m", "mean_input_tokens": 100.0,
         "accuracy": 0.5},
    ])
    paired = paired_comparisons(results, summary)
    assert paired.loc[0, "questions"] == 3
    assert (paired.loc[0, "codec_only_correct"], paired.loc[0, "baseline_only_correct"]) == (1, 1)


def test_encode_time_line_skips_zero_and_null_duration(tmp_path):
    path = tmp_path / "stats.jsonl"
    rows = [
        {"video": "a", "duration_s": 60.0, "encode_seconds": 10.0},
        {"video": "z", "duration_s": 0.0, "encode_seconds": 5.0},
        {"video": "n", "duration_s": None, "encode_seconds": 5.0},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert _encode_time_line(path) == (
        "Median 10.0 s of encoding per minute of video over 1 videos.")
    path.write_text(json.dumps(rows[1]) + "\n", encoding="utf-8")
    assert "No encoded videos with a positive duration" in _encode_time_line(path)


def test_gemini_agentic_is_labelled_and_gemini_codec_has_no_gallery(tmp_path):
    from codec.report import failure_gallery

    results = load_results(write_synthetic_results(tmp_path / "run"))
    results.loc[results.arm == "uniform_8x512", ["kind", "provider"]] = ["gemini_agentic", "gemini"]
    summary = arm_summary(results)
    notes = dict(zip(summary.arm, summary.note))
    assert "not transcript-controlled" in notes["uniform_8x512"] and notes["codec_2k"] == ""
    results.loc[results.arm == "codec_2k", "provider"] = "gemini"
    assert failure_gallery(results, "codec_2k", "uniform_32x512").empty


def test_failure_gallery_passes_rules_and_image_side(tmp_path):
    from codec.report import failure_gallery

    results = load_results(write_synthetic_results(tmp_path / "run"))
    results.loc[results.arm == "codec_2k", ["rules", "image_max_side"]] = ["keyframes", 512]
    gallery = failure_gallery(results, "codec_2k", "uniform_32x512")
    assert len(gallery) > 0
    command = gallery.preview_command.iloc[0]
    assert "--rules keyframes" in command and "--image-max-side 512" in command
    assert "--budget 2000" in command


def test_encode_time_adds_speech_and_keeps_the_last_row_of_videos_in_the_run(tmp_path):
    path = tmp_path / "stats.jsonl"
    rows = [
        {"video": "a", "duration_s": 60.0, "encode_seconds": 50.0, "speech_seconds": 50.0},
        {"video": "a", "duration_s": 60.0, "encode_seconds": 10.0, "speech_seconds": 20.0},
        {"video": "b", "duration_s": 60.0, "encode_seconds": 40.0},
        {"video": "elsewhere", "duration_s": 60.0, "encode_seconds": 999.0,
         "speech_seconds": 0.0},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    # a: last row only, 10 + 20 = 30 s per minute; b: no speech_seconds (older row) = 40.
    assert _encode_time_line(path, video_ids={"a", "b"}) == (
        "Median 35.0 s of encoding per minute of video over 2 videos.")


def test_write_report_encode_time_covers_only_the_run_videos(tmp_path):
    results_dir = write_synthetic_results(tmp_path / "run")
    stats_path = tmp_path / "encode_stats.jsonl"
    rows = [{"video": "yt000", "duration_s": 60.0, "encode_seconds": 6.0, "speech_seconds": 4.0},
            {"video": "other", "duration_s": 60.0, "encode_seconds": 600.0}]
    stats_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    write_report(results_dir, encode_stats_path=stats_path)
    report = (results_dir / "report" / "report.md").read_text(encoding="utf-8")
    assert "Median 10.0 s of encoding per minute of video over 1 videos." in report


def write_slice_and_errors(results_dir, errors):
    (results_dir / "slice.json").write_text(
        json.dumps({"slice": "headline", "hash": "x", "questions": 30}), encoding="utf-8")
    with (results_dir / "errors.jsonl").open("w", encoding="utf-8") as errors_file:
        for error in errors:
            errors_file.write(json.dumps(error) + "\n")


def test_arm_summary_counts_unresolved_errors_and_expected_questions(tmp_path):
    from codec.report import load_errors, load_slice_size

    results_dir = write_synthetic_results(tmp_path / "run")
    results_path = results_dir / "results.jsonl"
    kept = [line for line in results_path.read_text(encoding="utf-8").splitlines()
            if not ('"codec_2k"' in line and '"000-1-r0"' in line)]
    results_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    write_slice_and_errors(results_dir, [
        {"arm": "codec_2k", "custom_id": "000-1-r0", "error": "boom", "time": 1.0},
        {"arm": "codec_2k", "custom_id": "000-1-r0", "error": "boom again", "time": 2.0},
        {"arm": "uniform_8x512", "custom_id": "000-2-r0", "error": "retried", "time": 1.0},
    ])
    results = load_results(results_dir)
    summary = arm_summary(results, load_errors(results_dir), load_slice_size(results_dir))
    by_arm = summary.set_index("arm")
    assert by_arm.loc["codec_2k", "unresolved_errors"] == 1
    assert by_arm.loc["uniform_8x512", "unresolved_errors"] == 0
    assert (summary.expected_questions == 30).all()

    write_report(results_dir)
    report = (results_dir / "report" / "report.md").read_text(encoding="utf-8")
    warnings = [line for line in report.splitlines() if line.startswith("Warning:")]
    assert len(warnings) == 1
    assert "codec_2k" in warnings[0] and "29" in warnings[0] and "30" in warnings[0]
    csv = pd.read_csv(results_dir / "report" / "arm_summary.csv")
    assert {"unresolved_errors", "expected_questions"} <= set(csv.columns)


def test_load_results_skips_a_truncated_last_line(tmp_path):
    results_dir = write_synthetic_results(tmp_path / "run")
    results_path = results_dir / "results.jsonl"
    text = results_path.read_text(encoding="utf-8")
    results_path.write_text(text + '{"question_id": "009-', encoding="utf-8")
    assert len(load_results(results_dir)) == len(text.splitlines())


def test_expected_questions_come_from_the_plan_when_there_is_one(tmp_path):
    results_dir = write_synthetic_results(tmp_path / "run")
    results_path = results_dir / "results.jsonl"
    kept = [line for line in results_path.read_text(encoding="utf-8").splitlines()
            if not ('"uniform_8x512"' in line and '"video_id": "009"' in line)]
    results_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    write_slice_and_errors(results_dir, [])
    (results_dir / "plan.json").write_text(json.dumps({
        "uniform_8x512": {"expected_requests": 27, "config": {"max_questions": 27}},
    }), encoding="utf-8")
    write_report(results_dir)
    summary = pd.read_csv(results_dir / "report" / "arm_summary.csv").set_index("arm")
    assert summary.loc["uniform_8x512", "expected_questions"] == 27
    assert summary.loc["codec_2k", "expected_questions"] == 30  # not in the plan: slice x repeats
    report = (results_dir / "report" / "report.md").read_text(encoding="utf-8")
    assert not [line for line in report.splitlines() if line.startswith("Warning:")]
