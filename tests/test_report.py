import json

import numpy as np
import pandas as pd

from codec.cli import main
from codec.report import (
    arm_summary,
    blind_letter_accuracy,
    load_results,
    markdown_table,
    paired_comparisons,
    write_report,
)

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
    stats_path.write_text(json.dumps({"video": "x", "duration_s": 120.0, "encode_seconds": 30.0,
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


def test_paired_comparisons_drop_unanswered_rows(tmp_path):
    results = load_results(write_synthetic_results(tmp_path / "run"))
    unanswered = (results.arm == "codec_2k") & (results.question_id == "000-1")
    results.loc[unanswered, "letter"] = None
    paired = paired_comparisons(results, arm_summary(results))
    assert paired.set_index("codec_arm").loc["codec_2k", "questions"] == 29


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
