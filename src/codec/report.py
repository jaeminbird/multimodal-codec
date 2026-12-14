"""Turn results.jsonl into accuracy-vs-tokens curves, a controls table, paired comparisons
and a failure list for the write-up."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from codec.bench import read_jsonl  # noqa: E402
from codec.config import videomme_dir  # noqa: E402
from codec.data.videomme import DURATION_ORDER  # noqa: E402
from codec.stats import cluster_bootstrap_ci, mcnemar  # noqa: E402

DEFAULT_IMAGE_MAX_SIDE = 768
NOT_TRANSCRIPT_CONTROLLED = "hears the video's own audio, not transcript-controlled"
MATCH_TOLERANCE = 0.33
FAILURE_LIMIT = 20
PAIRED_COLUMNS = [
    "codec_arm", "baseline_arm", "questions", "codec_accuracy", "baseline_accuracy",
    "difference", "difference_low", "difference_high", "codec_only_correct",
    "baseline_only_correct", "mcnemar_p",
]
SUMMARY_COLUMNS = [
    "arm", "family", "model", "budget_tokens", "questions", "requests", "expected_questions",
    "unresolved_errors", "accuracy", "ci_low", "ci_high", "unparsed", "mean_input_tokens",
    "mean_usd", "note",
]
STRING_COLUMNS = ("question_id", "video_id", "videoID")


def load_results(results_dir: str | Path) -> pd.DataFrame:
    """results.jsonl as a frame; a truncated last line is skipped (see bench.read_jsonl)."""
    path = Path(results_dir) / "results.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"no results at {path}")
    results = pd.DataFrame(read_jsonl(path))
    if results.empty:
        raise ValueError(f"{path} is empty")
    present = [column for column in STRING_COLUMNS if column in results.columns]
    return results.astype({column: str for column in present})


def load_errors(results_dir: str | Path) -> pd.DataFrame:
    """errors.jsonl (one row per failed attempt: arm, custom_id, error, time, ...) as a frame."""
    errors = pd.DataFrame(read_jsonl(Path(results_dir) / "errors.jsonl"))
    if errors.empty:
        return pd.DataFrame(columns=["arm", "custom_id", "error"])
    return errors


def load_slice_size(results_dir: str | Path) -> int | None:
    """The question count bench recorded in slice.json, or None when there is no slice.json."""
    path = Path(results_dir) / "slice.json"
    if not path.exists():
        return None
    return int(json.loads(path.read_text(encoding="utf-8"))["questions"])


def load_plan(results_dir: str | Path) -> dict | None:
    """plan.json written by bench run: {arm: {"expected_requests", "config"}}, or None."""
    path = Path(results_dir) / "plan.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _repeat_of(custom_id: str) -> int:
    return int(custom_id.rsplit("-r", 1)[1])


def blind_letter_accuracy(results: pd.DataFrame) -> tuple[str, float]:
    questions = results.drop_duplicates("question_id")
    letter = str(questions.answer.value_counts().idxmax())
    return letter, float((questions.answer == letter).mean())


def scored_rows(results: pd.DataFrame) -> pd.DataFrame:
    """The one scoring rule shared by every table and plot.

    API errors (a non-null "error" column) are missing data and are dropped. A reply with no
    parseable letter is a wrong answer, never a missing row: it stays, with correct forced to
    False whatever value was stored.
    """
    scored = results
    if "error" in scored.columns:
        scored = scored[scored["error"].isna()]
    scored = scored.copy()
    scored["correct"] = scored["letter"].notna() & scored["correct"].fillna(False).astype(bool)
    return scored


def arm_summary(
    results: pd.DataFrame,
    errors: pd.DataFrame | None = None,
    slice_questions: int | None = None,
    plan: dict | None = None,
) -> pd.DataFrame:
    """One row per arm.

    unresolved_errors counts custom ids in errors.jsonl that have no row in results.jsonl.
    expected_questions is the arm's expected_requests from plan.json (which accounts for
    durations, max_questions and repeats); for an arm missing from the plan it falls back to
    slice_questions times the arm's repeats (highest repeat seen in its results or errors, plus
    one), or None without slice_questions.
    """
    rows = []
    scored_all = scored_rows(results)
    if errors is None:
        errors = pd.DataFrame(columns=["arm", "custom_id"])
    for arm, group in results.groupby("arm", sort=True):
        first = group.iloc[0]
        scored = scored_all[scored_all.arm == arm]
        if scored.empty:
            point = low = high = float("nan")
        else:
            point, low, high = cluster_bootstrap_ci(scored, "correct", "video_id")
        error_ids = set(errors[errors.arm == arm].custom_id)
        unresolved = error_ids - set(group.custom_id)
        repeats = max([int(group.repeat.max())] + [_repeat_of(cid) for cid in error_ids]) + 1
        rows.append({
            "unparsed": int(scored.letter.isna().sum()),
            "arm": arm, "family": first.family, "kind": first.kind, "rules": first.rules,
            "model": first.model, "budget_tokens": int(first.budget_tokens),
            "questions": int(group.question_id.nunique()), "requests": len(group),
            "expected_questions": _expected_requests(arm, plan, slice_questions, repeats),
            "unresolved_errors": len(unresolved),
            "accuracy": point, "ci_low": low, "ci_high": high,
            "mean_input_tokens": float(group.input_tokens.mean()),
            "mean_usd": float(group.usd.mean()), "total_usd": float(group.usd.sum()),
            "note": NOT_TRANSCRIPT_CONTROLLED if first.kind == "gemini_agentic" else "",
        })
    return pd.DataFrame(rows).sort_values(["family", "mean_input_tokens"]).reset_index(drop=True)


def _expected_requests(arm: str, plan: dict | None, slice_questions: int | None,
                       repeats: int) -> int | None:
    if plan is not None and arm in plan:
        return int(plan[arm]["expected_requests"])
    return None if slice_questions is None else slice_questions * repeats


def _paired_first_repeat(
    results: pd.DataFrame, left_arm: str, right_arm: str, left_columns: list[str]
) -> pd.DataFrame:
    """Join two arms on question_id over repeat 0, using the shared scored_rows rule.

    stats.accuracy and stats.mcnemar coerce with bool() and only check lengths, so the pairing
    must be right here. Only rows that are API errors (the error column) are excluded. A reply
    with no parseable letter stays in the pairing as a wrong answer (correct forced to False).
    The two arms are then inner-joined on question_id so every pair is the same question.
    """
    usable = scored_rows(results[results["repeat"] == 0]).drop_duplicates(["arm", "question_id"])
    left = usable[usable.arm == left_arm][left_columns]
    right = usable[usable.arm == right_arm][["question_id", "letter", "correct"]]
    joined = left.merge(right, on="question_id", suffixes=("_codec", "_baseline"))
    joined["correct_codec"] = joined["correct_codec"].astype(bool)
    joined["correct_baseline"] = joined["correct_baseline"].astype(bool)
    return joined


def paired_comparisons(
    results: pd.DataFrame, summary: pd.DataFrame, tolerance: float = MATCH_TOLERANCE
) -> pd.DataFrame:
    rows = []
    for codec in summary[summary.kind == "codec"].itertuples():
        candidates = summary[(summary.kind == "uniform_frames") & (summary.model == codec.model)]
        low = codec.mean_input_tokens / (1 + tolerance)
        high = codec.mean_input_tokens * (1 + tolerance)
        matched = candidates[candidates.mean_input_tokens.between(low, high)]
        if matched.empty:
            continue
        baseline = matched.sort_values(["accuracy", "arm"], ascending=[False, True]).iloc[0]
        joined = _paired_first_repeat(
            results, codec.arm, baseline.arm, ["question_id", "video_id", "letter", "correct"]
        )
        if joined.empty:
            continue
        codec_only, baseline_only, p_value = mcnemar(joined.correct_baseline, joined.correct_codec)
        differences = joined.assign(
            difference=joined.correct_codec.astype(float) - joined.correct_baseline.astype(float)
        )
        difference, difference_low, difference_high = cluster_bootstrap_ci(
            differences, "difference", "video_id"
        )
        rows.append({
            "codec_arm": codec.arm, "baseline_arm": baseline.arm, "questions": len(joined),
            "codec_accuracy": float(joined.correct_codec.mean()),
            "baseline_accuracy": float(joined.correct_baseline.mean()),
            "difference": difference, "difference_low": difference_low,
            "difference_high": difference_high, "codec_only_correct": codec_only,
            "baseline_only_correct": baseline_only, "mcnemar_p": p_value,
        })
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def failure_gallery(
    results: pd.DataFrame, codec_arm: str, baseline_arm: str, limit: int = FAILURE_LIMIT
) -> pd.DataFrame:
    codec_rows = results[results.arm == codec_arm]
    columns = ["question_id", "videoID", "duration", "task_type", "answer", "letter_codec",
               "letter_baseline", "preview_command"]
    # Preview reproduces Claude-style selection only, so Gemini arms have no preview command.
    if codec_rows.empty or (codec_rows.provider == "gemini").any():
        return pd.DataFrame(columns=columns)
    first = codec_rows.iloc[0]
    budget = int(first.budget_tokens)
    image_max_side = DEFAULT_IMAGE_MAX_SIDE
    if "image_max_side" in codec_rows.columns and pd.notna(first.image_max_side):
        image_max_side = int(first.image_max_side)
    joined = _paired_first_repeat(
        results, codec_arm, baseline_arm,
        ["question_id", "videoID", "duration", "task_type", "answer", "letter", "correct"],
    )
    failures = joined[~joined.correct_codec & joined.correct_baseline].head(limit).copy()
    vcf_dir = videomme_dir() / "vcf"
    failures["preview_command"] = [
        f"codec preview {vcf_dir / f'{video}.vcf'} --budget {budget} --rules {first.rules} "
        f"--image-max-side {image_max_side} --out previews/{question_id}.preview.html"
        for video, question_id in zip(failures.videoID, failures.question_id)
    ]
    return failures.drop(columns=["correct_codec", "correct_baseline"]).reset_index(drop=True)


def markdown_table(frame: pd.DataFrame, float_digits: int = 3) -> str:
    def cell(value) -> str:
        if isinstance(value, float):
            return f"{value:.{float_digits}f}"
        return str(value)

    lines = ["| " + " | ".join(str(c) for c in frame.columns) + " |",
             "| " + " | ".join("---" for _ in frame.columns) + " |"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def plot_accuracy_vs_tokens(summary: pd.DataFrame, references: dict[str, float],
                            out_path: Path) -> Path:
    figure, axis = plt.subplots(figsize=(8, 5))
    for (family, model), group in summary.groupby(["family", "model"]):
        group = group.sort_values("mean_input_tokens")
        lower = (group.accuracy - group.ci_low).clip(lower=0)
        upper = (group.ci_high - group.accuracy).clip(lower=0)
        suffix = " [own audio]" if (group.note != "").any() else ""
        axis.errorbar(group.mean_input_tokens, group.accuracy, yerr=[lower, upper], marker="o",
                      capsize=3, label=f"{family} ({model}){suffix}")
    for label, value in references.items():
        axis.axhline(value, linestyle="--", linewidth=1, color="gray")
        axis.annotate(label, (summary.mean_input_tokens.min(), value), fontsize=8,
                      xytext=(2, 2), textcoords="offset points")
    axis.set_xscale("log")
    axis.set_xlabel("mean billed input tokens per question")
    axis.set_ylabel("accuracy")
    axis.grid(alpha=0.3)
    axis.legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    return out_path


def plot_accuracy_by_duration(results: pd.DataFrame, out_path: Path) -> Path:
    results = scored_rows(results)
    durations = [d for d in DURATION_ORDER if d in set(results.duration)]
    figure, axes = plt.subplots(1, len(durations), figsize=(5 * len(durations), 4),
                                sharey=True, squeeze=False)
    for axis, duration in zip(axes[0], durations):
        subset = results[results.duration == duration]
        per_arm = subset.groupby(["family", "model", "arm"]).agg(
            accuracy=("correct", "mean"), tokens=("input_tokens", "mean")
        ).reset_index()
        for (family, model), group in per_arm.groupby(["family", "model"]):
            group = group.sort_values("tokens")
            axis.plot(group.tokens, group.accuracy, marker="o", label=f"{family} ({model})")
        axis.set_title(duration)
        axis.set_xscale("log")
        axis.set_xlabel("mean billed input tokens")
        axis.grid(alpha=0.3)
    axes[0][0].set_ylabel("accuracy")
    axes[0][-1].legend(fontsize="small")
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)
    return out_path


def _encode_time_line(encode_stats_path: Path, video_ids: set[str] | None = None) -> str:
    """Median encode time per minute of video, counting analysis plus speech.

    Only videos in video_ids (when given) count, and only each video's last successful row
    (a re-encode supersedes earlier rows). Rows written before speech_seconds existed count
    their speech as 0.
    """
    parsed = read_jsonl(encode_stats_path)
    if video_ids is not None:
        parsed = [row for row in parsed if row["video"] in video_ids]
    # Error rows carry an "error" key, a null duration_s and possibly a null encode_seconds.
    succeeded = [row for row in parsed if "error" not in row]
    if not succeeded:
        return f"No successfully encoded videos ({len(parsed)} error rows)."
    stats = pd.DataFrame(succeeded).drop_duplicates("video", keep="last")
    if "speech_seconds" not in stats.columns:
        stats["speech_seconds"] = 0.0
    # A zero or null duration has no per-minute rate; skip it rather than divide by zero.
    stats = stats[stats.duration_s.notna() & (stats.duration_s > 0)]
    if stats.empty:
        return "No encoded videos with a positive duration."
    total_seconds = stats.encode_seconds + stats.speech_seconds.fillna(0.0)
    per_minute = total_seconds / (stats.duration_s / 60.0)
    return (f"Median {per_minute.median():.1f} s of encoding per minute of video "
            f"over {len(stats)} videos.")


def _coverage_warnings(results: pd.DataFrame, errors: pd.DataFrame,
                       summary: pd.DataFrame) -> list[str]:
    """One "Warning:" line per arm whose scored request count is not the expected count, and
    per arm that has errors but no results at all."""
    scored_counts = scored_rows(results).groupby("arm").size()
    lines = []
    for row in summary.itertuples():
        if row.expected_questions is None or pd.isna(row.expected_questions):
            continue
        scored = int(scored_counts.get(row.arm, 0))
        if scored != int(row.expected_questions):
            lines.append(
                f"Warning: arm {row.arm} has {scored} scored requests but "
                f"{int(row.expected_questions)} expected; "
                f"{row.unresolved_errors} unresolved errors in errors.jsonl."
            )
    for arm in sorted(set(errors.arm) - set(summary.arm)):
        lines.append(f"Warning: arm {arm} has errors in errors.jsonl and no results.")
    return [*lines, ""] if lines else []


def write_report(
    results_dir: str | Path,
    out_dir: str | Path | None = None,
    encode_stats_path: str | Path | None = None,
) -> list[Path]:
    results_dir = Path(results_dir)
    out_dir = Path(out_dir) if out_dir else results_dir / "report"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(results_dir)
    errors = load_errors(results_dir)
    summary = arm_summary(results, errors, load_slice_size(results_dir),
                          load_plan(results_dir))
    paired = paired_comparisons(results, summary)
    blind_letter, blind_accuracy = blind_letter_accuracy(results)
    references = {f"blind letter {blind_letter}": blind_accuracy}
    for row in summary[summary.kind == "question_only"].itertuples():
        references[f"question only ({row.model})"] = row.accuracy

    written = []
    summary_path = out_dir / "arm_summary.csv"
    summary.to_csv(summary_path, index=False)
    paired_path = out_dir / "paired.csv"
    paired.to_csv(paired_path, index=False)
    written += [summary_path, paired_path]
    written.append(plot_accuracy_vs_tokens(summary, references, out_dir / "accuracy_vs_tokens.png"))
    written.append(plot_accuracy_by_duration(results, out_dir / "accuracy_by_duration.png"))

    failure_sections = ["# Failure gallery", ""]
    for pair in paired.itertuples():
        gallery = failure_gallery(results, pair.codec_arm, pair.baseline_arm)
        failure_sections += [f"## {pair.codec_arm} wrong, {pair.baseline_arm} right", "",
                             markdown_table(gallery) if len(gallery) else "None.", ""]
    failures_path = out_dir / "failures.md"
    failures_path.write_text("\n".join(failure_sections), encoding="utf-8")
    written.append(failures_path)

    report_lines = [
        f"# Results: {results_dir.name}",
        "",
        f"{results.question_id.nunique()} questions, {len(results)} requests, "
        f"${results.usd.sum():.2f} recorded spend.",
        "",
        "## Arms and controls",
        "",
        markdown_table(summary[SUMMARY_COLUMNS]),
        "",
        *_coverage_warnings(results, errors, summary),
        f'Note: arms marked "{NOT_TRANSCRIPT_CONTROLLED}" do not use the shared faster-whisper '
        "transcript that the other arms use." if (summary.note != "").any() else "",
        "",
        f"Blind letter baseline (always answer {blind_letter}): {blind_accuracy:.3f}.",
        "",
        "## Paired comparisons at matched tokens",
        "",
        markdown_table(paired) if len(paired) else
        "No codec arm had a uniform-frames arm within 33% of its mean billed tokens.",
        "",
    ]
    if encode_stats_path is not None:
        encode_line = _encode_time_line(Path(encode_stats_path), set(results.videoID))
        report_lines += ["## Encode time", "", encode_line, ""]
    report_lines += [
        "## Figures",
        "",
        "![Accuracy against billed tokens](accuracy_vs_tokens.png)",
        "",
        "![Accuracy by duration](accuracy_by_duration.png)",
        "",
    ]
    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    written.append(report_path)
    return written
