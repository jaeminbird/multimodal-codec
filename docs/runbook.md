# Run book

The exact order for stage 1 runs. Every command runs from `E:\codec` in PowerShell.
Nothing under `E:\codec-data` is ever committed.

## Headline arms

The headline config runs 20 arms on the same 300 questions: question-only, uniform
frames swept by count and resolution, uniform frames plus the shared transcript,
transcript only, codec at three budgets, codec text-only, codec visual-only at three
budgets, the Sonnet spot check, Gemini static (default and low resolution), Gemini
codec, and Gemini agentic. Three arms repeat 3 times for run-to-run variance.

Note: the `gemini_agentic` arm hears the video's own audio, so it is not
transcript-controlled. Every other arm that uses speech uses the codec's own
faster-whisper transcript. Treat `gemini_agentic` as a separate comparison, not a
matched control.

## 0. Once per machine

    $env:CODEC_DATA = "E:\codec-data"
    $env:HF_HOME = "E:\hf-cache"
    $env:CODEC_WHISPER_DEVICE = "cuda"
    uv sync
    uv run pytest

Set `ANTHROPIC_API_KEY` and `GEMINI_API_KEY` in the user environment (System
Properties, Environment Variables), then open a new shell. Before any live command, set
a Claude Console workspace spend limit of $30 and a Gemini project budget alert at $20.

`CODEC_WHISPER_DEVICE = "cuda"` makes speech strict: it fails fast instead of silently
falling back to CPU, which would take days on the scale slice. The CUDA 12 cuBLAS
packages are a base dependency on Windows, so `uv sync` already installs them. Close
Steam and the NVIDIA overlay before encoding (Whisper needs the GPU memory).

Check Whisper runs on CUDA: `uv run pytest tests/test_speech.py -m slow -v` must pass
with the variable set.

## 1. Headline slice: fetch and encode (about 11.5 GB)

    uv run codec data fetch --slice headline
    uv run codec encode-dir E:\codec-data\videomme\videos E:\codec-data\videomme\vcf --workers 4

Expected time: about 30 h of footage at roughly 2.9x realtime, so about 10 h. Measured
2026-12-14: 4 videos, 1,340 s of footage in 463 s, peak VRAM 3.1 GB on the RTX 2080
8 GB.

Check `E:\codec-data\videomme\vcf\encode_stats.jsonl`: any video with failures needs a
look before running models. Spot-check two previews (local only, never committed):

    uv run codec preview E:\codec-data\videomme\vcf\<videoID>.vcf --budget 8000 --out E:\codec-data\previews\<videoID>.preview.html

## 2. Pilot (under $2)

Follow Task 22 Step 4 in docs/plan.md: live tests, `scripts/pilot.py claude-tokens`,
`scripts/pilot.py gemini-usage`, then:

    uv run codec bench run experiments/pilot.json --dry-run
    uv run codec bench run experiments/pilot.json
    uv run codec report E:\codec-data\runs\pilot

This step is required before step 3. From `docs/calibration.md`:

- Update the measured constants in `src/codec/tokens.py`.
- In `experiments/headline.json`, set `gemini_agentic` `est_usd_per_question` to 1.25
  times the pilot's measured mean cost per question (the committed 0.0167 is only a
  placeholder) and update its `notes`.

Commit both changes.

Gate: the pilot must finish with 0 errors on `gemini_static_default`,
`gemini_static_low` and `gemini_codec_8k`. Every Gemini request is sent as a background
interaction, which so far is checked only against the SDK source; errors on these arms
mean the API refuses that mode and the client must be fixed before step 3.

## 3. Headline run (cap $25)

    uv run codec bench run experiments/headline.json --dry-run

Read the per-arm estimates. If the total is above $25, cut `gemini_static_low` first
(if the pilot showed it equals the default), then the Sonnet arms to fewer questions
with `"max_questions": 150`. Then:

    uv run codec bench run experiments/headline.json

Interrupted runs resume with the same command; submitted batches are collected, not
re-sent, and Gemini uploads less than 46 h old are reused from `gemini_uploads.json`
in the run directory. Errors are listed in `errors.jsonl` and retried on the next run.
A request that fails while being built (a missing video, a failed Gemini upload) is an
error row and the run continues with the other questions. A Gemini interaction that was
accepted but did not complete (poll timeout, a status such as `incomplete` or
`budget_exceeded`, or no billed usage) is never re-sent within the run: its error row
holds the `interaction_id` and the reported usage cost, or, when usage is unknown, the
arm's estimated cost with `usd_estimated: true`; either counts toward `max_usd`. Look
up such an interaction before rerunning, since the rerun pays again. A poll that passes
30 minutes also asks Gemini to cancel the interaction. Every Gemini request is a
background interaction and the SDK's own retries are off, so no request is silently
re-sent. A request that fails because Gemini no longer has its uploaded file drops that
file from `gemini_uploads.json` when the error names the file, so the next run uploads
it again.

Warning: never change an arm's parameters (kind, model, budget, frames, resolution,
rules, repeats, and so on) after it has results in a run directory. Resume skips every
question the arm already answered, so the old and new settings would be mixed under one
arm name. Rename the arm instead (for example `codec_8k_v2`); the new name starts from
scratch and the old rows stay as they were.

## 4. Scale slice: fetch and encode (about 40 GB more)

Check free space on E: first (`Get-PSDrive E`); the scale slice needs about 51 GB in
total including the headline videos.

    uv run codec data fetch --slice scale
    uv run codec encode-dir E:\codec-data\videomme\videos E:\codec-data\videomme\vcf --workers 4

## 5. Scale run (cap $8)

    uv run codec bench run experiments/scale_haiku.json --dry-run
    uv run codec bench run experiments/scale_haiku.json

## 6. Report

    uv run codec report E:\codec-data\runs\headline --encode-stats E:\codec-data\videomme\vcf\encode_stats.jsonl
    uv run codec report E:\codec-data\runs\scale_haiku

`arm_summary.csv` and the arms table in `report.md` have `expected_questions` (the
arm's `expected_requests` from `plan.json`, which every `bench run`, including
`--dry-run`, writes in the run directory and which accounts for `durations`,
`max_questions` and `repeats`; for an arm missing from the plan, the slice size from
`slice.json` times its repeats) and `unresolved_errors` (custom
ids in `errors.jsonl` with no result row). `report.md` prints a `Warning:` line for any
arm whose scored requests differ from `expected_questions`; resume the run to retry
those errors before using the numbers.

The encode time line (with `--encode-stats`) counts only the videos in that run, uses
each video's last successful row in `encode_stats.jsonl`, and adds speech to analysis:
`encode_seconds` is the analysis time excluding speech and `speech_seconds` the
transcription time, in both the sequential and the `--workers` path. Rows written before
`speech_seconds` existed count their speech as 0.

`failures.md` lists questions the codec got wrong and the matched uniform baseline got
right, with the `codec preview` command for each; pick 10 to 20 for the write-up's
failure analysis. Only aggregate tables and figures are published; benchmark frames
in figures or previews stay local.
