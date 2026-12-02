# A model-native video codec: design

Author: jaeminbird. Date: 2026-12-01. Status: design approved in brainstorming; implementation plan not yet written.

## Why this project

A personal research project, chosen because it's interesting and unusual, not to mirror any job. It replaces Pulse on the resume. It should end in a measured result and a public write-up, not a product.

## The question

How few tokens does a multimodal model need to understand a video, and can a video format built for models make them understand it better, not just cheaper?

Models spend tokens evenly: a fixed cost per sampled frame. Video is uneven. Most frames repeat, much of the information is text or speech, and what matters is often a small moving region or a brief moment that fixed-rate sampling skips.

## Hypothesis

At some token budget, video encoded in this format and rendered for Claude beats both naive fixed-rate frames and Gemini's native video on question-answering accuracy, while using substantially fewer tokens. Expected sources of the gain:

- **Time:** every element carries an explicit timestamp; models are weak at telling when something happened.
- **Text:** on-screen text that downsampled frames make unreadable is given exactly.
- **Detail:** full resolution is spent on regions that changed, not spread evenly.
- **Brief moments:** importance ranking keeps short events that fixed sampling misses.

## The core idea: encode once, render at any budget

Borrowed from progressive image coding: the stream is ordered by importance, so cutting it at any token count gives the best representation for that budget. One encode yields the whole accuracy-versus-tokens curve.

## Stages

1. **Stage 1 (this spec):** the v1 format in a simple container, the encoder, renderers, and the full evaluation. About 4 weeks of evenings and weekends.
2. **Stage 2:** freeze the format's semantics into a custom progressive bitstream with a written spec, an encoder and a decoder (Rust with Python bindings is the leading option), and benchmark file size against the source MP4. Designed after stage 1's results, because the format will change while learning what improves accuracy.
3. **Stretch:** a small learned, question-aware model that predicts which elements matter, compared against the rule-based ranking.

## The format (v1)

A container file (working extension `.vcf`) holding a manifest plus tracks. Every element carries a timestamp or time range, a kind, a payload, a token cost per target model, and an importance score.

| Track | Contents |
|---|---|
| Keyframes | One frame per shot or scene, stored at a few resolution tiers |
| Patches | Regions that changed between keyframes: cropped image, position, time |
| Text | On-screen text from OCR, deduplicated across frames, with time ranges |
| Speech | Timestamped transcript |

The v1 container is a zip of `manifest.json` plus image assets. The manifest records the encoder version, settings, source video metadata, and any analyzer that failed (so a missing track is explicit, not silent).

## Components

| Unit | Responsibility | Interface |
|---|---|---|
| `probe` | Read duration, fps, resolution, audio presence | path in, metadata out |
| `analyzers/shots` | Detect shot and scene boundaries, pick keyframes | video in, keyframe elements out |
| `analyzers/dedup` | Drop near-duplicate frames (perceptual hash plus pixel-difference threshold) | frames in, kept frames out |
| `analyzers/patches` | Find and crop changed regions between kept frames | frames in, patch elements out |
| `analyzers/ocr` | Extract on-screen text, merge repeats across time | frames in, text elements out |
| `analyzers/speech` | Transcribe audio with timestamps (local Whisper) | audio in, speech elements out |
| `rank` | Score elements and order them into priority layers; rules are swappable | elements in, ordered elements out |
| `container` | Write and read the v1 file | elements to file, file to elements |
| `render/claude` | Build one Messages API request: interleaved images and timestamped text, within budget, in time order | file and budget in, request out |
| `render/gemini` | Same content for Gemini, for the like-for-like comparison | file and budget in, request out |
| `render/preview` | A local HTML player showing exactly what the model saw at a budget | file and budget in, HTML out |
| `bench` | Load questions, render, call models, score, record | config in, results table out |
| `report` | Curves, control results, failure galleries | results in, figures out |

Language: Python. Video decoding through ffmpeg. Exact libraries for shot detection, OCR and speech are chosen during planning.

## Data flow

Video goes through the analyzers, then `rank`, then `container`, producing a `.vcf`. Encoding happens once per video and is cached. Everything downstream reads the `.vcf`, never the video: `render` plus a budget produces a model request, `bench` scores the answer, `report` draws the figures.

## Rendering rules

- Take elements in priority order until the budget is spent, then emit them in time order.
- Each renderer counts tokens by its model's own rules, so a budget means the same thing for every model. Planning verifies the counts against the usage each API reports.
- Every element is labelled with its timestamp in the rendered request.

## Evaluation

**Benchmarks.** Public multiple-choice video QA only, so scoring is exact:

- Video-MME as the primary set: several content domains and short, medium and long videos, so results break down by content type.
- One long-form or egocentric set (e.g. EgoSchema) as a stress test for constantly moving footage.
- Exact choices, versions and licenses are confirmed during planning.

**Two model tiers.**

- **Scale tier:** a local open vision-language model that fits on an RTX 2080 (8 GB), for example a small Qwen-VL, quantized if needed. Runs the full grid (thousands of questions, every configuration, several budgets) at no API cost.
- **Headline tier:** Claude (primary) and Gemini native video (baseline), on a fixed, balanced slice of a few hundred questions with the best configurations.

**Configurations.**

- Baselines: naive fixed-rate frames to each model; Gemini native video.
- Tracks added one at a time: keyframes, then patches, then text, then speech.
- Ranking rules switched on and off.
- Each configuration at several budgets (one encode serves them all).

**Controls that make the accuracy claim honest.**

- **Text-only:** text and speech tracks with no images. If this matches the full codec, the visual coding added nothing.
- **Visual-only:** keyframes and patches without text tracks, against naive frames at equal tokens. This isolates the codec's own contribution.

**Metrics.** Accuracy with confidence intervals (repeated trials on a subset), input tokens, dollars and latency per question, encode time per minute of video.

**Budget.** About $50 of API spend, all on the headline tier: Message Batches discount, the cheapest Claude model with non-trivial accuracy as the primary, a spot check on a stronger model, Gemini's free tier where possible. The slice is sized against current prices before anything runs.

**Write-up anchors.**

- Accuracy against tokens, one curve per content type, baselines marked.
- The text-only and visual-only control results.
- A failure analysis: 10 to 20 wrong answers with preview-player screenshots of what the model saw and what the codec dropped.
- Negative results reported plainly if a track or rule doesn't help.

## Error handling

- Each analyzer fails independently. A failed analyzer leaves its track empty and records the failure in the manifest; the encode still succeeds.
- Model calls retry with backoff. Every request and response is logged to disk so an interrupted run resumes without paying twice.
- `bench` refuses to run if the frozen question slice has changed since results were last recorded.

## Testing

- Analyzer unit tests on tiny synthetic clips generated with ffmpeg, with known ground truth (a cut at second 3, text appearing at second 5, a box moving in one corner).
- Container round-trip tests: write, read, compare.
- Renderer tests: output stays under budget, elements are in time order, timestamps are present.
- A smoke bench of 5 questions on the local model, run in CI.

## Out of scope for stage 1

Training any model, real-time or streaming encoding, a custom bitstream, a UI beyond the CLI and the preview player, and hosting.

## Open items for planning

- Benchmark choices, licenses and download sizes; whether a Video-MME subset is enough for the scale tier.
- Which local VLM fits in 8 GB with usable accuracy on these benchmarks.
- Current Claude and Gemini token rules and prices for images and video, to size the headline slice.
- Repo name, from video-coding vocabulary per the naming playbook. Candidates: `proxy` (editors' low-resolution stand-in media), `mezzanine` (an intermediate format other outputs are made from), `sidecar` (a companion file carrying extra tracks).

## Success criteria

- The format, encoder and renderers work end to end on both benchmarks.
- The full ablation grid has run on the local tier and the headline slice on Claude and Gemini.
- The write-up states whether the hypothesis held, with the controls, and is published with the code.

## Amendments after research (2026-12-01)

Research reports are in `research/` next to this file: `prior-art.md`, `benchmarks.md`, `tooling.md`, `costs-and-baselines.md`, `api-facts.md`. These amendments override the sections above where they conflict.

**Positioning.** Three 2026 works are close and must be cited and contrasted in the write-up: MEC "One Ranking, Any Budget" (arXiv 2608.05707; cut-anywhere ranking, but frames only and re-ranked per question), Lembas (2611.32938; splits a budget between frames and subtitles per question, open models), Memryoshka (2611.35456; truncatable rate-distortion memory inside an open model). Video-RAG already does the OCR and transcript side channel. The open contribution is a **question-blind ranking computed once at encode time**, mixing keyframes, patches, OCR and transcript in one stream, rendered to closed APIs, with published accuracy-versus-billed-tokens curves against Gemini's own settings. A 2026 study of 21 pruning methods (2611.25537) found question-blind coverage methods match question-aware ones, which supports the design.

**Benchmarks.** Primary: Video-MME v1 (`lmms-eval/Video-MME`, pin commit `ead1408f75b618502df9a1d8e0950166bf0a2a0b`), 4 options, ungated, academic-use only. Headline slice: 100 videos x 3 questions = 300, stratified 34/33/33 by duration and proportional by domain, seed 20261201; the list is `research/headline_100videos.csv` (11.5 GB). Scale slice: 450 videos / 1,350 questions (150 per duration bucket, same rule, about 51 GB) because E: has 83 GB free; the headline 100 videos are inside it. Secondary stress test: LVBench (`lmms-eval/LVBench`), used later for evidence-retention checks via its `time_reference` field. Videos are pulled one at a time from the remote zips with HTTP range requests.

**Models.** The ablation grid runs on `claude-haiku-5-5` via Message Batches (about $1.30 to $5 per configuration at 1,350 to 3,000 questions), not only on the local model. Settings: effort `low`, thinking `{"type": "disabled"}` (allowed on Haiku 5.5 at effort high or below), answer constrained to one letter, every request kept under 100K input tokens (Haiku's price cliff) and under 20 images or with every image at most 3,000 px per side. Spot check: `claude-sonnet-5-5`. Gemini baselines: `gemini-3.1-flash-lite` (cheapest) for static native video at default and low resolution, `gemini-3.5-flash-lite` for agentic video mode (the cheapest model that supports it). The local VLM tier (Qwen3-VL-4B-Instruct GGUF Q8_0 via llama.cpp's Windows CUDA build, OpenAI-compatible server) becomes optional: free iteration while tuning, not the reported grid.

**Mandatory baselines and controls,** all at matched billed tokens and on the same questions: question-only (no video; about 31% of Video-MME is answerable from prior knowledge), blind letter (always the most common letter: 31% on the headline slice), uniform frames swept by frame count and resolution, uniform frames plus the full transcript, transcript only, codec text-only, codec visual-only, Gemini static default, Gemini static low, Gemini agentic. Every arm that uses speech uses the **same** transcript, produced by this project's own ASR, never the benchmark's SRT, so text is held constant across arms.

**Statistics.** Paired comparisons on identical questions: McNemar's test, and a bootstrap that resamples videos (questions from one video are correlated). 300 questions give about +/-5.5 points on a single accuracy; per-domain cells are descriptive only. Expect small effects: training-free selectors add 1 to 6 points over uniform sampling at equal budget.

**Tooling.** uv with Python 3.13. PyAV decoding, PySceneDetect 0.7.3 (breaking API vs 0.6), imagehash plus SSIM for dedup, OpenCV for change regions, RapidOCR on onnxruntime, faster-whisper on CUDA with `compute_type="float16"` or `"int8_float16"` (no bf16 on Turing). WebP for stored assets, JPEG for anything sent to a model.

**Licensing.** The repo may become public: never commit benchmark videos, frames, encoded files or previews of benchmark content. Publish code, question IDs and aggregate results only. Data lives outside the repo (`E:\codec-data`).
