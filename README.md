# multimodal-codec

A model-native video format. A video is encoded once into a ranked stream of
timestamped elements (shot keyframes, changed-region crops, on-screen text,
speech), and the stream is cut at any token budget and rendered as a request
for Claude or Gemini.

Stage 1 asks how few tokens a multimodal model needs to answer questions about
a video, measured on Video-MME against uniform frames and Gemini's native video
input at matched billed tokens.

Status: in development. See `docs/design.md` for the design and `docs/plan.md`
for the implementation plan.

## Setup

    uv sync
    uv run pytest

Data (videos, encoded files, run outputs) lives outside the repo in
`E:\codec-data`; set `CODEC_DATA` to use another folder.

## Running the benchmark

`docs/runbook.md` has the exact order: fetch and encode the videos, run the pilot,
then the headline and scale configs in `experiments/`, then the report. Every
`codec bench run` takes `--dry-run` first to print the cost estimate; the run
refuses to start above the config's `max_usd`.

## License note

Benchmark videos, frames, encoded files and previews of benchmark content are
never committed. Only code, question IDs and aggregate results are published.

## License

Code is MIT licensed; see `LICENSE`. Video-MME videos and other benchmark
content keep their own licenses and are not covered.
