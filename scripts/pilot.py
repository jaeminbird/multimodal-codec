"""Live calibration for the pilot. Costs a few cents per command.

Run from E:\\codec:
    uv run python scripts/pilot.py claude-tokens --count 5
    uv run python scripts/pilot.py gemini-usage --video E:\\codec-data\\videomme\\videos\\<id>.mp4
Results are appended to docs/calibration.md.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from PIL import Image

from codec.baselines import gemini_agentic_input, gemini_static_input
from codec.bench import ArmConfig, RequestFactory, RunPaths
from codec.calibration import (
    append_calibration,
    fit_chars_per_token,
    relative_error,
    single_image_claude_request,
)
from codec.config import REPO_ROOT, videomme_dir
from codec.data.videomme import load_questions, load_slice
from codec.imaging import jpeg_base64
from codec.models import ClaudeClient, GeminiClient
from codec.render.common import SYSTEM_PROMPT, question_prompt
from codec.tokens import (
    CHARS_PER_TOKEN,
    GEMINI_IMAGE_TOKENS,
    claude_image_tokens,
    gemini_image_tokens,
    gemini_video_tokens,
)
from codec.video import probe

CALIBRATION_PATH = REPO_ROOT / "docs" / "calibration.md"
HAIKU = "claude-haiku-5-5"
FLASH_LITE = "gemini-3.1-flash-lite"
AGENTIC_MODEL = "gemini-3.5-flash-lite"
IMAGE_SIZES = [(512, 288), (768, 432), (1280, 720), (1000, 1000)]
QUESTION = "What happens in this video?"
OPTIONS = ["A. a person speaks", "B. a car drives", "C. text appears", "D. nothing"]
GENERATION_CONFIG = {"thinking_level": "minimal"}


def claude_tokens(arguments: argparse.Namespace) -> None:
    client = ClaudeClient()
    questions = load_slice("pilot", load_questions()).head(arguments.count)
    factory = RequestFactory(RunPaths(videomme_dir() / "vcf", videomme_dir() / "videos"))
    arms = [
        ArmConfig.from_dict({"name": "transcript_only", "kind": "transcript_only",
                             "provider": "claude", "model": HAIKU, "family": "transcript"}),
        ArmConfig.from_dict({"name": "codec_8k", "kind": "codec", "provider": "claude",
                             "model": HAIKU, "family": "codec", "budget_tokens": 8000}),
        ArmConfig.from_dict({"name": "uniform_32x512", "kind": "uniform_frames",
                             "provider": "claude", "model": HAIKU, "family": "uniform",
                             "n_frames": 32, "max_side": 512}),
    ]
    rows, text_samples = [], []
    for row in questions.to_dict("records"):
        for arm in arms:
            request = factory.build(arm, row)
            estimate = factory.estimate_tokens(arm, row)
            measured = client.count_tokens(request)
            rows.append({"item": row["question_id"], "arm": arm.name, "estimate": estimate,
                         "measured": measured,
                         "error": f"{relative_error(estimate, measured):+.1%}"})
            if arm.kind == "transcript_only":
                characters = len(request["system"]) + sum(
                    len(block["text"]) for block in request["messages"][0]["content"]
                )
                text_samples.append((characters, measured))
    base = client.count_tokens(single_image_claude_request(None))
    for width, height in IMAGE_SIZES:
        measured = client.count_tokens(single_image_claude_request((width, height))) - base
        estimate = claude_image_tokens(width, height)
        rows.append({"item": f"image {width}x{height}", "arm": "-", "estimate": estimate,
                     "measured": measured,
                     "error": f"{relative_error(estimate, measured):+.1%}"})
    ratio = fit_chars_per_token(text_samples)
    notes = (f"Model {HAIKU}. Fitted characters per token on transcript-only requests: "
             f"{ratio:.2f} (tokens.CHARS_PER_TOKEN is {CHARS_PER_TOKEN}).")
    append_calibration(CALIBRATION_PATH, "Claude count_tokens against estimates", rows, notes)
    print(notes)
    for item in rows:
        print(item)


def gemini_usage(arguments: argparse.Namespace) -> None:
    client = GeminiClient()
    video = Path(arguments.video)
    duration = probe(video).duration_s
    uri, mime_type = client.upload_video(video)
    text_only_input = [{"type": "text", "text": SYSTEM_PROMPT},
                       {"type": "text", "text": question_prompt(QUESTION, OPTIONS)}]
    text_tokens = client.answer({"model": FLASH_LITE, "input": text_only_input,
                                 "generation_config": GENERATION_CONFIG}).input_tokens
    cases = [
        ("static default", FLASH_LITE,
         gemini_static_input(uri, mime_type, QUESTION, OPTIONS), False,
         gemini_video_tokens(duration)),
        ("static low", FLASH_LITE,
         gemini_static_input(uri, mime_type, QUESTION, OPTIONS, resolution="low"), False,
         gemini_video_tokens(duration, resolution="low")),
        ("static high", FLASH_LITE,
         gemini_static_input(uri, mime_type, QUESTION, OPTIONS, resolution="high"), False,
         gemini_video_tokens(duration, resolution="high")),
        ("static default with audio", FLASH_LITE,
         gemini_static_input(uri, mime_type, QUESTION, OPTIONS,
                             content_layers=("frames", "audio")), False,
         gemini_video_tokens(duration, include_audio=True)),
        ("agentic", AGENTIC_MODEL, gemini_agentic_input(uri, mime_type, QUESTION, OPTIONS),
         True, None),
    ]
    rows = []
    for name, model, items, background, estimate in cases:
        request = {"model": model, "input": items, "generation_config": GENERATION_CONFIG}
        if background:
            request["background"] = True
        reply = client.answer(request)
        media_tokens = reply.input_tokens - text_tokens
        rows.append({
            "case": name, "model": model, "estimate": estimate if estimate is not None else "-",
            "measured_media_tokens": media_tokens,
            "tokens_per_second": f"{media_tokens / duration:.1f}",
            "output_tokens_incl_thought_and_tools": reply.output_tokens,
            "frames_at_1fps": math.ceil(duration),
        })
    image = Image.new("RGB", (768, 432), (90, 120, 150))
    for level in GEMINI_IMAGE_TOKENS:
        items = [{"type": "image", "data": jpeg_base64(image), "mime_type": "image/jpeg",
                  "resolution": level}, *text_only_input]
        reply = client.answer({"model": FLASH_LITE, "input": items,
                               "generation_config": GENERATION_CONFIG})
        rows.append({"case": f"image {level}", "model": FLASH_LITE,
                     "estimate": gemini_image_tokens(level),
                     "measured_media_tokens": reply.input_tokens - text_tokens,
                     "tokens_per_second": "-", "output_tokens_incl_thought_and_tools":
                     reply.output_tokens, "frames_at_1fps": "-"})
    notes = (f"Video {video.name}, {duration:.1f} s. Text-only request: {text_tokens} input "
             "tokens, subtracted from every row. Per-frame tokens = measured_media_tokens / "
             "frames_at_1fps for the frames-only static rows.")
    append_calibration(CALIBRATION_PATH, "Gemini usage against estimates", rows, notes)
    print(notes)
    for item in rows:
        print(item)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    claude_parser = commands.add_parser("claude-tokens")
    claude_parser.add_argument("--count", type=int, default=5)
    claude_parser.set_defaults(handler=claude_tokens)
    gemini_parser = commands.add_parser("gemini-usage")
    gemini_parser.add_argument("--video", required=True)
    gemini_parser.set_defaults(handler=gemini_usage)
    arguments = parser.parse_args()
    arguments.handler(arguments)


if __name__ == "__main__":
    main()
