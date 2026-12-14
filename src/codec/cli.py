"""Command-line entry point. Each command is added by one registrar function listed at the bottom."""

from __future__ import annotations

import argparse
from collections.abc import Callable

from codec import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="codec",
        description="Encode videos into ranked element streams and render them for models.",
    )
    parser.add_argument("--version", action="version", version=f"codec {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="command")
    for register_command in COMMAND_REGISTRARS:
        register_command(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    return int(arguments.handler(arguments) or 0)


def _encode_settings(arguments: argparse.Namespace):
    from codec.encode import EncodeSettings

    return EncodeSettings(enable_ocr=not arguments.no_ocr, enable_speech=not arguments.no_speech)


def _run_encode(arguments: argparse.Namespace) -> int:
    from codec.encode import encode

    manifest = encode(arguments.video, arguments.out, _encode_settings(arguments), force=arguments.force)
    print(f"{arguments.out}: {len(manifest.elements)} elements, "
          f"{manifest.stats.get('encode_seconds', 0)} s, failures: {manifest.failures or 'none'}")
    return 0


def register_encode(subparsers) -> None:
    parser = subparsers.add_parser("encode", help="encode one video into a .vcf file")
    parser.add_argument("video")
    parser.add_argument("out")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--no-speech", action="store_true")
    parser.add_argument("--force", action="store_true", help="re-encode even if cached")
    parser.set_defaults(handler=_run_encode)


def _run_encode_dir(arguments: argparse.Namespace) -> int:
    from codec.encode import encode_directory

    rows = encode_directory(arguments.videos_dir, arguments.vcf_dir, _encode_settings(arguments),
                           workers=arguments.workers)
    print(f"encoded {len(rows)} new videos into {arguments.vcf_dir}")
    return 0


def register_encode_dir(subparsers) -> None:
    parser = subparsers.add_parser("encode-dir", help="encode every .mp4 in a folder")
    parser.add_argument("videos_dir")
    parser.add_argument("vcf_dir")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--no-speech", action="store_true")
    parser.add_argument("--workers", type=int, default=1, help=(
        "worker processes for the CPU analyzers (OCR, shots, dedup, patches); speech "
        "runs once in the parent on the GPU; each worker uses about "
        "cpu_count/workers OCR threads"))
    parser.set_defaults(handler=_run_encode_dir)


def _run_preview(arguments: argparse.Namespace) -> int:
    from codec.container import read_vcf
    from codec.render.preview import PREVIEW_RULES, write_preview

    manifest, load_image = read_vcf(arguments.vcf)
    out_path = write_preview(manifest, load_image, arguments.budget, arguments.out,
                             image_max_side=arguments.image_max_side,
                             rules=PREVIEW_RULES[arguments.rules])
    print(f"wrote {out_path}")
    return 0


def register_preview(subparsers) -> None:
    parser = subparsers.add_parser("preview", help="write an HTML page of what a model sees")
    parser.add_argument("vcf")
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--image-max-side", type=int, default=768)
    parser.add_argument("--rules", choices=["default", "text_only", "visual_only"], default="default")
    parser.set_defaults(handler=_run_preview)


def _run_data_fetch(arguments: argparse.Namespace) -> int:
    from codec.config import videomme_dir
    from codec.data.fetch import (
        VIDEOMME_BASE_URL,
        VIDEOMME_CHUNKS,
        fetch,
        load_or_build_chunk_index,
    )
    from codec.data.videomme import load_questions, load_slice

    questions = load_slice(arguments.slice, load_questions())
    video_ids = sorted(questions.videoID.unique())
    where = load_or_build_chunk_index(
        videomme_dir() / "chunk_index.json", VIDEOMME_BASE_URL, VIDEOMME_CHUNKS
    )
    written = fetch(video_ids, videomme_dir() / "videos", where, VIDEOMME_BASE_URL)
    print(f"slice {arguments.slice}: {len(video_ids)} videos, {len(questions)} questions; "
          f"fetched {len(written)} new into {videomme_dir() / 'videos'}")
    return 0


def register_data(subparsers) -> None:
    parser = subparsers.add_parser("data", help="download benchmark questions and videos")
    data_commands = parser.add_subparsers(dest="data_command", required=True, metavar="command")
    fetch_parser = data_commands.add_parser("fetch", help="fetch the videos of a slice")
    fetch_parser.add_argument("--slice", choices=["pilot", "headline", "scale"], required=True)
    fetch_parser.set_defaults(handler=_run_data_fetch)


COMMAND_REGISTRARS: list[Callable[[argparse._SubParsersAction], None]] = [
    register_encode,
    register_encode_dir,
    register_preview,
    register_data,
]
