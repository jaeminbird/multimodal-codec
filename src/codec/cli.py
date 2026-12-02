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

    rows = encode_directory(arguments.videos_dir, arguments.vcf_dir, _encode_settings(arguments))
    print(f"encoded {len(rows)} new videos into {arguments.vcf_dir}")
    return 0


def register_encode_dir(subparsers) -> None:
    parser = subparsers.add_parser("encode-dir", help="encode every .mp4 in a folder")
    parser.add_argument("videos_dir")
    parser.add_argument("vcf_dir")
    parser.add_argument("--no-ocr", action="store_true")
    parser.add_argument("--no-speech", action="store_true")
    parser.set_defaults(handler=_run_encode_dir)


COMMAND_REGISTRARS: list[Callable[[argparse._SubParsersAction], None]] = [
    register_encode,
    register_encode_dir,
]
