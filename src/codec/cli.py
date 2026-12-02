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


COMMAND_REGISTRARS: list[Callable[[argparse._SubParsersAction], None]] = []
