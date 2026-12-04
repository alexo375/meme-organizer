"""Minimal CLI entrypoint for launching the curation UI."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from meme_organizer.curation.server import CurationAppFactory


def main() -> None:
    """Run the curation web UI."""
    parser = argparse.ArgumentParser(prog="meme-label")
    sub = parser.add_subparsers(dest="command", required=True)
    curate_cmd = sub.add_parser("curate")
    curate_cmd.add_argument("--host", default="127.0.0.1")
    curate_cmd.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    if args.command == "curate":
        app = CurationAppFactory.create_app(Path("data/silver"), Path("data/gold"))
        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
