"""Create the onsite harness credential files in the current user's profile."""
from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import sys


def write_private(path: Path, content: str) -> None:
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as file:
        file.write(content + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wallx-only", action="store_true", help="only prepare WALL-X passthrough")
    args = parser.parse_args()
    if not sys.stdin.isatty():
        parser.error("Run this command in an interactive terminal.")

    directory = Path.home() / ".embodied-agent-hackathon"
    directory.mkdir(mode=0o700, exist_ok=True)
    destinations = [("WALL-X", directory / "wallx_headers.json")]
    if not args.wallx_only:
        destinations.append(("DeepSeek", directory / "deepseek.key"))

    for provider, path in destinations:
        if path.exists():
            print(f"Using existing file {path}")
            continue
        secret = getpass.getpass(f"{provider} API key: ").strip()
        if not secret:
            parser.error(f"Missing {provider} API key.")
        if provider == "WALL-X":
            secret = json.dumps({"Authorization": "Bearer " + secret})
        write_private(path, secret)
        print(f"Created {path}")


if __name__ == "__main__":
    main()
