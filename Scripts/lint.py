#!/usr/bin/env python3
"""Run the shared Logging lint policy (checks configuration before linting)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--init", action="store_true")
    parser.add_argument("--all-files", action="store_true")
    parser.add_argument("--take", help="Comma-separated linter codes")
    parser.add_argument("--apply-patches", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args(argv)
    flags = []
    if args.take:
        flags += ["--take", args.take]
    if args.init:
        flags.append("init")
    else:
        if args.all_files:
            flags.append("--all-files")
        if args.apply_patches:
            flags.append("--apply-patches")
        flags += args.paths
    command = [
        sys.executable,
        "-m",
        "lint_tool",
        "policy",
        "run",
        str(ROOT),
        "--",
        *flags,
    ]
    print("Running:", subprocess.list2cmdline(command), flush=True)
    return (
        0 if args.dry_run else subprocess.run(command, cwd=ROOT, check=False).returncode
    )


if __name__ == "__main__":
    raise SystemExit(main())
