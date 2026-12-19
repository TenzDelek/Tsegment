"""Command line: `tsegment "བོད་ཀྱི་སྐད་ཡིག"`, or `tsegment < file.txt` (one text per line)."""
from __future__ import annotations

import argparse
import sys

from . import DEFAULT_MODEL, __version__, load


def main() -> int:
    ap = argparse.ArgumentParser(prog="tsegment", description="Cut Tibetan text into words.")
    ap.add_argument("text", nargs="*", help="text to cut; without it, lines are read from standard input")
    ap.add_argument("--model", help=f"Hugging Face id or local folder (default: {DEFAULT_MODEL})")
    ap.add_argument("--no-particles", action="store_true", help="leave fused particles on their word: no `+` in the output")
    ap.add_argument("--version", action="version", version=__version__)
    args = ap.parse_args()

    lines = [" ".join(args.text)] if args.text else [line.rstrip("\n") for line in sys.stdin]
    seg = load(args.model)
    for line, out in zip(lines, seg.cut_many(lines)):
        print(out.replace("+", "") if args.no_particles else out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
