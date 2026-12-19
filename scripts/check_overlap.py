"""Check that benchmark sentences do not appear in the training or dev data.

A benchmark row is flagged when a large share of its syllable n-grams occurs in
a single training chunk. Exact copies score 1.0, and near-copies (small
spelling or punctuation differences) score high too.

Usage:
    python scripts/check_overlap.py data/test/drafts.jsonl
    python scripts/check_overlap.py data/test/benchmark_v1.jsonl --against data/train/tsegment_train.jsonl data/dev/tsegment_dev.jsonl

Exit code 1 if any row is flagged.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

SYLLABLE = re.compile(r"[\u0F40-\u0FBC]+")


def grams(text: str, n: int) -> set[tuple[str, ...]]:
    syls = SYLLABLE.findall(text)
    if len(syls) < n:
        return {tuple(syls)} if syls else set()
    return {tuple(syls[i : i + n]) for i in range(len(syls) - n + 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test_file", type=Path)
    ap.add_argument(
        "--against",
        type=Path,
        nargs="+",
        default=[Path("data/train/tsegment_train.jsonl"), Path("data/dev/tsegment_dev.jsonl")],
    )
    ap.add_argument("-n", type=int, default=4, help="syllable n-gram size")
    ap.add_argument("--threshold", type=float, default=0.5, help="flag at this share of shared n-grams")
    args = ap.parse_args()

    tests = [json.loads(line) for line in args.test_file.open(encoding="utf-8") if line.strip()]
    test_grams = [grams(r["raw"], args.n) for r in tests]
    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, g in enumerate(test_grams):
        for gram in g:
            index[gram].append(i)

    best = [(0.0, "")] * len(tests)
    for path in args.against:
        if not path.exists():
            sys.exit(f"{path} not found. Build it with scripts/prepare_bows.py and scripts/convert_bows.py")
        with path.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                hits: dict[int, int] = defaultdict(int)
                for gram in grams(row["raw"], args.n):
                    for i in index.get(gram, ()):
                        hits[i] += 1
                for i, h in hits.items():
                    share = h / len(test_grams[i])
                    if share > best[i][0]:
                        best[i] = (share, row["id"])

    flagged = 0
    for r, (share, src) in zip(tests, best):
        if share >= args.threshold:
            flagged += 1
            print(f"id={r['id']}: {share:.0%} of its {args.n}-grams appear in {src}")
    print(f"{flagged} of {len(tests)} rows flagged (threshold {args.threshold:.0%}).")
    return 1 if flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
