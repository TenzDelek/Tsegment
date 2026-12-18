"""Build Tsegment training data from WeBuddhist/Bo-word-segmentation-data.

Only the human-reviewed part is used (the `csv/*` sources). The SegPOS part
has no recorded annotator or reviewer and closely matches Botok's output, so
it is left out.

Usage:
    python scripts/prepare_bows.py /path/to/Bo-word-segmentation-data/output/dataset

Writes (not tracked by git):
    data/train/bows_train.jsonl
    data/dev/bows_dev.jsonl

Each output line uses the Tsegment test-set format: `id`, `type`, `source`,
`raw`, `cut`, `note`. In `cut` a space marks a word boundary and `+` marks an
attached particle inside a syllable. Reviewer emails are not copied.

Long records are split into chunks at shad (།) boundaries. The train/dev split
is made per source record, so chunks of one record never land in both.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

LETTER = re.compile(r"[\u0F40-\u0F7E\u0F80-\u0F87\u0F8D-\u0FBC]")
NOISE = re.compile(r"[A-Za-z{}\[\]<>]")
SHAD = re.compile(r"^[\u0F0D-\u0F14\s]+$")

TYPE_BY_SOURCE = {
    "csv/1.csv": "classical",
    "csv/3.csv": "modern",  # modern dictionary definitions
    "csv/split with space.csv": "classical",
}


def to_cut(tokens: list[str]) -> str:
    """Join tokens; use '+' where a boundary falls inside a syllable."""
    out = tokens[0]
    for prev, tok in zip(tokens, tokens[1:]):
        inside = LETTER.match(prev[-1]) and LETTER.match(tok[0])
        out += ("+" if inside else " ") + tok
    return out


def chunks(tokens: list[str], max_tokens: int, min_tokens: int) -> list[list[str]]:
    """Split at shad tokens, merging pieces up to `max_tokens`."""
    pieces, cur = [], []
    for tok in tokens:
        cur.append(tok)
        if SHAD.match(tok):
            pieces.append(cur)
            cur = []
    if cur:
        pieces.append(cur)

    out, buf = [], []
    for piece in pieces:
        while len(piece) > max_tokens:  # a single overlong piece: hard cut
            if buf:
                out.append(buf)
                buf = []
            out.append(piece[:max_tokens])
            piece = piece[max_tokens:]
        if buf and len(buf) + len(piece) > max_tokens:
            out.append(buf)
            buf = []
        buf = buf + piece
        if len(buf) >= min_tokens:
            out.append(buf)
            buf = []
    if buf:
        if out and len(out[-1]) + len(buf) <= max_tokens:
            out[-1] = out[-1] + buf
        else:
            out.append(buf)
    return [c for c in out if any(LETTER.search(t) for t in c)]


def is_dev(record_id: str, dev_percent: int) -> bool:
    h = int(hashlib.sha256(record_id.encode()).hexdigest(), 16)
    return h % 100 < dev_percent


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset_dir", type=Path, help="Bo-word-segmentation-data/output/dataset")
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--dev-percent", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--min-tokens", type=int, default=20)
    args = ap.parse_args()

    files = sorted(args.dataset_dir.glob("batch_*.jsonl"))
    if not files:
        sys.exit(f"no batch_*.jsonl files in {args.dataset_dir}")

    (args.out / "train").mkdir(parents=True, exist_ok=True)
    (args.out / "dev").mkdir(parents=True, exist_ok=True)
    train = (args.out / "train" / "bows_train.jsonl").open("w", encoding="utf-8")
    dev = (args.out / "dev" / "bows_dev.jsonl").open("w", encoding="utf-8")

    stats: Counter = Counter()
    seen_reviewed = False
    for f in files:
        batch_has_reviewed = False
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            src = r["source"]["dataset"]
            if src not in TYPE_BY_SOURCE:
                continue
            batch_has_reviewed = True
            if r["annotation"].get("review_status") != "reviewed":
                stats["skipped_not_reviewed"] += 1
                continue
            if NOISE.search(r["segmented_text"]):
                stats["skipped_noise"] += 1
                continue
            tokens = r["segmented_text"].split()
            if not tokens:
                continue
            if any("+" in t for t in tokens):  # '+' is our particle marker
                stats["skipped_plus_sign"] += 1
                continue
            split = dev if is_dev(r["id"], args.dev_percent) else train
            for n, chunk in enumerate(chunks(tokens, args.max_tokens, args.min_tokens)):
                row = {
                    "id": f"{r['id']}-{n}",
                    "type": TYPE_BY_SOURCE[src],
                    "source": f"bo-word-segmentation-data {src} record {r['source'].get('record_id', '')}".strip(),
                    "raw": "".join(chunk),
                    "cut": to_cut(chunk),
                    "note": "",
                }
                split.write(json.dumps(row, ensure_ascii=False) + "\n")
                stats[f"{'dev' if split is dev else 'train'}_{TYPE_BY_SOURCE[src]}"] += 1
            stats[f"records_{src}"] += 1
        # Reviewed records come first in the dataset; stop once they run out.
        if batch_has_reviewed:
            seen_reviewed = True
        elif seen_reviewed:
            break

    train.close()
    dev.close()
    for k, v in sorted(stats.items()):
        print(f"{k:<40}{v:>10,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
