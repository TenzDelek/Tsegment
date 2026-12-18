"""Draft cuts for new benchmark sentences, for a person to correct.

Botok cuts each sentence first, written in the test-set format (space between
words, `+` before an attached particle). The output is a starting point only:
every row is marked as a draft until it has been reviewed against docs/rules.md.

Usage:
    python scripts/draft_cuts.py sentences.txt --type modern --source "..." --start-id 101 \
        >> data/test/drafts.jsonl

`sentences.txt` holds one raw sentence per line. Empty lines and lines that
start with `#` are skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

WHITESPACE = re.compile(r"\s+")


def compact(text: str) -> str:
    return WHITESPACE.sub("", text)


def load_botok(base_path: str | None):
    try:
        from botok import Config, WordTokenizer
    except ImportError:
        sys.exit("Botok is not installed. Run: pip install botok")
    if base_path:
        config = Config(dialect_name="general", base_path=Path(base_path).expanduser())
        return WordTokenizer(config=config)
    return WordTokenizer()


def draft_cut(wt, raw: str) -> str:
    """Botok's cut of `raw`, as a `cut` string."""
    out = ""
    for tok in wt.tokenize(raw, split_affixes=True):
        piece = WHITESPACE.sub(" ", tok.text).strip()
        if not piece:
            continue
        if tok.affix and out:
            out += "+" + piece
        else:
            out += (" " if out else "") + piece
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sentences", type=Path, help="text file, one raw sentence per line")
    ap.add_argument("--type", required=True, choices=["classical", "modern", "colloquial"])
    ap.add_argument("--source", required=True, help="where the sentences come from (title, URL, licence)")
    ap.add_argument("--start-id", type=int, required=True, help="id of the first new row")
    ap.add_argument("--botok-base-path", help="local folder with Botok dialect packs (for offline use)")
    args = ap.parse_args()

    wt = load_botok(args.botok_base_path)
    rid = args.start_id
    with args.sentences.open(encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            cut = draft_cut(wt, raw)
            note = "DRAFT (Botok cut), not yet reviewed"
            if compact(cut.replace("+", "")) != compact(raw):
                note += ". WARNING: cut does not rebuild raw, fix by hand"
            row = {"id": rid, "type": args.type, "source": args.source, "raw": raw, "cut": cut, "note": note}
            print(json.dumps(row, ensure_ascii=False))
            rid += 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
