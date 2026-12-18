"""Convert prepared WeBuddhist chunks to the Tsegment rules (docs/rules.md).

Input is the output of scripts/prepare_bows.py. The reviewed data already
follows most of our rules; this script fixes the patterns that differ and can
be fixed mechanically, and drops chunks it cannot fix.

    T1  punctuation glued to a word is cut off              (R8)
    T2  unsplit fused འི འོ འམ འང are split with `+`        (R4)
    T3  ཕྱིར standing alone becomes ཕྱི+ར                  (R4)
    T4  after `+`, only the fused particle stays attached;
        any following syllables become their own word       (R3, R4)
    T6  a `+` piece that is not a fused particle is a word
        written without the tsek before it (ལདེ་ཡང་): the
        missing tsek is inserted in `raw` and `cut`, and the
        piece becomes its own word. After ཿ or ྋ no tsek is
        needed; only དུཿཁ (Sanskrit duḥkha) is joined.
    T5  negation + copula/existential is split: མ་ ཡིན་པ    (R6)

Fused ས and ར are not split automatically: ཆོས is a word, ཚོས is ཚོ+ས, and
only a reader can tell. Those stay as the reviewers cut them.

Usage:
    python scripts/convert_bows.py
    python scripts/convert_bows.py --sample 200   # also write a review sample

Reads  data/train/bows_train.jsonl, data/dev/bows_dev.jsonl
Writes data/train/tsegment_train.jsonl, data/dev/tsegment_dev.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

TSEK = "\u0F0B"
TSEKS = re.compile("[\u0F0B\u0F0C]")
SIGN_END = ("\u0F7F", "\u0F88", "\u0F89", "\u0F8A", "\u0F8B", "\u0F8C")  # ཿ ྈ … ྌ
LETTER = re.compile(r"[\u0F40-\u0F7E\u0F80-\u0F87\u0F8D-\u0FBC]")
PUNCT_RUN = re.compile(r"([\u0F01-\u0F0A\u0F0D-\u0F14]+)")
FUSED = ("འི", "ས", "ར", "འམ", "འང", "འོ")
FUSED_VOWEL = ("འི", "འོ", "འམ", "འང")  # unambiguous when attached to a syllable
NEG_COPULA = re.compile(r"^(མ|མི)་((?:ཡིན|ཡོད|རེད|འདུག)(?:་.*)?)$")
WHITESPACE = re.compile(r"\s+")


class Drop(Exception):
    """The chunk cannot be converted safely."""


def compact(text: str) -> str:
    return WHITESPACE.sub("", text)


def parse(cut: str) -> list[list[str]]:
    """`cut` -> list of words, each word a list of parts joined by `+`."""
    return [tok.split("+") for tok in cut.split(" ") if tok]


def render(words: list[list[str]]) -> str:
    return " ".join("+".join(parts) for parts in words)


def split_punct(words, stats):
    out = []
    for parts in words:
        if len(parts) == 1 and not LETTER.search(parts[0]):
            out.append(parts)
            continue
        text = "+".join(parts)
        pieces = [p for p in PUNCT_RUN.split(text) if p]
        if len(pieces) == 1:
            out.append(parts)
            continue
        stats["T1_punct"] += 1
        out.extend(p.split("+") for p in pieces)
    return out


def fix_plus(words, stats):
    out = []
    for parts in words:
        word = [parts[0]]
        out.append(word)
        for piece in parts[1:]:
            head = TSEKS.split(piece)[0]
            if head not in FUSED:
                if word[-1].endswith("དུཿ") and piece.startswith("ཁ"):
                    stats["T6_duhkha_joined"] += 1
                    word[-1] += piece
                    continue
                if word[-1].endswith(SIGN_END):
                    stats["T6_after_sign"] += 1
                    word = [piece]
                    out.append(word)
                    continue
                stats["T6_tsek_inserted"] += 1
                word[-1] += TSEK
                word = [piece]
                out.append(word)
                continue
            tail = piece[len(head) + 1:]
            if TSEKS.sub("", tail):
                stats["T4_split_after_particle"] += 1
                word.append(piece[: len(head) + 1])
                word = [tail]
                out.append(word)
            else:
                word.append(piece)
    return out


def split_fused_vowel(words, stats):
    out = []
    for parts in words:
        last = parts[-1]
        body = last.rstrip(TSEK)
        tsek = last[len(body):]
        syl = body.split(TSEK)[-1]
        for f in FUSED_VOWEL:
            if syl.endswith(f) and len(syl) > len(f) and LETTER.match(syl[-len(f) - 1]):
                stats["T2_fused"] += 1
                parts = parts[:-1] + [body[: -len(f)], f + tsek]
                break
        out.append(parts)
    return out


def fix_phyir(words, stats):
    out = []
    for parts in words:
        if len(parts) == 1 and parts[0].rstrip(TSEK) == "ཕྱིར":
            stats["T3_phyir"] += 1
            parts = ["ཕྱི", "ར" + parts[0][len("ཕྱིར"):]]
        out.append(parts)
    return out


def split_negation(words, stats):
    out = []
    for parts in words:
        m = NEG_COPULA.match(parts[0])
        if m:
            stats["T5_negation"] += 1
            out.append([m.group(1) + TSEK])
            out.append([m.group(2)] + parts[1:])
        else:
            out.append(parts)
    return out


def convert(cut: str, stats: Counter) -> str:
    words = parse(cut)
    words = split_punct(words, stats)
    words = fix_plus(words, stats)
    words = split_fused_vowel(words, stats)
    words = fix_phyir(words, stats)
    words = split_negation(words, stats)
    return render(words)


def repair_raw(raw: str, new_text: str) -> str:
    """Insert into `raw` the tseks that `new_text` (compact) has in addition."""
    out, j = [], 0
    for ch in raw:
        if ch.isspace():
            out.append(ch)
            continue
        while j < len(new_text) and new_text[j] != ch and new_text[j] == TSEK:
            out.append(TSEK)
            j += 1
        out.append(ch)
        j += 1
    out.append(new_text[j:])
    return "".join(out)


def run(src: Path, dst: Path, stats: Counter) -> list[dict]:
    kept = []
    with src.open(encoding="utf-8") as f, dst.open("w", encoding="utf-8") as out:
        for line in f:
            row = json.loads(line)
            stats["chunks_in"] += 1
            try:
                new = convert(row["cut"], stats)
            except Drop as e:
                stats[f"dropped_{e}"] += 1
                continue
            new_text = compact(new.replace("+", ""))
            if new_text != compact(row["raw"]):
                row["raw"] = repair_raw(row["raw"], new_text)
            if new_text != compact(row["raw"]):
                stats["dropped_rebuild_mismatch"] += 1
                continue
            if new != row["cut"]:
                stats["chunks_changed"] += 1
            row["cut"] = new
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            stats["chunks_out"] += 1
            kept.append(row)
    return kept


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--sample", type=int, default=0, help="write N random converted dev chunks for review")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    for split in ("train", "dev"):
        stats: Counter = Counter()
        kept = run(args.data / split / f"bows_{split}.jsonl", args.data / split / f"tsegment_{split}.jsonl", stats)
        print(f"\n[{split}]")
        for k, v in sorted(stats.items()):
            print(f"  {k:<28}{v:>10,}")
        if split == "dev" and args.sample:
            path = args.data / "review" / "convert_sample.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = random.Random(args.seed).sample(kept, args.sample)
            with path.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps({**r, "note": "review: correct `cut` in place"}, ensure_ascii=False) + "\n")
            print(f"  review sample -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
