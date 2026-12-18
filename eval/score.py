"""Score a Tibetan word segmenter against a hand-checked test set.

Usage:
    python eval/score.py data/test/sample.jsonl --segmenter syllable
    python eval/score.py data/test/sample.jsonl --segmenter botok
    python eval/score.py data/test/sample.jsonl --segmenter botok --botok-base-path ~/botok-data/dialect_packs
    python eval/score.py data/test/sample.jsonl --segmenter upos
    python eval/score.py reviewed.jsonl --segmenter file --pred-file other.jsonl

With `--segmenter file`, the cuts in `--pred-file` are scored as predictions,
matched to the gold rows by `raw`. Use it to measure agreement between two
annotators, or between a reviewed file and the file before review.

Each line of the test file is a JSON object with at least `id`, `type`, `raw`
and `cut`. In `cut`, a space marks a word boundary and `+` marks an attached
particle inside a syllable (for example བདེ་བ+འི་).

Scoring works on boundary positions in the sentence with all whitespace
removed, so it does not depend on how a tool spaces its output. Two views are
reported:

- with particles: every boundary counts, including splits inside a syllable
- words only:     splits inside a syllable (attached particles) are ignored
                  in both the gold cut and the prediction

In both views, boundaries inside a run of punctuation are ignored, so
`། །` and `།།` score the same. A boundary between a word and punctuation
still counts. The tsek is not treated as punctuation.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Callable, Iterable

# Tibetan letters, vowel signs and subjoined letters. Tsek (U+0F0B) and shad
# (U+0F0D) are outside this range on purpose, and so are the visarga ཿ (U+0F7F)
# and the signs U+0F88-0F8C (e.g. ྋ before names): a word can end at them
# without a tsek, so a cut there is a word boundary, not a split syllable.
LETTER = re.compile(r"[\u0F40-\u0F7E\u0F80-\u0F87\u0F8D-\u0FBC]")
WHITESPACE = re.compile(r"\s+")
TSEKS = {"\u0F0B", "\u0F0C"}


def compact(text: str) -> str:
    return WHITESPACE.sub("", text)


def gold_boundaries(cut: str) -> tuple[str, set[int]]:
    """Return the compact text of a `cut` string and its boundary positions."""
    chars: list[str] = []
    bounds: set[int] = set()
    pending = False
    for ch in cut:
        if ch.isspace() or ch == "+":
            pending = True
            continue
        if pending and chars:
            bounds.add(len(chars))
        pending = False
        chars.append(ch)
    return "".join(chars), bounds


def pred_boundaries(tokens: Iterable[str]) -> tuple[str, set[int]]:
    """Return the compact text of predicted tokens and their boundary positions."""
    text = ""
    bounds: set[int] = set()
    for tok in tokens:
        piece = compact(tok)
        if not piece:
            continue
        if text:
            bounds.add(len(text))
        text += piece
    return text, bounds


def is_intra_syllable(text: str, pos: int) -> bool:
    """True if the boundary at `pos` splits a syllable (an attached particle)."""
    return bool(LETTER.match(text[pos - 1]) and LETTER.match(text[pos]))


def is_punct(ch: str) -> bool:
    """Shad, ornaments, brackets and other punctuation or symbols; not the tsek."""
    return ch not in TSEKS and unicodedata.category(ch)[0] in "PS"


def inside_punct(text: str, pos: int) -> bool:
    """True if the boundary at `pos` falls between two punctuation marks."""
    return is_punct(text[pos - 1]) and is_punct(text[pos])


# --- segmenters -------------------------------------------------------------

def syllable_segmenter() -> Callable[[str], list[str]]:
    """Baseline: cut after every tsek and around punctuation."""
    pattern = re.compile(r"[\u0F40-\u0FBC]+\u0F0B?|[^\u0F40-\u0FBC\s]+")

    def segment(raw: str) -> list[str]:
        return pattern.findall(compact(raw))

    return segment


def botok_segmenter(base_path: str | None) -> Callable[[str], list[str]]:
    try:
        from botok import Config, WordTokenizer
    except ImportError:
        sys.exit("Botok is not installed. Run: pip install botok")

    if base_path:
        config = Config(dialect_name="general", base_path=Path(base_path).expanduser())
        wt = WordTokenizer(config=config)
    else:
        wt = WordTokenizer()

    def segment(raw: str) -> list[str]:
        return [t.text for t in wt.tokenize(raw, split_affixes=True)]

    return segment


def file_segmenter(path: Path) -> Callable[[str], list[str]]:
    """Predictions read from another file in the test-set format, matched by `raw`."""
    cuts = {compact(r["raw"]): r["cut"] for r in load(path)}

    def segment(raw: str) -> list[str]:
        cut = cuts.get(compact(raw))
        if cut is None:
            return []
        return [t for t in re.split(r"[\s+]+", cut) if t]

    return segment


def upos_segmenter(model: str) -> Callable[[str], list[str]]:
    """Yasuoka's BERT-UPOS tagger used as a segmenter (the model esupar wraps).

    The model tags tokens with UPOS labels; `I-` marks a token that continues
    the word before it, so every other token starts a word. Whitespace in
    `raw` always starts a word. Needs torch and transformers.
    """
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    net = AutoModelForTokenClassification.from_pretrained(model).eval()
    labels = net.config.id2label
    limit = tok.model_max_length if tok.model_max_length < 10**6 else 512

    def tag(text: str, base: int, starts: set[int]) -> None:
        enc = tok(text, return_offsets_mapping=True, return_tensors="pt")
        if enc["input_ids"].shape[1] > limit:
            # split at the middle shad or space and tag each half
            mid = len(text) // 2
            cuts = [m.end() for m in re.finditer(r"[\u0F0D-\u0F12\s]+", text)]
            cut = min(cuts, key=lambda c: abs(c - mid)) if cuts else mid
            tag(text[:cut], base, starts)
            tag(text[cut:], base + cut, starts)
            return
        offsets = enc.pop("offset_mapping")[0].tolist()
        with torch.no_grad():
            ids = net(**enc).logits[0].argmax(-1).tolist()
        for (a, b), i in zip(offsets, ids):
            if a < b and not labels[i].startswith("I-"):
                starts.add(base + a)

    def segment(raw: str) -> list[str]:
        starts: set[int] = {0}
        tag(raw, 0, starts)
        starts |= {m.end() for m in re.finditer(r"\s+", raw)}
        bounds = sorted(starts) + [len(raw)]
        words = [compact(raw[a:b]) for a, b in zip(bounds, bounds[1:])]
        return [w for w in words if w]

    return segment


def tsegment_segmenter(model: str) -> Callable[[str], list[str]]:
    """A trained Tsegment model (folder or Hugging Face id). Needs torch and transformers."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from tsegment.segmenter import Segmenter

    seg = Segmenter(model)
    return seg.segment


# --- scoring ----------------------------------------------------------------

class Counts:
    def __init__(self) -> None:
        self.tp = self.fp = self.fn = 0

    def add(self, gold: set[int], pred: set[int]) -> None:
        self.tp += len(gold & pred)
        self.fp += len(pred - gold)
        self.fn += len(gold - pred)

    def prf(self) -> tuple[float, float, float]:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f


def load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    sys.exit(f"{path}:{n}: invalid JSON ({e})")
    return rows


def measure(rows: list[dict], segment: Callable[[str], list[str]], verbose: bool = False):
    """Count boundary hits per text type, in both views. Used by score() and training."""
    full: dict[str, Counts] = defaultdict(Counts)
    words: dict[str, Counts] = defaultdict(Counts)
    sentences: dict[str, int] = defaultdict(int)
    skipped = 0

    for row in rows:
        rid, kind = row.get("id"), row.get("type", "unknown")
        raw = compact(row["raw"])
        gold_text, gold = gold_boundaries(row["cut"])
        if gold_text != raw:
            print(f"[skip] id={rid}: `cut` does not rebuild `raw`", file=sys.stderr)
            skipped += 1
            continue

        pred_text, pred = pred_boundaries(segment(row["raw"]))
        if pred_text != raw:
            print(f"[skip] id={rid}: segmenter output does not rebuild `raw`", file=sys.stderr)
            skipped += 1
            continue

        gold = {b for b in gold if not inside_punct(raw, b)}
        pred = {b for b in pred if not inside_punct(raw, b)}
        gold_w = {b for b in gold if not is_intra_syllable(raw, b)}
        pred_w = {b for b in pred if not is_intra_syllable(raw, b)}

        for key in (kind, "ALL"):
            full[key].add(gold, pred)
            words[key].add(gold_w, pred_w)
            sentences[key] += 1

        if verbose:
            show = lambda text, b: " | ".join(  # noqa: E731
                text[i:j] for i, j in zip([0, *sorted(b)], [*sorted(b), len(text)])
            )
            print(f"id={rid} ({kind})")
            print(f"  gold: {show(raw, gold)}")
            print(f"  pred: {show(raw, pred)}")

    return full, words, sentences, skipped


def score(rows: list[dict], segment: Callable[[str], list[str]], verbose: bool) -> int:
    full, words, sentences, skipped = measure(rows, segment, verbose)
    kinds = sorted(k for k in sentences if k != "ALL") + ["ALL"]
    header = f"{'type':<12}{'sent':>6}   {'P':>6}{'R':>6}{'F1':>6}   {'P':>6}{'R':>6}{'F1':>6}"
    print()
    print(f"{'':<18}   {'with particles':^18}   {'words only':^18}")
    print(header)
    print("-" * len(header))
    for k in kinds:
        if not sentences[k]:
            continue
        p1, r1, f1 = full[k].prf()
        p2, r2, f2 = words[k].prf()
        print(f"{k:<12}{sentences[k]:>6}   {p1:>6.3f}{r1:>6.3f}{f1:>6.3f}   {p2:>6.3f}{r2:>6.3f}{f2:>6.3f}")
    if skipped:
        print(f"\n{skipped} sentence(s) skipped; see messages above.")
    return 0 if sentences["ALL"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test_file", type=Path)
    ap.add_argument("--segmenter", choices=["syllable", "botok", "upos", "file", "tsegment"], default="syllable")
    ap.add_argument("--botok-base-path", help="local folder with Botok dialect packs (for offline use)")
    ap.add_argument("--pred-file", type=Path, help="predictions for --segmenter file")
    ap.add_argument("--model", help="model folder or Hugging Face id for --segmenter tsegment (or upos)")
    ap.add_argument("-v", "--verbose", action="store_true", help="print gold and predicted cuts")
    args = ap.parse_args()

    if args.segmenter == "botok":
        segment = botok_segmenter(args.botok_base_path)
    elif args.segmenter == "upos":
        segment = upos_segmenter(args.model or "KoichiYasuoka/bert-base-tibetan-upos")
    elif args.segmenter == "file":
        if not args.pred_file:
            sys.exit("--segmenter file needs --pred-file")
        segment = file_segmenter(args.pred_file)
    elif args.segmenter == "tsegment":
        if not args.model:
            sys.exit("--segmenter tsegment needs --model")
        segment = tsegment_segmenter(args.model)
    else:
        segment = syllable_segmenter()

    return score(load(args.test_file), segment, args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
