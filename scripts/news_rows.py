"""Make training rows from news sentences that nobody has cut by hand.

    python scripts/news_rows.py --model models/ky-e2

The training data is classical and dictionary text, so a model trained on it
is unsure about news: it cuts མི་མང་ in half the sentences and joins it in the
other half. This script lets the model cut fresh news sentences
(data/train/news_raw.json) and then corrects the cuts, so that every word is
cut one way:

  N1  the word lists of scripts/unify_style.py, read as for a "modern" row
  N2  a word that the model itself joins three times out of four is joined everywhere
  N3  a verb or noun with the suffix ཐབས, སྟངས or ལུགས is one word (D7): གཏོང་ཐབས་
  N4  the parts of a personal name are one word (D5): བསྟན་འཛིན་དབང་འདུས་ ལགས་

Sentences that share half of their 4-grams with a row of the benchmark or of
the dev set (data/devset/) are left out. The output, data/train/news_silver.jsonl,
is read by train/train.py next to the main training file.

With --mine N it prints the N word pairs the model most often leaves cut, to
find words for the [join-modern] list in scripts/style_words.txt.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import unify_style as U  # noqa: E402
from check_overlap import grams  # noqa: E402

from tsegment.labels import LabelError, encode  # noqa: E402

SUFFIXES = {"ཐབས", "སྟངས", "ལུགས"}
HONORIFICS = {("ལགས",), ("མཆོག",)}
# Titles and common nouns that stand before ལགས but are not part of a name.
NOT_NAMES = {U.syls(w) for w in """
སྤྱི་འཐུས དགེ་བཤེས མཁན་པོ སློབ་དཔོན འགན་འཛིན དྲུང་ཆེ ཚོགས་གཙོ ཚོགས་གཞོན སྲིད་སྐྱོང བཀའ་བློན སྐུ་ཚབ དགེ་རྒན སྨན་པ
རྒན་ལགས སྐུ་ཞབས ལྕམ་སྐུ སྐུ་ངོ དྲུང་ཡིག རྩོམ་པ་པོ གསར་འགོད་པ སློབ་མ སྐུ་ཟླ ཟུར་པ གཞོན་པ རིན་པོ་ཆེ སྤྲུལ་སྐུ བླ་མ
""".split()}
# Parts of personal names. Two or three of these in a row are one name.
NAME_PARTS = {U.syls(w) for w in """
བསྟན་འཛིན ཚེ་རིང བཀྲ་ཤིས རྡོ་རྗེ བློ་བཟང ཐུབ་བསྟན རྒྱ་མཚོ ལྷ་མོ སྒྲོལ་མ ཕུན་ཚོགས དོན་གྲུབ ནོར་བུ དབང་མོ ཆོས་སྐྱིད རིག་འཛིན
ཚེ་དབང འཇིགས་མེད མགོན་པོ འཕྲིན་ལས འཆི་མེད ཆོས་ཉིད བུ་ཆུང གཡང་མཚོ རིན་ཆེན དབང་རྒྱལ སྦྱིན་པ ཡར་རྒྱས བསྟན་པ ཨོ་རྒྱན བྱམས་པ
དཔལ་ལྡན ཡོན་ཏན དཀོན་མཆོག པ་སངས ཀུན་བཟང བཟང་པོ ཆོས་གྲགས ཤེས་རབ བདེ་སྐྱིད ཟླ་བ ཕུན་སྐྱིད འཇམ་དཔལ ལྷུན་གྲུབ འཇམ་དབྱངས
དབྱངས་ཅན བྱང་ཆུབ ཚེ་བརྟན བློ་གྲོས སྟོབས་ལྡན ལྷ་སྒྲོན སྐལ་བཟང ངག་དབང བསོད་ནམས དབང་འདུས དབང་ཕྱུག རྣམ་རྒྱལ ཆོས་འཕེལ
ཆོས་སྒྲོན ཆོས་འཛོམས དཔལ་མོ དཔལ་འབྱོར སྤེན་པ མིག་དམར ལྷག་པ ཕུར་བུ ཉི་མ དར་རྒྱས རྒྱལ་མཚན ཚུལ་ཁྲིམས བཟང་མོ དབྱངས་སྐྱིད
གསལ་སྒྲོན མཁས་གྲུབ ལེགས་བཤད ནོར་རྒྱས ཕན་ཐོགས ཐག་ཆོད བསྟན་ཆོས འོད་འབར ཀརྨ པདྨ ཚེ་སྒྲོན སྒྲོལ་དཀར བདེ་ཆེན ཆོས་དབྱིངས
བསམ་གཏན བསམ་འགྲུབ དགེ་འདུན ཡེ་ཤེས བློ་གསལ ཚེ་དཔལ དབྱངས་འཛོམས ལྷ་སྐྱིད སྐྱིད་འཛོམས དོན་ཡོད ཀུན་དགའ རབ་བརྟན རབ་རྒྱས
བསྟན་དར ཆོས་རྒྱལ ཆོས་འབྱོར གྲགས་པ དགེ་ལེགས ཚེ་སྐྱིད ཚེ་དོན ནམ་མཁའ རྣམ་སྒྲོལ ཀུན་གསལ བདེ་སྐྱོང སྟོབས་རྒྱལ དངོས་གྲུབ མཚོ་མོ
གཡུ་སྒྲོན
""".split()}


def style_lists(data: Path):
    """The lists of unify_style.py, set up as its main() does."""
    manual, modern, initial, guarded, split_list, regroup, negation = U.load_lists(ROOT / "scripts/style_words.txt")
    joined, split_counts, verbish = U.count(data / "train" / "tsegment_train.jsonl")
    auto = U.auto_list(joined, split_counts, set(split_list) | set(negation))
    top = max(joined.values())
    lex = dict(auto)
    for key in manual | initial | guarded | set(regroup) | modern:
        lex[key] = max(lex.get(key, 0), joined.get(key, 0)) + top
    return (lex, lex, initial, manual, verbish, split_list, split_counts, regroup, negation), verbish


def pair_counts(rows):
    """How often two neighbouring words are cut, and how often they are one word."""
    func = U.FUNC | U.PARTICLES
    pair, joined = Counter(), Counter()
    for words in rows:
        for w in words:
            if w.tib and len(w.key) >= 2:
                joined[w.key] += 1
        for a, b in zip(words, words[1:]):
            if not (a.tib and b.tib and a.open_right and b.open_left) or len(a.key) + len(b.key) > 4:
                continue
            if a.key[-1] in func or b.key[0] in func or (set(a.key) | set(b.key)) & U.PARTICLES:
                continue
            pair[a.key + b.key] += 1
    return pair, joined


def suffix_join(words, stats):
    out = []
    for w in words:
        prev = out[-1] if out else None
        if (prev and w.tib and w.key[0] in SUFFIXES and len(w.key) == 1 and w.open_left and prev.open_right
                and len(prev.key) == 1 and prev.key[0] not in U.PARTICLES):
            out[-1] = U.glue([prev, w])
            stats["N3 suffix"] += 1
        else:
            out.append(w)
    return out


def name_parts(rows) -> set:
    """Two-syllable words that often stand right before ལགས: the last part of a name."""
    seen = Counter()
    for words in rows:
        for a, b in zip(words, words[1:]):
            if b.key == ("ལགས",) and a.tib and len(a.key) == 2 and len(a.parts) == 1:
                seen[a.key] += 1
    return {k for k, v in seen.items() if v >= 3 and k not in NOT_NAMES}


def name_join(words, names, stats):
    """Join a run of two or three name parts: always when all are in NAME_PARTS,
    and for the parts found by name_parts() only right before ལགས or མཆོག."""
    def part(w, known):
        return w.tib and w.key in known and len(w.parts) == 1

    out, i = [], 0
    while i < len(words):
        n = 1
        while (n < 3 and i + n < len(words) and part(words[i + n - 1], names | NAME_PARTS)
               and part(words[i + n], names | NAME_PARTS)
               and words[i + n - 1].open_right and words[i + n].open_left):
            n += 1
        run = words[i:i + n]
        after = words[i + n] if i + n < len(words) else None
        if n > 1 and (all(w.key in NAME_PARTS for w in run) or (after is not None and after.key in HONORIFICS)):
            out.append(U.glue(run))
            stats["N4 name"] += 1
        else:
            out.extend(run)
        i += n
    return out


def pieces(words):
    """Cut a sentence where a space follows a syllable with no tsek (`འདུག གོམ་`).
    The labels can't mark that boundary, so each side becomes a row of its own."""
    out = [[]]
    for w in words:
        prev = out[-1][-1] if out[-1] else None
        if prev is not None and w.spaced and w.tib and prev.tib and not U.TSEKS.search(prev.parts[-1][-1]):
            out.append([])
        out[-1].append(w)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="model folder used for the first cut")
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--mine", type=int, default=0, help="only print the N most common cut pairs")
    ap.add_argument("--reuse", action="store_true", help="read the model's cuts saved by the last run")
    ap.add_argument("--threshold", type=float, default=0.5, help="leave out rows this close to a held-out row")
    args = ap.parse_args()

    held = []
    for path in (args.data / "test" / "benchmark_v1.jsonl", args.data / "devset" / "dev_v1.jsonl"):
        held += [grams(json.loads(line)["raw"], 4) for line in path.open(encoding="utf-8") if line.strip()]
    held_index: dict = {}
    for k, g in enumerate(held):
        for x in g:
            held_index.setdefault(x, []).append(k)

    def too_close(raw: str) -> bool:
        g = grams(raw, 4)
        hits = Counter(k for x in g for k in held_index.get(x, ()))
        return bool(hits) and max(hits.values()) / len(g) >= args.threshold

    seen, pool, dropped = set(), [], 0
    for p in json.loads((args.data / "train" / "news_raw.json").read_text(encoding="utf-8")):
        raw = p["raw"].strip()
        if raw in seen:
            continue
        seen.add(raw)
        if too_close(raw):
            dropped += 1
            continue
        pool.append((raw, p["url"]))
    print(f"{len(pool):,} sentences; {dropped} left out as too close to the benchmark or the dev set")

    saved = args.data / "train" / "news_model_cuts.json"
    if args.reuse and saved.exists():
        cuts = json.loads(saved.read_text(encoding="utf-8"))
        if len(cuts) != len(pool):
            raise SystemExit(f"{saved} does not match the sentences; run without --reuse")
    else:
        from tsegment.segmenter import Segmenter
        cuts = Segmenter(args.model, batch_size=64).cut_many([raw for raw, _ in pool])
        saved.write_text(json.dumps(cuts, ensure_ascii=False), encoding="utf-8")

    lists, verbish = style_lists(args.data)
    stats: Counter = Counter()
    rows = []
    for (raw, _), cut in zip(pool, cuts):
        rows.append(U.parse(raw, U.unify({"raw": raw, "cut": cut, "type": "modern"}, lists, stats)))
    stats["N1 word lists"] = stats.pop("J2/J3 join", 0)

    pair, joined = pair_counts(rows)
    if args.mine:
        rest = [(k, v) for k, v in pair.most_common() if joined[k] < 3 * v][: args.mine]
        print("  ".join(f"{'་'.join(k)} {v}/{joined[k]}" for k, v in rest))
        return 0
    majority = {k: joined[k] for k, v in pair.items() if joined[k] >= 3 * v and joined[k] >= 6}
    names = name_parts(rows)

    out = args.data / "train" / "news_silver.jsonl"
    kept = skipped = 0
    with out.open("w", encoding="utf-8") as f:
        for n, ((raw, url), words) in enumerate(zip(pool, rows)):
            words = U.join_pass(words, majority, set(), set(majority), verbish, stats, "N2 model majority")
            words = suffix_join(words, stats)
            words = name_join(words, names, stats)
            if U.render(words).replace(" ", "").replace("+", "") != "".join(raw.split()):
                raise SystemExit(f"text changed: {raw}")
            for k, piece in enumerate(pieces(words)):
                cut = U.render(piece)
                try:
                    encode(cut)
                except LabelError:
                    skipped += 1
                    continue
                kept += 1
                text = "".join((" " if w.spaced and j else "") + "".join(w.parts) for j, w in enumerate(piece))
                f.write(json.dumps({"id": f"news_{n:06d}" + "abcdefgh"[k:k + 1] * (k > 0), "type": "modern", "source": url,
                                    "raw": text, "cut": cut}, ensure_ascii=False) + "\n")
    print(f"wrote {kept:,} rows to {out} ({skipped} skipped: labels could not be encoded)")
    for k in sorted(k for k in stats if k[:2] in ("N1", "N2", "N3", "N4", "S1", "S2", "S3", "S4", "J1", "J4", "J5", "W1")):
        print(f"  {k:<22}{stats[k]:>8,}")
    print(f"  name parts: {len(names)}   majority words: {len(majority)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
