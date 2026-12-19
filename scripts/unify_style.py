"""Make the converted training data cut every word the same way.

The WeBuddhist chunks come from many reviewers, and they don't agree: one
text writes དེ་དག, གནས་སྟངས and ཁྱེད་རང as one word, the next cuts them. A
model trained on that learns to guess the reviewer from the context, and on
short modern sentences it falls back to cutting everything. This script picks
one cut per word and applies it everywhere.

    S1  manual splits: particles that docs/rules.md cuts off      (R3, D7)
    S2  the plural ཚོ is cut off: ང་ ཚོ                           (R3, R4)
    S3  the future nominalizer རྒྱུ is cut off: བྱེད་ རྒྱུ          (D6)
    S4  a negation glued to the word before it is cut off:
        ཆོས་མ་ ཡིན་པ་ becomes ཆོས་ མ་ ཡིན་པ་                       (R6)
    J1  number words are joined: ལྔ་བརྒྱ                           (R7)
    J2  manual joins: lexicalized words from scripts/style_words.txt (R2);
        some only in rows of type "modern", where they are not ambiguous
    J3  automatic joins: a word the training data itself keeps whole
        most of the time is kept whole everywhere
    J4  the suffixes ཅན མཁན ཤོས join the word before them          (R1)
    J5  regroup: བོད་ མི་ མང་ becomes བོད་ མི་མང་, not བོད་མི་ མང་    (D4)
    W1  a final ར that is no longer a particle: ལྷག་པར་, not ལྷག་པ+ར་    (D8)
    S5  automatic splits, the mirror of J3: a word that is glued in a few
        rows but cut in at least 80% of its occurrences is cut everywhere,
        the way it is cut most often: ན་ནི་ becomes ན་ ནི་

J3 counts, for every multi-syllable word in the training data, how often its
syllables appear as one word and how often as several. It joins when the
"one word" share is at least 50% (75% and 20 occurrences when the word has a
syllable that can also be a particle). Words with a number syllable are left
alone, except through J1.

Two guards keep a join from swallowing a negation (R6). A word that ends in
མ is not joined when the next word is one the data often shows right after a
clear negation, such as ཡིན, ཤེས or བྱུང་བ (ངོ་ མ་ ཤེས་, དགེ་སློང་ མ་ ཡིན་).
A word that ends in མི is joined only when what follows shows it is the noun
"person": a particle, a fused particle, a number or punctuation (ཡུལ་མི་ རྣམས་
but ཡུལ་ མི་ གཟིགས་). Words in the [join] section of the list, such as བོད་མི,
skip the མི guard.

Nothing here reads data/test/. A join never crosses a space in `raw`, a
fused particle or punctuation.

S5 is decided on the data as it stands after the other steps. It leaves alone
words in the manual lists, automatic joins, words that end in མ or མི (the
glued form is often a different word: ལས་མི "worker", ལས་ མི་ "from not"),
and Sanskrit.

Usage:
    python scripts/unify_style.py
    python scripts/unify_style.py --report 40   # also print sample changes

Reads  data/train/tsegment_train.jsonl, data/dev/tsegment_dev.jsonl
Writes data/train/tsegment_train_v2.jsonl, data/dev/tsegment_dev_v2.jsonl
       data/train/join_auto.tsv, data/train/split_auto.tsv (the J3 and S5 lists)
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

TSEKS = re.compile("[\u0F0B\u0F0C]")
TSEK_CHARS = "\u0F0B\u0F0C"
SYL = re.compile("[^\u0F0B\u0F0C]+[\u0F0B\u0F0C]*")
TIB = re.compile(r"^[\u0F40-\u0FBC\u0F0B\u0F0C]+$")
MAX_SYL = 5

# Syllables that are, or can be, a particle, pronoun, auxiliary or light verb.
# A word that has one needs stronger evidence before J4 joins it.
FUNC = set("""
ཀྱི གྱི གི ཡི འི ཀྱིས གྱིས གིས ཡིས ལ ན ཏུ དུ སུ རུ ར ནས ལས དང ཅིང ཞིང ཤིང སྟེ ཏེ དེ ཀྱང ཡང འང ཅིག ཞིག ཤིག
གམ ངམ དམ ནམ བམ མམ འམ རམ ལམ སམ ཏམ གོ ངོ དོ ནོ བོ མོ འོ རོ ལོ སོ ཏོ ནི འདི གང ཅི ཇི མི མ ཡིན ཡོད རེད འདུག མེད མིན
རྣམས དག ཚོ ཅག ཞེས ཅེས ཤེས ཞེ ཅེ ཤེ པ བ པོ པས བས པར བར ཀྱིན གྱིན གིན བཞིན ཙམ ཉིད ཁོ ང ངེད ཁྱོད ཁྱེད རང བདག
ཡོང སོང བྱུང ཚར མྱོང རྒྱུ དགོས ཐུབ ཆོག སྲིད འགྱུར གྱུར བྱེད བྱས བྱ ཞུ གནང མཛད བགྱི གས ཕྱིར ཕྱི
""".split())
SUFFIX_OK = {"པ", "བ"}  # as the last syllable these are just the nominal suffix (R1)
# A suffix never joins one of these.
PARTICLES = set("""
ཀྱི གྱི གི ཡི ཀྱིས གྱིས གིས ཡིས ལ ན ཏུ དུ སུ རུ ནས ལས དང ཅིང ཞིང ཤིང སྟེ ཏེ ཀྱང ཡང འང ནི ཅིག ཞིག ཤིག རྣམས དག ཚོ
""".split())
SUFFIXES = {"ཅན", "མཁན", "ཤོས"}

DIGITS = set("གཅིག གཉིས གསུམ བཞི ལྔ དྲུག བདུན བརྒྱད དགུ ཆིག ཉིས སུམ ཉི".split())
TENS = set("བཅུ ཅུ ཤུ".split())
BIG = set("བརྒྱ སྟོང ཁྲི འབུམ".split())
LINKS = set("རྩ ཉེར སོ ཞེ ང རེ དོན གྱ གོ".split())  # ཉི་ཤུ་རྩ་གཅིག, སུམ་ཅུ་སོ་གཉིས …
# After a word that ends in མི, these show the མི is "person", not "not".
QUANT = {("ཐམས", "ཅད"), ("ཀུན",), ("ཚང", "མ"), ("མང", "པོ"), ("ཁག",), ("འགའ",), ("ཁ", "ཤས")}
SANSKRIT = re.compile("[\u0F71\u0F7E\u0F7F\u0F83\u0F84\u0F4A-\u0F4E\u0F65\u0F9A-\u0F9E\u0FB5\u0F76-\u0F79]")
NUM_ANY = set("གཅིག གཉིས གསུམ བཞི ལྔ དྲུག བདུན བརྒྱད དགུ བཅུ བརྒྱ འབུམ".split())  # J4 skips these


def syls(part: str) -> tuple[str, ...]:
    return tuple(s for s in TSEKS.split(part) if s)


class Word:
    """One word of a cut: its `+` parts, and whether `raw` had a space before it."""

    __slots__ = ("parts", "spaced", "key", "tib")

    def __init__(self, parts: list[str], spaced: bool) -> None:
        self.parts = parts
        self.spaced = spaced
        self.key = syls(parts[0])
        self.tib = bool(self.key) and bool(TIB.match(parts[0]))

    @property
    def open_right(self) -> bool:
        """Can the next word be glued on? Needs a plain word that ends in a tsek."""
        return self.tib and len(self.parts) == 1 and bool(TSEKS.search(self.parts[0][-1]))

    @property
    def open_left(self) -> bool:
        return self.tib and not self.spaced


def parse(raw: str, cut: str) -> list[Word]:
    spaced_at, n, gap = set(), 0, False
    for ch in raw:
        if ch.isspace():
            gap = True
            continue
        if gap:
            spaced_at.add(n)
        gap = False
        n += 1
    words, pos = [], 0
    for tok in cut.split(" "):
        if not tok:
            continue
        words.append(Word(tok.split("+"), pos in spaced_at))
        pos += len(tok) - tok.count("+")
    return words


def render(words: list[Word]) -> str:
    return " ".join("+".join(w.parts) for w in words)


def glue(words: list[Word]) -> Word:
    head = "".join(w.parts[0] for w in words)
    return Word([head] + words[-1].parts[1:], words[0].spaced)


def cut_word(word: Word, sizes: list[int]) -> list[Word]:
    """Cut the first part of `word` into pieces of `sizes` syllables."""
    text = word.parts[0]
    pieces, s, i = [], SYL.findall(text), 0
    s[0] = text[: len(text) - len(text.lstrip(TSEK_CHARS))] + s[0]  # a stray tsek at the start stays
    for k, size in enumerate(sizes):
        text = "".join(s[i:i + size])
        i += size
        last = k == len(sizes) - 1
        pieces.append(Word([text] + (word.parts[1:] if last else []), word.spaced if k == 0 else False))
    return pieces


# --- lists -------------------------------------------------------------------

def load_lists(path: Path):
    join, modern, initial, guarded, split, regroup, negation = set(), set(), set(), set(), {}, {}, {}
    section = None
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if not line:
            continue
        if line.startswith("["):
            section = line.strip("[]")
            continue
        if section == "split-negation":
            # "ངོ་མ > ཤེས ཤེས་པ": cut only before these words; no ">" means before any verb
            word, _, after = line.partition(">")
            for t in word.split():
                negation[syls(t)] = {syls(a) for a in after.split()}
        elif section in ("split", "regroup"):
            # entries are written "A་ B": pair up the pieces of each entry
            target = split if section == "split" else regroup
            toks = line.split()
            entry: list[str] = []
            for t in toks:
                entry.append(t)
                if not TSEKS.search(t[-1]):  # the last piece has no tsek
                    pieces = [syls(p) for p in entry]
                    target[sum(pieces, ())] = [len(p) for p in pieces]
                    entry = []
        elif section == "join":
            join.update(syls(t) for t in line.split())
        elif section == "join-modern":
            modern.update(syls(t) for t in line.split())
        elif section == "join-clause-initial":
            initial.update(syls(t) for t in line.split())
        elif section == "join-guarded":
            guarded.update(syls(t) for t in line.split())
    return join, modern, initial, guarded, split, regroup, negation


def count(path: Path, want: set | None = None):
    """How often each syllable sequence is one word, and how often several.

    Also returns the words that often follow a clear negation: a lone མ that
    cannot be a suffix, because a particle, punctuation or a space is before it.
    """
    joined, split, seen, negated = Counter(), Counter(), Counter(), Counter()
    patterns: dict = {}  # for the words in `want`: how the pieces are sized when it is cut
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ws = parse(row["raw"], row["cut"])
            for i, w in enumerate(ws):
                if w.tib:
                    seen[w.key] += 1
                if w.tib and len(w.key) >= 2:
                    joined[w.key] += 1
                if w.key == ("མ",) and len(w.parts) == 1 and i + 1 < len(ws) and ws[i + 1].tib:
                    prev = ws[i - 1] if i else None
                    if (prev is None or not prev.tib or len(prev.parts) > 1 or w.spaced
                            or prev.key[-1] in PARTICLES):
                        negated[ws[i + 1].key] += 1
                if not w.open_right:
                    continue
                key = w.key
                for j in range(i + 1, len(ws)):
                    if not ws[j].open_left:
                        break
                    key = key + ws[j].key
                    if len(key) > MAX_SYL:
                        break
                    split[key] += 1
                    if want is not None and key in want:
                        sizes = tuple(len(x.key) for x in ws[i:j + 1])
                        patterns.setdefault(key, Counter())[sizes] += 1
                    if not ws[j].open_right:
                        break
    if want is not None:
        return patterns
    verbish = {k for k, n in negated.items() if n >= 5 and n / seen[k] >= 0.006}
    return joined, split, verbish


def auto_list(joined: Counter, split: Counter, blocked: set) -> dict:
    out = {}
    for key, j in joined.items():
        s = split.get(key, 0)
        if not s or j < 5 or len(key) > MAX_SYL or key in blocked:
            continue
        if any(x in NUM_ANY for x in key) or key[-1] == "ཚོ":
            continue
        func = any(x in FUNC for x in key[:-1]) or (key[-1] in FUNC and key[-1] not in SUFFIX_OK)
        share = j / (j + s)
        if (not func and share >= 0.5) or (func and share >= 0.75 and j >= 20):
            out[key] = j
    return out


def auto_splits(path: Path, blocked: set) -> dict:
    """Words to cut everywhere, with the sizes of the pieces (step S5)."""
    joined, split, _ = count(path)
    want = set()
    for key, j in joined.items():
        s = split.get(key, 0)
        if s < 20 or s / (j + s) < 0.8 or key in blocked or key[-1] in ("མ", "མི"):
            continue
        if all(x in DIGITS | TENS | BIG | LINKS for x in key) or any(SANSKRIT.search(x) for x in key):
            continue
        want.add(key)
    out = {}
    for key, pats in count(path, want).items():
        sizes, n = pats.most_common(1)[0]
        if n / sum(pats.values()) >= 0.8:
            out[key] = (list(sizes), joined[key], split[key])
    return out


# --- transforms --------------------------------------------------------------

def split_pass(words, split_list, split_counts, negation, verbish, stats):
    out = []
    for i, w in enumerate(words):
        key = w.key
        nxt = words[i + 1].key if i + 1 < len(words) else None
        if (w.tib and key in negation and len(w.parts) == 1
                and (nxt in negation[key] if negation[key] else nxt in verbish)):
            stats["S4 " + "་".join(key)] += 1
            out.extend(cut_word(w, [len(key) - 1, 1]))
        elif w.tib and key in split_list:
            stats["S1 " + "་".join(key)] += 1
            out.extend(cut_word(w, split_list[key]))
        elif w.tib and len(key) >= 2 and key[-1] == "ཚོ":
            stats["S2 ཚོ"] += 1
            out.extend(cut_word(w, [len(key) - 1, 1]))
        elif w.tib and len(key) == 2 and key[-1] == "རྒྱུ" and split_counts.get(key, 0) >= 3:
            stats["S3 རྒྱུ"] += 1
            out.extend(cut_word(w, [1, 1]))
        else:
            out.append(w)
    return out


def number_kind(w: Word) -> str:
    """'num' for a number word, 'link' for a lone linking syllable, '' otherwise."""
    if not w.tib or len(w.parts) > 1 and not w.key:
        return ""
    k = w.key
    if len(k) == 1 and k[0] in LINKS:
        return "link"
    if all(x in DIGITS or x in TENS or x in BIG or x in LINKS for x in k) and any(
        x in DIGITS or x in TENS or x in BIG for x in k
    ):
        return "num"
    return ""


def number_pass(words, stats):
    out, i = [], 0
    while i < len(words):
        run = [words[i]]
        if number_kind(words[i]) == "num":
            j = i + 1
            while j < len(words) and run[-1].open_right and words[j].open_left:
                prev, cur, kind = run[-1].key, words[j].key, number_kind(words[j])
                if kind == "link":
                    # ཉི་ཤུ་ རྩ་ གཅིག: a link needs tens or more before and a digit after
                    nxt = words[j + 1] if j + 1 < len(words) else None
                    if not (prev[-1] in TENS | BIG and words[j].open_right and nxt is not None
                            and nxt.open_left and number_kind(nxt) == "num" and nxt.key[0] in DIGITS):
                        break
                elif kind == "num":
                    a, b = prev[-1], cur[0]
                    if a in DIGITS and b in DIGITS:
                        break  # གཅིག་ གཉིས་: a list, not one number
                    if a in BIG and b in BIG:
                        break  # བརྒྱ་ སྟོང་: "hundreds and thousands"
                    if a in LINKS and b not in DIGITS:
                        break
                else:
                    break
                run.append(words[j])
                j += 1
        if len(run) > 1 and any(x in TENS | BIG for w in run for x in w.key):
            stats["J1 number"] += 1
            out.append(glue(run))
        else:
            run = run[:1]
            out.append(run[0])
        i += len(run)
    return out


# Words where a final ར is no longer felt as a particle: ལྷག་པར་, not ལྷག་པ+ར་.
WHOLE = {("ལྷག", "པར")}


def whole_pass(words, stats):
    out = []
    for w in words:
        if len(w.parts) == 2 and syls(w.parts[0] + w.parts[1]) in WHOLE:
            stats["W1 " + "་".join(syls(w.parts[0] + w.parts[1]))] += 1
            w = Word([w.parts[0] + w.parts[1]], w.spaced)
        out.append(w)
    return out


def suffix_pass(words, stats):
    out: list[Word] = []
    for w in words:
        if (out and w.tib and len(w.key) == 1 and w.key[0] in SUFFIXES and w.open_left
                and out[-1].open_right and out[-1].key[-1] not in PARTICLES):
            stats["J4 " + w.key[0]] += 1
            out[-1] = glue([out[-1], w])
        else:
            out.append(w)
    return out


def regroup_pass(words, regroup, stats):
    out = []
    for w in words:
        if w.tib and w.key in regroup:
            stats["J5 " + "་".join(w.key)] += 1
            out.extend(cut_word(w, regroup[w.key]))
        else:
            out.append(w)
    return out


def spans_from(words, i, lex):
    """Joinable spans that start at word i, as (end, key), longest first."""
    found = []
    if not words[i].open_right:
        return found
    key = words[i].key
    for j in range(i + 1, len(words)):
        if not words[j].open_left:
            break
        key = key + words[j].key
        if len(key) > MAX_SYL:
            break
        if key in lex:
            found.append((j, key))
        if not words[j].open_right:
            break
    return found[::-1]


def noun_follows(words, j) -> bool:
    """Does the context after word j show that its final མི is the noun?"""
    if len(words[j].parts) > 1 or j + 1 == len(words):
        return True
    nxt = words[j + 1]
    return not nxt.tib or nxt.key[0] in PARTICLES or nxt.key in QUANT or number_kind(nxt) == "num"


def join_pass(words, lex, initial, free, verbish, stats, tag):
    out, i = [], 0
    while i < len(words):
        done = False
        for j, key in spans_from(words, i, lex):
            if key in initial and not (i == 0 or not words[i - 1].tib):
                continue
            # a later, stronger word that overlaps this one wins
            rival = max((lex[k2] for k in range(i + 1, j + 1) for j2, k2 in spans_from(words, k, lex) if j2 > j),
                        default=0)
            if rival > lex[key]:
                continue
            # དགེ་སློང་ མ་ ཡིན་: a final མ before a verb is the negation, not a suffix
            nxt = words[j + 1] if j + 1 < len(words) else None
            if key[-1] == "མ" and nxt is not None and nxt.key in verbish:
                stats["! " + "་".join(key)] += 1
                continue
            if key[-1] == "མི" and key not in free and not noun_follows(words, j):
                stats["! " + "་".join(key)] += 1
                continue
            stats[tag] += 1
            stats["  " + "་".join(key)] += 1
            out.append(glue(words[i:j + 1]))
            i = j + 1
            done = True
            break
        if not done:
            out.append(words[i])
            i += 1
    return out


def unify(row, lists, stats):
    lex, lex_modern, initial, free, verbish, split_list, split_counts, regroup, negation = lists
    if row.get("type") == "modern":
        lex = lex_modern
    words = parse(row["raw"], row["cut"])
    words = split_pass(words, split_list, split_counts, negation, verbish, stats)
    words = number_pass(words, stats)
    words = join_pass(words, lex, initial, free, verbish, stats, "J2/J3 join")
    words = suffix_pass(words, stats)
    words = regroup_pass(words, regroup, stats)
    words = whole_pass(words, stats)
    return render(words)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--lists", type=Path, default=Path(__file__).with_name("style_words.txt"))
    ap.add_argument("--report", type=int, default=0, help="print N random changed dev chunks")
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()

    manual, modern, initial, guarded, split_list, regroup, negation = load_lists(args.lists)
    train = args.data / "train" / "tsegment_train.jsonl"
    joined, split_counts, verbish = count(train)
    auto = auto_list(joined, split_counts, set(split_list) | set(negation))
    # A manual word outranks an automatic one of the same length.
    top = max(joined.values())
    lex = dict(auto)
    for key in manual | initial | guarded | set(regroup):
        lex[key] = max(lex.get(key, 0), joined.get(key, 0)) + top
    lex_modern = dict(lex)
    for key in modern:
        lex_modern[key] = max(lex.get(key, 0), joined.get(key, 0)) + top
    with (args.data / "train" / "join_auto.tsv").open("w", encoding="utf-8") as f:
        for key, j in sorted(auto.items(), key=lambda kv: -split_counts[kv[0]]):
            f.write(f"{'་'.join(key)}\t{j}\t{split_counts[key]}\n")
    lists = (lex, lex_modern, initial, manual, verbish, split_list, split_counts, regroup, negation)

    # First pass: every step but S5, into a temporary file.
    names = ("train", "dev")
    src = {n: args.data / n / f"tsegment_{n}.jsonl" for n in names}
    tmp = {n: args.data / n / f"tsegment_{n}_v2.tmp" for n in names}
    dst = {n: args.data / n / f"tsegment_{n}_v2.jsonl" for n in names}
    stats = {n: Counter() for n in names}
    for n in names:
        with src[n].open(encoding="utf-8") as f, tmp[n].open("w", encoding="utf-8") as out:
            for line in f:
                row = json.loads(line)
                row["cut"] = unify(row, lists, stats[n])
                out.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Second pass: S5, decided on the training data as it now stands.
    blocked = manual | modern | initial | guarded | set(regroup) | set(negation) | set(split_list) | set(auto)
    cuts = auto_splits(tmp["train"], blocked)
    with (args.data / "train" / "split_auto.tsv").open("w", encoding="utf-8") as f:
        for key, (sizes, j, sp) in sorted(cuts.items(), key=lambda kv: -kv[1][1]):
            pieces = [w.parts[0] for w in cut_word(Word(["་".join(key)], False), sizes)]
            f.write(f"{' '.join(pieces)}\t{j}\t{sp}\n")
    print(f"manual joins {len(manual | initial | modern | guarded):,}   automatic joins {len(auto):,}   "
          f"manual splits {len(split_list):,}   automatic splits {len(cuts):,}")

    for n in names:
        st, changed = stats[n], []
        with src[n].open(encoding="utf-8") as f0, tmp[n].open(encoding="utf-8") as f1, \
                dst[n].open("w", encoding="utf-8") as out:
            for line0, line1 in zip(f0, f1):
                old, row = json.loads(line0)["cut"], json.loads(line1)
                words = []
                for w in parse(row["raw"], row["cut"]):
                    if w.tib and w.key in cuts:
                        st["S5 automatic split"] += 1
                        st["- " + "་".join(w.key)] += 1
                        words.extend(cut_word(w, cuts[w.key][0]))
                    else:
                        words.append(w)
                new = render(words)
                if new.replace(" ", "").replace("+", "") != old.replace(" ", "").replace("+", ""):
                    raise SystemExit(f"text changed in {row['id']}")
                st["chunks"] += 1
                if new != old:
                    st["chunks changed"] += 1
                    if n == "dev":
                        changed.append((old, new))
                row["cut"] = new
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        tmp[n].unlink()
        print(f"\n[{n}]")
        for k in ("chunks", "chunks changed"):
            print(f"  {k:<22}{st[k]:>10,}")
        for k, v in sorted(st.items()):
            if k[:2] in ("S1", "S2", "S3", "S4", "S5", "J1", "J2", "J4", "J5", "W1"):
                print(f"  {k:<22}{v:>10,}")
        for title, mark in (("most joined", "  "), ("most cut by S5", "- "), ("held back by a guard", "! ")):
            words = sorted(((v, k) for k, v in st.items() if k.startswith(mark)), reverse=True)
            print(f"  {title}: " + "  ".join(f"{k[2:]} {v:,}" for v, k in words[:40]))
        if n == "dev" and args.report:
            for old, new in random.Random(args.seed).sample(changed, min(args.report, len(changed))):
                print("\n  - " + old + "\n  + " + new)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
