"""Write colloquial training sentences from a small grammar.

    python scripts/colloquial_rows.py

The training data has almost no spoken Tibetan, so the model does not know its
endings: it reads the question ཡོད་པས as ཡོད་པ + ས. This script builds
sentences from hand-cut pieces (subjects, objects, verbs, endings), so every
cut is right by construction and follows docs/rules.md: the verb, its
auxiliaries and its particles are separate words (R5), ཚོ is its own word, and
a fused particle is marked with + (R4).

Sentences that share half of their 4-grams with a row of the benchmark or of
the dev set are left out. Output: data/train/colloquial_rows.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from check_overlap import grams  # noqa: E402

from tsegment.labels import encode  # noqa: E402

# (plain form, agent form, person). Person 1 takes ཡིན / ཡོད, the others རེད / འདུག.
SUBJECTS = [
    ("ང་", "ང+ས་", 1), ("ང་ ཚོ་", "ང་ ཚོ+ས་", 1), ("ང་རང་", "ང་རང་ གིས་", 1), ("ང་ གཉིས་", "ང་ གཉིས་ ཀྱིས་", 1),
    ("ཁྱེད་རང་", "ཁྱེད་རང་ གིས་", 2), ("ཁྱེད་རང་ ཚོ་", "ཁྱེད་རང་ ཚོ+ས་", 2), ("ཁྱོད་རང་", "ཁྱོད་རང་ གིས་", 2),
    ("ཁོ་", "ཁོ+ས་", 3), ("མོ་", "མོ+ས་", 3), ("ཁོང་", "ཁོང་ གིས་", 3), ("ཁོ་རང་", "ཁོ་རང་ གིས་", 3),
    ("མོ་རང་", "མོ་རང་ གིས་", 3), ("ཁོ་ ཚོ་", "ཁོ་ ཚོ+ས་", 3), ("ཁོང་ ཚོ་", "ཁོང་ ཚོ+ས་", 3),
    ("ཨ་མ་ ལགས་", "ཨ་མ་ ལགས་ ཀྱིས་", 3), ("པ་ལགས་", "པ་ལགས་ ཀྱིས་", 3), ("ང+འི་ གྲོགས་པོ་", "ང+འི་ གྲོགས་པོ+ས་", 3),
    ("ང+འི་ ཨ་ཅག་", "ང+འི་ ཨ་ཅག་ གིས་", 3), ("ང+འི་ གཅུང་པོ་", "ང+འི་ གཅུང་པོ+ས་", 3), ("དགེ་རྒན་ ལགས་", "དགེ་རྒན་ ལགས་ ཀྱིས་", 3),
    ("ཕྲུ་གུ་ དེ་", "ཕྲུ་གུ་ དེ+ས་", 3), ("ཕྲུ་གུ་ ཚོ་", "ཕྲུ་གུ་ ཚོ+ས་", 3), ("བུ་མོ་ དེ་", "བུ་མོ་ དེ+ས་", 3),
    ("བཀྲ་ཤིས་ ལགས་", "བཀྲ་ཤིས་ ལགས་ ཀྱིས་", 3), ("སྒྲོལ་མ་ ལགས་", "སྒྲོལ་མ་ ལགས་ ཀྱིས་", 3), ("ཚེ་རིང་ ལགས་", "ཚེ་རིང་ ལགས་ ཀྱིས་", 3),
    ("སྨན་པ་ དེ་", "སྨན་པ་ དེ+ས་", 3), ("ཚོང་པ་ དེ་", "ཚོང་པ་ དེ+ས་", 3), ("སློབ་ཕྲུག་ ཚོ་", "སློབ་ཕྲུག་ ཚོ+ས་", 3),
    ("ཁྱེད་རང་ གི་ ཨ་མ་ ལགས་", "ཁྱེད་རང་ གི་ ཨ་མ་ ལགས་ ཀྱིས་", 3), ("ཁོ+འི་ སྤུན་ཀྱག་", "ཁོ+འི་ སྤུན་ཀྱག་ གིས་", 3),
    ("རྨོ་མོ་ ལགས་", "རྨོ་མོ་ ལགས་ ཀྱིས་", 3), ("ང+འི་ བུ་", "ང+འི་ བུ+ས་", 3), ("ང་ ཚོ+འི་ དགེ་རྒན་", "ང་ ཚོ+འི་ དགེ་རྒན་ གྱིས་", 3),
]

# (object or place, present stem, its particle, past stem, takes an agent)
VERBS = [
    ("ཁ་ལག་", "ཟ", "གི", "བཟས", True), ("ཇ་", "འཐུང", "གི", "བཏུངས", True), ("ཆུ་", "འཐུང", "གི", "བཏུངས", True),
    ("དེབ་", "ཀློག", "གི", "བཀླགས", True), ("ཡི་གེ་", "འབྲི", "གི", "བྲིས", True), ("ལས་ཀ་", "བྱེད", "ཀྱི", "བྱས", True),
    ("སློབ་སྦྱོང་", "བྱེད", "ཀྱི", "བྱས", True), ("གློག་བརྙན་ ལ་", "ལྟ", "གི", "བལྟས", True), ("གཞས་", "གཏོང", "གི", "བཏང", True),
    ("ཁ་པར་", "གཏོང", "གི", "བཏང", True), ("སྐད་ཆ་", "བཤད", "ཀྱི", "བཤད", True), ("ཚལ་", "ཉོ", "གི", "ཉོས", True),
    ("དུག་སློག་", "འཁྲུ", "གི", "བཀྲུས", True), ("མོ་ཊ་", "གཏོང", "གི", "བཏང", True), ("རྐང་རྩེད་སྤོ་ལོ་", "རྩེ", "གི", "རྩེས", True),
    ("ཞབས་བྲོ་", "རྒྱག", "གི", "བརྒྱབ", True), ("པར་", "རྒྱག", "གི", "བརྒྱབ", True), ("བོད་སྐད་", "སྦྱོང", "གི", "སྦྱངས", True),
    ("མོག་མོག་", "བཟོ", "གི", "བཟོས", True), ("དངུལ་", "སྤྲོད", "ཀྱི", "སྤྲད", True), ("སྨན་", "ཟ", "གི", "བཟས", True),
    ("དྲི་བ་", "འདྲི", "གི", "དྲིས", True), ("རོགས་པ་", "བྱེད", "ཀྱི", "བྱས", True), ("ངལ་གསོ་", "རྒྱག", "གི", "བརྒྱབ", True),
    ("ཐུག་པ་", "བཟོ", "གི", "བཟོས", True), ("བོད་ཡིག་", "སློབ", "ཀྱི", "བསླབས", True), ("ཁང་པ་", "གཙང་མ་ བཟོ", "གི", "གཙང་མ་ བཟོས", True),
    ("ཤིང་ཏོག་", "ཉོ", "གི", "ཉོས", True), ("གསར་ཤོག་", "ཀློག", "གི", "བཀླགས", True), ("རི་མོ་", "འབྲི", "གི", "བྲིས", True),
    ("ཁོ་ ལ་ དངུལ་", "གཡར", "གྱི", "གཡར", True), ("ཁ་ལག་ ཞིམ་པོ་", "བཟོ", "གི", "བཟོས", True), ("གློག་ཀླད་", "བེད་སྤྱོད་ བྱེད", "ཀྱི", "བེད་སྤྱོད་ བྱས", True),
    ("མི་ མང་པོ་ ལ་", "ཐུག", "གི", "ཐུག", False), ("གྲོགས་པོ་ ལ་", "ཐུག", "གི", "ཐུག", False), ("ཚོང་ཁང་ ལ་", "འགྲོ", "གི", "ཕྱིན", False),
    ("སློབ་གྲྭ+ར་", "འགྲོ", "གི", "ཕྱིན", False), ("ལྷ་ས+ར་", "འགྲོ", "གི", "ཕྱིན", False), ("ནང་ ལ་", "ལོག", "གི", "ལོག", False),
    ("འདི+ར་", "ཡོང", "གི", "ཡོང", False), ("ཁྲོམ་ ལ་", "འགྲོ", "གི", "ཕྱིན", False), ("སྨན་ཁང་ ལ་", "འགྲོ", "གི", "ཕྱིན", False),
    ("དགོན་པ+ར་", "འགྲོ", "གི", "ཕྱིན", False), ("རྒྱ་གར་ ལ་", "འགྲོ", "གི", "ཕྱིན", False), ("ལས་ཁུངས་ ལ་", "འགྲོ", "གི", "ཕྱིན", False),
    ("རི་ ལ་", "འཛེགས", "ཀྱི", "འཛེགས", False), ("མལ་ས+ར་", "ཉལ", "གྱི", "ཉལ", False), ("ཕྱི་ལོགས་ ལ་", "འགྲོ", "གི", "ཕྱིན", False),
    ("ནང་ ལ་", "བསྡད", "ཀྱི", "བསྡད", False), ("གླིང་ཁ+ར་", "འགྲོ", "གི", "ཕྱིན", False), ("ཕ་ཡུལ་ ལ་", "ལོག", "གི", "ལོག", False),
    ("ལྷ་ཁང་ ལ་ མཆོད་མཇལ་ ལ་", "འགྲོ", "གི", "ཕྱིན", False), ("གནམ་གྲུ+འི་ ནང་ ལ་", "འགྲོ", "གི", "ཕྱིན", False),
]

TIMES = {
    "past": ["ཁ་སང་", "ཁ་སང་ དགོང་དག་", "དེ་རིང་ ཞོགས་པ་", "ཟླ་བ་ སྔོན་མ+ར་", "ན་ནིང་", "ཁས་ཉིན་", "གཟའ་ཉི་མ་ སྔོན་མ+ར་"],
    "present": ["ད་ལྟ་", "དེང་སང་", "ཉིན་ལྟར་", "ཞོགས་པ་ ཉིན་ལྟར་", "གཟའ་ཉི་མ+ར་", "ད་དུང་"],
    "future": ["སང་ཉིན་", "དོ་དགོང་", "གནངས་ཉིན་", "ཟླ་བ་ རྗེས་མ+ར་", "ལོ་ རྗེས་མ+ར་", "སང་ཉིན་ ཞོགས་པ་", "རྗེས་ ལ་"],
}
MANNER = ["ཡག་པོ་", "མགྱོགས་པོ་", "ག་ལེར་", "མཉམ་ དུ་", "ཡང་སྐྱར་", "ཏོག་ཙམ་", "མང་པོ་", "གཅིག་པུ་", "ཧ་ཅང་ ཡག་པོ་", "རྟག་པར་"]
OPENERS = ["ཨ་ནི་", "ད་", "འོ་ན་", "ཡིན་ ན+འང་", "བྱས་ཙང་", "དངོས་གནས་", "ཕལ་ཆེར་", "གཅིག་བྱས་ན་"]

NOUNS = ["དེབ་", "ཁ་ལག་", "ཇ་", "མོག་མོག་", "ཁང་པ་", "མོ་ཊ་", "ཁ་པར་", "གློག་ཀླད་", "དུག་སློག་", "ལམ་ཁ་", "གནམ་གཤིས་",
         "སློབ་གྲྭ་", "གཞས་", "གློག་བརྙན་", "ཚོང་ཁང་", "རྐང་འཁོར་", "མིག་ཤེལ་", "ཁྱི་", "ཞི་མི་", "མེ་ཏོག་", "ཤིང་ཏོག་",
         "ཐུག་པ་", "རྩམ་པ་", "འོ་མ་", "ཚལ་", "ལྷམ་གོག་", "ཞྭ་མོ་", "རྐུབ་ཀྱག་", "སྒེའུ་ཁུང་", "ཟ་ཁང་", "གྲོང་ཁྱེར་"]
ADJECTIVES = ["ཡག་པོ་", "ཞིམ་པོ་", "ཆེན་པོ་", "ཆུང་ཆུང་", "གསར་པ་", "རྙིང་པ་", "སྙན་པོ་", "མཛེས་པོ་", "གྲང་མོ་", "ཚ་པོ་",
              "སྐྱིད་པོ་", "གོང་ ཆེན་པོ་", "རིང་པོ་", "ཐུང་ཐུང་", "ལྕི་པོ་", "ཡང་པོ་", "གཙང་མ་", "བཙོག་པ་", "དཀར་པོ་", "ནག་པོ་",
              "དམར་པོ་", "ཁེ་པོ་", "དཀའ་ལས་ ཁག་པོ་", "སྡུག་ཅག་", "ཉམས་དགའ་པོ་"]
DEGREES = ["", "", "ཧ་ཅང་", "དངོས་གནས་", "ཏོག་ཙམ་"]
OWNERS = ["ང་ ལ་", "ཁྱེད་རང་ ལ་", "ཁོ་ ལ་", "མོ་ ལ་", "ཁོང་ ལ་", "ང་ ཚོ+ར་", "ཁོང་ ཚོ+ར་", "ང+འི་ གྲོགས་པོ་ ལ་", "ཨ་མ་ ལགས་ ལ་",
          "ང་ ཚོ+འི་ ནང་ ལ་", "སློབ་གྲྭ་ དེ+ར་", "ཚོང་ཁང་ དེ+འི་ ནང་ ལ་", "ལྷ་ས+ར་", "ང་ ཚོ+འི་ གྲོང་གསེབ་ ལ་"]
AMOUNTS = ["", "མང་པོ་", "གཅིག་", "གཉིས་", "གསུམ་", "ཏོག་ཙམ་", "ཁ་ཤས་", "གསར་པ་ ཞིག་"]
REQUESTS = ["ཕེབས་", "བཞུགས་", "གསུང་", "སྒུག་", "གཟིགས་", "མཆོད་", "ཡར་ ཕེབས་", "འདི+ར་ བཞུགས་", "ཡང་སྐྱར་ གསུང་", "ཏོག་ཙམ་ སྒུག་",
            "ང་ ལ་ གསུང་", "ང་ ལ་ རོགས་པ་ བྱེད་", "སྒོ་ ཕྱེ་", "སྒོ་ རྒྱག་", "ང་ ལ་ སྤྲད་", "ཁོ་ ལ་ ལབ་", "ག་ལེར་ གསུང་", "ནང་ ལ་ ཕེབས་"]
REQUEST_ENDS = ["རོགས་ གནང་", "རོགས", "ཨ", "དང་"]
ASKS = ["ག་རེ་", "ག་པ+ར་", "ག་དུས་", "ག་ཚོད་", "སུ་", "ག་འདྲ་ བྱས་ ནས་", "ག་རེ་ བྱས་ ནས་"]


def nominal(stem: str) -> str:
    """The stem with པ or བ: ཕྱིན་པ་, བཏང་བ་."""
    return stem + ("་བ་" if stem[-1] in "ངའརལ" or stem[-1] in "\u0F72\u0F74\u0F7A\u0F7C" else "་པ་")


def endings(present, particle, past, person, tense, kind):
    """Cut forms of the verb with its ending, for a statement, a negation or a question."""
    p, g, q = present + "་", particle + "་", past + "་"
    first = person == 1
    if kind == "say":
        if tense == "present":
            return [p + " " + g + " ཡོད"] if first else [p + " " + g + " འདུག", p + " " + g + " ཡོད་ རེད", p + " བཞིན་པ་ རེད"]
        if tense == "future":
            return [p + " " + g + " ཡིན", p + " རྩིས་ ཡོད"] if first else [p + " " + g + " རེད", p + " རྩིས་ འདུག"]
        return ([nominal(past) + " ཡིན", q + " ཚར་བ་ ཡིན", q + " མྱོང་ ཡོད"] if first else
                [q + " སོང་", nominal(past) + " རེད", q + " འདུག", q + " ཚར་ སོང་", q + " ཚར་ འདུག", q + " མྱོང་ ཡོད་ རེད", q + " བཞག"])
    if kind == "not":
        if tense == "present":
            return [p + " " + g + " མེད"] if first else [p + " " + g + " མི་ འདུག", p + " " + g + " ཡོད་ མ་ རེད"]
        if tense == "future":
            return [p + " " + g + " མིན"] if first else [p + " " + g + " མ་ རེད"]
        return [q + " མེད", q + " མ་ མྱོང་"] if first else [q + " མ་ སོང་", q + " མི་ འདུག", q + " ཡོད་ མ་ རེད", q + " མ་ མྱོང་"]
    # questions: to "you" with ཡིན / ཡོད, about others with རེད / འདུག
    if tense == "present":
        return [p + " " + g + " ཡོད་ པས"] if person == 2 else [p + " " + g + " འདུག་ གས", p + " " + g + " ཡོད་ རེད་ པས"]
    if tense == "future":
        return [p + " " + g + " ཡིན་ པས"] if person == 2 else [p + " " + g + " རེད་ པས"]
    return ([nominal(past) + " ཡིན་ པས", q + " ཚར་ རམ", q + " མྱོང་ ཡོད་ པས"] if person == 2 else
            [q + " སོང་ ངམ", q + " ཚར་ སོང་ ངམ", nominal(past) + " རེད་ པས", q + " འདུག་ གས"])


def modals(present, particle, person, rng):
    p = present + "་"
    first = person == 1
    return rng.choice([
        p + " དགོས་ ཀྱི་ " + ("ཡོད" if first else "འདུག"), p + " དགོས་ ཀྱི་ རེད", p + " དགོས་ རེད་ པས", p + " དགོས་ ཡོད",
        p + " ཐུབ་ ཀྱི་ " + ("ཡོད" if first else "རེད"), p + " ཐུབ་ ཀྱི་ " + ("མེད" if first else "མ་ རེད"), p + " ཐུབ་ ཀྱི་ རེད་ པས",
        p + " ཆོག་ གི་ རེད", p + " ཆོག་ གི་ མ་ རེད", p + " ཆོག་ གི་ རེད་ པས", p + " ཤེས་ ཀྱི་ " + ("ཡོད" if first else "འདུག"),
        p + " ཤེས་ ཀྱི་ ཡོད་ པས", p + " འདོད་ " + ("ཡོད" if first else "འདུག"), p + " རྒྱུ+ར་ དགའ་པོ་ " + ("ཡོད" if first else "ཡོད་ རེད"),
        p + " དགོས་ བྱུང་", p + " མི་ དགོས", p + " ན་ འགྲིག་ གི་ རེད", p + " ན་ འགྲིག་ གི་ རེད་ པས",
    ])


def clause(rng, tense=None, kind=None, subject=None):
    """One clause as a list of cut pieces; the verb with its ending comes last."""
    tense = tense or rng.choice(["past", "present", "future"])
    kind = kind or rng.choices(["say", "not", "ask", "modal"], [5, 2, 3, 2])[0]
    obj, present, particle, past, agent = rng.choice(VERBS)
    plain, erg, person = subject or rng.choice(SUBJECTS)
    if kind == "ask" and person == 1:
        plain, erg, person = rng.choice([s for s in SUBJECTS if s[2] != 1])
    parts = []
    if rng.random() < 0.5:
        parts.append(rng.choice(TIMES[tense]))
    parts.append(erg if agent and (tense == "past" or rng.random() < 0.3) else plain)
    if rng.random() < 0.15:
        parts.append(rng.choice(MANNER))
    if kind == "ask" and rng.random() < 0.35:
        obj = rng.choice(ASKS)
    parts.append(obj)
    if kind == "modal":
        parts.append(modals(present, particle, person, rng))
    else:
        parts.append(rng.choice(endings(present, particle, past, person, tense, kind)))
    return parts, (present, past)


def close(pieces) -> str:
    """Join pieces and add the shad: no tsek before it, except after ང; none at all after ག."""
    cut = " ".join(p for p in pieces if p).strip()
    cut = cut.rstrip("་")
    if cut.endswith("ང"):
        return cut + "་ །"
    return cut if cut.endswith("ག") else cut + " །"


def sentence(rng) -> str:
    kind = rng.choices(["verb", "two", "is", "have", "request", "linked"], [8, 3, 3, 2, 1, 3])[0]
    if kind == "verb":
        parts, _ = clause(rng)
        if rng.random() < 0.12:
            parts.insert(0, rng.choice(OPENERS))
        return close(parts)
    if kind == "two":  # two short sentences
        a, _ = clause(rng)
        while close(a).endswith("ག"):  # no shad after ག, so the two would run together
            a, _ = clause(rng)
        b, _ = clause(rng)
        if rng.random() < 0.4:
            b.insert(0, rng.choice(OPENERS))
        return close(a) + "\n" + close(b)
    if kind == "is":
        noun, adj, deg = rng.choice(NOUNS), rng.choice(ADJECTIVES), rng.choice(DEGREES)
        end = rng.choice(["འདུག", "རེད", "ཡོད་ རེད", "མི་ འདུག", "མ་ རེད", "འདུག་ གས", "རེད་ པས", "ཞེ་དྲག་ འདུག", "ཡོད་ མ་ རེད"])
        this = rng.choice(["འདི་", "དེ་", "ཕ་གི་", "ང+འི་", "ཁྱེད་རང་ གི་"])
        head = [this, noun] if "+" in this or this.startswith("ཁྱེད") else [noun, this]
        return close(head + [deg, adj, end])
    if kind == "have":
        end = rng.choice(["ཡོད", "མེད", "འདུག", "མི་ འདུག", "ཡོད་ རེད", "ཡོད་ མ་ རེད", "ཡོད་ པས", "འདུག་ གས", "ཡོད་ རེད་ པས"])
        return close([rng.choice(OWNERS), rng.choice(NOUNS), rng.choice(AMOUNTS), end])
    if kind == "request":
        return close([rng.choice(["", "", "ད་", "ཁྱེད་རང་", "སྐུ་མཁྱེན་"]), rng.choice(REQUESTS), rng.choice(REQUEST_ENDS)])
    # linked: a first clause that ends in a linking word, then a full clause
    obj, present, particle, past, agent = rng.choice(VERBS)
    plain, erg, person = rng.choice(SUBJECTS)
    link = rng.choice([(past, "ནས་"), (past, "ན་"), (present, "དུས་"), (past, "ཙང་"), (past, "པ+འི་ རྗེས་ ལ་"), (present, "ན་"),
                       (present, "དགོས་ ཙང་"), (past, "ན+འང་")])
    first = [erg if agent and rng.random() < 0.5 else plain, obj, link[0] + "་", link[1]]
    if link[1].startswith("པ+འི"):
        first[2:] = [nominal(link[0]).rstrip("་") + link[1][1:]]
    elif link[1] == "ན+འང་":
        first[2:] = [link[0] + "་", "ན+འང་"]
    second, _ = clause(rng, subject=(plain, erg, person))
    second = [p for p in second if p not in (plain, erg)]
    return close(first + second)


def to_raw(cut: str) -> str:
    """The text as written: no spaces inside a sentence, one between sentences."""
    return " ".join(s.replace("+", "").replace(" ", "") for s in cut.split("\n"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("-n", type=int, default=6000, help="sentences to write")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--show", type=int, default=0, help="print N sentences and stop")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    if args.show:
        for _ in range(args.show):
            print(sentence(rng).replace("\n", " "))
        return 0

    held = []
    for path in (args.data / "test" / "benchmark_v1.jsonl", args.data / "devset" / "dev_v1.jsonl"):
        held += [grams(json.loads(line)["raw"], 4) for line in path.open(encoding="utf-8") if line.strip()]
    index: dict = {}
    for k, g in enumerate(held):
        for x in g:
            index.setdefault(x, []).append(k)

    seen, rows, close_to, tries = set(), [], 0, 0
    while len(rows) < args.n and tries < args.n * 20:
        tries += 1
        cut = sentence(rng)
        if cut in seen:
            continue
        seen.add(cut)
        raw, cut = to_raw(cut), cut.replace("\n", " ")
        g = grams(raw, 4)
        hits = Counter(k for x in g for k in index.get(x, ()))
        if hits and max(hits.values()) / len(g) >= 0.5:
            close_to += 1
            continue
        encode(cut)  # fails loudly if a piece is not cut the way the labels need
        rows.append({"id": f"coll_{len(rows):05d}", "type": "colloquial", "source": "scripts/colloquial_rows.py",
                     "raw": raw, "cut": cut})
    out = args.data / "train" / "colloquial_rows.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows):,} rows to {out}; {close_to} left out as too close to the benchmark or the dev set")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
