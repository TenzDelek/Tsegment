"""Syllable units and B / I / B+P / I+P tags, to and from the `cut` format.

The model tags units, not characters. A unit is one syllable with its tsek, or
one digit, or one other mark (shad, sign, bracket ...). Each unit gets:

    B    a word starts at this unit
    I    this unit continues the word before it
    +P   the unit ends in a fused particle (འི ས ར འམ འང འོ), cut off with `+`

So `བདེ་བ+འི་ ཆོས་` is  བདེ་/B  བའི་/I+P  ཆོས་/B.
A word always starts after a fused particle, so the tag of the next unit
says nothing new there; it is kept as B.

A few training rows can't be encoded (two fused particles in one syllable,
e.g. པའིའོ); encode() raises LabelError and training skips them.
"""
from __future__ import annotations

import re

TAGS = ["B", "I", "B+P", "I+P"]
PARTICLES = ("འི", "འམ", "འང", "འོ", "ས", "ར")  # longest first
TSEKS = "\u0F0B\u0F0C"
LETTER = re.compile(r"[\u0F40-\u0F7E\u0F80-\u0F87\u0F8D-\u0FBC]")
DIGIT = re.compile(r"[\u0F20-\u0F33]")
WHITESPACE = re.compile(r"\s+")


def _kind(ch: str) -> str:
    if LETTER.match(ch):
        return "letter"
    if DIGIT.match(ch):
        return "digit"
    return "other"


def unit_starts(text: str) -> list[int]:
    """Start positions of the units of `text` (whitespace already removed)."""
    starts = []
    for i, ch in enumerate(text):
        if i == 0:
            starts.append(i)
            continue
        prev = text[i - 1]
        if ch in TSEKS and prev not in TSEKS:
            continue  # a tsek stays with its syllable
        if prev in TSEKS or _kind(prev) != _kind(ch) or _kind(ch) != "letter":
            starts.append(i)
    return starts


def units(text: str) -> list[str]:
    text = WHITESPACE.sub("", text)
    s = unit_starts(text)
    return [text[a:b] for a, b in zip(s, s[1:] + [len(text)])]


def _parse_cut(cut: str) -> tuple[str, set[int], set[int]]:
    """Compact text, word-boundary positions, and fused-particle positions."""
    chars: list[str] = []
    words: set[int] = set()
    plus: set[int] = set()
    pending = ""
    for ch in cut:
        if ch.isspace():
            pending = pending or " "
            continue
        if ch == "+":
            pending = "+"
            continue
        if ch in TSEKS and chars:
            # A tsek belongs to the syllable before it: a stray space before
            # it in the source (`ཇི ་ལྟར`) is moved after it.
            chars.append(ch)
            continue
        if pending and chars:
            (plus if pending == "+" else words).add(len(chars))
        pending = ""
        chars.append(ch)
    return "".join(chars), words, plus


class LabelError(ValueError):
    pass


def encode(cut: str) -> tuple[list[str], list[str]]:
    """Turn a `cut` string into units and tags. Raises LabelError if it can't."""
    text, words, plus = _parse_cut(cut)
    starts = unit_starts(text)
    ends = starts[1:] + [len(text)]
    out_units, tags = [], []
    for a, b in zip(starts, ends):
        unit = text[a:b]
        inner_words = [p for p in words if a < p < b]
        inner_plus = [p for p in plus if a < p < b]
        if inner_words:
            raise LabelError(f"word boundary inside a syllable: {unit!r}")
        if len(inner_plus) > 1:
            raise LabelError(f"more than one fused particle: {unit!r}")
        tag = "B" if (a == 0 or a in words or a in plus) else "I"
        if inner_plus:
            core = unit.rstrip(TSEKS)
            if text[inner_plus[0]:a + len(core)] not in PARTICLES:
                raise LabelError(f"not a fused particle: {unit!r}")
            if split_point(unit) != inner_plus[0] - a:
                raise LabelError(f"particle split is ambiguous: {unit!r}")
            tag += "+P"
        out_units.append(unit)
        tags.append(tag)
    return out_units, tags


def split_point(unit: str) -> int | None:
    """Where the fused particle of `unit` starts (longest match), or None."""
    core = unit.rstrip(TSEKS)
    for p in PARTICLES:
        if core.endswith(p) and len(core) > len(p):
            return len(core) - len(p)
    return None


def decode(unit_list: list[str], tags: list[str]) -> str:
    """Turn units and tags back into a `cut` string."""
    parts: list[str] = []
    after_particle = False
    for i, (unit, tag) in enumerate(zip(unit_list, tags)):
        if i and (tag.startswith("B") or after_particle):
            parts.append(" ")
        after_particle = False
        cut_at = split_point(unit) if tag.endswith("+P") else None
        if cut_at is None:
            parts.append(unit)
        else:
            parts.append(unit[:cut_at] + "+" + unit[cut_at:])
            after_particle = True
    return "".join(parts)
