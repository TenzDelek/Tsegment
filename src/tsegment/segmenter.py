"""Segment Tibetan text with a trained Tsegment model.

    from tsegment import Segmenter
    seg = Segmenter("path/or/hub-id")
    seg.cut("བདེ་བའི་ཆོས།")      # 'བདེ་བ+འི་ ཆོས །'
    seg.segment("བདེ་བའི་ཆོས།")  # ['བདེ་བ', 'འི་', 'ཆོས', '།']

Needs torch and transformers. A space in the input is always kept as a word
boundary (rule D2). A run of digits or of non-Tibetan letters is always one
word (rule R7): `WHO`, `COVID-19`, `༢༠༢༦`, `1.5`.
"""
from __future__ import annotations

import re
from typing import Iterable, Optional, Union

from .encoding import UnitEncoder
from .labels import DIGIT, LETTER, TAGS, decode, unit_starts
from .wordlist import WordList

Words = Union[WordList, Iterable[str]]

_MARK = "\u0F38"
_INNER_ANY = set("-'’")  # join letters or digits: COVID-19, don't
_INNER_NUM = set(".,:/")  # join digits only: 1.5, 10,000, 12:30


def _kind(unit: str) -> Optional[str]:
    """'num' for a digit, 'word' for a non-Tibetan letter, None for the rest."""
    ch = unit[0]
    if LETTER.match(ch):
        return None  # a Tibetan syllable
    if DIGIT.match(ch) or ch.isdigit():
        return "num"
    return "word" if ch.isalpha() else None


def _runs(units: list[str]) -> tuple[set[int], set[int]]:
    """Where runs of digits or non-Tibetan letters start, and the units inside them.

    The model sees each of these characters as its own unit and has little
    training data for them, so the tags inside a run are set here instead.
    """
    kinds = [_kind(u) for u in units]
    first, inside = set(), set()
    k = 0
    while k < len(units):
        if not kinds[k]:
            k += 1
            continue
        first.add(k)
        k += 1
        while k < len(units) and len(units[k - 1]) == 1:  # a tsek ends the run: ༡༩༥༩་
            if kinds[k]:
                inside.add(k)
                k += 1
            elif (k + 1 < len(units) and kinds[k + 1] and units[k] in _INNER_ANY | _INNER_NUM
                    and (units[k] in _INNER_ANY or kinds[k - 1] == kinds[k + 1] == "num")):
                inside.update((k, k + 1))
                k += 2
            else:
                break
    return first, inside


def _compact(text: str) -> tuple[str, set[int]]:
    """Text without whitespace, and the positions that followed whitespace."""
    chars: list[str] = []
    after_space: set[int] = set()
    gap = False
    for ch in text:
        if ch.isspace():
            gap = True
            continue
        if gap and chars:
            after_space.add(len(chars))
        gap = False
        chars.append(ch)
    return "".join(chars), after_space


class Segmenter:
    def __init__(self, model: str, device: Optional[str] = None, batch_size: int = 32) -> None:
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model)
        net = AutoModelForTokenClassification.from_pretrained(model)
        self._setup(net, tok, device, batch_size)

    @classmethod
    def from_loaded(cls, model, tokenizer, device: Optional[str] = None, batch_size: int = 32) -> "Segmenter":
        self = cls.__new__(cls)
        self._setup(model, tokenizer, device, batch_size)
        return self

    def _setup(self, model, tokenizer, device, batch_size) -> None:
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.to(self.device).eval()
        self.enc = UnitEncoder(tokenizer)
        self.pad = tokenizer.pad_token_id or 0
        self.batch_size = batch_size

    def cut_many(self, texts: list[str], words: Optional[Words] = None) -> list[str]:
        torch = self.torch
        if words is not None and not isinstance(words, WordList):
            words = WordList(words)
        prepared, jobs = [], []
        for ti, text in enumerate(texts):
            compact, after_space = _compact(text)
            # A space always starts a new unit (D2), also after a syllable with no tsek: `འདུག གོམ་`.
            starts = sorted(set(unit_starts(compact)) | after_space)
            units = [compact[a:b] for a, b in zip(starts, starts[1:] + [len(compact)])]
            forced = {k for k, a in enumerate(starts) if a in after_space}
            prepared.append((units, forced, ["B"] * len(units)))
            for a, b in self.enc.windows(units):
                ids, firsts, _ = self.enc.build(units[a:b])
                jobs.append((ti, a, ids, firsts))

        jobs.sort(key=lambda j: len(j[2]))
        with torch.no_grad():
            for i in range(0, len(jobs), self.batch_size):
                batch = jobs[i : i + self.batch_size]
                width = max(len(j[2]) for j in batch)
                ids = torch.full((len(batch), width), self.pad, dtype=torch.long)
                mask = torch.zeros((len(batch), width), dtype=torch.long)
                for r, (_, _, x, _) in enumerate(batch):
                    ids[r, : len(x)] = torch.tensor(x)
                    mask[r, : len(x)] = 1
                logits = self.model(input_ids=ids.to(self.device), attention_mask=mask.to(self.device)).logits
                pred = logits.argmax(-1).cpu().tolist()
                for r, (ti, a, _, firsts) in enumerate(batch):
                    tags = prepared[ti][2]
                    for j, pos in enumerate(firsts):
                        tags[a + j] = TAGS[pred[r][pos]]

        out = []
        for units, forced, tags in prepared:
            first, inside = _runs(units)
            tags = ["B" if k in first else "I" if k in inside else t for k, t in enumerate(tags)]
            # The honorific mark ༸ is its own token (R8).
            tags = ["B" if u == _MARK or (k and units[k - 1] == _MARK) else t for k, (u, t) in enumerate(zip(units, tags))]
            tags = ["B" + t[1:] if (k == 0 or k in forced) else t for k, t in enumerate(tags)]
            if words is not None:
                tags = words.apply(units, tags, forced)
            out.append(decode(units, tags))
        return out

    def cut(self, text: str, words: Optional[Words] = None) -> str:
        return self.cut_many([text], words=words)[0]

    def segment(self, text: str, particles: bool = True, words: Optional[Words] = None) -> list[str]:
        """The words as a list. A fused particle is an item of its own,
        or stays on its word with `particles=False`."""
        cut = self.cut(text, words=words)
        return [w for w in re.split(r"[ +]+", cut) if w] if particles else cut.replace("+", "").split()
