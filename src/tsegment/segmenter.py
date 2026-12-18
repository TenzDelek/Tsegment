"""Segment Tibetan text with a trained Tsegment model.

    from tsegment.segmenter import Segmenter
    seg = Segmenter("path/or/hub-id")
    seg.cut("བདེ་བའི་ཆོས།")      # 'བདེ་བ+འི་ ཆོས །'
    seg.segment("བདེ་བའི་ཆོས།")  # ['བདེ་བ', 'འི་', 'ཆོས་', '།']

Needs torch and transformers. A space in the input is always kept as a word
boundary (rule D2).
"""
from __future__ import annotations

import re
from typing import Optional

from .encoding import UnitEncoder
from .labels import TAGS, decode, unit_starts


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

    def cut_many(self, texts: list[str]) -> list[str]:
        torch = self.torch
        prepared, jobs = [], []
        for ti, text in enumerate(texts):
            compact, after_space = _compact(text)
            starts = unit_starts(compact)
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
            tags = ["B" + t[1:] if (k == 0 or k in forced) else t for k, t in enumerate(tags)]
            out.append(decode(units, tags))
        return out

    def cut(self, text: str) -> str:
        return self.cut_many([text])[0]

    def segment(self, text: str) -> list[str]:
        """Words and fused particles as a list (particles are their own items)."""
        return [w for w in re.split(r"[ +]+", self.cut(text)) if w]
