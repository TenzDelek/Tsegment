"""Turn syllable units into BERT input ids, for training and for segmenting.

Each unit (see labels.py) is tokenized on its own and cached. The tag of a
unit sits on its first sub-token; the other sub-tokens get -100 (no loss).
Long texts are cut into windows of whole units that fit the model.
"""
from __future__ import annotations

from typing import Iterator, Optional

from .labels import TAGS

TAG2ID = {t: i for i, t in enumerate(TAGS)}
IGNORE = -100


class UnitEncoder:
    def __init__(self, tokenizer, max_tokens: int = 510) -> None:
        self.tok = tokenizer
        self.max_tokens = max_tokens  # without [CLS] and [SEP]
        self.cls = tokenizer.cls_token_id
        self.sep = tokenizer.sep_token_id
        self.unk = tokenizer.unk_token_id
        self.cache: dict[str, list[int]] = {}

    def ids(self, unit: str) -> list[int]:
        got = self.cache.get(unit)
        if got is None:
            got = self.tok(unit, add_special_tokens=False)["input_ids"] or [self.unk]
            got = got[: self.max_tokens]
            self.cache[unit] = got
        return got

    def windows(self, units: list[str]) -> Iterator[tuple[int, int]]:
        """(start, end) unit ranges whose tokens fit in one model input."""
        start, used = 0, 0
        for i, unit in enumerate(units):
            n = len(self.ids(unit))
            if used + n > self.max_tokens and i > start:
                yield start, i
                start, used = i, 0
            used += n
        if start < len(units):
            yield start, len(units)

    def build(self, units: list[str], tag_ids: Optional[list[int]] = None):
        """Input ids, the position of each unit's first token, and labels."""
        input_ids, firsts, labels = [self.cls], [], [IGNORE]
        for j, unit in enumerate(units):
            ids = self.ids(unit)
            firsts.append(len(input_ids))
            input_ids.extend(ids)
            if tag_ids is not None:
                labels.append(tag_ids[j])
                labels.extend([IGNORE] * (len(ids) - 1))
        input_ids.append(self.sep)
        labels.append(IGNORE)
        return input_ids, firsts, labels
