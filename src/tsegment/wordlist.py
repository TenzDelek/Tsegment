"""A custom word list: words that should stay whole, whatever the model says.

    words = WordList(["ཡུ་ཊུབ་", "བཀྲ་ཤིས་ལྷུན་པོ་"])
    words = WordList.from_file("words.txt")   # one word per line, # for comments

The model still does the cutting; the list corrects it afterwards. The longest
listed word wins. A few things the list does on purpose:

- A fused particle on a listed word is still split off: with ཡུ་ཊུ་ listed,
  ཡུ་ཊུའི་ gives ཡུ་ཊུ+འི་. This needs a word of two or more syllables: a
  listed ལ must not turn ལས་ into ལ+ས་.
- A longer word that the model kept whole is not cut up, so a short entry
  does no damage inside it.
- A space in the text is always a word boundary (rule D2), so a listed word
  is not found across one.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Iterable, Optional, Union

from .labels import TSEKS, split_point, units

_BASE = re.compile(r"[\u0F40-\u0F6C]")
_VOWEL_END = re.compile(r"[\u0F71-\u0F7E\u0F80\u0F81]$")


def _core(unit: str) -> str:
    """The unit without its tsek, in one canonical Unicode form."""
    return unicodedata.normalize("NFD", unit.rstrip(TSEKS))


def _takes_particle(core: str) -> bool:
    """Whether a fused particle can follow: only a syllable with no suffix letter takes one."""
    return bool(_VOWEL_END.search(core)) or len(_BASE.findall(core)) == 1


def _hosts(unit: str) -> list[str]:
    """The syllables that `unit` can be, plus a fused particle: བའི་ -> བ or བའ."""
    at = split_point(unit)
    if at is None:
        return []
    host = _core(unit[:at])
    # A final འ gives way to the particle: ནམ་མཁའ་ -> ནམ་མཁའི་.
    return ([host] if _takes_particle(host) else []) + [host + "འ"]


def _starts_word(tags: list[str], k: int) -> bool:
    return k == 0 or tags[k].startswith("B") or tags[k - 1].endswith("+P")


class WordList:
    def __init__(self, words: Iterable[str]) -> None:
        if isinstance(words, (str, bytes)):
            raise TypeError("words must be a list of words, not one string")
        self._words: set[tuple[str, ...]] = set()
        for word in words:
            word = word.strip()
            if not word:
                continue
            if "+" in word or any(ch.isspace() for ch in word):
                raise ValueError(f"a listed word can't contain a space or '+': {word!r}")
            self._words.add(tuple(_core(u) for u in units(word)))
        self._longest = max(map(len, self._words), default=0)

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "WordList":
        """Read a UTF-8 file with one word per line. Blank lines and lines starting with # are skipped."""
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
        return cls(line for line in lines if not line.lstrip().startswith("#"))

    def __len__(self) -> int:
        return len(self._words)

    def _match(self, cores: list[str], unit_list: list[str], i: int, forced: set[int]) -> Optional[tuple[int, bool]]:
        """The longest listed word at unit `i`: its end, and whether a fused particle follows it."""
        stop = min(len(cores), i + self._longest)
        stop = next((k for k in range(i + 1, stop) if k in forced), stop)
        for j in range(stop, i, -1):
            if tuple(cores[i:j]) in self._words:
                return j, False
            hosts = _hosts(unit_list[j - 1]) if j - i > 1 else []
            if any((*cores[i:j - 1], h) in self._words for h in hosts):
                return j, True
        return None

    def apply(self, unit_list: list[str], tags: list[str], forced: Iterable[int] = ()) -> list[str]:
        """Correct the tags so that listed words are whole. `forced` are units that follow a space."""
        tags, forced = list(tags), set(forced)
        cores = [_core(u) for u in unit_list]
        n = len(tags)
        i = 0
        while i < n:
            found = self._match(cores, unit_list, i, forced)
            if not found:
                i += 1
                continue
            j, particle = found
            joined = not any(_starts_word(tags, k) for k in range(i + 1, j))
            edges = _starts_word(tags, i) and (j == n or _starts_word(tags, j))
            if joined and not edges:  # inside a longer word of the model
                i += 1
                continue
            tags[i:j] = ["B"] + ["I"] * (j - i - 1)
            if particle:
                tags[j - 1] += "+P"
            if j < n:
                tags[j] = "B" + tags[j][1:]
            i = j
        return tags
