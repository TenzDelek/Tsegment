"""Tsegment: an open-source Tibetan word segmenter.

    from tsegment import segment, cut

    segment("ང་ཚོ་སློབ་གྲྭར་འགྲོ་གི་ཡིན།")
    # ['ང་', 'ཚོ་', 'སློབ་གྲྭ', 'ར་', 'འགྲོ་', 'གི་', 'ཡིན', '།']

    cut("ང་ཚོ་སློབ་གྲྭར་འགྲོ་གི་ཡིན།")
    # 'ང་ ཚོ་ སློབ་གྲྭ+ར་ འགྲོ་ གི་ ཡིན །'

The model is downloaded from the Hugging Face Hub the first time it is used
and runs on a CPU. To use another model, a local folder for example, call
`load("path/to/model")` first or set the TSEGMENT_MODEL environment variable.
"""
from __future__ import annotations

import os
from typing import Optional

from .segmenter import Segmenter, Words
from .wordlist import WordList

__version__ = "0.3.0"
__all__ = ["DEFAULT_MODEL", "Segmenter", "WordList", "cut", "load", "segment"]

DEFAULT_MODEL = "tenzdelek/tsegment"

_segmenter: Optional[Segmenter] = None


def load(model: Optional[str] = None, device: Optional[str] = None) -> Segmenter:
    """Load a model and make it the one that `segment` and `cut` use.

    `model` is a Hugging Face id or a local folder. Without it, the
    TSEGMENT_MODEL environment variable is used, and then DEFAULT_MODEL.
    """
    global _segmenter
    _segmenter = Segmenter(model or os.environ.get("TSEGMENT_MODEL") or DEFAULT_MODEL, device=device)
    return _segmenter


def _default() -> Segmenter:
    return _segmenter or load()


def segment(text: str, particles: bool = True, words: Optional[Words] = None) -> list[str]:
    """Cut `text` into a list of words.

    A fused particle (འི ས ར འམ འང འོ) is an item of its own: བདེ་བའི་ gives
    'བདེ་བ', 'འི་'. With `particles=False` it stays on its word: 'བདེ་བའི་'.

    `words` is an optional list of words to keep whole, names for example:
    `segment(text, words=["ཡུ་ཊུབ་"])`. See `WordList`.
    """
    return _default().segment(text, particles=particles, words=words)


def cut(text: str, words: Optional[Words] = None) -> str:
    """Cut `text` and return one string: a space between words, `+` before a fused particle.

    `words` is an optional list of words to keep whole, as in `segment`.
    """
    return _default().cut(text, words=words)
