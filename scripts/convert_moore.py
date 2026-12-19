"""Convert Moore & Li's 100-utterance segmentation set into Tsegment's test format.

Source: https://huggingface.co/datasets/billingsmoore/tibetan-word-segmentation-ds
(CC-BY-4.0; Moore & Li 2026, arXiv 2610.27002). These are Lhasa news-speech
transcriptions from the NICT-Tib1 test set, segmented by one annotator.

Their rules differ from ours. Particles stay joined to the word before them
(`འགོར་བའི་`, `ཞི་འཇགས་སུ་`), and there are no `+` marks. Compare tools on this
set by the "words only" F1, and treat it as a secondary, out-of-domain check.

Usage:
    python scripts/convert_moore.py data/external/moore2026.jsonl
"""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

URL = ("https://datasets-server.huggingface.co/rows?dataset=billingsmoore/"
       "tibetan-word-segmentation-ds&config=default&split=train&offset=0&length=100")
SOURCE = ("Moore & Li 2026 (arXiv 2610.27002), "
          "huggingface.co/datasets/billingsmoore/tibetan-word-segmentation-ds, CC-BY-4.0")


def convert(row: dict, idx: int) -> dict | None:
    raw = row["transcription"].strip()
    cut = re.sub(r"\s+", " ", row["segmented_transcription"].strip())
    # Put shad marks on their own, as in our format, so punctuation is not
    # counted as part of a word.
    cut = re.sub(r"([^ ])(།+)", r"\1 \2", cut)
    if cut.replace(" ", "") != raw.replace(" ", ""):
        print(f"[skip] row {idx}: segmented text does not rebuild the transcription", file=sys.stderr)
        return None
    return {"id": idx + 1, "type": "modern", "source": SOURCE, "raw": raw, "cut": cut,
            "note": "", "drafted_by": "Moore & Li", "reviewed_by": "Moore & Li"}


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/external/moore2026.jsonl")
    with urllib.request.urlopen(URL, timeout=60) as resp:
        rows = [r["row"] for r in json.load(resp)["rows"]]
    conv = [c for i, r in enumerate(rows) if (c := convert(r, i))]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in conv), encoding="utf-8")
    print(f"{len(conv)} of {len(rows)} rows written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
