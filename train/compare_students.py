"""Compare trained students with the teacher on this computer's CPU: accuracy, size and speed.

    python train/compare_students.py models/students --teacher models/ky-e3

The folder holds one folder per student, each with a `best` folder, as distill.py
writes them. Accuracy is on data/devset/dev_v1.jsonl, not the benchmark.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from students import TEACHER, load_student, source
from transformers import AutoTokenizer

from train import ROOT, evaluate, load_rows  # also sets sys.path
from tsegment.segmenter import Segmenter


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--teacher", default=TEACHER)
    args = ap.parse_args()

    rows = load_rows(ROOT / "data/devset/dev_v1.jsonl")
    texts = [r["raw"] for r in rows]
    syllables = sum(t.count("་") for t in texts)
    found = sorted(p.parent for p in args.folder.glob("*/best"))
    if not found:
        raise SystemExit(f"no <student>/best folders in {args.folder}")
    print(f"{'model':<12}{'all':>8}{'colloquial':>12}{'modern':>8}{'MB':>8}{'syllables/s':>13}")
    for name, path in [("teacher", args.teacher), *((p.name, p / "best") for p in found)]:
        tokenizer, model = AutoTokenizer.from_pretrained(**source(path)), load_student(path)
        seg = Segmenter.from_loaded(model, tokenizer, device="cpu")
        seg.cut_many(texts[:8])  # warm up
        times = []
        for _ in range(3):
            t0 = time.perf_counter()
            seg.cut_many(texts)
            times.append(time.perf_counter() - t0)
        f1 = {k: v["with_particles_f1"] for k, v in evaluate(model, tokenizer, rows, "cpu").items()}
        size = sum(p.numel() for p in model.parameters()) * 4 / 1e6
        print(f"{name:<12}{f1['ALL']:>8.4f}{f1['colloquial']:>12.4f}{f1['modern']:>8.4f}{size:>8.0f}"
              f"{syllables / min(times):>13,.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
