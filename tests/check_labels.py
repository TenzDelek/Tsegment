"""Round-trip check: cut -> units/tags -> cut keeps every boundary.

Usage: python tests/check_labels.py FILE.jsonl [FILE.jsonl ...]

Fails if any round trip changes a cut, or if a test-set row can't be encoded.
Training rows that can't be encoded (two fused particles in one syllable,
about 0.05%) are only counted: training skips them.
"""
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsegment.labels import LabelError, _parse_cut, decode, encode  # noqa: E402

bad = 0
for path in sys.argv[1:]:
    n, errors, tags_seen = 0, collections.Counter(), collections.Counter()
    examples = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        row = json.loads(line)
        n += 1
        try:
            u, t = encode(row["cut"])
        except LabelError as e:
            kind = str(e).split(":")[0]
            errors[kind] += 1
            examples.setdefault(kind, (row["id"], str(e)))
            continue
        tags_seen.update(t)
        if _parse_cut(decode(u, t)) != _parse_cut(row["cut"]):
            errors["round trip differs"] += 1
            examples.setdefault("round trip differs", (row["id"], row["cut"][:120]))
    bad += errors["round trip differs"] + (sum(errors.values()) if "/test/" in path else 0)
    print(f"{path}: {n} rows, {sum(errors.values())} failed; tags {dict(tags_seen)}")
    for kind, c in errors.most_common():
        print(f"   {c:7d}  {kind}   e.g. {examples[kind]}")
sys.exit(1 if bad else 0)
