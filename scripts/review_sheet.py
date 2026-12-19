"""Turn cut files into plain-text review sheets, and read the reviewed sheets back.

    python scripts/review_sheet.py export data/test/drafts.jsonl data/review/batch2.txt
    python scripts/review_sheet.py import data/review/batch2.txt data/test/drafts.jsonl \
        --out data/test/drafts_reviewed.jsonl --reviewer "Name"

In a sheet, each row is a `## <id> (<type>)` header followed by one line of
cuts. A reviewer changes only spaces and `+`. A colloquial line may be
rewritten freely, and its `raw` is then rebuilt from the cut. A line starting
with `?` is kept as a note. Lines starting with `#` are ignored.

`import` refuses a sheet where letters changed in a non-colloquial row, so a
typo cannot slip into the benchmark.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

WHITESPACE = re.compile(r"\s+")

HELP = """# Review sheet
#
# Each sentence has one line of cuts under its header.
#   - a SPACE means a word boundary
#   - a + means a particle fused into a syllable, e.g. བདེ་བ+འི་
#
# How to review:
#   1. Read the cut line. If it is right, leave it as it is.
#   2. If it is wrong, fix it: add or remove spaces and +.
#      Do not change any letters (except in colloquial lines, see 3).
#   3. Colloquial lines: if the sentence sounds unnatural, rewrite it
#      the way people really talk, already cut into words.
#   4. If you are unsure, add a line starting with ? under the cut line.
#   5. Save with Cmd+S, then tell Claude 'done'. Partial work is fine.
#
# Lines starting with # are ignored. Rules: docs/rules.md
"""


def compact(text: str) -> str:
    return WHITESPACE.sub("", text)


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def export(src: Path, dst: Path) -> None:
    lines = [HELP]
    for r in load(src):
        lines.append(f"## {r['id']} ({r.get('type', '')})")
        note = r.get("note", "")
        if note and not note.startswith(("DRAFT", "review:", "Check this")):
            lines.append(f"# question: {note}")
        lines.append(r["cut"])
        lines.append("")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {dst}")


def parse_sheet(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    cuts, notes, cur = {}, {}, None
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"##\s+(\S+)", line)
        if m:
            cur = m.group(1)
            continue
        if cur is None or not line.strip() or line.startswith("#"):
            continue
        if line.startswith("?"):
            notes[cur] = (notes.get(cur, "") + " " + line[1:].strip()).strip()
        else:
            cuts[cur] = WHITESPACE.sub(" ", line).strip()
    return cuts, notes


def do_import(sheet: Path, src: Path, out: Path, reviewer: str) -> int:
    cuts, notes = parse_sheet(sheet)
    rows = load(src)
    errors, changed, rewritten = [], 0, 0
    for r in rows:
        key = str(r["id"])
        if key not in cuts:
            errors.append(f"id={key}: missing from the sheet")
            continue
        new = cuts[key]
        if compact(new.replace("+", "")) != compact(r["raw"]):
            if r.get("type") == "colloquial":
                r["raw"] = new.replace(" ", "").replace("+", "")
                rewritten += 1
            else:
                errors.append(f"id={key}: letters changed (only spaces and + may change)")
                continue
        if new != r["cut"]:
            changed += 1
        r["cut"] = new
        r["note"] = notes.get(key, "")
        r["reviewed_by"] = f"{reviewer} ({date.today().isoformat()})"
    if errors:
        print("\n".join(errors), file=sys.stderr)
        print("Nothing written. Fix the sheet and run again.", file=sys.stderr)
        return 1
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} rows: {changed} cuts changed, {rewritten} colloquial rewritten, "
          f"{len(notes)} with notes -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("src", type=Path)
    e.add_argument("sheet", type=Path)
    i = sub.add_parser("import")
    i.add_argument("sheet", type=Path)
    i.add_argument("src", type=Path)
    i.add_argument("--out", type=Path, required=True)
    i.add_argument("--reviewer", required=True)
    args = ap.parse_args()
    if args.cmd == "export":
        export(args.src, args.sheet)
        return 0
    return do_import(args.sheet, args.src, args.out, args.reviewer)


if __name__ == "__main__":
    raise SystemExit(main())
