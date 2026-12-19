"""Fine-tune a Tibetan BERT to tag syllables B / I / B+P / I+P.

    python train/train.py --model KoichiYasuoka/bert-base-tibetan --out runs/ky

Reads data/train/tsegment_train_v2.jsonl and data/dev/tsegment_dev_v2.jsonl (built
by scripts/prepare_bows.py, scripts/convert_bows.py and scripts/unify_style.py). Tunes on dev only: the
benchmark (data/test/) is never read here.

Every --eval-every steps it scores a fixed dev sample with eval/score.py's
measure(), and keeps the model with the best "with particles" F1 in OUT/best.
At the end it scores the whole dev set and writes OUT/metrics.json.

With --resume it continues from OUT/last (saved at every evaluation), so a
Colab disconnect costs at most --eval-every steps.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

import score  # noqa: E402
from tsegment.encoding import IGNORE, TAG2ID, UnitEncoder  # noqa: E402
from tsegment.labels import TAGS, LabelError, encode  # noqa: E402
from tsegment.segmenter import Segmenter  # noqa: E402


def load_rows(path: Path, limit: int = 0, seed: int = 0) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def make_examples(rows: list[dict], enc: UnitEncoder):
    examples, skipped = [], 0
    for row in rows:
        try:
            units, tags = encode(row["cut"])
        except LabelError:
            skipped += 1  # e.g. two fused particles on one syllable (a source error)
            continue
        tag_ids = [TAG2ID[t] for t in tags]
        for a, b in enc.windows(units):
            ids, _, labels = enc.build(units[a:b], tag_ids[a:b])
            examples.append((ids, labels))
    return examples, skipped


def make_batches(examples, batch_size: int, rng: random.Random) -> list[list[int]]:
    """Batches of similar length (less padding), in random order."""
    order = list(range(len(examples)))
    rng.shuffle(order)
    batches = []
    pool = batch_size * 100
    for i in range(0, len(order), pool):
        part = sorted(order[i : i + pool], key=lambda k: len(examples[k][0]))
        batches += [part[j : j + batch_size] for j in range(0, len(part), batch_size)]
    rng.shuffle(batches)
    return batches


def collate(examples, batch: list[int], pad: int):
    width = max(len(examples[k][0]) for k in batch)
    ids = torch.full((len(batch), width), pad, dtype=torch.long)
    labels = torch.full((len(batch), width), IGNORE, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    for r, k in enumerate(batch):
        x, y = examples[k]
        ids[r, : len(x)] = torch.tensor(x)
        labels[r, : len(y)] = torch.tensor(y)
        mask[r, : len(x)] = 1
    return ids, mask, labels


def evaluate(model, tokenizer, rows: list[dict], device: str) -> dict:
    seg = Segmenter.from_loaded(model, tokenizer, device=device, batch_size=64)
    cuts = dict(zip((r["raw"] for r in rows), seg.cut_many([r["raw"] for r in rows])))
    full, words, sentences, _ = score.measure(
        rows, lambda raw: [t for t in cuts[raw].replace("+", " ").split() if t]
    )
    model.train()
    return {
        k: {"sentences": sentences[k], "with_particles_f1": round(full[k].prf()[2], 4),
            "words_only_f1": round(words[k].prf()[2], 4)}
        for k in sentences
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="KoichiYasuoka/bert-base-tibetan")
    ap.add_argument("--train", type=Path, default=ROOT / "data/train/tsegment_train_v2.jsonl")
    ap.add_argument("--dev", type=Path, default=ROOT / "data/dev/tsegment_dev_v2.jsonl")
    ap.add_argument("--extra", nargs="*", default=[], metavar="FILE[:N]",
                    help="more training files, each used N times (default 1): news_silver.jsonl:3")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=float, default=0.06, help="share of steps for warmup")
    ap.add_argument("--max-train", type=int, default=0, help="use only N random training rows (0 = all)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (0 = no limit)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-rows", type=int, default=3000, help="dev rows scored during training")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last if it exists")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "log.txt").open("a", encoding="utf-8")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"model {args.model} on {device}; args {vars(args)}")
    last = args.out / "last"
    resuming = args.resume and (last / "train_state.pt").exists()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForTokenClassification.from_pretrained(
        last if resuming else args.model, num_labels=len(TAGS),
        id2label=dict(enumerate(TAGS)), label2id=TAG2ID,
    ).to(device)

    enc = UnitEncoder(tokenizer)
    train_rows = load_rows(args.train, args.max_train, args.seed)
    for spec in args.extra:
        name, _, times = spec.rpartition(":")
        name, times = (name, int(times)) if times.isdigit() and name else (spec, 1)
        extra = load_rows(Path(name))
        train_rows += extra * times
        print(f"extra: {len(extra):,} rows x {times} from {name}")
    dev_rows = load_rows(args.dev)
    dev_sample = random.Random(args.seed).sample(dev_rows, min(args.eval_rows, len(dev_rows)))
    examples, skipped = make_examples(train_rows, enc)
    unk = sum(x.count(tokenizer.unk_token_id) for x, _ in examples)
    total = sum(len(x) for x, _ in examples)
    say(f"train rows {len(train_rows)}, skipped {skipped}, examples {len(examples)}, "
        f"tokens {total}, [UNK] {unk / max(total, 1):.4f}")

    steps_per_epoch = (len(examples) + args.batch_size - 1) // args.batch_size
    total_steps = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(total_steps * args.warmup), total_steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best, step, running = -1.0, 0, 0.0
    if resuming:
        state = torch.load(last / "train_state.pt", map_location=device, weights_only=False)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        best, step = state["best"], state["step"]
        say(f"resumed from {last} at step {step} (best so far {best})")
    start_step, t0 = step, time.time()
    model.train()

    def checkpoint(tag: str) -> None:
        nonlocal best
        result = evaluate(model, tokenizer, dev_sample, device)
        f1 = result["ALL"]["with_particles_f1"]
        say(f"[eval {tag}] step {step}: " + json.dumps(result, ensure_ascii=False))
        if f1 > best:
            best = f1
            model.save_pretrained(args.out / "best")
            tokenizer.save_pretrained(args.out / "best")
            say(f"  saved best (dev sample F1 {f1})")
        model.save_pretrained(last)
        tokenizer.save_pretrained(last)
        torch.save({"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "best": best, "step": step}, last / "train_state.pt")

    while step < total_steps:
        epoch, done = divmod(step, steps_per_epoch)
        # Same seed per epoch, so a resumed run sees the same batch order and skips what it did.
        for batch in make_batches(examples, args.batch_size, random.Random(args.seed + epoch))[done:]:
            ids, mask, labels = (t.to(device) for t in collate(examples, batch, tokenizer.pad_token_id))
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 100 == 0 or step == total_steps:
                rate = (step - start_step) / (time.time() - t0)
                say(f"step {step}/{total_steps} loss {running:.4f} "
                    f"{rate:.2f} steps/s, about {(total_steps - step) / rate / 60:.0f} min left")
            if step % args.eval_every == 0:
                checkpoint("sample")
            if step >= total_steps:
                break

    checkpoint("sample, end")
    best_model = AutoModelForTokenClassification.from_pretrained(args.out / "best").to(device)
    final = evaluate(best_model, tokenizer, dev_rows, device)
    say("[eval full dev, best model] " + json.dumps(final, ensure_ascii=False))
    (args.out / "metrics.json").write_text(
        json.dumps({"model": args.model, "steps": step, "dev": final, "args": {k: str(v) for k, v in vars(args).items()}},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
