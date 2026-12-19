"""Train small, fast models (students) to copy the Tsegment model (the teacher).

    python train/distill.py --out runs/students

For each batch the teacher gives its probabilities for every syllable, and each
student learns from them (soft loss) and from the tags in the data (hard loss).
All students train in one run on the same batches, so the teacher runs once.
See students.py for the models.

Tunes on dev data only: the benchmark (data/test/) is never read here. Every
--eval-every steps each student is scored on a fixed dev sample, and its best
version is kept in OUT/<student>/best. At the end OUT/metrics.json holds the
scores on the whole dev split and on data/devset/dev_v1.jsonl, next to the teacher's.

With --resume it continues from OUT/last.pt (saved at every evaluation).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from students import STUDENTS, TEACHER, build, load_student, source
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from train import ROOT, collate, evaluate, load_rows, make_batches, make_examples  # also sets sys.path
from tsegment.encoding import IGNORE, UnitEncoder


def distill_loss(student, teacher, labels, hard: float, temperature: float):
    """Mix of copying the teacher (KL) and matching the data's tags (cross-entropy). One row per syllable."""
    student, teacher = student.float(), teacher.float()
    soft = F.kl_div(F.log_softmax(student / temperature, -1), F.log_softmax(teacher / temperature, -1),
                    log_target=True, reduction="batchmean") * temperature ** 2
    return (1 - hard) * soft + hard * F.cross_entropy(student, labels)


class Student:
    """A model with its own optimizer, schedule and best score."""

    def __init__(self, name: str, teacher, device: str, total_steps: int, warmup: float) -> None:
        self.name = name
        self.model = build(name, teacher).to(device).train()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=STUDENTS[name], weight_decay=0.01)
        self.sched = get_linear_schedule_with_warmup(self.opt, int(total_steps * warmup), total_steps)
        self.scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
        self.best = -1.0
        self.running = None

    def parts(self) -> dict:
        return {"model": self.model, "opt": self.opt, "sched": self.sched, "scaler": self.scaler}

    def state(self) -> dict:
        return {"best": self.best, **{k: v.state_dict() for k, v in self.parts().items()}}

    def restore(self, state: dict) -> None:
        self.best = state["best"]
        for k, part in self.parts().items():
            part.load_state_dict(state[k])

    def step(self, ids, mask, labels, teacher_logits, hard: float, temperature: float, amp: bool) -> None:
        keep = labels != IGNORE
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            logits = self.model(input_ids=ids, attention_mask=mask).logits
        loss = distill_loss(logits[keep], teacher_logits, labels[keep], hard, temperature)
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.sched.step()
        value = loss.item()
        self.running = value if self.running is None else 0.98 * self.running + 0.02 * value


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", default=TEACHER, help="Hugging Face id or local folder")
    ap.add_argument("--students", nargs="+", default=list(STUDENTS), choices=list(STUDENTS))
    ap.add_argument("--train", type=Path, default=ROOT / "data/train/tsegment_train_v2.jsonl")
    ap.add_argument("--dev", type=Path, default=ROOT / "data/dev/tsegment_dev_v2.jsonl")
    ap.add_argument("--devset", type=Path, default=ROOT / "data/devset/dev_v1.jsonl")
    ap.add_argument("--extra", nargs="*", default=[], metavar="FILE[:N]",
                    help="more training files, each used N times (default 1): news_silver.jsonl:3")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hard", type=float, default=0.3, help="share of the loss that comes from the data's own tags")
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--warmup", type=float, default=0.05, help="share of steps for warmup")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (0 = no limit)")
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-rows", type=int, default=3000, help="dev rows scored during training")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--resume", action="store_true", help="continue from OUT/last.pt if it exists")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"
    args.out.mkdir(parents=True, exist_ok=True)
    log = (args.out / "log.txt").open("a", encoding="utf-8")

    def say(msg: str) -> None:
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

    say(f"teacher {args.teacher} on {device}; args {vars(args)}")
    tokenizer = AutoTokenizer.from_pretrained(**source(args.teacher))
    teacher = AutoModelForTokenClassification.from_pretrained(**source(args.teacher), dtype=torch.float32).to(device).eval()

    enc = UnitEncoder(tokenizer)
    rows = load_rows(args.train)
    for spec in args.extra:
        name, _, times = spec.rpartition(":")
        name, times = (name, int(times)) if times.isdigit() and name else (spec, 1)
        extra = load_rows(Path(name))
        rows += extra * times
        say(f"extra: {len(extra):,} rows x {times} from {name}")
    examples, skipped = make_examples(rows, enc)
    say(f"train rows {len(rows):,}, skipped {skipped:,}, examples {len(examples):,}")
    del rows
    dev_rows, devset = load_rows(args.dev), load_rows(args.devset)
    dev_sample = random.Random(args.seed).sample(dev_rows, min(args.eval_rows, len(dev_rows)))

    steps_per_epoch = (len(examples) + args.batch_size - 1) // args.batch_size
    total_steps = int(steps_per_epoch * args.epochs)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    students = [Student(n, teacher, device, total_steps, args.warmup) for n in args.students]
    for s in students:
        say(f"student {s.name}: {sum(p.numel() for p in s.model.parameters()) / 1e6:.1f}M parameters")

    step = 0
    last = args.out / "last.pt"
    if args.resume and last.exists():
        state = torch.load(last, map_location="cpu", weights_only=False)
        if set(state["students"]) != set(args.students) or state["total_steps"] != total_steps:
            raise SystemExit(f"{last} is from a run with other students or another length; use a new --out")
        step = state["step"]
        for s in students:
            s.restore(state["students"][s.name])
        del state
        say(f"resumed at step {step}: best so far " + ", ".join(f"{s.name} {s.best}" for s in students))
    start, t0 = step, time.time()

    def checkpoint() -> None:
        for s in students:
            f1 = evaluate(s.model, tokenizer, dev_sample, device)["ALL"]["with_particles_f1"]
            ours = evaluate(s.model, tokenizer, devset, device)["ALL"]["with_particles_f1"]
            mark = ""
            if f1 > s.best:
                s.best, mark = f1, "  saved as best"
                s.model.save_pretrained(args.out / s.name / "best")
                tokenizer.save_pretrained(args.out / s.name / "best")
            say(f"[eval] step {step} {s.name:<11} dev sample {f1:.4f}  our dev set {ours:.4f}{mark}")
        # Write to a second file first: a disconnect while saving must not destroy the last good save.
        part = last.with_suffix(".part")
        torch.save({"step": step, "total_steps": total_steps, "students": {s.name: s.state() for s in students}}, part)
        os.replace(part, last)

    while step < total_steps:
        epoch, done = divmod(step, steps_per_epoch)
        # Same seed per epoch, so a resumed run sees the same batch order and skips what it did.
        for batch in make_batches(examples, args.batch_size, random.Random(args.seed + epoch))[done:]:
            ids, mask, labels = (t.to(device) for t in collate(examples, batch, tokenizer.pad_token_id))
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                teacher_logits = teacher(input_ids=ids, attention_mask=mask).logits[labels != IGNORE]
            for s in students:
                s.step(ids, mask, labels, teacher_logits, args.hard, args.temperature, amp)
            step += 1
            if step % 100 == 0 or step == total_steps:
                rate = (step - start) / (time.time() - t0)
                say(f"step {step}/{total_steps} " + " ".join(f"{s.name} {s.running:.4f}" for s in students)
                    + f" | {rate:.2f} steps/s, about {(total_steps - step) / rate / 60:.0f} min left")
            if step % args.eval_every == 0 or step == total_steps:
                checkpoint()
            if step >= total_steps:
                break

    result = {}
    for name in ["teacher", *args.students]:
        model = teacher if name == "teacher" else load_student(args.out / name / "best").to(device)
        result[name] = {"dev": evaluate(model, tokenizer, dev_rows, device),
                        "devset": evaluate(model, tokenizer, devset, device)}
        say(f"[final] {name:<11} full dev {result[name]['dev']['ALL']['with_particles_f1']:.4f}"
            f"  our dev set {result[name]['devset']['ALL']['with_particles_f1']:.4f}")
    (args.out / "metrics.json").write_text(
        json.dumps({"steps": step, "args": {k: str(v) for k, v in vars(args).items()}, "results": result},
                   ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
