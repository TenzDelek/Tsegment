"""Upload a trained model and its card to the Hugging Face Hub.

    hf auth login                      # once, with a token that can write
    python scripts/publish_model.py --model models/students/bert-small/best --repo tenzdelek/tsegment --private

The card is train/model_card.md. Leave out --private to make a new repository
public; an existing repository keeps the visibility it has.
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True, help="folder with the trained model")
    ap.add_argument("--repo", required=True, help="Hub id, such as tenzdelek/tsegment")
    ap.add_argument("--card", type=Path, default=ROOT / "train" / "model_card.md")
    ap.add_argument("--private", action="store_true", help="create the repository as private")
    args = ap.parse_args()

    missing = [f for f in FILES if not (args.model / f).exists()]
    if missing:
        raise SystemExit(f"{args.model} has no {', '.join(missing)}")

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=args.private, exist_ok=True)
    api.upload_file(path_or_fileobj=str(args.card), path_in_repo="README.md", repo_id=args.repo)
    api.upload_folder(folder_path=str(args.model), repo_id=args.repo, allow_patterns=FILES)
    print(f"uploaded to https://huggingface.co/{args.repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
