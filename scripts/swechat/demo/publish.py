"""Upload the slop-detector demo to its Hugging Face Space.

    python scripts/swechat/demo/publish.py [--space CS329M/Final_Project_Demo] [--dry-run]

The Space is public, so this stages an explicit allowlist and nothing else: the demo code, the pipeline modules it
imports, the example file (written for the demo, not taken from the dataset), the model weights, a requirements file
and the Space README. No dataset tables, comments or sessions are uploaded.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[3]
SWECHAT = ROOT / "scripts/swechat"
MODEL = ROOT / "data/swechat/classifier/demo_model"

FILES = {
    # demo
    "app.py": SWECHAT / "demo/app.py",
    "predictor.py": SWECHAT / "demo/predictor.py",
    "example.py": SWECHAT / "demo/example.py",
    # comment extraction and sentence splitting, as used to build the training data
    "comments.py": SWECHAT / "comments.py",
    "sentences.py": SWECHAT / "sentences.py",
    "languages.py": SWECHAT / "languages.py",
    # chunking and the model definition (train.py imports metrics; data and inputs import split)
    "data.py": SWECHAT / "classifier/data.py",
    "inputs.py": SWECHAT / "classifier/inputs.py",
    "train.py": SWECHAT / "classifier/train.py",
    "split.py": SWECHAT / "classifier/split.py",
    "metrics.py": SWECHAT / "classifier/metrics.py",
    # the 512-token model: half-precision weights and its config (base model, context length, val threshold)
    "demo_model/weights.pt": MODEL / "weights.pt",
    "demo_model/config.json": MODEL / "config.json",
}

REQUIREMENTS = """\
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.11.0+cpu
transformers==5.23.0
numpy
pandas
duckdb
scikit-learn
pysbd==0.3.4
tree-sitter==0.26.0
tree-sitter-language-pack==1.22.1
"""

README = """\
---
title: AI Slop Comment Detector
emoji: 🧹
colorFrom: green
colorTo: red
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Flags code comments that depend on an AI agent's session
---

# AI Slop Comment Detector

CS329M final project demo. Upload a source file and every comment sentence is scored for **slop**: text an AI coding
agent wrote whose meaning or truth depends on its authoring session (the chat, its machine, a plan outside the
repository) rather than on the code, e.g. *"as the user asked in the chat"* or *"on this machine that's Blender 5.x"*.

The classifier is ModernBERT-base fine-tuned with span pooling over each sentence's tokens, on 162k comment sentences
from real Claude Code sessions (SWE-chat), labeled by an LLM judge that saw the session. It reads only the file.
On repositories unseen in training it reaches F1 0.41 (precision 0.40, recall 0.42 at its validation threshold),
against 0.15 for a keyword baseline.
"""


def stage(dest: Path) -> list[Path]:
    for name, source in FILES.items():
        if not source.exists():
            raise SystemExit(f"missing {source}")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    (dest / "requirements.txt").write_text(REQUIREMENTS)
    (dest / "README.md").write_text(README)
    return sorted(p for p in dest.rglob("*") if p.is_file())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--space", default="CS329M/Final_Project_Demo")
    parser.add_argument("--dry-run", action="store_true", help="stage and list the files without uploading")
    args = parser.parse_args()

    dest = Path(tempfile.mkdtemp(prefix="slop_demo_"))
    files = stage(dest)
    for p in files:
        print(f"  {p.relative_to(dest)}  {p.stat().st_size / 1e6:.2f} MB")
    if args.dry_run:
        print(f"staged in {dest}")
        return

    api = HfApi()
    print(f"uploading {len(files)} files to {args.space} (private: {api.space_info(args.space).private}) …")
    api.upload_folder(repo_id=args.space, repo_type="space", folder_path=dest, commit_message="Update slop detector demo")
    remote = set(api.list_repo_files(args.space, repo_type="space"))
    missing = [str(p.relative_to(dest)) for p in files if str(p.relative_to(dest)) not in remote]
    if missing:
        raise SystemExit(f"{len(missing)} files missing on the Space: {missing}")
    print(f"done: https://huggingface.co/spaces/{args.space}")


if __name__ == "__main__":
    main()
