"""Upload the demo model (weights + config) and a model card to the class organization's Hugging Face model repo.

    python scripts/swechat/demo/publish_model.py [--repo CS329M/SlopCommentClassifier] [--dry-run]

The editor tools (lsp/server.py) and the web demo download the model from this repository when no local copy
exists. Only the model is uploaded: no dataset tables, comments or sessions.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "data/swechat/classifier/demo_model"
CODE_URL = "https://github.com/losif63/CS329M-Final-Project"

CARD = """\
---
license: apache-2.0
base_model: answerdotai/ModernBERT-base
tags:
  - code
  - code-comments
  - text-classification
---

# Slop Comment Classifier

Scores each sentence of a source file's comments for **slop**: text an AI coding agent wrote whose meaning or truth
depends on its authoring session (the chat, the agent's machine, a plan outside the repository) rather than on the
code, for example *"as the user asked in the chat"* or *"on this machine that's Blender 5.x at /Applications/..."*.
CS329M (Stanford) final project.

## Model

- ModernBERT-base, fully fine-tuned, with a 2-layer MLP head.
- Input: the source file, cut into chunks of up to {max_tokens} tokens around its comment sentences. Each sentence's
  score comes from the mean of its own tokens' vectors concatenated with the chunk's [CLS] vector.
- `weights.pt`: the state dict in half precision (load as float32 for CPU inference). `config.json`: base model,
  context length, and the decision threshold chosen on validation ({threshold}).
- The model reads only the file, never the authoring session.

## Use

The code in [{code_url}]({code_url}) loads this model:
`scripts/swechat/demo/predictor.py` (Python API and command line), the language server `scripts/swechat/lsp/server.py`
(Neovim, VS Code) and the web demo `scripts/swechat/demo/app.py`. They download these files automatically.

## Results

On 63 repositories unseen in training (28,056 comment sentences, 498 slop), at the validation threshold:
precision 0.40, recall 0.42, F1 0.41, PR-AUC 0.35, against F1 0.15 for a keyword baseline.

## Training data and limitations

Trained on 162,584 comment sentences written by Claude Code in real sessions from
[SALT-NLP/SWE-chat](https://huggingface.co/datasets/SALT-NLP/SWE-chat) (Baumann et al., 2026; ODC-By 1.0), labeled by
an LLM judge (Claude) that read each session under a written rulebook.

- Finds about half of slop, with about 40% precision; flags are suggestions for review, not automatic deletions.
- Plan references ("Phase 2", "slice 3.1b", "issue #6") are a main error source: whether they are slop depends on
  whether the plan is committed to the repository, which the model cannot see.
- Mostly English training data; weaker on non-English comments.
- Labels come from one LLM judge and a recall-limited screen, so some training labels are wrong.

## License

Apache-2.0, like the base model. Provided as is, without warranty. The training data is derived from SWE-chat
(ODC-By 1.0); please keep its attribution above when redistributing.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", default="CS329M/SlopCommentClassifier")
    parser.add_argument("--dry-run", action="store_true", help="stage and list the files without uploading")
    args = parser.parse_args()

    config = json.loads((MODEL / "config.json").read_text())
    dest = Path(tempfile.mkdtemp(prefix="slop_model_"))
    for name in ("weights.pt", "config.json"):
        shutil.copy2(MODEL / name, dest / name)
    (dest / "README.md").write_text(CARD.format(max_tokens=config["max_tokens"], threshold=config["threshold"],
                                                code_url=CODE_URL))
    files = sorted(dest.iterdir())
    for p in files:
        print(f"  {p.name}  {p.stat().st_size / 1e6:.2f} MB")
    if args.dry_run:
        print(f"staged in {dest}")
        return

    api = HfApi()
    api.upload_folder(repo_id=args.repo, repo_type="model", folder_path=dest, commit_message="Upload slop comment classifier")
    remote = set(api.list_repo_files(args.repo, repo_type="model"))
    missing = [p.name for p in files if p.name not in remote]
    if missing:
        raise SystemExit(f"missing on the Hub: {missing}")
    print(f"done: https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
