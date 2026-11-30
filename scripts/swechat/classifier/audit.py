"""Error audit of the classifier on the validation set: a blind hand-labeling sample of its mistakes.

    python scripts/swechat/classifier/audit.py sample [--run n512] [--n 30] [--seed 0]

Errors are defined at the run's validation threshold (the cutoff with the best val F1, the one all reported metrics
use): a false positive is a not_slop sentence scored at or above it, a false negative a slop sentence scored below.
`sample` draws --n random false positives and --n random false negatives (random, so the error-type shares we find
estimate those of all errors) and writes them in the labeling pilot's format to data/swechat/labels/audit_val/.
Then build the context files and the blind hand sheet, and label in the web UI:

    python scripts/swechat/labeling/pilot.py prompts   --run audit_val
    python scripts/swechat/labeling/pilot.py handsheet --run audit_val --n 60
    python scripts/swechat/labeling/pilot.py serve     --run audit_val

The UI shows the sentence, its file, the other files of the session and the whole conversation, but not the LLM
label, the model score, or whether an item is a false positive or a false negative.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from markers import MARKER_RE  # noqa: E402
from split import DB, OUT  # noqa: E402

AUDIT = OUT.parent / "labels" / "audit_val"


def val_errors(run: str) -> tuple[pd.DataFrame, float]:
    """The run's validation predictions with an `error` column (fp / fn / None), and its threshold."""
    run_dir = OUT / "runs" / run
    history = json.loads((run_dir / "history.json").read_text())
    threshold = max(history, key=lambda e: e["pr_auc"])["threshold"]  # the evaluation that saved best.pt
    preds = pd.read_parquet(run_dir / "val_predictions.parquet")
    flagged = preds.score >= threshold
    preds["error"] = None
    preds.loc[flagged & (preds.label == 0), "error"] = "fp"
    preds.loc[~flagged & (preds.label == 1), "error"] = "fn"
    return preds, threshold


def cmd_sample(args) -> None:
    preds, threshold = val_errors(args.run)
    errors = preds[preds.error.notna()]
    picked = pd.concat([errors.loc[errors.error == kind].sample(args.n, random_state=args.seed) for kind in ("fp", "fn")])

    con = duckdb.connect()
    con.register("picked", picked)
    items = con.execute(f"""
        SELECT c.id AS comment_id, c.sentence, c.comment_kind, s.session_id, s.repo_id, s.language,
               s.tool_name, s.certified_by, s.file_path, p.error AS stratum, p.score
        FROM picked p
        JOIN '{DB / "comment.parquet"}' c ON c.id = p.comment_id
        JOIN '{DB / "source_file.parquet"}' s ON s.id = c.source_id
        ORDER BY p.error, c.id""").df()
    items["marker"] = items.sentence.map(lambda s: bool(MARKER_RE.search(s)))
    items["item_id"] = [f"{kind}{i:03d}" for kind, i in zip(items.stratum, items.groupby("stratum").cumcount())]

    AUDIT.mkdir(parents=True, exist_ok=True)
    if (AUDIT / "handsheet.csv").exists():
        sys.exit(f"{AUDIT / 'handsheet.csv'} exists and may hold labels; move it away to resample")
    items.to_parquet(AUDIT / "sample.parquet", index=False)
    meta = {"run": args.run, "threshold": threshold, "seed": args.seed, "per_kind": args.n,
            "val_sentences": len(preds), "false_positives": int((preds.error == "fp").sum()),
            "false_negatives": int((preds.error == "fn").sum())}
    (AUDIT / "sample_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print(f"wrote {len(items)} items to {AUDIT / 'sample.parquet'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample", help="draw random false positives and false negatives for blind labeling")
    s.add_argument("--run", default="n512")
    s.add_argument("--n", type=int, default=30, help="items per error kind")
    s.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    {"sample": cmd_sample}[args.command](args)


if __name__ == "__main__":
    main()
