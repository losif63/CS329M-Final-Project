"""Measure how long the editor tools take to score a Python file on CPU.

    python scripts/swechat/lsp/latency.py [--files 100] [--threads 0] [--seed 0]

Times SlopPredictor.predict (the work the language server does on every open, save, or pause in typing) on random
Python file versions from the test split, after the model is loaded and warmed up. Also times the model load once.
--threads limits PyTorch's CPU threads (0 = PyTorch's default). Writes latency.json next to the demo model.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "demo"))
from predictor import SlopPredictor  # noqa: E402

DATA = HERE.parents[2] / "data/swechat"
MODEL_DIR = DATA / "classifier/demo_model"


def test_python_files(n: int, seed: int) -> list[tuple[str, str]]:
    """(file name, text) of n random Python file versions from the test split."""
    rows = duckdb.connect().execute(f"""
        SELECT s.file_path, s.content
        FROM '{DATA / "classifier/inputs.parquet"}' i
        JOIN '{DATA / "db/source_file.parquet"}' s ON s.id = i.source_id
        WHERE i.split = 'test' AND s.language = 'python'""").fetchall()
    rng = np.random.default_rng(seed)
    return [(rows[i][0].replace("\\", "/").rsplit("/", 1)[-1], rows[i][1])
            for i in rng.choice(len(rows), size=min(n, len(rows)), replace=False)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", type=int, default=100)
    parser.add_argument("--threads", type=int, default=0, help="PyTorch CPU threads (0 = default)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    started = time.perf_counter()
    predictor = SlopPredictor(MODEL_DIR)
    load_seconds = time.perf_counter() - started

    files = test_python_files(args.files, args.seed)
    predictor.predict(files[0][1], files[0][0])  # warm-up: first call pays one-time costs
    rows = []
    for name, text in files:
        started = time.perf_counter()
        sentences = predictor.predict(text, name)
        rows.append((time.perf_counter() - started, len(text.splitlines()), len(sentences)))
    seconds, lines, counts = (np.array(column) for column in zip(*rows))

    result = {
        "machine": f"{platform.machine()} {platform.processor() or ''}".strip(),
        "torch_threads": torch.get_num_threads(),
        "device": str(predictor.device),
        "model_load_seconds": round(load_seconds, 2),
        "files": len(files),
        "lines": {"median": int(np.median(lines)), "p90": int(np.percentile(lines, 90)), "max": int(lines.max())},
        "comment_sentences": {"median": int(np.median(counts)), "p90": int(np.percentile(counts, 90))},
        "seconds_per_file": {"median": round(float(np.median(seconds)), 3),
                             "p90": round(float(np.percentile(seconds, 90)), 3),
                             "max": round(float(seconds.max()), 3)},
    }
    out = MODEL_DIR / f"latency_threads{args.threads or 'default'}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
