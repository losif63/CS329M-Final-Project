"""Figures for the classifier results: training curves, validation curves, and final test metrics vs baselines.

    python scripts/swechat/classifier/plots.py

Reads, for each run in data/swechat/classifier/runs/<run>/ (copied from the training server):
    train.log      training loss, logged every 25 optimizer steps
    history.json   val metrics every half epoch
    eval.json      test metrics of the best checkpoint (evaluate.py)
    predictions_test.parquet
and data/swechat/classifier/baselines.json for the majority and keyword baselines.

Writes PNG and PDF files to data/swechat/classifier/figures/:
    1_train_loss       training loss by epoch
    2_val_curves       val PR-AUC, F1, precision and recall by epoch, with the keyword baseline
    3_test_metrics     test precision / recall / F1 / PR-AUC for majority, keyword and both encoders
    4_test_by_category test recall per slop category, keyword vs encoders
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.metrics import average_precision_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from markers import MARKER_RE  # noqa: E402

DATA = Path(__file__).resolve().parents[3] / "data/swechat/classifier"
FIGURES = DATA / "figures"

RUNS = {"n512": "Encoder, 512 tokens", "n2048": "Encoder, 2,048 tokens"}
COLORS = {"n512": "#2a78d6", "n2048": "#eb6834", "keyword": "#52514e", "majority": "#b5b3ab"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3de"
LOG_LINE = re.compile(r"^epoch (\d+) batch (\d+)/(\d+) step \d+/\d+ loss ([\d.]+)")

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
    "legend.frameon": False, "lines.linewidth": 2, "figure.dpi": 150, "savefig.bbox": "tight",
})


def save(fig, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIGURES / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {FIGURES / name}.png/.pdf")


def plot_train_loss() -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for run, name in RUNS.items():
        rows = [LOG_LINE.match(line) for line in (DATA / "runs" / run / "train.log").read_text().splitlines()]
        points = pd.DataFrame([(int(m[1]) - 1 + int(m[2]) / int(m[3]), float(m[4])) for m in rows if m],
                              columns=["epoch", "loss"])
        ax.plot(points.epoch, points.loss, color=COLORS[run], alpha=0.25, linewidth=1)
        ax.plot(points.epoch, points.loss.rolling(6, min_periods=1).mean(), color=COLORS[run], label=name)
    ax.set(yscale="log", xlabel="Epoch", ylabel="Training loss (log scale)",
           title="Training loss (faint: single batches; solid: moving average)")
    ax.legend()
    save(fig, "1_train_loss")


def plot_val_curves(baselines: dict) -> None:
    metrics = [("pr_auc", "PR-AUC"), ("f1", "F1"), ("precision", "Precision"), ("recall", "Recall")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4), sharex=True)
    keyword = baselines["val"]["keyword"]
    for ax, (key, title) in zip(axes, metrics):
        for run, name in RUNS.items():
            history = pd.DataFrame(json.loads((DATA / "runs" / run / "history.json").read_text()))
            ax.plot(history.epoch, history[key], color=COLORS[run], marker="o", markersize=5, label=name)
            best = history.loc[history.pr_auc.idxmax()]
            ax.plot(best.epoch, best[key], marker="o", markersize=10, markerfacecolor="none",
                    markeredgecolor=COLORS[run], markeredgewidth=1.5)
        if key in keyword:
            ax.axhline(keyword[key], color=COLORS["keyword"], linestyle="--", linewidth=1.5, label="Keyword regex")
        ax.set(title=title, xlabel="Epoch", ylim=(0, 0.65))
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Validation metrics during training (open circle: best checkpoint, chosen by val PR-AUC)",
                 color=INK, y=1.03)
    save(fig, "2_val_curves")


def plot_test_metrics(baselines: dict, evals: dict) -> None:
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("pr_auc", "PR-AUC")]
    test = pd.read_parquet(DATA / "runs" / "n512" / "predictions_test.parquet", columns=["label", "sentence"])
    keyword_scores = test.sentence.map(lambda s: float(bool(MARKER_RE.search(s))))
    majority = {**baselines["test"]["majority"], "pr_auc": round(test.label.mean(), 4)}  # a constant score's PR-AUC
    keyword = {**baselines["test"]["keyword"], "pr_auc": round(average_precision_score(test.label, keyword_scores), 4)}
    models = [("majority", "Majority class", majority),
              ("keyword", "Keyword regex", keyword),
              *[(run, name, evals[run]["test"]) for run, name in RUNS.items()]]
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, (key, name, result) in enumerate(models):
        ax.bar(0, 0, 0, color=COLORS[key], label=name)  # legend entry, even for a model whose bars are all zero
        for j, (metric, _) in enumerate(metrics):
            x = j + (i - 1.5) * width
            value = result.get(metric)
            if value is None:  # majority precision is 0/0: nothing is flagged
                ax.text(x, 0.01, "n/a", ha="center", va="bottom", fontsize=7, color=MUTED, rotation=90)
                continue
            interval = result.get("intervals_95", {}).get(metric)
            error = [[value - interval[0]], [interval[1] - value]] if interval else None
            ax.bar(x, value, width * 0.9, color=COLORS[key], yerr=error, capsize=3,
                   error_kw={"elinewidth": 1, "ecolor": INK})
            ax.text(x, value + (interval[1] - value if interval else 0) + 0.01, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(range(len(metrics)), [title for _, title in metrics])
    ax.set(ylim=(0, 0.62), ylabel="Test score",
           title="Test set: 63 unseen repositories, 498 slop of 28,056 sentences (bars: 95% repository bootstrap)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncols=4, loc="upper left", fontsize=8)
    save(fig, "3_test_metrics")


def plot_test_by_category() -> None:
    slop_by_run = {run: (lambda df: df[df.label == 1])(pd.read_parquet(DATA / "runs" / run / "predictions_test.parquet"))
                   for run in RUNS}
    slop = slop_by_run["n512"]
    counts = slop.category.value_counts()
    hits = slop.sentence.map(lambda s: bool(MARKER_RE.search(s)))
    columns = {"Keyword regex": hits.groupby(slop.category).mean()}
    for run, name in RUNS.items():
        columns[name] = slop_by_run[run].groupby("category").predicted.mean()
    table = pd.DataFrame(columns).loc[counts.index]

    fig, ax = plt.subplots(figsize=(8, 3.8))
    width = 0.27
    keys = ["keyword", *RUNS]
    for i, (column, key) in enumerate(zip(table.columns, keys)):
        xs = [k + (i - 1) * width for k in range(len(table))]
        ax.bar(xs, table[column], width * 0.9, color=COLORS[key], label=column)
    labels = [f"{c.replace('_', chr(10))}\n({counts[c]})" for c in table.index]
    ax.set_xticks(range(len(table)), labels, fontsize=8)
    ax.set(ylim=(0, 1), ylabel="Recall on test slop", title="Test recall by slop category (number of slop sentences)")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8)
    save(fig, "4_test_by_category")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    baselines = json.loads((DATA / "baselines.json").read_text())
    evals = {run: json.loads((DATA / "runs" / run / "eval.json").read_text()) for run in RUNS}
    plot_train_loss()
    plot_val_curves(baselines)
    plot_test_metrics(baselines, evals)
    plot_test_by_category()


if __name__ == "__main__":
    main()
