"""
scripts/generate_paper_figures.py (README Section 9; docs/milestone_draft.tex).

Generates the figures used in the milestone draft's Results/Methodology
sections directly from real, already-persisted data -- never from
hardcoded or remembered numbers. Two real data sources:

- `experiments/logs/*.json` -- the real 45-run primary hypothesis test
  results (5 models x 3 datasets x 3 seeds), read fresh every time this
  script runs, so a figure can never silently drift from the actual log
  files.
- `experiments/logs/history/*_history.json` -- the 15 real single-seed
  learning-curve runs (session 30), used for the illustrative learning-
  curve panel figure.

Significance results (TGAT vs. best static baseline per dataset) are
recomputed here via `src.evaluation.significance.paired_significance_test`
against the same real log files, rather than copied from README -- so a
number in the figure is always independently reproducible from the
underlying data, not just consistent with a document that could itself
have drifted.

Three figures are generated as PNGs under `plots/`:
1. results_summary.png -- grouped bar chart, real macro-F1 by model x
   dataset, with a significance marker over TGAT's bar where the paired
   t-test is significant at alpha=0.05.
2. learning_curves.png -- a 2-panel figure using 2 of the 15 real
   session-30 learning curves, picked as the most illustrative for the
   overfitting-validation story (see SELECTED_CURVES below for which
   and why). This is a NEW figure built from the saved per-epoch JSON
   history, not a copy of session 30's already-rendered per-config PNGs
   (those remain under experiments/logs/history/ for full-resolution,
   one-config-at-a-time inspection).
3. pipeline_overview.png -- a simple, hand-laid-out stage diagram
   (Datasets -> Graph construction -> Models -> Training -> Evaluation)
   for the Methodology section. No data dependency; purely illustrative.

The dataset-summary table (real parsing/exclusion/buildable-graph
counts) is NOT generated here as an image -- it's written directly as a
LaTeX table in docs/milestone_draft.tex, since exact integer counts are
more precisely and more conventionally represented as a table in an
IEEE-style paper than as a bar chart PNG.
"""

from __future__ import annotations

import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluation.significance import paired_significance_test

LOGS_ROOT = Path("experiments/logs")
HISTORY_ROOT = LOGS_ROOT / "history"
PLOTS_ROOT = Path("plots")

MODELS = ["text_baseline", "gcn", "graphsage", "bigcn", "tgat", "bitgat", "tgn"]
MODEL_LABELS = {
    "text_baseline": "Text baseline",
    "gcn": "GCN",
    "graphsage": "GraphSAGE",
    "bigcn": "Bi-GCN",
    "tgat": "TGAT",
    "bitgat": "BiTGAT",
    "tgn": "TGN",
}
TEMPORAL_MODELS = ["tgat", "bitgat", "tgn"]
DATASETS = ["pheme", "twitter15", "twitter16"]
DATASET_LABELS = {"pheme": "PHEME", "twitter15": "Twitter15", "twitter16": "Twitter16"}


def load_real_results() -> dict:
    """{(dataset, model): {seed: test_macro_f1}} -- read fresh from the
    real 45-run log files every time, never cached/hardcoded."""
    results = defaultdict(dict)
    for f in glob.glob(str(LOGS_ROOT / "*.json")):
        if "/splits/" in f or f.endswith("failures.log"):
            continue
        d = json.load(open(f))
        if "metrics" not in d:
            continue
        results[(d["dataset"], d["model"])][d["random_seed"]] = d["metrics"]["test_macro_f1"]
    return results


def compute_significance(results: dict) -> dict:
    """{dataset: {"best_static": name, "vs_static": {model: SignificanceResult},
    "vs_tgat": {model: SignificanceResult}}} -- every temporal model
    (TGAT/BiTGAT/TGN) vs. the real best static baseline per dataset, AND
    every temporal model vs. plain TGAT, all recomputed here against the
    real log data, never copied from README."""
    static_models = ["text_baseline", "gcn", "graphsage", "bigcn"]
    out = {}
    for dataset in DATASETS:
        means = {m: statistics.mean(results[(dataset, m)].values()) for m in static_models}
        best = max(means, key=means.get)
        vs_static = {
            m: paired_significance_test(results[(dataset, m)], results[(dataset, best)])
            for m in TEMPORAL_MODELS
        }
        vs_tgat = {
            m: paired_significance_test(results[(dataset, m)], results[(dataset, "tgat")])
            for m in TEMPORAL_MODELS if m != "tgat"
        }
        out[dataset] = {"best_static": best, "vs_static": vs_static, "vs_tgat": vs_tgat}
    return out


def plot_results_summary(results: dict, sig: dict) -> Path:
    fig, ax = plt.subplots(figsize=(11, 5.5))
    n_models = len(MODELS)
    n_datasets = len(DATASETS)
    bar_width = 0.11
    x = range(n_datasets)
    colors = plt.cm.tab10.colors

    for i, model in enumerate(MODELS):
        means = [statistics.mean(results[(d, model)].values()) for d in DATASETS]
        stds = [
            statistics.stdev(results[(d, model)].values()) if len(results[(d, model)]) > 1 else 0.0
            for d in DATASETS
        ]
        offsets = [xi + (i - n_models / 2) * bar_width + bar_width / 2 for xi in x]
        ax.bar(
            offsets, means, bar_width, yerr=stds, capsize=3,
            label=MODEL_LABELS[model], color=colors[i % len(colors)],
        )
        if model in TEMPORAL_MODELS:
            for xi, mean, std, dataset in zip(offsets, means, stds, DATASETS):
                p = sig[dataset]["vs_static"][model].p_value
                marker = "*" if p < 0.05 else "n.s."
                ax.text(xi, mean + std + 0.02, marker, ha="center", fontsize=8, fontweight="bold")

    ax.set_xticks(list(x))
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS])
    ax.set_ylabel("Test macro-F1 (mean $\\pm$ std, n=3 seeds)")
    ax.set_ylim(0, 1.08)
    ax.set_title("Real results, all 7 models: macro-F1 by model and dataset\n(* = temporal model vs. best static baseline significant at $\\alpha$=0.05)")
    ax.legend(loc="lower center", fontsize=8, ncol=4, bbox_to_anchor=(0.5, -0.22))
    fig.tight_layout()

    path = PLOTS_ROOT / "results_summary.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_temporal_comparison(results: dict, sig: dict) -> Path:
    """A second, dedicated figure focused specifically on the three
    temporal variants (TGAT/BiTGAT/TGN) against each other and against
    each dataset's best static baseline -- the comparison the
    Discussion's attention -> bidirectional-attention -> memory
    synthesis narrative is actually about, which the all-7-models
    figure above makes harder to read at a glance."""
    models = ["tgat", "bitgat", "tgn"]
    fig, ax = plt.subplots(figsize=(8, 5))
    n_datasets = len(DATASETS)
    bar_width = 0.18
    x = list(range(n_datasets))
    colors = {"tgat": "#9467bd", "bitgat": "#8c564b", "tgn": "#e377c2", "best_static": "#7f7f7f"}

    for i, model in enumerate(models):
        means = [statistics.mean(results[(d, model)].values()) for d in DATASETS]
        stds = [statistics.stdev(results[(d, model)].values()) for d in DATASETS]
        offsets = [xi + (i - 1.5) * bar_width + bar_width / 2 for xi in x]
        ax.bar(offsets, means, bar_width, yerr=stds, capsize=3,
               label=MODEL_LABELS[model], color=colors[model])

    best_static_means = [statistics.mean(results[(d, sig[d]["best_static"])].values()) for d in DATASETS]
    best_static_stds = [statistics.stdev(results[(d, sig[d]["best_static"])].values()) for d in DATASETS]
    offsets = [xi + (3 - 1.5) * bar_width + bar_width / 2 for xi in x]
    ax.bar(offsets, best_static_means, bar_width, yerr=best_static_stds, capsize=3,
           label="Best static", color=colors["best_static"])
    for xi, mean, std, dataset in zip(offsets, best_static_means, best_static_stds, DATASETS):
        ax.text(xi, mean + std + 0.02, sig[dataset]["best_static"].upper(), ha="center", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[d] for d in DATASETS])
    ax.set_ylabel("Test macro-F1 (mean $\\pm$ std, n=3 seeds)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Temporal-model comparison: attention $\\to$ bidirectional attention $\\to$ memory")
    ax.legend(loc="lower center", fontsize=8, ncol=4, bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()

    path = PLOTS_ROOT / "temporal_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# Which 2 of the 15 real session-30 learning curves to use, and why --
# stated explicitly rather than picked without justification:
#   pheme/bigcn:     largest train/val gap of all 15 curves (train 0.906
#                     vs. val 0.516 at best_epoch) -- the clearest real
#                     illustration of the overfitting-validation story
#                     this figure exists to tell.
#   twitter15/tgat:   the temporal arm of the primary hypothesis itself,
#                      on the one dataset where the TGAT-vs-static gap is
#                      NOT significant -- illustrative of that model's
#                      longer training and higher variance, directly
#                      relevant to the paper's own Discussion of this
#                      result.
SELECTED_CURVES = [("pheme", "bigcn"), ("twitter15", "tgat")]


def plot_learning_curves() -> Path:
    fig, axes = plt.subplots(1, len(SELECTED_CURVES), figsize=(11, 4.2))
    for ax, (dataset, model) in zip(axes, SELECTED_CURVES):
        history_path = HISTORY_ROOT / f"{dataset}__{model}__seed0_history.json"
        d = json.load(open(history_path))
        epochs = list(range(len(d["train_loss"])))
        ax.plot(epochs, d["train_loss"], label="train loss", color="#1f77b4")
        ax.plot(epochs, d["val_loss"], label="val loss", color="#d62728")
        ax.axvline(d["best_epoch"], color="green", linestyle="--", linewidth=1,
                   label=f"best_epoch={d['best_epoch']}")
        ax.axvline(d["stopped_epoch"], color="gray", linestyle=":", linewidth=1,
                   label=f"stopped_epoch={d['stopped_epoch']}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
        ax.set_title(f"{DATASET_LABELS[dataset]} / {MODEL_LABELS[model]} (seed=0)")
        ax.legend(fontsize=7)
    fig.suptitle("Real learning curves (single seed, illustrative overfitting-validation evidence)")
    fig.tight_layout()

    path = PLOTS_ROOT / "learning_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_pipeline_overview() -> Path:
    stages = ["Datasets\n(PHEME, Twitter15,\nTwitter16)", "Graph\nconstruction", "Models\n(7: 5 essential\n+ 2 extended)", "Training", "Evaluation"]
    fig, ax = plt.subplots(figsize=(10, 2.2))
    n = len(stages)
    box_w, box_h, gap = 1.6, 0.9, 0.5
    total_w = n * box_w + (n - 1) * gap
    x0 = -total_w / 2
    for i, stage in enumerate(stages):
        x = x0 + i * (box_w + gap)
        rect = plt.Rectangle((x, -box_h / 2), box_w, box_h, fill=True,
                              facecolor="#dbe9f6", edgecolor="#1f4e79", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + box_w / 2, 0, stage, ha="center", va="center", fontsize=8.5)
        if i < n - 1:
            ax.annotate("", xy=(x + box_w + gap, 0), xytext=(x + box_w, 0),
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="#1f4e79"))
    ax.set_xlim(x0 - 0.3, -x0 + 0.3)
    ax.set_ylim(-1.1, 1.1)
    ax.axis("off")
    fig.tight_layout()

    path = PLOTS_ROOT / "pipeline_overview.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    PLOTS_ROOT.mkdir(parents=True, exist_ok=True)
    results = load_real_results()
    sig = compute_significance(results)

    print("Real mean +/- std, all 7 models x 3 datasets (recomputed from experiments/logs/):")
    for dataset in DATASETS:
        for model in MODELS:
            vals = results[(dataset, model)]
            print(f"  {dataset}/{model}: mean={statistics.mean(vals.values()):.4f} "
                  f"std={statistics.stdev(vals.values()):.4f} n={len(vals)}")

    print("\nReal significance results (recomputed from experiments/logs/):")
    for dataset in DATASETS:
        best = sig[dataset]["best_static"]
        print(f"  {dataset}: best_static={best}")
        for m in TEMPORAL_MODELS:
            r = sig[dataset]["vs_static"][m]
            print(f"    {m} vs {best}: t={r.statistic:.3f}, p={r.p_value:.4f}, n={r.num_pairs}")
        for m in ["bitgat", "tgn"]:
            r = sig[dataset]["vs_tgat"][m]
            print(f"    {m} vs tgat: t={r.statistic:.3f}, p={r.p_value:.4f}, n={r.num_pairs}")

    p1 = plot_results_summary(results, sig)
    print(f"saved: {p1}")
    p1b = plot_temporal_comparison(results, sig)
    print(f"saved: {p1b}")
    p2 = plot_learning_curves()
    print(f"saved: {p2}")
    p3 = plot_pipeline_overview()
    print(f"saved: {p3}")


if __name__ == "__main__":
    main()
