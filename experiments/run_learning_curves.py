"""
experiments/run_learning_curves.py (README Section 6.6/9).

A separate, clearly-additive script -- NOT part of `runner.py`'s main
45-run pipeline -- for closing the one Section 6.6 overfitting-evidence
gap the real 45-run results left open: learning curves (train+val loss
and macro-F1 vs. epoch), retained per run.

**Why a separate script rather than modifying `runner.py` in place**:
`runner.py`'s `write_log_entry()` only ever persists `TrainingHistory`'s
`best_epoch`/`stopped_epoch` summary values, by design -- the full
per-epoch arrays were never meant to bloat every one of the 45 log
files. Changing that in place would touch the already-finalised,
reviewed 45-run pipeline for the sake of a one-off, single-seed need.
Keeping this as a separate script means the original 45 results,
their log files, and Section 9's summary tables are untouched by
anything here -- this is purely additive.

**Scope, deliberately narrower than the 45-run protocol, per explicit
instruction**: ONE real run per (dataset, model) config, at seed=0
only -- 15 runs total, not 45. Learning curves are illustrative
evidence of whether a model overfits, not statistical evidence
requiring a 3-seed mean/std the way the headline results do; one real
curve per config is enough to see whether validation performance
diverges from training.

**Fidelity, not a simplified stand-in**: every input this script uses
-- the split, the class weights, the learning rate, the regularisation,
max_epochs/patience/batch_size -- is read directly from the SAME
already-persisted artifacts the real 45-run pipeline used: the split
files under `experiments/logs/splits/`, and the chosen LR / class
weights already recorded in each config's own `..._seed0.json` log
entry (produced by the real run, not re-derived here). This
deliberately avoids re-invoking `find_learning_rate` or
`compute_class_weights`, which would be *equivalent* in principle
(both are deterministic given the same split and seed) but reading the
already-recorded real values is the more direct, lower-risk way to
guarantee this re-run cannot silently drift from the real experimental
setup -- exactly the discipline requested.

**What gets written**:
- `experiments/logs/history/<dataset>__<model>__seed0_history.json` --
  the full per-epoch `TrainingHistory` (train/val loss and macro-F1 at
  every epoch, plus `best_epoch`/`stopped_epoch`), one file per config.
- `experiments/logs/history/<dataset>__<model>__seed0_plot.png` -- a
  rendered plot (loss + macro-F1 vs. epoch, both splits, best/stopped
  epoch marked), one per config, generated NOW rather than deferred to
  the dissertation write-up stage, so the visual evidence is inspectable
  immediately without needing dissertation tooling.

**Verification, not assumed**: after each re-run, this script checks
the re-run's own train/val macro-F1 at `best_epoch` against the
ALREADY-RECORDED values in that config's real `..._seed0.json` log
entry and reports any mismatch loudly -- confirming this really is a
faithful reproduction of the real run, not a drifted stand-in, before
the resulting curve is treated as representative.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch_geometric.data import Batch

from experiments.runner import (
    LOGS_ROOT,
    MODEL_REGISTRY,
    build_graphs,
    get_or_create_split,
    load_configs,
    log_path_for,
)
from src.training.seeds import set_all_seeds
from src.training.trainer import EarlyStopping, train_model

HISTORY_ROOT = LOGS_ROOT / "history"
SEED = 0


def _load_real_seed0_entry(dataset: str, model: str) -> dict:
    path = log_path_for(dataset, model, SEED)
    if not path.exists():
        raise FileNotFoundError(
            f"No real seed={SEED} log entry at {path} -- the real 45-run "
            "pipeline must be run first. This script reads its recorded "
            "LR/class weights from that entry rather than re-deriving them."
        )
    with open(path) as f:
        return json.load(f)


def run_one_learning_curve(config: dict) -> dict:
    dataset = config["dataset"]
    model_name = config["model"]
    model_cls = MODEL_REGISTRY[model_name]
    reg = config["regularization"]

    real_entry = _load_real_seed0_entry(dataset, model_name)
    lr = real_entry["parameters"]["lr"]
    class_weights = torch.tensor(real_entry["parameters"]["class_weights"], dtype=torch.float)

    # Same split as the real run -- LOADED from the persisted split file,
    # never recomputed (identical to what get_or_create_split does inside
    # the real 45-run pipeline).
    split = get_or_create_split(dataset)
    train_data, _ = build_graphs(dataset, split.train)
    val_data, _ = build_graphs(dataset, split.val)

    set_all_seeds(SEED)
    model = model_cls(dropout=reg["dropout"])

    history = train_model(
        model, train_data, val_data,
        lr=lr,
        weight_decay=reg["weight_decay"],
        batch_size=config.get("batch_size", 32),
        max_epochs=config.get("max_epochs", 100),
        class_weights=class_weights,
        early_stopping=EarlyStopping(patience=config.get("patience", 10)),
        seed=SEED,
    )

    # Fidelity check: this re-run's train/val macro-F1 AT best_epoch must
    # match the real, already-recorded seed=0 log entry -- confirming
    # this is a faithful reproduction, not a drifted stand-in.
    reproduced_train_f1 = history.train_macro_f1[history.best_epoch]
    reproduced_val_f1 = history.val_macro_f1[history.best_epoch]
    real_train_f1 = real_entry["metrics"]["train_macro_f1"]
    real_val_f1 = real_entry["metrics"]["val_macro_f1"]
    matches = (
        abs(reproduced_train_f1 - real_train_f1) < 1e-6
        and abs(reproduced_val_f1 - real_val_f1) < 1e-6
        and history.best_epoch == real_entry["best_epoch"]
        and history.stopped_epoch == real_entry["stopped_epoch"]
    )
    status = "MATCH" if matches else "MISMATCH"
    print(
        f"[{dataset}/{model_name}] fidelity check: {status} "
        f"(reproduced train/val F1 @ best_epoch={history.best_epoch}: "
        f"{reproduced_train_f1:.4f}/{reproduced_val_f1:.4f} vs. real "
        f"{real_train_f1:.4f}/{real_val_f1:.4f} @ best_epoch={real_entry['best_epoch']})"
    )
    if not matches:
        print(f"  *** WARNING: {dataset}/{model_name} did NOT reproduce the real run faithfully. ***")

    return {
        "dataset": dataset,
        "model": model_name,
        "seed": SEED,
        "lr": lr,
        "class_weights": real_entry["parameters"]["class_weights"],
        "train_loss": history.train_loss,
        "train_macro_f1": history.train_macro_f1,
        "val_loss": history.val_loss,
        "val_macro_f1": history.val_macro_f1,
        "best_epoch": history.best_epoch,
        "stopped_epoch": history.stopped_epoch,
        "fidelity_check": status,
    }


def save_history(record: dict) -> Path:
    HISTORY_ROOT.mkdir(parents=True, exist_ok=True)
    path = HISTORY_ROOT / f"{record['dataset']}__{record['model']}__seed{record['seed']}_history.json"
    with open(path, "w") as f:
        json.dump(record, f, indent=2)
    return path


def plot_history(record: dict) -> Path:
    HISTORY_ROOT.mkdir(parents=True, exist_ok=True)
    dataset, model = record["dataset"], record["model"]
    epochs = list(range(len(record["train_loss"])))
    best_epoch, stopped_epoch = record["best_epoch"], record["stopped_epoch"]

    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(11, 4))

    ax_loss.plot(epochs, record["train_loss"], label="train loss", color="#1f77b4")
    ax_loss.plot(epochs, record["val_loss"], label="val loss", color="#d62728")
    ax_loss.axvline(best_epoch, color="green", linestyle="--", linewidth=1, label=f"best_epoch={best_epoch}")
    ax_loss.axvline(stopped_epoch, color="gray", linestyle=":", linewidth=1, label=f"stopped_epoch={stopped_epoch}")
    ax_loss.set_xlabel("epoch")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title("Loss")
    ax_loss.legend(fontsize=8)

    ax_f1.plot(epochs, record["train_macro_f1"], label="train macro-F1", color="#1f77b4")
    ax_f1.plot(epochs, record["val_macro_f1"], label="val macro-F1", color="#d62728")
    ax_f1.axvline(best_epoch, color="green", linestyle="--", linewidth=1, label=f"best_epoch={best_epoch}")
    ax_f1.axvline(stopped_epoch, color="gray", linestyle=":", linewidth=1, label=f"stopped_epoch={stopped_epoch}")
    ax_f1.set_xlabel("epoch")
    ax_f1.set_ylabel("macro-F1")
    ax_f1.set_title("Macro-F1")
    ax_f1.legend(fontsize=8)

    fig.suptitle(f"{dataset} / {model} (seed=0) -- lr={record['lr']}")
    fig.tight_layout()

    path = HISTORY_ROOT / f"{dataset}__{model}__seed{record['seed']}_plot.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _history_path_for(dataset: str, model: str) -> Path:
    return HISTORY_ROOT / f"{dataset}__{model}__seed{SEED}_history.json"


def main() -> None:
    """Resumable (added when BiTGAT's 3 configs were added after the
    original 15, session 31): skips any config whose history file
    already exists, so re-running this script for newly-added configs
    never touches or regenerates the original 15's already-committed,
    already-referenced artifacts (including twitter15__tgat's
    deliberately-preserved, documented nondeterminism)."""
    configs = load_configs()
    results = []
    for config in configs:
        existing = _history_path_for(config["dataset"], config["model"])
        if existing.exists():
            print(f"SKIP (already generated): {config['dataset']}/{config['model']}")
            continue
        record = run_one_learning_curve(config)
        save_history(record)
        plot_path = plot_history(record)
        results.append(record)
        print(f"  saved: {HISTORY_ROOT / (record['dataset'] + '__' + record['model'] + '__seed0_history.json')}")
        print(f"  saved: {plot_path}")

    mismatches = [r for r in results if r["fidelity_check"] != "MATCH"]
    print(f"\n{len(results)} learning curves generated. {len(mismatches)} fidelity mismatches.")
    if mismatches:
        for r in mismatches:
            print(f"  MISMATCH: {r['dataset']}/{r['model']}")


if __name__ == "__main__":
    main()
