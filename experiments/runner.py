"""
experiments/runner.py (README Section 6.5/6.6/7.2/9).

The config-driven orchestrator -- the only thing that produces a
reportable number for this dissertation. Reads one config per
(dataset, model) pair, runs `datasets -> graphs -> training ->
evaluation` for each of that config's seeds, and writes one Section 9
log entry per completed `(dataset, model, seed)` run.

Ownership boundaries (README Section 7.2), enforced by construction, not
just convention:
- Never recomputes a dataset's train/val/test split once it exists on
  disk (`get_or_create_split`) -- Section 6.5/6.6's "the split is fixed
  across all 3 seeds" requirement, structural, not merely documented:
  nothing downstream of the first call for a given dataset ever calls
  `stratified_*_split` again.
- Calls `find_learning_rate` exactly once per (dataset, model) config,
  never once per seed -- LR is a property of the (model, dataset) pair,
  not of a particular seed's weight initialisation.
- Calls `src.training.seeds.set_all_seeds(seed)` BEFORE constructing
  each seed's model instance, not merely before training it -- see
  `seeds.py`'s own docstring for why the ordering itself is a real,
  previously-unflagged correctness requirement, not a style preference.
- Never computes test-set metrics inside the training loop, and never
  retrains inside evaluation -- `trainer.py`/`evaluation/` already
  enforce this on their own side; this module just calls each in the
  right order.

**Correction (session 28, 2026-08-06): inverse-frequency class weighting
(Section 6.3/7.2) was missing from this file until now.** `trainer.py`
was built correctly, accepting a `class_weights` argument from its very
first version -- but the `experiments/runner.py` design review (session
27) never once mentioned computing or threading class weights through;
it wasn't dropped during implementation, it was never in the plan that
was reviewed. That's a planning gap, not an implementation slip: the
capability existed and was never wired up because nothing in the
reviewed design called for wiring it up. Discovered from real results,
not by re-reading the plan: PHEME's real class imbalance (confirmed,
89.7%/10.3% in the actual train split) combined with uniform
(`weight=None`) loss produced Text baseline/GCN/GraphSAGE macro-F1
scores (~0.42-0.45) matching a hand-calculated always-predict-majority-
class baseline (0.4475) almost exactly -- direct quantitative evidence
of the gap, not a guess. `compute_class_weights()` below closes it.
"""

from __future__ import annotations

import json
import subprocess
import time
import traceback
from pathlib import Path

import torch
from torch_geometric.data import Batch

from src.datasets.pheme_parser import parse_all_events
from src.datasets.twitter_parser import parse_dataset
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.report import build_run_report
from src.graphs.builder import build_graph, filter_labeled_records, get_ordered_nodes
from src.graphs.node_features import compute_embedding_lookup, compute_feature_matrix
from src.models.bigcn import BiGCNModel
from src.models.gcn import GCNModel
from src.models.graphsage import GraphSAGEModel
from src.models.text_baseline import TextBaselineModel
from src.models.tgat import TGATModel
from src.models.tgat_bidirectional import BiTGATModel
from src.models.tgn import TGNModel
from src.training.lr_finder import find_learning_rate
from src.training.seeds import set_all_seeds
from src.training.splits import DatasetSplit, stratified_claim_split, stratified_group_split
from src.training.trainer import EarlyStopping, train_model

MODEL_REGISTRY = {
    "text_baseline": TextBaselineModel,
    "gcn": GCNModel,
    "graphsage": GraphSAGEModel,
    "bigcn": BiGCNModel,
    "tgat": TGATModel,
    # BiTGAT (session 31): added post-45-run, supervisor-approved,
    # sequenced before any other new model -- see src/models/
    # tgat_bidirectional.py's own docstring for the full rationale and
    # the real design-review finding (TD-direction Δt) that shaped it.
    "bitgat": BiTGATModel,
    # TGN (session 32): full architecture (memory + message function +
    # GRU updater), same uniform protocol as every other model -- no
    # exception for its materially higher per-epoch cost (session log,
    # 2026-08-12). See src/models/tgn.py's own docstring for its
    # departures from the source paper and the real design-review
    # finding (message_fn needed raw features, not just memory) found
    # while testing it.
    "tgn": TGNModel,
}

RAW_ROOT = Path("data/raw")
CACHE_ROOT = Path("data/cache/embeddings")
LOGS_ROOT = Path("experiments/logs")
SPLITS_ROOT = LOGS_ROOT / "splits"
CONFIGS_ROOT = Path("experiments/configs")


# ---------------------------------------------------------------------
# Code version (Section 9's "Code version" field)
# ---------------------------------------------------------------------


def get_code_version() -> str:
    """The real git commit hash (session 27: git initialised
    specifically so this field is a genuine, traceable value, not a
    fallback placeholder -- README Section 7). Recorded per run, since
    a resumed batch could in principle span more than one commit if the
    codebase changes between sessions."""
    try:
        return (
            subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
            .decode()
            .strip()
        )
    except Exception:
        return "UNKNOWN (git rev-parse failed)"


def get_hardware_description() -> str:
    if torch.cuda.is_available():
        return f"GPU: {torch.cuda.get_device_name(0)}"
    return "CPU"


# ---------------------------------------------------------------------
# Dataset parsing / splitting -- once per dataset, never per config
# ---------------------------------------------------------------------


def parse_dataset_records(dataset: str) -> list:
    if dataset == "pheme":
        records = parse_all_events(RAW_ROOT / "pheme" / "all-rnr-annotated-threads")
    elif dataset in ("twitter15", "twitter16"):
        records = parse_dataset(
            RAW_ROOT / "twitter1516" / "rumor_detection_acl2017" / dataset, dataset
        )
    else:
        raise ValueError(f"Unknown dataset {dataset!r}; expected 'pheme', 'twitter15', or 'twitter16'.")
    labeled, _ = filter_labeled_records(records)
    return labeled


def get_or_create_split(dataset: str) -> DatasetSplit:
    """Computed once per dataset, persisted to `SPLITS_ROOT`, LOADED
    (never recomputed) on every subsequent call for the same dataset --
    including calls from a different config in the same batch, and
    calls from a freshly-restarted `runner.py` process after an
    interruption. This is the structural enforcement of "the split is
    fixed across all 3 seeds and all 5 models for a dataset": nothing
    after the first successful call ever invokes `stratified_*_split`
    again, so a wrong seed argument on a later config cannot desync it
    from the others even by accident.
    """
    split_path = SPLITS_ROOT / f"{dataset}_split.json"
    records = parse_dataset_records(dataset)
    records_by_id = {r.cascade_id: r for r in records}

    if split_path.exists():
        with open(split_path) as f:
            ids = json.load(f)
        return DatasetSplit(
            train=[records_by_id[i] for i in ids["train"]],
            val=[records_by_id[i] for i in ids["val"]],
            test=[records_by_id[i] for i in ids["test"]],
        )

    if dataset == "pheme":
        split = stratified_group_split(records, seed=42)
    else:
        split = stratified_claim_split(records, seed=42)

    SPLITS_ROOT.mkdir(parents=True, exist_ok=True)
    ids = {
        "train": [r.cascade_id for r in split.train],
        "val": [r.cascade_id for r in split.val],
        "test": [r.cascade_id for r in split.test],
    }
    with open(split_path, "w") as f:
        json.dump(ids, f, indent=2)
    return split


def build_graphs(dataset: str, records: list) -> tuple[list, list]:
    """Embeddings computed once per dataset (via `node_features.py`'s
    own on-disk cache -- shared across every config that touches this
    dataset, never recomputed per config). Records that trip a real
    referential-integrity gap (README Stage Log, session 17) are
    flagged and skipped, not silently dropped or allowed to crash the
    whole batch."""
    lookup = compute_embedding_lookup(records, dataset, cache_root=CACHE_ROOT)
    data_list, flagged = [], []
    for r in records:
        try:
            get_ordered_nodes(r)
            x = compute_feature_matrix(r, lookup)
            data_list.append(build_graph(r, x=x))
        except ValueError as exc:
            flagged.append((r.cascade_id, str(exc)))
    return data_list, flagged


def compute_class_weights(train_data: list) -> torch.Tensor:
    """Inverse-frequency class weights (README Section 6.3), computed
    from the TRAIN split's own label distribution ONLY -- never val or
    test, which must stay untouched by anything that shapes training.

    Uses the standard "balanced" formula (matches scikit-learn's
    `class_weight='balanced'`): `weight_c = N / (num_classes * count_c)`.
    Computed once per config from the same `train_data` actually used
    for training, so it can never silently drift from what a given run
    actually trained on.
    """
    labels = [int(d.y.item()) for d in train_data]
    num_classes = 2
    total = len(labels)
    counts = [labels.count(c) for c in range(num_classes)]
    weights = [total / (num_classes * max(count, 1)) for count in counts]
    return torch.tensor(weights, dtype=torch.float)


# ---------------------------------------------------------------------
# Per-run log entries -- the single source of truth for resumability
# ---------------------------------------------------------------------


def log_path_for(dataset: str, model: str, seed: int) -> Path:
    return LOGS_ROOT / f"{dataset}__{model}__seed{seed}.json"


def is_already_completed(dataset: str, model: str, seed: int) -> bool:
    """The entire resumability mechanism: does a completed log entry
    already exist for this exact triple? No separate state-tracking
    file that could drift out of sync with what's actually on disk."""
    return log_path_for(dataset, model, seed).exists()


def write_log_entry(
    dataset, model, seed, report, lr_result, config, runtime_seconds, hardware, class_weights
) -> None:
    entry = {
        "experiment_id": f"{dataset}__{model}__seed{seed}",
        "dataset": dataset,
        "model": model,
        "parameters": {
            "lr": lr_result.chosen_lr,
            "lr_finder_per_lr_results": lr_result.per_lr_results,
            "regularization": config["regularization"],
            "class_weights": class_weights,
            "max_epochs": config.get("max_epochs", 100),
            "patience": config.get("patience", 10),
            "batch_size": config.get("batch_size", 32),
        },
        "random_seed": seed,
        "metrics": {
            "train_macro_f1": report.train_macro_f1,
            "val_macro_f1": report.val_macro_f1,
            "test_macro_f1": report.test_macro_f1,
            "test_per_class_f1": report.test_per_class_f1,
            "test_per_class_precision": report.test_per_class_precision,
            "test_per_class_recall": report.test_per_class_recall,
            "test_auc": report.test_auc,
        },
        "stopped_epoch": report.stopped_epoch,
        "best_epoch": report.best_epoch,
        "runtime_seconds": runtime_seconds,
        "hardware": hardware,
        "code_version": get_code_version(),
    }
    LOGS_ROOT.mkdir(parents=True, exist_ok=True)
    with open(log_path_for(dataset, model, seed), "w") as f:
        json.dump(entry, f, indent=2)


def write_failure(dataset: str, model: str, seed: int, exc: Exception, runtime_seconds: float) -> None:
    """A failed run is recorded, never silently swallowed, and never
    allowed to abort the rest of the batch (see `run_config`'s
    try/except) -- README's discussion of the fewer-than-3-seeds policy:
    report the actual n achieved, never fabricate a substitute seed."""
    LOGS_ROOT.mkdir(parents=True, exist_ok=True)
    failure = {
        "dataset": dataset,
        "model": model,
        "seed": seed,
        "error": str(exc),
        "traceback": traceback.format_exc(),
        "runtime_seconds": runtime_seconds,
    }
    with open(LOGS_ROOT / "failures.log", "a") as f:
        f.write(json.dumps(failure) + "\n")


# ---------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------


def run_config(config: dict) -> None:
    dataset = config["dataset"]
    model_name = config["model"]
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model {model_name!r}; expected one of {sorted(MODEL_REGISTRY)}")
    model_cls = MODEL_REGISTRY[model_name]
    reg = config["regularization"]

    split = get_or_create_split(dataset)
    train_data, train_flagged = build_graphs(dataset, split.train)
    val_data, val_flagged = build_graphs(dataset, split.val)
    test_data, test_flagged = build_graphs(dataset, split.test)
    print(
        f"[{dataset}/{model_name}] train={len(train_data)} (+{len(train_flagged)} flagged), "
        f"val={len(val_data)} (+{len(val_flagged)} flagged), "
        f"test={len(test_data)} (+{len(test_flagged)} flagged)"
    )

    # Inverse-frequency class weights (README Section 6.3), computed
    # ONCE per config from the TRAIN split only -- see
    # compute_class_weights()'s docstring, and this module's own
    # docstring for why this was missing until session 28.
    class_weights = compute_class_weights(train_data)
    print(f"[{dataset}/{model_name}] class weights (class0, class1): {class_weights.tolist()}")

    # LR found ONCE per (dataset, model) config, reused across every seed below.
    lr_cfg = config.get("lr_finder", {})
    probe_batch = Batch.from_data_list(train_data[: min(32, len(train_data))])
    lr_result = find_learning_rate(
        lambda: model_cls(dropout=reg["dropout"]),
        probe_batch,
        candidate_lrs=tuple(lr_cfg.get("candidate_lrs", (0.1, 0.01, 0.001))),
        num_steps=lr_cfg.get("num_steps", 100),
        pass_threshold=lr_cfg.get("pass_threshold", 0.7),
        seed=0,
    )
    print(f"[{dataset}/{model_name}] chosen LR: {lr_result.chosen_lr}")

    hardware = get_hardware_description()

    for seed in config["seeds"]:
        if is_already_completed(dataset, model_name, seed):
            print(f"SKIP (already completed): {dataset}/{model_name}/seed={seed}")
            continue

        print(f"RUNNING: {dataset}/{model_name}/seed={seed}")
        t0 = time.perf_counter()
        try:
            # Seed BEFORE constructing the model -- see seeds.py's
            # docstring for why this ordering is load-bearing, not
            # cosmetic.
            set_all_seeds(seed)
            model = model_cls(dropout=reg["dropout"])

            history = train_model(
                model, train_data, val_data,
                lr=lr_result.chosen_lr,
                weight_decay=reg["weight_decay"],
                batch_size=config.get("batch_size", 32),
                max_epochs=config.get("max_epochs", 100),
                class_weights=class_weights,
                early_stopping=EarlyStopping(patience=config.get("patience", 10)),
                seed=seed,
            )

            model.eval()
            with torch.no_grad():
                test_batch = Batch.from_data_list(test_data)
                test_logits = model(test_batch)
                test_probs = torch.softmax(test_logits, dim=1)[:, 1].tolist()
                test_preds = test_logits.argmax(dim=1).tolist()
                test_labels = test_batch.y.tolist()
            test_metrics = compute_classification_metrics(test_labels, test_preds, y_score=test_probs)

            report = build_run_report(dataset, model_name, seed, history, test_metrics)
            runtime = time.perf_counter() - t0
            write_log_entry(
                dataset, model_name, seed, report, lr_result, config, runtime, hardware,
                class_weights=class_weights.tolist(),
            )
            print(
                f"DONE: {dataset}/{model_name}/seed={seed} in {runtime:.1f}s, "
                f"test_macro_f1={report.test_macro_f1:.4f}"
            )
        except Exception as exc:  # noqa: BLE001 -- deliberate: isolate one run's failure from the batch
            runtime = time.perf_counter() - t0
            write_failure(dataset, model_name, seed, exc, runtime)
            print(f"FAILED: {dataset}/{model_name}/seed={seed}: {exc}")
            continue


def load_configs(configs_dir: Path = CONFIGS_ROOT) -> list[dict]:
    configs = []
    for path in sorted(configs_dir.glob("*.json")):
        with open(path) as f:
            configs.append(json.load(f))
    return configs


def run_batch(configs: list[dict]) -> None:
    for config in configs:
        run_config(config)


if __name__ == "__main__":
    run_batch(load_configs())
