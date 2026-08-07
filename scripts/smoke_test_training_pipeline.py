"""
End-to-end integration smoke test for src/training/ (README Section
7.3): splits.py -> lr_finder.py -> trainer.py, wired together on real
data, exactly as they will be used once experiments/runner.py exists.
Not a full 3-seed/15-combination run -- one dataset, one model, a real
but modest slice, to confirm the pieces genuinely fit together.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.data import Batch

from src.datasets.pheme_parser import parse_all_events
from src.graphs.builder import build_graph, filter_labeled_records, get_ordered_nodes
from src.graphs.node_features import compute_embedding_lookup, compute_feature_matrix
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.report import build_run_report
from src.models.gcn import GCNModel
from src.training.lr_finder import find_learning_rate
from src.training.splits import stratified_group_split
from src.training.trainer import EarlyStopping, train_model

RAW_ROOT = Path("data/raw")
CACHE_ROOT = Path("data/cache/embeddings")


def main() -> None:
    print("=== Step 1: parse full PHEME archive, filter to labeled records ===")
    records = parse_all_events(RAW_ROOT / "pheme" / "all-rnr-annotated-threads")
    labeled, excluded = filter_labeled_records(records)
    print(f"{len(records)} parsed, {len(excluded)} excluded, {len(labeled)} labeled.")

    print("\n=== Step 2: stratified GROUP split (real 9 events) -- computed ONCE ===")
    split = stratified_group_split(labeled, val_frac=0.15, test_frac=0.15, seed=42)
    print(f"train={len(split.train)}, val={len(split.val)}, test={len(split.test)}")
    train_events = {r.event for r in split.train}
    val_events = {r.event for r in split.val}
    test_events = {r.event for r in split.test}
    print(f"train events: {sorted(train_events)}")
    print(f"val events: {sorted(val_events)}")
    print(f"test events: {sorted(test_events)}")
    assert not (train_events & val_events) and not (train_events & test_events) and not (val_events & test_events)
    print("Confirmed: no event appears in more than one split.")

    # Keep this a genuine smoke test, not a full run: take a modest, fast
    # real subset of train/val (still real PHEME cascades, just fewer of
    # them) rather than building embeddings for all ~5700 labeled graphs.
    train_subset = split.train[:120]
    val_subset = split.val[:40]
    print(f"\nUsing a real subset for this smoke test: {len(train_subset)} train, "
          f"{len(val_subset)} val (full split sizes confirmed above).")

    print("\n=== Step 3: build graphs (real cached embeddings) ===")
    lookup = compute_embedding_lookup(train_subset + val_subset, "pheme", cache_root=CACHE_ROOT)

    def build_all(recs):
        data_list, flagged = [], []
        for r in recs:
            try:
                get_ordered_nodes(r)
                x = compute_feature_matrix(r, lookup)
                data_list.append(build_graph(r, x=x))
            except ValueError as exc:
                flagged.append((r.cascade_id, str(exc)[:60]))
        return data_list, flagged

    train_data, train_flagged = build_all(train_subset)
    val_data, val_flagged = build_all(val_subset)
    print(f"train: {len(train_data)} built, {len(train_flagged)} flagged (referential-integrity)")
    print(f"val: {len(val_data)} built, {len(val_flagged)} flagged")

    print("\n=== Step 4: LR finder (real batch, GCNModel) ===")
    lr_probe_batch = Batch.from_data_list(train_data[:16])
    lr_result = find_learning_rate(GCNModel, lr_probe_batch, seed=0)
    print(f"Chosen LR: {lr_result.chosen_lr}")
    for lr, r in sorted(lr_result.per_lr_results.items(), reverse=True):
        print(f"  lr={lr}: initial={r['initial_loss']:.4f} final={r['final_loss']:.4f} passed={r['passed']}")

    print("\n=== Step 5: train_model using the chosen LR, real split data ===")
    model = GCNModel()
    history = train_model(
        model, train_data, val_data,
        lr=lr_result.chosen_lr, max_epochs=30,
        early_stopping=EarlyStopping(patience=8),
        seed=0,
    )
    print(f"Stopped at epoch: {history.stopped_epoch}, best epoch: {history.best_epoch}")
    print(f"Final train loss: {history.train_loss[-1]:.4f}, train macro-F1: {history.train_macro_f1[-1]:.4f}")
    print(f"Final val loss: {history.val_loss[-1]:.4f}, val macro-F1: {history.val_macro_f1[-1]:.4f}")
    print(f"Best val loss: {history.val_loss[history.best_epoch]:.4f} (at epoch {history.best_epoch})")

    assert all(torch.isfinite(torch.tensor(history.train_loss)))
    assert all(torch.isfinite(torch.tensor(history.val_loss)))
    print("\nSmoke test PASSED: full splits -> lr_finder -> trainer pipeline runs end-to-end on real data.")

    print("\n=== Step 6: src/evaluation/ -- real metrics + report on this run's actual val split ===")
    model.eval()
    with torch.no_grad():
        val_batch = Batch.from_data_list(val_data)
        val_logits = model(val_batch)
        val_probs = torch.softmax(val_logits, dim=1)[:, 1].tolist()
        val_preds = val_logits.argmax(dim=1).tolist()
        val_labels = val_batch.y.tolist()

    test_metrics = compute_classification_metrics(val_labels, val_preds, y_score=val_probs)
    print(f"Real (val-split) metrics: macro_f1={test_metrics.macro_f1:.4f}, "
          f"per_class_f1={test_metrics.per_class_f1}, auc={test_metrics.auc}")

    report = build_run_report("pheme", "gcn", seed=0, history=history, test_metrics=test_metrics)
    print(f"\nAssembled RunReport (train/val/test together, per Section 6.6):")
    print(f"  dataset={report.dataset}, model={report.model}, seed={report.seed}")
    print(f"  stopped_epoch={report.stopped_epoch}, best_epoch={report.best_epoch}")
    print(f"  train_macro_f1={report.train_macro_f1:.4f}")
    print(f"  val_macro_f1={report.val_macro_f1:.4f}")
    print(f"  test_macro_f1={report.test_macro_f1:.4f}")
    print(f"  test_per_class_f1={report.test_per_class_f1}")
    print(f"  test_auc={report.test_auc}")

    # Confirm the report's train/val numbers genuinely match the
    # best_epoch's recorded history values, not the last epoch's --
    # direct evidence against the actual real run, not just the unit tests.
    assert report.train_macro_f1 == history.train_macro_f1[history.best_epoch]
    assert report.val_macro_f1 == history.val_macro_f1[history.best_epoch]
    print("\nConfirmed: report's train/val numbers match history[best_epoch], not the last recorded epoch.")
    print("Evaluation smoke test PASSED.")


if __name__ == "__main__":
    main()
