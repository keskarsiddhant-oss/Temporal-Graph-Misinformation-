"""
src/evaluation/report.py (README Section 6.6/7.2).

Assembles the "train/val/test performance reported together, always,
never test-only" record Section 6.6 requires for every run. Reads a
`TrainingHistory` (`src/training/trainer.py`) plus test-set metrics
(`src/evaluation/metrics.py`, computed separately on a frozen
checkpoint) -- never computes test metrics itself, per Section 7.2's
training/evaluation split.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.evaluation.metrics import ClassificationMetrics
from src.training.trainer import TrainingHistory


@dataclass
class RunReport:
    dataset: str
    model: str
    seed: int
    stopped_epoch: int
    best_epoch: int
    train_macro_f1: float
    val_macro_f1: float
    test_macro_f1: float
    test_per_class_f1: dict[int, float]
    test_per_class_precision: dict[int, float]
    test_per_class_recall: dict[int, float]
    test_auc: float | None


def build_run_report(
    dataset: str,
    model: str,
    seed: int,
    history: TrainingHistory,
    test_metrics: ClassificationMetrics,
) -> RunReport:
    """
    Train/val numbers are pulled from `history.best_epoch` -- NOT the
    last recorded epoch. `TrainingHistory` records every epoch,
    including the `patience` epochs after the actual best one (that's
    what lets `EarlyStopping` decide to stop); the checkpoint that would
    actually be saved and evaluated on test is the BEST one, not
    whichever epoch training happened to be on when it stopped. Using
    the last epoch's train/val numbers here would silently misreport
    every run's train/val performance against a checkpoint that was
    never the one actually evaluated on test -- caught in this
    project's own design review before any code existed, not discovered
    after the fact.
    """
    if history.best_epoch < 0 or history.best_epoch >= len(history.val_loss):
        raise ValueError(
            f"history.best_epoch={history.best_epoch} is out of range for "
            f"a history with {len(history.val_loss)} recorded epochs -- "
            "cannot build a report for this run."
        )

    return RunReport(
        dataset=dataset,
        model=model,
        seed=seed,
        stopped_epoch=history.stopped_epoch,
        best_epoch=history.best_epoch,
        train_macro_f1=history.train_macro_f1[history.best_epoch],
        val_macro_f1=history.val_macro_f1[history.best_epoch],
        test_macro_f1=test_metrics.macro_f1,
        test_per_class_f1=test_metrics.per_class_f1,
        test_per_class_precision=test_metrics.per_class_precision,
        test_per_class_recall=test_metrics.per_class_recall,
        test_auc=test_metrics.auc,
    )
