"""
src/evaluation/metrics.py (README Section 6.3/7.2).

Computes the predictive-performance metrics Section 6.3 commits to:
macro-F1 (primary), per-class F1/precision/recall, and AUC (secondary).
Operates purely on predictions/labels already produced by a trained
checkpoint -- never trains or retrains anything itself, per Section
7.2's explicit training/evaluation split.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score


@dataclass
class ClassificationMetrics:
    macro_f1: float
    per_class_f1: dict[int, float]
    per_class_precision: dict[int, float]
    per_class_recall: dict[int, float]
    auc: float | None  # None when undefined -- e.g. only one class present


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    y_score: list[float] | None = None,
) -> ClassificationMetrics:
    """
    y_true / y_pred: integer class labels (0/1, the primary binary
        label, Section 3.8).
    y_score: optional per-example score for the positive class (1),
        used for AUC. AUC is `None` (not an error, not a fabricated
        value) when undefined -- concretely, when only one class is
        present in `y_true` (a real, confirmed possibility for a small
        split, e.g. Twitter16's val/test pools, Section 6.5). Checked
        for explicitly (not left to whatever the installed sklearn
        version happens to do): older sklearn versions raise
        `ValueError` for this case, newer ones return `nan` with an
        `UndefinedMetricWarning` instead -- both are converted to
        `auc=None` here, deliberately and silently (the warning is
        expected and not a signal of a real problem), rather than
        letting either propagate as an unexplained crash or a NaN
        silently poisoning downstream reporting.
    """
    if len(y_true) == 0:
        raise ValueError("Cannot compute metrics on an empty split.")

    labels = sorted(set(y_true) | set(y_pred))
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    per_class_precision = precision_score(
        y_true, y_pred, average=None, labels=labels, zero_division=0
    )
    per_class_recall = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)

    auc: float | None = None
    if y_score is not None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # UndefinedMetricWarning, handled below via NaN check
                raw_auc = roc_auc_score(y_true, y_score)
            auc = None if math.isnan(raw_auc) else float(raw_auc)
        except ValueError:
            auc = None  # older sklearn: only one class present -- AUC is genuinely undefined here

    return ClassificationMetrics(
        macro_f1=float(macro_f1),
        per_class_f1={int(k): float(v) for k, v in zip(labels, per_class_f1)},
        per_class_precision={int(k): float(v) for k, v in zip(labels, per_class_precision)},
        per_class_recall={int(k): float(v) for k, v in zip(labels, per_class_recall)},
        auc=auc,
    )
