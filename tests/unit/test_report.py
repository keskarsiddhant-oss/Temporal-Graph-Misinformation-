"""
Unit tests for src/evaluation/report.py (README Section 6.6/7.2).

The single most important property tested here: train/val numbers must
come from `history.best_epoch`, not the last recorded epoch -- an
important, non-obvious distinction with early stopping (the last few
recorded epochs are the "waiting to confirm no more improvement" ones,
never the checkpoint actually evaluated on test).
"""

import pytest

from src.evaluation.metrics import ClassificationMetrics
from src.evaluation.report import build_run_report
from src.training.trainer import TrainingHistory


def _history_with_distinct_best_and_last_epoch() -> TrainingHistory:
    """5 epochs recorded; epoch 1 is the real best (lowest val_loss),
    epochs 2-4 are patience epochs after it -- with deliberately
    DIFFERENT train/val macro-F1 values at epoch 1 vs. epoch 4 (the
    last), so a test can tell which one a given implementation actually
    used."""
    history = TrainingHistory(
        train_loss=[0.9, 0.5, 0.6, 0.65, 0.7],
        train_macro_f1=[0.5, 0.80, 0.55, 0.50, 0.45],
        val_loss=[0.85, 0.40, 0.50, 0.55, 0.60],
        val_macro_f1=[0.5, 0.90, 0.60, 0.55, 0.50],
        stopped_epoch=4,
        best_epoch=1,
    )
    return history


def _fake_test_metrics() -> ClassificationMetrics:
    return ClassificationMetrics(
        macro_f1=0.75,
        per_class_f1={0: 0.70, 1: 0.80},
        per_class_precision={0: 0.72, 1: 0.78},
        per_class_recall={0: 0.68, 1: 0.82},
        auc=0.81,
    )


class TestBestEpochSelection:
    def test_train_and_val_metrics_come_from_best_epoch_not_last(self):
        history = _history_with_distinct_best_and_last_epoch()
        report = build_run_report("pheme", "gcn", seed=0, history=history, test_metrics=_fake_test_metrics())

        assert report.best_epoch == 1
        assert report.stopped_epoch == 4
        # These must match epoch 1's values, NOT epoch 4's (0.45/0.50).
        assert report.train_macro_f1 == pytest.approx(0.80)
        assert report.val_macro_f1 == pytest.approx(0.90)

    def test_raises_on_out_of_range_best_epoch(self):
        history = _history_with_distinct_best_and_last_epoch()
        history.best_epoch = 99
        with pytest.raises(ValueError, match="out of range"):
            build_run_report("pheme", "gcn", seed=0, history=history, test_metrics=_fake_test_metrics())


class TestNeverOmitsASplit:
    def test_report_contains_train_val_and_test_together(self):
        history = _history_with_distinct_best_and_last_epoch()
        report = build_run_report("twitter15", "bigcn", seed=1, history=history, test_metrics=_fake_test_metrics())

        assert report.train_macro_f1 is not None
        assert report.val_macro_f1 is not None
        assert report.test_macro_f1 is not None
        assert report.test_per_class_f1 == {0: 0.70, 1: 0.80}
        assert report.test_auc == pytest.approx(0.81)

    def test_missing_required_argument_raises(self):
        """A caller cannot silently build a report missing test_metrics
        -- there is no default, so Python itself refuses. Confirmed
        directly rather than assumed."""
        history = _history_with_distinct_best_and_last_epoch()
        with pytest.raises(TypeError):
            build_run_report("twitter15", "bigcn", seed=1, history=history)  # test_metrics omitted
