"""
Unit tests for src/evaluation/metrics.py (README Section 6.3/7.2).

The macro-F1/per-class test below uses an expected value computed BY
HAND from the confusion matrix, not trusted from sklearn's own output --
the point is to catch this function computing the wrong THING (e.g.
micro instead of macro averaging), which a test that only re-derives
the same sklearn call would not catch.
"""

import pytest

from src.evaluation.metrics import compute_classification_metrics


class TestHandCalculatedMetrics:
    """
    y_true = [0, 0, 0, 1, 1]
    y_pred = [0, 0, 1, 1, 0]

    Confusion matrix, worked out by hand:
      class 0: TP=2 (idx 0,1), FN=1 (idx 2, true=0 pred=1), FP=1 (idx 4, true=1 pred=0)
        precision_0 = 2/3, recall_0 = 2/3, f1_0 = 2/3
      class 1: TP=1 (idx 3), FN=1 (idx 4), FP=1 (idx 2)
        precision_1 = 1/2, recall_1 = 1/2, f1_1 = 1/2
      macro_f1 = (2/3 + 1/2) / 2 = 7/12 ~= 0.58333
    """

    y_true = [0, 0, 0, 1, 1]
    y_pred = [0, 0, 1, 1, 0]

    def test_macro_f1_matches_hand_calculation(self):
        metrics = compute_classification_metrics(self.y_true, self.y_pred)
        assert metrics.macro_f1 == pytest.approx(7 / 12, abs=1e-6)

    def test_per_class_values_match_hand_calculation(self):
        metrics = compute_classification_metrics(self.y_true, self.y_pred)
        assert metrics.per_class_f1[0] == pytest.approx(2 / 3, abs=1e-6)
        assert metrics.per_class_f1[1] == pytest.approx(1 / 2, abs=1e-6)
        assert metrics.per_class_precision[0] == pytest.approx(2 / 3, abs=1e-6)
        assert metrics.per_class_recall[0] == pytest.approx(2 / 3, abs=1e-6)
        assert metrics.per_class_precision[1] == pytest.approx(1 / 2, abs=1e-6)
        assert metrics.per_class_recall[1] == pytest.approx(1 / 2, abs=1e-6)


class TestEdgeCases:
    def test_empty_split_raises(self):
        with pytest.raises(ValueError, match="empty"):
            compute_classification_metrics([], [])

    def test_auc_is_none_when_only_one_class_present(self):
        """A real, confirmed possibility for a small split (Section
        6.5's Twitter16/PHEME single-event val pool) -- AUC must come
        back as None, not crash and not a fabricated number."""
        y_true = [1, 1, 1, 1]
        y_pred = [1, 1, 0, 1]
        y_score = [0.9, 0.8, 0.3, 0.7]
        metrics = compute_classification_metrics(y_true, y_pred, y_score=y_score)
        assert metrics.auc is None

    def test_auc_is_computed_when_both_classes_present(self):
        y_true = [0, 0, 1, 1]
        y_pred = [0, 1, 1, 1]
        y_score = [0.1, 0.6, 0.7, 0.9]
        metrics = compute_classification_metrics(y_true, y_pred, y_score=y_score)
        assert metrics.auc is not None
        assert 0.0 <= metrics.auc <= 1.0

    def test_perfect_predictions_give_macro_f1_of_one(self):
        y_true = [0, 1, 0, 1, 0]
        y_pred = [0, 1, 0, 1, 0]
        metrics = compute_classification_metrics(y_true, y_pred)
        assert metrics.macro_f1 == pytest.approx(1.0)
