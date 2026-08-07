"""
Unit tests for src/evaluation/significance.py (README Section 6.6/7.2).

Per explicit review instruction: the alignment guard must be tested by
confirming it actually RAISES on deliberately misaligned input, not
just by observing the result changes if it doesn't. The seed-keyed dict
design is the primary defence (misalignment is difficult to create by
accident); the insertion-order-independence test positively confirms
pairing is genuinely seed-keyed, not position-dependent.
"""

import pytest

from src.evaluation.significance import paired_significance_test


class TestPlantedDifference:
    def test_detects_a_real_planted_difference(self):
        # Model A consistently scores ~0.9, model B consistently ~0.7,
        # same 3 seeds -- a clear, real difference a paired test should
        # find significant.
        scores_a = {0: 0.90, 1: 0.91, 2: 0.89}
        scores_b = {0: 0.70, 1: 0.68, 2: 0.72}
        result = paired_significance_test(scores_a, scores_b, test="ttest")
        assert result.p_value < 0.05
        assert result.num_pairs == 3

    def test_no_difference_gives_a_high_p_value(self):
        # Genuinely identical paired scores give a 0/0 (NaN) t-statistic
        # -- correct degenerate behaviour (zero variance in the paired
        # difference), not a bug -- so this uses realistic small noise
        # instead, the actual "no real difference" scenario a paired
        # test needs to handle.
        scores_a = {0: 0.80, 1: 0.81, 2: 0.79, 3: 0.805}
        scores_b = {0: 0.81, 1: 0.80, 2: 0.795, 3: 0.80}
        result = paired_significance_test(scores_a, scores_b, test="ttest")
        assert result.p_value > 0.5  # small, inconsistent-direction noise -> no detectable difference


class TestAlignmentGuard:
    def test_raises_on_mismatched_seed_sets(self):
        scores_a = {0: 0.9, 1: 0.8, 2: 0.85}
        scores_b = {0: 0.7, 1: 0.6, 3: 0.65}  # seed 3, not 2 -- mismatched
        with pytest.raises(ValueError, match="identical seed sets"):
            paired_significance_test(scores_a, scores_b)

    def test_raises_on_too_few_pairs(self):
        with pytest.raises(ValueError, match="at least 2"):
            paired_significance_test({0: 0.9}, {0: 0.7})

    def test_raises_on_unknown_test_name(self):
        with pytest.raises(ValueError, match="Unknown test"):
            paired_significance_test({0: 0.9, 1: 0.8}, {0: 0.7, 1: 0.6}, test="not_a_real_test")


class TestPairingIsSeedKeyedNotPositional:
    """Positive confirmation of the actual mechanism, not just the
    absence of a crash: pairing must be looked up by seed key, so the
    SAME {seed: value} content, inserted in a different dict order,
    must give an identical result."""

    def test_insertion_order_does_not_affect_result(self):
        scores_a_ordered = {0: 0.90, 1: 0.85, 2: 0.80}
        scores_b_ordered = {0: 0.60, 1: 0.65, 2: 0.55}
        # Same content, deliberately different insertion order.
        scores_a_shuffled = {2: 0.80, 0: 0.90, 1: 0.85}
        scores_b_shuffled = {1: 0.65, 2: 0.55, 0: 0.60}

        result_ordered = paired_significance_test(scores_a_ordered, scores_b_ordered)
        result_shuffled = paired_significance_test(scores_a_shuffled, scores_b_shuffled)

        assert result_ordered.statistic == pytest.approx(result_shuffled.statistic)
        assert result_ordered.p_value == pytest.approx(result_shuffled.p_value)

    def test_mispairing_would_give_a_different_result_than_correct_pairing(self):
        """A concrete, asserted comparison (not just an observation):
        correctly-paired scores (a should-be-higher, matched by seed)
        vs. deliberately mis-paired scores (values shuffled onto the
        wrong seeds) must give a DIFFERENT result -- direct evidence
        that pairing genuinely matters to this function's output, i.e.
        that the alignment guard exists to prevent a real, consequential
        failure mode, not a cosmetic one."""
        scores_a = {0: 0.95, 1: 0.60, 2: 0.90}
        scores_b_correct = {0: 0.55, 1: 0.95, 2: 0.50}
        # Deliberately mis-paired: same VALUES, reassigned to different
        # seed keys, simulating "the wrong run got matched to the wrong
        # seed" -- a real, plausible upstream bug this guard exists for.
        scores_b_mispaired = {0: 0.95, 1: 0.55, 2: 0.50}

        result_correct = paired_significance_test(scores_a, scores_b_correct)
        result_mispaired = paired_significance_test(scores_a, scores_b_mispaired)

        assert result_correct.statistic != pytest.approx(result_mispaired.statistic)
