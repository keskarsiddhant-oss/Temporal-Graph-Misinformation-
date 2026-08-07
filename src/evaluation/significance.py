"""
src/evaluation/significance.py (README Section 6.6/7.2).

The TGAT-vs-best-static significance test, scoped per dataset (Section
6.6): a paired test (t-test or Wilcoxon) across the 3 seeds, comparing
TGAT against whichever static essential model performed best on that
dataset.
"""

from __future__ import annotations

from dataclasses import dataclass

from scipy import stats


@dataclass
class SignificanceResult:
    statistic: float
    p_value: float
    test_name: str
    num_pairs: int


def paired_significance_test(
    scores_a: dict[int, float],
    scores_b: dict[int, float],
    test: str = "ttest",
) -> SignificanceResult:
    """
    scores_a / scores_b: `{seed: metric_value}` -- per-seed scores for
    the two models being compared, on the same dataset.

    Deliberately keyed by seed, not parallel positional lists: pairing
    is looked up by matching seed key, not list index, which makes the
    obvious real risk here -- accidentally pairing TGAT's seed-0 run
    against the static baseline's seed-2 run -- structurally difficult
    to create by accident, rather than merely detectable after the
    fact. Confirmed insertion-order-independent (see
    `tests/unit/test_significance.py`): the same `{seed: value}` content
    built via a different dict insertion order produces an identical
    result, since pairing is keyed, not positional.

    Raises `ValueError` if the two seed sets don't match exactly -- a
    partial or mismatched overlap needs manual review (missing seeds,
    a typo'd seed value, or a genuine misalignment bug upstream), not a
    silently-computed test over whatever pairs happen to intersect.
    """
    if set(scores_a) != set(scores_b):
        raise ValueError(
            f"paired_significance_test requires identical seed sets. "
            f"scores_a has seeds {sorted(scores_a)}, scores_b has seeds "
            f"{sorted(scores_b)}. A mismatch here would either silently "
            "drop seeds or pair the wrong runs together -- needs manual "
            "review, not a partial/best-effort test."
        )
    if len(scores_a) < 2:
        raise ValueError(
            f"paired_significance_test needs at least 2 paired seeds to "
            f"run a paired test, got {len(scores_a)}."
        )

    seeds = sorted(scores_a)
    a = [scores_a[s] for s in seeds]
    b = [scores_b[s] for s in seeds]

    if test == "ttest":
        result = stats.ttest_rel(a, b)
        test_name = "paired t-test"
    elif test == "wilcoxon":
        result = stats.wilcoxon(a, b)
        test_name = "Wilcoxon signed-rank"
    else:
        raise ValueError(f"Unknown test {test!r}; expected 'ttest' or 'wilcoxon'.")

    return SignificanceResult(
        statistic=float(result.statistic),
        p_value=float(result.pvalue),
        test_name=test_name,
        num_pairs=len(seeds),
    )
