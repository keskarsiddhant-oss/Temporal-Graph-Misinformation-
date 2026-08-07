"""
Unit tests for src/training/splits.py (README Section 6.5/7.2).

Uses the FULL real PHEME and Twitter15 archives (not fixtures) for the
two "preserves proportions" tests specifically -- deliberately, not for
convenience: PHEME's fixtures cover only 2 of 9 real events with 3
usable (labeled) records total, which is too degenerate to meaningfully
test proportion-preservation across a 3-way split (whichever way 2
groups are assigned to 3 buckets, at least one bucket is empty). This is
exactly the kind of property fixtures cannot exercise, the same reason
session 17's full-dataset validation had to run against full archives
rather than fixtures. Loaded once per test module (not per test) to keep
this tractable.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.datasets.pheme_parser import parse_all_events, parse_event
from src.datasets.schema import CascadeNode, CascadeRecord
from src.datasets.twitter_parser import parse_dataset
from src.graphs.builder import filter_labeled_records
from src.training.splits import DatasetSplit, stratified_claim_split, stratified_group_split

PHEME_FIXTURES_ROOT = Path(__file__).parent.parent / "fixtures" / "pheme" / "all-rnr-annotated-threads"
PHEME_RAW_ROOT = Path("data/raw/pheme/all-rnr-annotated-threads")
TWITTER15_RAW_ROOT = Path("data/raw/twitter1516/rumor_detection_acl2017/twitter15")


@pytest.fixture(scope="module")
def pheme_labeled_records():
    records = parse_all_events(PHEME_RAW_ROOT)
    labeled, _ = filter_labeled_records(records)
    return labeled


@pytest.fixture(scope="module")
def twitter15_labeled_records():
    records = parse_dataset(TWITTER15_RAW_ROOT, "twitter15")
    labeled, _ = filter_labeled_records(records)
    return labeled


def _fake_record(cascade_id: str, primary_label: int, event: str | None = None) -> CascadeRecord:
    """A minimal synthetic record for the fast validation-error tests
    below, where real data isn't needed -- only the presence/absence of
    primary_label/event fields matters."""
    root = CascadeNode(node_id=cascade_id, parent_id=None, relative_time=0.0, text="t")
    return CascadeRecord(
        dataset="pheme", cascade_id=cascade_id, nodes=[root],
        primary_label=primary_label, event=event,
    )


class TestValidation:
    def test_claim_split_rejects_unlabeled_record(self):
        records = [_fake_record("1", 1), _fake_record("2", None)]
        with pytest.raises(ValueError, match="primary_label"):
            stratified_claim_split(records)

    def test_group_split_rejects_missing_event(self):
        records = [_fake_record("1", 1, event="e1"), _fake_record("2", 0, event=None)]
        with pytest.raises(ValueError, match="event"):
            stratified_group_split(records)

    def test_group_split_rejects_unlabeled_record(self):
        records = [_fake_record("1", None, event="e1"), _fake_record("2", 0, event="e1")]
        with pytest.raises(ValueError, match="primary_label"):
            stratified_group_split(records)

    def test_rejects_empty_list(self):
        with pytest.raises(ValueError, match="empty"):
            stratified_claim_split([])


class TestStratifiedClaimSplitOnRealData:
    def test_preserves_label_proportions(self, twitter15_labeled_records):
        records = twitter15_labeled_records
        split = stratified_claim_split(records, val_frac=0.15, test_frac=0.15, seed=42)

        full_frac = sum(r.primary_label for r in records) / len(records)
        for name, part in [("train", split.train), ("val", split.val), ("test", split.test)]:
            part_frac = sum(r.primary_label for r in part) / len(part)
            assert abs(part_frac - full_frac) < 0.03, (
                f"{name} split's label proportion ({part_frac:.3f}) deviates from the "
                f"full dataset's ({full_frac:.3f}) by more than the expected tight "
                f"tolerance -- a per-claim split has thousands of independent units "
                f"to allocate, so it should match closely, unlike PHEME's group split."
            )

    def test_no_record_appears_in_more_than_one_split(self, twitter15_labeled_records):
        split = stratified_claim_split(twitter15_labeled_records, seed=42)
        train_ids = {r.cascade_id for r in split.train}
        val_ids = {r.cascade_id for r in split.val}
        test_ids = {r.cascade_id for r in split.test}
        assert not (train_ids & val_ids)
        assert not (train_ids & test_ids)
        assert not (val_ids & test_ids)
        assert len(train_ids) + len(val_ids) + len(test_ids) == len(twitter15_labeled_records)


class TestStratifiedGroupSplitOnRealData:
    """The PHEME-specific tests -- the ones that actually exercise the
    distinguishing mechanism (group integrity), not just proportions."""

    def test_no_event_is_split_across_train_val_test(self, pheme_labeled_records):
        """The single most important correctness property of this
        function: an event assigned to one split must not have ANY of
        its records appear in another split. Checked directly against
        all 9 real PHEME events, not assumed from the algorithm's
        design."""
        split = stratified_group_split(pheme_labeled_records, seed=42)

        events_in = {
            "train": {r.event for r in split.train},
            "val": {r.event for r in split.val},
            "test": {r.event for r in split.test},
        }
        assert not (events_in["train"] & events_in["val"])
        assert not (events_in["train"] & events_in["test"])
        assert not (events_in["val"] & events_in["test"])

        all_events = {r.event for r in pheme_labeled_records}
        covered = events_in["train"] | events_in["val"] | events_in["test"]
        assert covered == all_events  # every event assigned somewhere, none dropped

    def test_preserves_label_proportions_within_a_loose_tolerance(self, pheme_labeled_records):
        """Unlike Twitter15's near-exact match, PHEME's group split is
        inherently coarser (9 indivisible groups, README Section 6.5's
        documented diversity limitation) -- a loose, explicitly-justified
        tolerance is used here deliberately, not a tight one copied from
        the claim-split test."""
        split = stratified_group_split(pheme_labeled_records, seed=42)
        full_frac = sum(r.primary_label for r in pheme_labeled_records) / len(pheme_labeled_records)

        for name, part in [("train", split.train), ("val", split.val), ("test", split.test)]:
            assert len(part) > 0, f"{name} split is empty -- every split must get at least one event"
            part_frac = sum(r.primary_label for r in part) / len(part)
            assert abs(part_frac - full_frac) < 0.20, (
                f"{name} split's label proportion ({part_frac:.3f}) deviates from the "
                f"full dataset's ({full_frac:.3f}) by more than the loose tolerance "
                f"appropriate for a 9-group split."
            )

    def test_split_sizes_roughly_match_requested_fractions(self, pheme_labeled_records):
        split = stratified_group_split(pheme_labeled_records, val_frac=0.15, test_frac=0.15, seed=42)
        total = len(pheme_labeled_records)
        train_frac = len(split.train) / total
        val_frac = len(split.val) / total
        test_frac = len(split.test) / total
        # Loose bounds -- 9 groups of very unequal size (Section 3.2's
        # confirmed per-event thread counts vary widely) cannot hit exact
        # 70/15/15, only approximate it.
        assert 0.5 < train_frac < 0.9
        assert 0.03 < val_frac < 0.35
        assert 0.03 < test_frac < 0.35
