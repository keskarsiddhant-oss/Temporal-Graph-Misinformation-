"""
src/training/splits.py (README Section 6.5/7.2).

Implements the two stratified splitting strategies already committed to
in Section 6.5:

- **Twitter15/16**: a standard per-claim stratified split -- each claim
  is already an independent tree, so a plain stratified split by
  `primary_label` is directly applicable.
- **PHEME**: a stratified GROUP split -- whole events (9 confirmed,
  Section 3.2) are assigned to train/val/test so each split's aggregate
  label proportion approximates the full dataset's, without ever
  splitting one event's threads across splits (the leakage-avoidance
  constraint Section 6.5 already committed to: the same breaking-news
  event must not appear in more than one split).

**Structural requirement, not just documented intention (explicit
instruction, session 25):** a `DatasetSplit` produced by either function
here is a fixed, immutable partition -- computed ONCE per dataset and
reused across all 5 models and all 3 seeds for that dataset (Section
6.6's 3 seeds vary model weight-init/training stochasticity, never the
data split; re-splitting per seed would silently conflate split-variance
with model-variance in the "mean ± std across seeds" reporting
convention). This module has no notion of a "current seed" being looped
over -- callers (eventually `experiments/runner.py`) must call these
functions exactly once per dataset and pass the resulting `DatasetSplit`
into every seed's training run. `src/training/trainer.py` enforces this
structurally from the other side: it only ever accepts already-split
train/val record lists as arguments -- it has no access to a full,
unsplit dataset or a splitting seed at all, so it cannot recompute or
vary the split even by accident.

**PHEME diversity limitation, flagged here and in the README (Section
6.5) rather than only in the eventual dissertation limitations section:**
with only 9 events, PHEME's val/test pools are constrained to roughly
2-3 events' worth of topical/structural diversity, despite containing
thousands of individual graphs. This is an inherent consequence of the
leakage-avoidance constraint already committed to, not a bug in the
group-split algorithm below -- `stratified_group_split`'s proportion-
matching is correspondingly coarser than `stratified_claim_split`'s
(which can match proportions almost exactly, since it has thousands of
independent claims to allocate rather than 9 indivisible groups).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from src.datasets.schema import CascadeRecord


@dataclass
class DatasetSplit:
    """An immutable train/val/test partition of a dataset's records.
    Callers must compute this once per dataset and reuse it across every
    seed and model for that dataset (see module docstring)."""

    train: list[CascadeRecord]
    val: list[CascadeRecord]
    test: list[CascadeRecord]


def _validate_labeled(records: list[CascadeRecord], group_required: bool = False) -> None:
    if not records:
        raise ValueError("Cannot split an empty record list.")
    if any(r.primary_label is None for r in records):
        raise ValueError(
            "All records must have primary_label set -- call "
            "src.graphs.builder.filter_labeled_records() first. Splitting "
            "a record with primary_label=None would silently put an "
            "excluded (unverified/unclear) record into a supposedly "
            "labeled split."
        )
    if group_required and any(r.event is None for r in records):
        raise ValueError(
            "stratified_group_split requires every record's `event` field "
            "to be set (PHEME only, populated by pheme_parser.py's "
            "parse_event()). A None event means this record's group "
            "membership is unknown -- it cannot be safely assigned "
            "without risking the exact leakage this split exists to avoid."
        )


def stratified_claim_split(
    records: list[CascadeRecord],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> DatasetSplit:
    """Standard per-claim stratified split (Twitter15/16, Section 6.5).
    Each record is its own independent unit -- no grouping constraint."""
    _validate_labeled(records)
    from sklearn.model_selection import train_test_split

    labels = [r.primary_label for r in records]
    train_records, temp_records = train_test_split(
        records, test_size=val_frac + test_frac, stratify=labels, random_state=seed
    )
    temp_labels = [r.primary_label for r in temp_records]
    test_within_temp = test_frac / (val_frac + test_frac)
    val_records, test_records = train_test_split(
        temp_records, test_size=test_within_temp, stratify=temp_labels, random_state=seed
    )
    return DatasetSplit(train=train_records, val=val_records, test=test_records)


def stratified_group_split(
    records: list[CascadeRecord],
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> DatasetSplit:
    """Stratified GROUP split by `record.event` (PHEME, Section 6.5).

    Algorithm (a standard largest-deficit-first bin-balancing greedy,
    documented as such, not exhaustive-optimal, which is unnecessary
    given only 9 groups): events are considered largest-first (harder to
    place well later, since a large event can single-handedly skew a
    split's size). Each event goes to whichever split currently has the
    largest **remaining size deficit** (`target_size_frac - current_size_frac`),
    adjusted by a smaller secondary penalty for how much adding this
    event would push that split's label proportion away from the full
    dataset's. Deficit-based assignment (not "deviation after adding")
    is deliberate: an earlier version of this function scored splits by
    their deviation *after* tentatively adding the event, which biased
    the very first (largest) event towards whichever split has the
    *smallest* target fraction (val/test at 0.15) -- exactly backwards,
    since train (target 0.7) needs the largest events the most. Caught
    directly by `tests/unit/test_splits.py` producing a completely empty
    train split on real PHEME data, not a hypothetical concern. `seed`
    shuffles event processing order before the largest-first sort
    (affects tie-breaking only) so the result is deterministic per seed.
    """
    _validate_labeled(records, group_required=True)

    events = sorted({r.event for r in records})
    records_by_event: dict[str, list[CascadeRecord]] = {e: [] for e in events}
    for r in records:
        records_by_event[r.event].append(r)

    event_stats = {
        e: (sum(1 for r in recs if r.primary_label == 1), len(recs))
        for e, recs in records_by_event.items()
    }

    total = len(records)
    target_label_frac = sum(r.primary_label for r in records) / total
    target_size_frac = {"train": 1.0 - val_frac - test_frac, "val": val_frac, "test": test_frac}

    rng = random.Random(seed)
    ordered_events = list(events)
    rng.shuffle(ordered_events)
    ordered_events.sort(key=lambda e: -event_stats[e][1])  # largest events placed first

    running = {"train": [0, 0], "val": [0, 0], "test": [0, 0]}  # [misinfo_count, total_count]
    assigned_events: dict[str, list[str]] = {"train": [], "val": [], "test": []}

    label_balance_weight = 0.3  # secondary factor -- size balance dominates, deliberately

    for e in ordered_events:
        misinfo_e, total_e = event_stats[e]
        best_split, best_score = None, None
        for split_name in ("train", "val", "test"):
            cur_misinfo, cur_total = running[split_name]
            current_size_frac = cur_total / total
            deficit = target_size_frac[split_name] - current_size_frac  # larger = needs more

            new_total = cur_total + total_e
            new_misinfo = cur_misinfo + misinfo_e
            label_dev_after = abs((new_misinfo / new_total) - target_label_frac)

            score = deficit - label_balance_weight * label_dev_after  # maximise
            if best_score is None or score > best_score:
                best_score, best_split = score, split_name
        assigned_events[best_split].append(e)
        running[best_split][0] += misinfo_e
        running[best_split][1] += total_e

    result = {"train": [], "val": [], "test": []}
    for split_name, events_in_split in assigned_events.items():
        for e in events_in_split:
            result[split_name].extend(records_by_event[e])

    return DatasetSplit(train=result["train"], val=result["val"], test=result["test"])
