"""
Shared abstract-schema types for the common intermediate record format
(README Section 2.1, Section 7.2). Every dataset parser produces
`CascadeRecord` objects in this shape; `src/graphs/builder.py` (not yet
built) is the only thing that turns them into PyG tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class CascadeNode:
    """
    One node in a rumour cascade (README Section 2.2's core narrative
    unit): the root claim/post, or one reply/retweet beneath it.

    node_id: an identifier unique within this cascade (kept as a string
        across all datasets, even where the source uses integers, so
        downstream code never has to special-case ID types per dataset).
        Not necessarily the dataset's own native post ID by itself --
        e.g. Twitter15/16's parser uses a composite "uid:tid" key
        because a bare tweet ID (`tid`) is not unique within a retweet
        cascade there (discovered via real-data validation, see
        `twitter_parser.py`'s module docstring). Each parser documents
        and owns its own node_id construction.
    parent_id: the node this one replies to/was retweeted from; None only
        for the root node of a cascade.
    relative_time: time elapsed since the cascade root, in seconds
        (README Section 2.1, Q3 -- the resolved relative-to-root
        baseline). Always 0.0 for the root node.
    text: the node's own text content, or None if this dataset/node
        genuinely has none natively (README Section 2.1, Q2) -- e.g.
        a Twitter15/16 reply/retweet node (and, when MuMiN was in active
        scope, every MuMiN node -- see the note on `official_masks`
        below; MuMiN is commented out as of 2026-07-08, README Stage
        Log). A None here is a deliberate signal, consumed downstream by
        `src/graphs/node_features.py` to assign structural/positional
        features instead of a text embedding -- it must never be
        silently treated as "text happens to be empty".
    """

    node_id: str
    parent_id: str | None
    relative_time: float
    text: str | None


@dataclass
class CascadeRecord:
    """
    One full rumour cascade (README Section 2.2): a root node plus its
    complete reply/retweet tree, together with its native and
    primary-binary labels.

    dataset: one of "pheme", "twitter15", "twitter16" (active core scope,
        2026-07-08). "mumin" and "upfd" were removed from active scope
        this session (README Stage Log) -- their parsers are commented
        out (MuMiN) or were never built (UPFD); this field itself is
        left generic rather than restricted, so re-adding either dataset
        later does not require a schema change.
    cascade_id: the dataset's own ID for this cascade (source tweet ID
        for PHEME/Twitter15/16; previously the claim ID for MuMiN, see
        above).
    nodes: the root node (parent_id=None) followed by every descendant,
        in no particular guaranteed order beyond "root first" -- callers
        needing a specific traversal order must sort/walk this list
        themselves using each node's parent_id.
    native_label: this dataset's own native label string for the
        cascade (e.g. "false", "non-rumor"), or None if no label could
        be derived at all for this cascade (a data-quality exclusion --
        see `label_mapping.py`'s documented distinction between this and
        a legitimately excluded "unverified" label).
    primary_label: the Section 3.8 primary binary label (1 =
        misinformation, 0 = not misinformation), or None if this cascade
        is excluded from the primary metric (either because
        native_label itself is None, or because native_label maps to
        an excluded class such as "unverified"). UPFD records leave this
        None always, since UPFD is not part of the primary cross-dataset
        metric (README Section 3.8) and uses its own binary label
        directly instead.
    official_masks: was MuMiN-only (README Section 3.1) -- the official
        {"train_mask", "val_mask", "test_mask"} booleans for a claim,
        which MUST be used for splitting instead of a random split.
        Currently unused by any active dataset (MuMiN is commented out
        as of 2026-07-08, README Stage Log; none of PHEME/Twitter15/16
        have an official split) -- left in place, not removed, since
        it's a generic optional field with no cost to keep.
    event: added session 25 (2026-08-06), a small additive amendment to
        this already-reviewed schema -- PHEME's stratified GROUP split
        (README Section 6.5/6.6, `src/training/splits.py`) needs to know
        which of PHEME's 9 confirmed events (Section 3.2) a thread
        belongs to, so whole events (not individual threads) can be
        assigned to train/val/test without violating the leakage-
        avoidance constraint. This information was always available to
        `pheme_parser.py`'s own directory traversal but was never
        carried into the record itself -- discovered as a genuine gap
        only when the splitting module needed it, not designed for
        upfront. `None` for every other dataset (Twitter15/16 have no
        event notion; MuMiN/UPFD are inactive) -- purely additive, does
        not change behaviour for any existing consumer of this schema.
    """

    dataset: str
    cascade_id: str
    nodes: list[CascadeNode] = field(default_factory=list)
    native_label: str | None = None
    primary_label: int | None = None
    official_masks: dict[str, bool] | None = None
    event: str | None = None
