"""
src/graphs/builder.py (README Section 7.2/7.1).

Converts one `CascadeRecord` (the common intermediate format,
`src/datasets/schema.py`, already produced by the PHEME and Twitter15/16
parsers) into a PyTorch Geometric `Data` object. Owns: node ordering,
`edge_index`, `edge_attr`, `y`. Does NOT own node features (`x`) -- that's
`src/graphs/node_features.py`'s job; the two modules share the same
`get_ordered_nodes()` function specifically so a feature matrix built by
one lines up row-for-row with the graph structure built by the other,
which is the actual failure mode this split has to avoid.

The Stage 1 prototype notebook computed a temporal edge feature
(`delta_t`) and then never fed it into the model (`GCNConv` only reads
`edge_index`). This module's specific job is to make sure that mistake
cannot happen silently here: `edge_attr` is populated from each node's
`relative_time` (already computed by `timestamp_utils.py` inside the
dataset parsers) and is a first-class field on the returned `Data`
object -- whether a model actually *uses* `edge_attr` is a model-level
concern (out of scope for this module), but it is genuinely present and
non-trivial in the object this module produces, not just carried along
unused.
"""

from __future__ import annotations

import torch
from torch_geometric.data import Data

from src.datasets.schema import CascadeNode, CascadeRecord


def get_ordered_nodes(record: CascadeRecord) -> list[CascadeNode]:
    """
    The single, deterministic node order used by both this module and
    `node_features.py` -- required so a feature matrix and a graph built
    from the same record always line up row-for-row, regardless of
    `record.nodes`' own order (its docstring only guarantees "root
    first", which is not sufficient on its own for a stable, reproducible
    tensor index across repeated runs).

    Order: the root node (parent_id is None) first, then every other
    node sorted by `node_id` (lexicographic, stable) -- deterministic
    given only the record's contents, independent of dict/list iteration
    order or any upstream parser's internal construction order.

    Raises ValueError if `record.nodes` contains a duplicate `node_id`.
    Confirmed via the full-dataset validation run to be a genuine PHEME
    archive gap (not hypothetical): ~772 real PHEME threads (2026-08-05
    validation) have their root tweet's ID appear a second time deeper in
    the reply tree with a different `parent_id` -- almost certainly a
    self-reply/quote-of-root recorded by Twitter's own API. Left
    unguarded, this silently corrupts `build_graph()`'s `index_of` dict
    (a duplicate node_id collides to a single index, so edges into
    whichever copy loses the collision point at the wrong row) AND makes
    `node_features.py`'s depth/out-degree BFS traverse a genuine cycle
    back to the root, hanging indefinitely rather than raising. Both
    modules call this function specifically so this single check
    protects both -- this needs manual review/exclusion upstream of
    model training, not a silent corruption or a hang.
    """
    seen_ids = [n.node_id for n in record.nodes]
    if len(seen_ids) != len(set(seen_ids)):
        counts: dict[str, int] = {}
        for node_id in seen_ids:
            counts[node_id] = counts.get(node_id, 0) + 1
        duplicates = {k: v for k, v in counts.items() if v > 1}
        raise ValueError(
            f"CascadeRecord {record.dataset}:{record.cascade_id} has "
            f"duplicate node_id(s): {duplicates}. A well-formed cascade "
            "(README Section 2.2) has each node_id exactly once -- this "
            "needs manual review, not a silent index collision or a "
            "hang in the downstream BFS (node_features.py)."
        )

    roots = [n for n in record.nodes if n.parent_id is None]
    if len(roots) != 1:
        raise ValueError(
            f"CascadeRecord {record.dataset}:{record.cascade_id} has "
            f"{len(roots)} root nodes (parent_id=None); expected exactly "
            "1. A well-formed cascade (README Section 2.2) has a single "
            "root -- this needs manual review, not a silent pick of one."
        )
    others = sorted(
        (n for n in record.nodes if n.parent_id is not None),
        key=lambda n: n.node_id,
    )
    return [roots[0]] + others


def filter_labeled_records(
    records: list[CascadeRecord],
) -> tuple[list[CascadeRecord], list[CascadeRecord]]:
    """
    Splits `records` into (labeled, excluded) by `primary_label is not
    None` -- the two-layer label mapping's excluded `unverified`/
    `unclear` cases (README Section 3.8) must be filtered out *before*
    graph construction, not passed through as a graph with a missing
    label. `build_graph()` itself refuses (raises) a `None`-labeled
    record rather than silently accepting one, specifically so this
    filtering step cannot be skipped by accident -- callers are meant to
    call this function first and inspect `excluded`, not discover the
    problem via a crash deep in a training loop later.
    """
    labeled = [r for r in records if r.primary_label is not None]
    excluded = [r for r in records if r.primary_label is None]
    return labeled, excluded


def build_graph(record: CascadeRecord, x: torch.Tensor | None = None) -> Data:
    """
    Builds a PyG `Data` object for one cascade.

    record: must have `primary_label is not None` -- call
        `filter_labeled_records()` first; this function raises rather
        than silently building a label-less graph.
    x: optional pre-computed node feature matrix, shape
        `[len(get_ordered_nodes(record)), feature_dim]`, in the same row
        order `get_ordered_nodes()` returns. If omitted, the returned
        `Data` has no `x` (useful for testing `edge_index`/`edge_attr`/`y`
        in isolation from `node_features.py`); a real training pipeline
        must supply it before the graph is used by any model.

    Returns a `Data` with:
      - `edge_index`: `[2, num_edges]`, one directed edge per non-root
        node, from that node's parent to itself (a single-rooted tree,
        README Section 2.2 -- never more than one incoming edge per
        node, since every non-root node has exactly one `parent_id`).
      - `edge_attr`: `[num_edges, 1]`, the *child* node's `relative_time`
        for each edge -- i.e. how long after the cascade root this
        specific reply/retweet event occurred. This is the field the
        Stage 1 notebook computed and never used; it is a genuine,
        populated field here, not a placeholder.
      - `y`: `[1]`, the record's `primary_label` (0 or 1).
      - `num_nodes`: set explicitly, so an all-zero-edge single-node
        cascade (a claim with no reactions at all) still reports the
        correct node count rather than 0.
    """
    if record.primary_label is None:
        raise ValueError(
            f"build_graph() called on CascadeRecord "
            f"{record.dataset}:{record.cascade_id} with "
            "primary_label=None. Records excluded from the primary "
            "metric (unverified/unclear, README Section 3.8) must be "
            "filtered out via filter_labeled_records() before graph "
            "construction -- this is a deliberate refusal, not a bug."
        )

    ordered = get_ordered_nodes(record)
    index_of = {node.node_id: i for i, node in enumerate(ordered)}

    src: list[int] = []
    dst: list[int] = []
    edge_times: list[float] = []

    for i, node in enumerate(ordered):
        if node.parent_id is None:
            continue  # the root has no incoming edge
        if node.parent_id not in index_of:
            raise ValueError(
                f"CascadeRecord {record.dataset}:{record.cascade_id}: "
                f"node {node.node_id!r} has parent_id {node.parent_id!r}, "
                "which is not present among this record's own nodes. "
                "Every parser is expected to guarantee referential "
                "integrity within a record -- this needs manual review, "
                "not a silently dropped edge."
            )
        src.append(index_of[node.parent_id])
        dst.append(i)
        edge_times.append(node.relative_time)

    if src:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(edge_times, dtype=torch.float).unsqueeze(1)
    else:
        # A claim with a root and no reactions at all -- a real,
        # confirmed possibility (e.g. Twitter15/16 claims can have very
        # few or, in principle, zero reactions), not an error case.
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 1), dtype=torch.float)

    y = torch.tensor([record.primary_label], dtype=torch.long)

    data = Data(edge_index=edge_index, edge_attr=edge_attr, y=y)
    data.num_nodes = len(ordered)

    if x is not None:
        if x.shape[0] != len(ordered):
            raise ValueError(
                f"CascadeRecord {record.dataset}:{record.cascade_id}: "
                f"provided x has {x.shape[0]} rows but get_ordered_nodes() "
                f"returns {len(ordered)} nodes -- x must be built against "
                "the same ordering (see node_features.py), or edges and "
                "features will silently refer to different nodes."
            )
        data.x = x

    return data
