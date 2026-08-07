"""
One-off validation script (not a permanent module) for the current
review gate: runs src/graphs/builder.py + node_features.py over the
FULL real parsed output of all three active datasets (PHEME, Twitter15,
Twitter16) and reports exactly what was asked for -- records dropped for
missing primary_label, any shape/dimension inconsistencies, and timing
for the full embedding-caching pass per dataset. Not part of the test
suite; run manually, output captured for the review.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch

from src.datasets.pheme_parser import parse_all_events
from src.datasets.twitter_parser import parse_dataset
from src.graphs.builder import build_graph, filter_labeled_records, get_ordered_nodes
from src.graphs.node_features import compute_embedding_lookup, compute_feature_matrix

RAW_ROOT = Path("data/raw")
CACHE_ROOT = Path("data/cache/embeddings")


def validate(dataset_name: str, records) -> None:
    print(f"\n=== {dataset_name} ===")
    print(f"Total parsed records: {len(records)}")

    labeled, excluded = filter_labeled_records(records)
    print(f"Dropped for primary_label=None: {len(excluded)}")
    print(f"Retained (labeled) records: {len(labeled)}")

    t0 = time.perf_counter()
    lookup = compute_embedding_lookup(labeled, dataset_name, cache_root=CACHE_ROOT)
    embed_elapsed = time.perf_counter() - t0
    print(f"Embedding pass (compute-or-load-from-cache) time: {embed_elapsed:.2f}s")
    print(f"Distinct text-bearing node embeddings in lookup: {len(lookup)}")

    shape_issues = []
    referential_issues = []
    dim = None
    built = 0
    t0 = time.perf_counter()
    for i, record in enumerate(labeled):
        if i % 1000 == 0:
            print(f"  ...building graph {i}/{len(labeled)}", flush=True)
        record_t0 = time.perf_counter()
        try:
            ordered = get_ordered_nodes(record)
        except ValueError as exc:
            # Confirmed real PHEME data-quality gap (see builder.py
            # docstring): a duplicate node_id (root ID repeated deeper in
            # the tree). Bucketed with the other referential-integrity
            # issue rather than a plain shape bug -- both are upstream
            # data gaps, flagged for manual review.
            referential_issues.append(f"{record.cascade_id}: {exc}")
            continue
        try:
            x = compute_feature_matrix(record, lookup)
        except ValueError as exc:
            # Confirmed real data-quality gaps (see node_features.py
            # docstring): a node's parent_id not among the record's own
            # nodes (PHEME), or a node forming a disconnected sub-tree
            # unreachable from the true root (Twitter15/16). Bucketed
            # separately from primary_label=None drops and from genuine
            # shape bugs -- these are upstream data issues, flagged for
            # manual review, not silently dropped or crashed on.
            referential_issues.append(f"{record.cascade_id}: {exc}")
            continue
        except KeyError as exc:
            shape_issues.append(f"{record.cascade_id}: {exc}")
            continue
        if x.shape[0] != len(ordered):
            shape_issues.append(
                f"{record.cascade_id}: x has {x.shape[0]} rows, expected {len(ordered)}"
            )
            continue
        if dim is None:
            dim = x.shape[1]
        elif x.shape[1] != dim:
            shape_issues.append(
                f"{record.cascade_id}: x has {x.shape[1]} feature dims, expected {dim}"
            )
            continue
        try:
            build_graph(record, x=x)
            built += 1
        except ValueError as exc:
            shape_issues.append(f"{record.cascade_id}: build_graph raised: {exc}")
        record_elapsed = time.perf_counter() - record_t0
        if record_elapsed > 0.5:
            print(
                f"  SLOW record {i} ({record.cascade_id}, "
                f"{len(record.nodes)} nodes): {record_elapsed:.2f}s",
                flush=True,
            )
    build_elapsed = time.perf_counter() - t0

    print(f"Graphs successfully built: {built}/{len(labeled)}")
    print(f"Feature dimension observed: {dim}")
    print(f"Graph-build pass time (using cached embeddings): {build_elapsed:.2f}s")
    print(
        f"Referential-integrity issues (dangling parent_id, upstream data "
        f"gap -- see node_features.py docstring): {len(referential_issues)}"
    )
    for issue in referential_issues[:5]:
        print(f"  - {issue}")
    if len(referential_issues) > 5:
        print(f"  ... and {len(referential_issues) - 5} more")
    if shape_issues:
        print(f"Other shape/dimension issues ({len(shape_issues)}):")
        for issue in shape_issues[:20]:
            print(f"  - {issue}")
    else:
        print("Other shape/dimension issues: none")


def main() -> None:
    pheme_records = parse_all_events(RAW_ROOT / "pheme" / "all-rnr-annotated-threads")
    validate("pheme", pheme_records)

    twitter15_records = parse_dataset(RAW_ROOT / "twitter1516" / "rumor_detection_acl2017" / "twitter15", "twitter15")
    validate("twitter15", twitter15_records)

    twitter16_records = parse_dataset(RAW_ROOT / "twitter1516" / "rumor_detection_acl2017" / "twitter16", "twitter16")
    validate("twitter16", twitter16_records)


if __name__ == "__main__":
    main()
