"""
Smoke test for GCN (README Section 7.3): one small REAL data slice ->
one model -> one epoch -> assert no exceptions, correct tensor shapes,
finite (non-NaN) loss. Uses the REAL cached `all-MiniLM-L6-v2` embedding
pipeline, not the fast fake embedder used in the unit tests -- same
structure as scripts/smoke_test_text_baseline.py, swapped to GCNModel.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.data import Batch

from src.datasets.pheme_parser import parse_all_events
from src.datasets.twitter_parser import parse_dataset
from src.graphs.builder import build_graph, filter_labeled_records, get_ordered_nodes
from src.graphs.node_features import compute_embedding_lookup, compute_feature_matrix
from src.models.gcn import GCNModel

RAW_ROOT = Path("data/raw")
CACHE_ROOT = Path("data/cache/embeddings")


def small_real_slice() -> list:
    pheme_records = parse_all_events(RAW_ROOT / "pheme" / "all-rnr-annotated-threads")[:5]
    twitter_records = parse_dataset(
        RAW_ROOT / "twitter1516" / "rumor_detection_acl2017" / "twitter15", "twitter15"
    )[:5]
    return pheme_records + twitter_records


def main() -> None:
    records = small_real_slice()
    labeled, excluded = filter_labeled_records(records)
    print(f"Slice: {len(records)} records, {len(excluded)} excluded (primary_label=None), "
          f"{len(labeled)} usable.")

    lookup_pheme = compute_embedding_lookup(
        [r for r in labeled if r.dataset == "pheme"], "pheme", cache_root=CACHE_ROOT
    )
    lookup_twitter = compute_embedding_lookup(
        [r for r in labeled if r.dataset == "twitter15"], "twitter15", cache_root=CACHE_ROOT
    )

    data_list = []
    flagged = []
    for record in labeled:
        lookup = lookup_pheme if record.dataset == "pheme" else lookup_twitter
        try:
            get_ordered_nodes(record)
            x = compute_feature_matrix(record, lookup)
            data_list.append(build_graph(record, x=x))
        except ValueError as exc:
            flagged.append((record.cascade_id, str(exc)[:80]))
    if flagged:
        print(f"Flagged for referential-integrity gaps ({len(flagged)}): {flagged}")

    batch = Batch.from_data_list(data_list)
    print(f"Batch: {batch.num_graphs} graphs, x shape {tuple(batch.x.shape)}, "
          f"edge_index shape {tuple(batch.edge_index.shape)}, y shape {tuple(batch.y.shape)}")

    model = GCNModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()

    model.train()
    optimizer.zero_grad()
    logits = model(batch)
    loss = loss_fn(logits, batch.y)
    loss.backward()
    optimizer.step()

    print(f"logits shape: {tuple(logits.shape)} (expected ({batch.num_graphs}, 2))")
    print(f"loss after one epoch: {loss.item():.6f}")
    print(f"loss finite: {torch.isfinite(loss).item()}")
    assert logits.shape == (batch.num_graphs, 2)
    assert torch.isfinite(loss)
    print("Smoke test PASSED: no exceptions, correct shapes, finite loss.")


if __name__ == "__main__":
    main()
