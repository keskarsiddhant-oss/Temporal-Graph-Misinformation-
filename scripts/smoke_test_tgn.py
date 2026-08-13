"""
Smoke test for TGN (README Section 5.1/6.1/6.4/7.2), mirroring
smoke_test_tgat.py/smoke_test_bitgat.py's structure (small real slice ->
one epoch -> assert no exceptions, correct shapes, finite loss), PLUS an
explicit real-data TIMING check -- a new concern this project hasn't had
to watch for any prior model: TGN's memory update is a genuine
event-by-event Python loop (not a vectorized tensor op like every other
model's forward pass), so wall-clock cost scales with total edge count,
not just node/graph count. Checked directly against real data before
trusting this will run acceptably at full-dataset scale, not assumed
from the architecture alone.
"""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch_geometric.data import Batch

from src.datasets.pheme_parser import parse_all_events
from src.datasets.twitter_parser import parse_dataset
from src.graphs.builder import build_graph, filter_labeled_records, get_ordered_nodes
from src.graphs.node_features import compute_embedding_lookup, compute_feature_matrix
from src.models.tgn import TGNModel

RAW_ROOT = Path("data/raw")
CACHE_ROOT = Path("data/cache/embeddings")


def small_real_slice() -> list:
    pheme_records = parse_all_events(RAW_ROOT / "pheme" / "all-rnr-annotated-threads")[:5]
    twitter_records = parse_dataset(
        RAW_ROOT / "twitter1516" / "rumor_detection_acl2017" / "twitter15", "twitter15"
    )[:5]
    return pheme_records + twitter_records


def build_real_batch() -> Batch:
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
    total_edges = batch.edge_index.shape[1]
    print(f"Batch: {batch.num_graphs} graphs, x shape {tuple(batch.x.shape)}, "
          f"edge_index shape {tuple(batch.edge_index.shape)}, y shape {tuple(batch.y.shape)}")
    print(f"Total edges (events) to replay: {total_edges}")
    return batch


def run_smoke_test(batch: Batch) -> None:
    model = TGNModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()

    model.train()
    t0 = time.perf_counter()
    optimizer.zero_grad()
    logits = model(batch)
    loss = loss_fn(logits, batch.y)
    loss.backward()
    optimizer.step()
    elapsed = time.perf_counter() - t0

    print(f"logits shape: {tuple(logits.shape)} (expected ({batch.num_graphs}, 2))")
    print(f"loss after one epoch: {loss.item():.6f}")
    print(f"loss finite: {torch.isfinite(loss).item()}")
    print(f"ONE forward+backward pass took {elapsed:.3f}s for {batch.edge_index.shape[1]} edges "
          f"({elapsed / max(batch.edge_index.shape[1], 1) * 1000:.3f} ms/edge)")
    assert logits.shape == (batch.num_graphs, 2)
    assert torch.isfinite(loss)
    print("Smoke test PASSED: no exceptions, correct shapes, finite loss.")


def timing_check_larger_batch() -> None:
    """Real-scale timing check: how long does one forward pass take on a
    batch closer to a real training batch_size=32, using real archive
    data, not just the 10-record slice above -- directly relevant to
    whether the real 9-run batch (max_epochs=100) is going to be
    minutes or hours."""
    print("\n=== Real-scale timing check (batch_size=32 slice) ===")
    records = parse_all_events(RAW_ROOT / "pheme" / "all-rnr-annotated-threads")[:60]
    labeled, _ = filter_labeled_records(records)
    lookup = compute_embedding_lookup(labeled, "pheme", cache_root=CACHE_ROOT)

    data_list = []
    for record in labeled:
        try:
            get_ordered_nodes(record)
            x = compute_feature_matrix(record, lookup)
            data_list.append(build_graph(record, x=x))
        except ValueError:
            continue
    batch = Batch.from_data_list(data_list[:32])
    total_edges = batch.edge_index.shape[1]
    print(f"Batch: {batch.num_graphs} graphs, {total_edges} total edges")

    model = TGNModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = torch.nn.CrossEntropyLoss()
    model.train()

    t0 = time.perf_counter()
    optimizer.zero_grad()
    logits = model(batch)
    loss = loss_fn(logits, batch.y)
    loss.backward()
    optimizer.step()
    elapsed = time.perf_counter() - t0
    print(f"ONE forward+backward pass (batch_size=32, {total_edges} edges): {elapsed:.3f}s")
    print(f"Projected for max_epochs=100 (train pass only, ignores val/eval overhead): "
          f"~{elapsed * 100:.1f}s per seed for a similarly-sized dataset")


if __name__ == "__main__":
    real_batch = build_real_batch()
    run_smoke_test(real_batch)
    timing_check_larger_batch()
