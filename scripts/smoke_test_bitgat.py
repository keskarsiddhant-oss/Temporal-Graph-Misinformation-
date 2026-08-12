"""
Smoke test for BiTGAT (README Section 5.1/6.1/6.4/7.2), mirroring
smoke_test_tgat.py's structure (small real slice -> one epoch -> assert
no exceptions, correct shapes, finite loss), PLUS an explicit real-data
check of BiTGAT's own distinguishing mechanism: are `s_td` and `s_bu`
both non-degenerate (not all-zero, not collapsed-constant across the
batch) AND genuinely different from each other on real data -- not just
in the synthetic fixture the unit tests use. This directly guards
against the exact class of bug session 25/26 found for a different
model (a fixture-only test passing for the wrong reason because the
fixture had a property real data doesn't) before trusting the unit
tests alone.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.data import Batch

from src.datasets.pheme_parser import parse_all_events
from src.datasets.twitter_parser import parse_dataset
from src.graphs.builder import build_graph, filter_labeled_records, get_ordered_nodes
from src.graphs.node_features import compute_embedding_lookup, compute_feature_matrix
from src.models.tgat_bidirectional import BiTGATModel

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
    print(f"Batch: {batch.num_graphs} graphs, x shape {tuple(batch.x.shape)}, "
          f"edge_index shape {tuple(batch.edge_index.shape)}, y shape {tuple(batch.y.shape)}")
    return batch


def run_smoke_test(batch: Batch) -> None:
    model = BiTGATModel()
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


def real_branch_representation_check(batch: Batch) -> None:
    """The extension explicitly called for in the validation plan: on
    REAL data (not the synthetic unit-test fixture), confirm s_td and
    s_bu are each non-degenerate and genuinely differ from each other --
    checked directly, not inferred from the unit tests passing alone."""
    print("\n=== Real-data branch-representation check (s_td vs s_bu) ===")
    model = BiTGATModel()
    model.eval()
    with torch.no_grad():
        s_td, s_bu = model.branch_representations(batch)

    print(f"s_td shape: {tuple(s_td.shape)}, s_bu shape: {tuple(s_bu.shape)}")
    assert torch.all(torch.isfinite(s_td)) and torch.all(torch.isfinite(s_bu))

    td_var = s_td.var(dim=0).mean().item()
    bu_var = s_bu.var(dim=0).mean().item()
    print(f"s_td per-dim variance across the batch (mean): {td_var:.6f}")
    print(f"s_bu per-dim variance across the batch (mean): {bu_var:.6f}")
    if td_var < 1e-8:
        print("  WARNING: s_td looks collapsed/near-constant across real graphs.")
    else:
        print("  OK: s_td varies meaningfully across real graphs.")
    if bu_var < 1e-8:
        print("  WARNING: s_bu looks collapsed/near-constant across real graphs.")
    else:
        print("  OK: s_bu varies meaningfully across real graphs.")

    diff = (s_td - s_bu).norm(dim=1)
    print(f"per-graph ||s_td - s_bu||: min={diff.min().item():.4f}, "
          f"max={diff.max().item():.4f}, mean={diff.mean().item():.4f}")
    assert torch.all(diff > 1e-6), "s_td and s_bu must not be identical on real data"
    print("  OK: s_td and s_bu are genuinely different on every real graph in this batch.")


if __name__ == "__main__":
    real_batch = build_real_batch()
    run_smoke_test(real_batch)
    real_branch_representation_check(real_batch)
