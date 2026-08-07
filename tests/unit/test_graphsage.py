"""
Unit tests for src/models/graphsage.py (README Section 5.1/6.4/7.2).

Same structure and same discipline as test_gcn.py -- reuses real
PHEME/Twitter15 fixtures, and includes a dedicated edge-structure-
sensitivity test for the same reason: a shape/finiteness-only test would
pass even if `SAGEConv` were never actually reading `edge_index`.
"""

import copy
from pathlib import Path

import torch
from torch_geometric.data import Batch

from src.datasets.pheme_parser import parse_thread
from src.datasets.twitter_parser import parse_claim
from src.graphs.builder import build_graph, get_ordered_nodes
from src.graphs.node_features import EMBEDDING_DIM, compute_feature_matrix
from src.models.graphsage import GraphSAGEModel

PHEME_FIXTURES_ROOT = (
    Path(__file__).parent.parent / "fixtures" / "pheme" / "all-rnr-annotated-threads"
)
TWITTER_FIXTURES_ROOT = Path(__file__).parent.parent / "fixtures" / "twitter1516"


def _pheme_record_false():
    thread_dir = (
        PHEME_FIXTURES_ROOT / "ebola-essien-all-rnr-threads" / "rumours"
        / "521358118597689344"
    )
    return parse_thread(thread_dir, is_rumour_dir=True)


def _pheme_record_true():
    thread_dir = (
        PHEME_FIXTURES_ROOT / "germanwings-crash-all-rnr-threads" / "rumours"
        / "580347961256837120"
    )
    return parse_thread(thread_dir, is_rumour_dir=True)


def _twitter_record_false():
    claim_id = "524317344730869760"
    tree_path = TWITTER_FIXTURES_ROOT / "twitter15" / "tree" / f"{claim_id}.txt"
    return parse_claim(claim_id, tree_path, "false", "root text A", "twitter15")


def _twitter_record_true():
    claim_id = "407159686786732032"
    tree_path = TWITTER_FIXTURES_ROOT / "twitter15" / "tree" / f"{claim_id}.txt"
    return parse_claim(claim_id, tree_path, "true", "root text B", "twitter15")


def _fake_lookup(record) -> dict:
    ordered = get_ordered_nodes(record)
    return {
        node.node_id: torch.full((EMBEDDING_DIM,), 0.1 + 0.01 * i)
        for i, node in enumerate(ordered)
        if node.text is not None
    }


def _build_data(record) -> "torch_geometric.data.Data":
    lookup = _fake_lookup(record)
    x = compute_feature_matrix(record, lookup)
    return build_graph(record, x=x)


def _real_batch() -> Batch:
    records = [
        _pheme_record_false(),
        _pheme_record_true(),
        _twitter_record_false(),
        _twitter_record_true(),
    ]
    return Batch.from_data_list([_build_data(r) for r in records])


class TestGraphSAGEModel:
    def test_capability_flags(self):
        model = GraphSAGEModel()
        assert model.is_temporal is False
        assert model.supports_heterogeneous is False

    def test_output_shape_and_finite(self):
        model = GraphSAGEModel()
        batch = _real_batch()
        logits = model(batch)
        assert logits.shape == (4, 2)
        assert torch.all(torch.isfinite(logits))

    def test_single_graph_batch(self):
        model = GraphSAGEModel()
        data = _build_data(_pheme_record_false())
        batch = Batch.from_data_list([data])
        logits = model(batch)
        assert logits.shape == (1, 2)

    def test_zero_edge_single_node_graph(self):
        """A claim with a root and no reactions at all. Unlike GCNConv,
        SAGEConv does not add self-loops by default -- with zero edges,
        a node's aggregated neighbourhood is empty, and its output comes
        from SAGEConv's own root/self transformation path alone. Must
        still produce a finite output, not crash or produce NaN from an
        empty aggregation."""
        record = _pheme_record_false()
        record.nodes = [n for n in record.nodes if n.parent_id is None]
        data = _build_data(record)
        assert data.edge_index.shape == (2, 0)
        model = GraphSAGEModel()
        logits = model(Batch.from_data_list([data]))
        assert logits.shape == (1, 2)
        assert torch.all(torch.isfinite(logits))


class TestGraphSAGEEdgeStructureSensitivity:
    def _star_and_chain_graphs(self):
        original = _pheme_record_false()
        assert len(original.nodes) == 5

        lookup = _fake_lookup(original)
        x = compute_feature_matrix(original, lookup)
        star_data = build_graph(original, x=x)

        chained = copy.deepcopy(original)
        ordered = get_ordered_nodes(chained)
        for i in range(1, len(ordered)):
            ordered[i].parent_id = ordered[i - 1].node_id
        chain_data = build_graph(chained, x=x)

        assert torch.equal(star_data.x, chain_data.x)
        assert not torch.equal(star_data.edge_index, chain_data.edge_index)

        return star_data, chain_data

    def test_different_structure_yields_different_output(self):
        model = GraphSAGEModel()
        model.eval()
        star_data, chain_data = self._star_and_chain_graphs()

        star_logits = model(Batch.from_data_list([star_data]))
        chain_logits = model(Batch.from_data_list([chain_data]))

        assert not torch.allclose(star_logits, chain_logits)


class TestGraphSAGEGradientFlow:
    def test_loss_decreases_on_tiny_batch(self):
        """Gradient-flow sanity check ONLY, not a real training run --
        same pattern/rationale as test_gcn.py and test_text_baseline.py."""
        torch.manual_seed(0)
        model = GraphSAGEModel()
        model.eval()
        batch = _real_batch()
        # lr=0.1 was originally reported to stall this model at exactly
        # ln(2), diagnosed (incorrectly) as a dying-ReLU failure mode.
        # CORRECTED (session 25, src/training/lr_finder.py's testing):
        # the real cause was this file's own _fake_lookup giving every
        # record's root node an identical embedding regardless of label
        # (index i=0 for every record's root) -- the model had nothing
        # to learn from at ANY learning rate, not specifically at 0.1.
        # With that fixed (see tests/unit/test_lr_finder.py), GraphSAGE
        # converges fine at 0.1 too. lr=0.01 is left as-is here since it
        # still works and changing it isn't necessary -- not because 0.1
        # is confirmed to fail for this model.
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        loss_fn = torch.nn.CrossEntropyLoss()

        losses = []
        for _ in range(100):
            optimizer.zero_grad()
            logits = model(batch)
            loss = loss_fn(logits, batch.y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert all(torch.isfinite(torch.tensor(losses)))
        assert losses[-1] < losses[0] * 0.5
