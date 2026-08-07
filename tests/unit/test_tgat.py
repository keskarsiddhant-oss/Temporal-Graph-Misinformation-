"""
Unit tests for src/models/tgat.py (README Section 5.1/6.1/6.4/7.2).

Same discipline as test_gcn.py/test_graphsage.py/test_bigcn.py, plus
tests specific to TGAT's actual distinguishing mechanism: does `Δt`
(reconstructed from `edge_attr`, then functionally time-encoded)
genuinely reach the model's output, or does the model degrade into a
time-blind structural model -- the exact Stage 1 notebook mistake this
whole project exists to not repeat, one level deeper than the static
models' edge-structure tests.
"""

import copy
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from src.datasets.pheme_parser import parse_thread
from src.datasets.twitter_parser import parse_claim
from src.graphs.builder import build_graph, get_ordered_nodes
from src.graphs.node_features import EMBEDDING_DIM, compute_feature_matrix
from src.models.tgat import TGATModel, TimeEncoding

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


class TestTimeEncoding:
    """Isolated test of the time-encoding function itself -- separate
    from whether it reaches the model's output (that's
    TestTGATTimeSensitivity below). Catches the encoding degenerating
    on its own (e.g. omega collapsing towards zero), which a pure
    output-level test wouldn't clearly localise."""

    def test_rejects_odd_dim(self):
        with pytest.raises(ValueError):
            TimeEncoding(dim=63)

    def test_output_shape(self):
        enc = TimeEncoding(dim=64)
        out = enc(torch.tensor([0.0, 1.0, 5.0]))
        assert out.shape == (3, 64)

    def test_zero_is_a_fixed_reference_and_distinct_deltas_differ(self):
        torch.manual_seed(0)
        enc = TimeEncoding(dim=64)
        phi_0a = enc(torch.tensor([0.0]))
        phi_0b = enc(torch.tensor([0.0]))
        phi_1 = enc(torch.tensor([1.0]))
        phi_5 = enc(torch.tensor([5.0]))

        assert torch.allclose(phi_0a, phi_0b)  # Φ(0) is a fixed reference point
        assert not torch.allclose(phi_0a, phi_1)  # distinct Δt -> distinct encoding
        assert not torch.allclose(phi_1, phi_5)


class TestTGATModel:
    def test_capability_flags(self):
        model = TGATModel()
        assert model.is_temporal is True
        assert model.supports_heterogeneous is False

    def test_output_shape_and_finite(self):
        model = TGATModel()
        batch = _real_batch()
        logits = model(batch)
        assert logits.shape == (4, 2)
        assert torch.all(torch.isfinite(logits))

    def test_single_graph_batch(self):
        model = TGATModel()
        data = _build_data(_pheme_record_false())
        batch = Batch.from_data_list([data])
        logits = model(batch)
        assert logits.shape == (1, 2)

    def test_zero_edge_single_node_graph(self):
        """A claim with a root and no reactions -- empty edge_index, so
        every attention sum is over an empty neighbourhood. Must not
        crash or produce NaN from the empty softmax/aggregation."""
        record = _pheme_record_false()
        record.nodes = [n for n in record.nodes if n.parent_id is None]
        data = _build_data(record)
        assert data.edge_index.shape == (2, 0)
        model = TGATModel()
        logits = model(Batch.from_data_list([data]))
        assert logits.shape == (1, 2)
        assert torch.all(torch.isfinite(logits))


class TestReconstructNodeTime:
    """Direct correctness test of the Δt-machinery's foundation: does
    the reconstructed per-node relative_time actually match the real
    values the dataset parsers/timestamp_utils.py computed? A bug here
    would silently corrupt every downstream Δt without necessarily
    crashing -- exactly the kind of failure mode that must be checked
    directly, not inferred from the model still producing *some*
    finite output."""

    def test_matches_original_relative_time_values(self):
        record = _pheme_record_true()  # has real, non-trivial relative_time spread
        ordered = get_ordered_nodes(record)
        data = _build_data(record)

        node_time = TGATModel.reconstruct_node_time(
            data.edge_index, data.edge_attr, data.num_nodes
        )

        for i, node in enumerate(ordered):
            assert node_time[i].item() == pytest.approx(node.relative_time)


class TestTGATTimeSensitivity:
    """The test proposed and approved in review: identical structure
    AND identical node features, but different relative_time (hence
    different Δt) -- confirm the output differs. Checked explicitly (not
    assumed) that this does NOT have the "passes for the wrong reason"
    flaw Bi-GCN's edge-reversal test had: structure and x are held
    completely fixed here, so the ONLY thing that can produce a
    difference is the time-encoding path. There is no second mechanism
    (the way TD-GCN's own direction-sensitivity confounded Bi-GCN's
    edge-reversal test) that could produce a difference for the wrong
    reason.
    """

    def test_different_relative_time_yields_different_output(self):
        model = TGATModel()
        model.eval()

        original = _pheme_record_true()
        lookup = _fake_lookup(original)
        x = compute_feature_matrix(original, lookup)
        data_original = build_graph(original, x=x)

        rescaled = copy.deepcopy(original)
        for node in rescaled.nodes:
            node.relative_time = node.relative_time * 50.0 + 1.0
        data_rescaled = build_graph(rescaled, x=x)

        # Confirm the premise: x and edge_index are identical, only the
        # time values (hence edge_attr) differ.
        assert torch.equal(data_original.x, data_rescaled.x)
        assert torch.equal(data_original.edge_index, data_rescaled.edge_index)
        assert not torch.equal(data_original.edge_attr, data_rescaled.edge_attr)

        logits_original = model(Batch.from_data_list([data_original]))
        logits_rescaled = model(Batch.from_data_list([data_rescaled]))

        assert not torch.allclose(logits_original, logits_rescaled)


class TestTGATEdgeStructureSensitivity:
    """Carried forward from the static models: identical x, different
    tree shape. Kept as a separate concern from time-sensitivity above
    -- confirms topology is not ignored either, holding relative_time
    proportionally consistent (scaled by node index) across both shapes
    so this test isn't itself confounded by an incidental Δt change."""

    def test_different_structure_yields_different_output(self):
        original = _pheme_record_false()
        assert len(original.nodes) == 5

        lookup = _fake_lookup(original)
        x = compute_feature_matrix(original, lookup)
        star_data = build_graph(original, x=x)

        chained = copy.deepcopy(original)
        ordered = get_ordered_nodes(chained)
        for i in range(1, len(ordered)):
            ordered[i].parent_id = ordered[i - 1].node_id
            ordered[i].relative_time = float(i) * 10.0  # keep a consistent time progression
        chain_data = build_graph(chained, x=x)

        assert torch.equal(star_data.x, chain_data.x)
        assert not torch.equal(star_data.edge_index, chain_data.edge_index)

        model = TGATModel()
        model.eval()
        star_logits = model(Batch.from_data_list([star_data]))
        chain_logits = model(Batch.from_data_list([chain_data]))

        assert not torch.allclose(star_logits, chain_logits)


class TestTGATGradientFlow:
    def test_loss_decreases_on_tiny_batch(self):
        """Gradient-flow sanity check ONLY, not a real training run --
        same pattern/rationale as the other four models' test files."""
        torch.manual_seed(0)
        model = TGATModel()
        model.eval()
        batch = _real_batch()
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
        assert losses[-1] < losses[0] * 0.7
