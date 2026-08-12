"""
Unit tests for src/models/tgat_bidirectional.py (README Section
5.1/6.1/6.4/7.2).

Same discipline as test_bigcn.py's distinguishing-mechanism tests
(TestBiTGATBothBranchesContribute below mirrors
TestBiGCNBothBranchesContribute exactly, including the specific
forward()-level gap that Bi-GCN's own test history surfaced -- see that
class's docstring), plus tests specific to the TD-direction Δt fix
found during this model's own design review (TestTopDownDeltaIsAbs),
plus the baseline suite carried over from test_tgat.py's pattern
(capability flags, shape/finiteness, zero-edge graph, edge-structure
sensitivity, time sensitivity, gradient flow).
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
from src.models.tgat_bidirectional import BiTGATModel, _TopDownTGATLayer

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


def _build_data(record):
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


class TestTopDownDeltaIsAbs:
    """Directly exercises _TopDownTGATLayer.forward() itself -- NOT a
    standalone recomputation of .abs() in the test (an earlier version
    of this test did exactly that, and passed even after the fix was
    reverted back to the broken .clamp(min=0.0) during this session's
    own sanity-check, since it never actually called the layer under
    test at all; caught and rewritten before being trusted, same
    discipline as every other model's distinguishing-mechanism test).

    Real TD edges have a genuinely negative raw delta (parent earlier
    than child); .abs() and .clamp(min=0.0) therefore give DIFFERENT
    non-trivial Δt on the same real input, which must produce different
    layer outputs if -- and only if -- .forward() actually uses .abs().
    Checked directly by calling the same instantiated layer's overridden
    forward() and its inherited (unbound, .clamp(min=0.0)) parent
    forward() on the IDENTICAL weights and IDENTICAL real input, and
    confirming they diverge -- proving forward() itself, not just this
    test's own arithmetic, uses the fixed computation.
    """

    def test_td_layer_forward_diverges_from_the_inherited_clamp_version_on_real_data(self):
        from src.models.tgat import TGATLayer

        record = _pheme_record_true()  # real, non-trivial relative_time spread
        data = _build_data(record)
        node_time = BiTGATModel.reconstruct_node_time(
            data.edge_index, data.edge_attr, data.num_nodes
        )
        src, dst = data.edge_index[0], data.edge_index[1]  # TD: src=parent, dst=child
        raw_delta = node_time[src] - node_time[dst]
        # Confirm the premise: real TD edges here are genuinely negative,
        # so a .clamp(min=0.0) bug and an .abs() fix give different,
        # non-trivial Δt, not just different in a way that happens not
        # to matter.
        assert torch.all(raw_delta <= 0.0)
        assert torch.any(raw_delta < 0.0)

        torch.manual_seed(0)
        layer = _TopDownTGATLayer(in_dim=384, raw_dim=384, time_dim=64, out_dim=64, num_heads=2)
        layer.eval()
        h = data.x
        x_raw = data.x

        fixed_output = layer.forward(h, x_raw, data.edge_index, node_time)
        # Calls the INHERITED TGATLayer.forward (the pre-fix, .clamp(min=0.0)
        # version) on the exact same instance -- same weights, same
        # inputs -- isolating the delta-computation line as the only
        # possible source of any difference.
        broken_output = TGATLayer.forward(layer, h, x_raw, data.edge_index, node_time)

        assert not torch.allclose(fixed_output, broken_output)

    def test_bu_layer_still_uses_the_unmodified_tgat_layer(self):
        """Confirms the BU branch is genuinely tgat.py's own TGATLayer,
        not accidentally also patched to _TopDownTGATLayer -- the BU
        direction's existing clamp(min=0.0) behaviour (and its own,
        separately-documented small real-data caveat) must be left
        completely alone by this file, per the approved plan."""
        from src.models.tgat import TGATLayer
        model = BiTGATModel()
        assert type(model.bu_layers[0]) is TGATLayer
        assert not isinstance(model.bu_layers[0], _TopDownTGATLayer)
        assert isinstance(model.td_layers[0], _TopDownTGATLayer)


class TestBiTGATModel:
    def test_capability_flags(self):
        model = BiTGATModel()
        assert model.is_temporal is True
        assert model.supports_heterogeneous is False

    def test_output_shape_and_finite(self):
        model = BiTGATModel()
        batch = _real_batch()
        logits = model(batch)
        assert logits.shape == (4, 2)
        assert torch.all(torch.isfinite(logits))

    def test_single_graph_batch(self):
        model = BiTGATModel()
        data = _build_data(_pheme_record_false())
        batch = Batch.from_data_list([data])
        logits = model(batch)
        assert logits.shape == (1, 2)

    def test_zero_edge_single_node_graph(self):
        """A claim with a root and no reactions -- empty edge_index in
        BOTH directions. Must not crash or produce NaN in either
        branch's empty softmax/aggregation."""
        record = _pheme_record_false()
        record.nodes = [n for n in record.nodes if n.parent_id is None]
        data = _build_data(record)
        assert data.edge_index.shape == (2, 0)
        model = BiTGATModel()
        logits = model(Batch.from_data_list([data]))
        assert logits.shape == (1, 2)
        assert torch.all(torch.isfinite(logits))


class TestBiTGATBothBranchesContribute:
    """BiTGAT's actual distinguishing mechanism -- directly mirrors
    test_bigcn.py's TestBiGCNBothBranchesContribute, including its two-
    test structure and the specific forward()-level gap test 2 exists
    to catch (see that class's docstring in test_bigcn.py for the full
    reasoning: a model whose one branch is computed but never wired
    into forward()'s actual output can still pass a pure edge-reversal
    test, since the other branch alone may already be direction-
    sensitive)."""

    def test_reversing_all_edges_changes_output(self):
        model = BiTGATModel()
        model.eval()
        data = _build_data(_pheme_record_true())  # germanwings-crash: not a flat star

        reversed_data = copy.deepcopy(data)
        reversed_data.edge_index = data.edge_index.flip(0)

        original_logits = model(Batch.from_data_list([data]))
        reversed_logits = model(Batch.from_data_list([reversed_data]))

        assert not torch.allclose(original_logits, reversed_logits)

    def test_both_branches_independently_affect_output(self):
        model = BiTGATModel()
        model.eval()
        batch = _real_batch()

        logits = model(batch)  # the actual forward pass under test
        s_td, s_bu = model.branch_representations(batch)
        expected_logits = model.classifier(torch.cat([s_td, s_bu], dim=1))
        # Exercises forward() itself: if forward() secretly used s_td
        # (or s_bu) twice, logits would diverge from this independently
        # reconstructed expected value.
        assert torch.allclose(logits, expected_logits)

        zero_bu_logits = model.classifier(torch.cat([s_td, torch.zeros_like(s_bu)], dim=1))
        zero_td_logits = model.classifier(torch.cat([torch.zeros_like(s_td), s_bu], dim=1))

        assert not torch.allclose(expected_logits, zero_bu_logits)
        assert not torch.allclose(expected_logits, zero_td_logits)


class TestBiTGATTimeSensitivity:
    """Carried forward from test_tgat.py's TestTGATTimeSensitivity:
    identical structure AND identical node features, only relative_time
    differs -- confirms the time-encoding path (now exercised in BOTH
    branches) genuinely reaches the output, not just structure."""

    def test_different_relative_time_yields_different_output(self):
        model = BiTGATModel()
        model.eval()

        original = _pheme_record_true()
        lookup = _fake_lookup(original)
        x = compute_feature_matrix(original, lookup)
        data_original = build_graph(original, x=x)

        rescaled = copy.deepcopy(original)
        for node in rescaled.nodes:
            node.relative_time = node.relative_time * 50.0 + 1.0
        data_rescaled = build_graph(rescaled, x=x)

        assert torch.equal(data_original.x, data_rescaled.x)
        assert torch.equal(data_original.edge_index, data_rescaled.edge_index)
        assert not torch.equal(data_original.edge_attr, data_rescaled.edge_attr)

        logits_original = model(Batch.from_data_list([data_original]))
        logits_rescaled = model(Batch.from_data_list([data_rescaled]))

        assert not torch.allclose(logits_original, logits_rescaled)


class TestBiTGATEdgeStructureSensitivity:
    """Carried forward from the static models/TGAT: identical x,
    different tree shape, relative_time kept proportionally consistent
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
            ordered[i].relative_time = float(i) * 10.0
        chain_data = build_graph(chained, x=x)

        assert torch.equal(star_data.x, chain_data.x)
        assert not torch.equal(star_data.edge_index, chain_data.edge_index)

        model = BiTGATModel()
        model.eval()
        star_logits = model(Batch.from_data_list([star_data]))
        chain_logits = model(Batch.from_data_list([chain_data]))

        assert not torch.allclose(star_logits, chain_logits)


class TestBiTGATGradientFlow:
    def test_loss_decreases_on_tiny_batch(self):
        """Gradient-flow sanity check ONLY, not a real training run --
        same pattern as every other model's test file."""
        torch.manual_seed(0)
        model = BiTGATModel()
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
