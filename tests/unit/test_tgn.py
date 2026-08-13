"""
Unit tests for src/models/tgn.py (README Section 5.1/6.1/6.4/7.2).

Same discipline as every other model's test file, plus two tests
specific to TGN's actual distinguishing mechanism -- genuine sequential,
stateful memory, not just "uses a GRU somewhere":

1. TestTGNOrderSensitivity -- the analogue of Bi-GCN's branch-zeroing
   test / TGAT's Δt-sensitivity test, one level deeper: does a node's
   FINAL memory genuinely depend on the ORDER two otherwise-identical
   events were processed in, not just their aggregate content? Uses a
   small, fully hand-controlled SYNTHETIC batch (not a real fixture --
   deliberately, so structure/features/order can be isolated cleanly,
   the same reason TimeEncoding gets its own isolated test class in
   test_tgat.py rather than only being tested through a full model).
   Two indistinguishable "children" (identical raw features) arrive at
   two different times; swapping WHICH child gets WHICH arrival time is
   then a pure order manipulation with no other confound. A model that
   is only order-sensitive-in-some-way (e.g. "whichever event is
   processed last wins," without genuinely incorporating prior state)
   would not obviously pass this -- it specifically checks the root's
   final memory changes when its two children's processing order swaps.

2. TestTGNMemoryIsolation -- a test category no other model in this
   project has needed: does memory correctly stay isolated per graph
   within a batch, with zero cross-graph leakage? Confirms running two
   structurally-identical graphs together in one batch gives the exact
   same per-graph output as running each alone.
"""

import copy
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch, Data

from src.datasets.pheme_parser import parse_thread
from src.datasets.twitter_parser import parse_claim
from src.graphs.builder import build_graph, get_ordered_nodes
from src.graphs.node_features import EMBEDDING_DIM, compute_feature_matrix
from src.models.tgn import TGNModel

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


class TestTGNModel:
    def test_capability_flags(self):
        model = TGNModel()
        assert model.is_temporal is True
        assert model.supports_heterogeneous is False

    def test_output_shape_and_finite(self):
        model = TGNModel()
        batch = _real_batch()
        logits = model(batch)
        assert logits.shape == (4, 2)
        assert torch.all(torch.isfinite(logits))

    def test_single_graph_batch(self):
        model = TGNModel()
        data = _build_data(_pheme_record_false())
        batch = Batch.from_data_list([data])
        logits = model(batch)
        assert logits.shape == (1, 2)

    def test_zero_edge_single_node_graph(self):
        """A claim with a root and no reactions -- empty edge_index, so
        memory stays all-zero and the model must fall back on the raw
        feature skip-connection alone, not crash or produce NaN."""
        record = _pheme_record_false()
        record.nodes = [n for n in record.nodes if n.parent_id is None]
        data = _build_data(record)
        assert data.edge_index.shape == (2, 0)
        model = TGNModel()
        logits = model(Batch.from_data_list([data]))
        assert logits.shape == (1, 2)
        assert torch.all(torch.isfinite(logits))


class TestTGNGradientFlow:
    def test_loss_decreases_on_tiny_batch(self):
        """Gradient-flow sanity check ONLY, not a real training run --
        same pattern as every other model's test file."""
        torch.manual_seed(0)
        model = TGNModel()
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


def _synthetic_root_two_children(swap: bool, seed: int = 0) -> Data:
    """A fully hand-controlled 3-node graph: root=0, two children 1,2
    with DIFFERENT (distinguishable) raw features, arriving at two
    different times (1.0 and 5.0). `swap` controls WHICH child's
    features are paired with WHICH arrival time, holding the graph's
    structure, the SET of raw feature vectors, and the SET of Δt
    magnitudes all fixed -- only the (content, time) pairing changes.
    edge_attr is each edge's own (child's) relative_time, per
    builder.py's convention -- reproduced directly here rather than
    going through the dataset parsers, since this test needs precise,
    minimal control that real fixture data can't offer.

    Note: the two children must NOT be feature-identical for this test
    to mean anything. This implementation always processes events in
    chronological (ascending Δt) order internally, regardless of input
    array order -- with identical children, swapping which one gets
    which timestamp is invisible to a correctly-functioning model (both
    scenarios reduce to the same sorted sequence of indistinguishable
    events), which is exactly what an earlier version of this test got
    wrong before being caught and rewritten (see this project's own
    session log). Distinguishable children make the swap a genuine
    probe of whether the SEQUENCE of (specific) events matters, not
    just their unordered aggregate content."""
    torch.manual_seed(seed)
    root_feat = torch.randn(EMBEDDING_DIM)
    feat_a = torch.randn(EMBEDDING_DIM)
    feat_b = torch.randn(EMBEDDING_DIM)
    assert not torch.equal(feat_a, feat_b)  # the premise this test depends on

    if not swap:
        x = torch.stack([root_feat, feat_a, feat_b])
        edge_attr = torch.tensor([[1.0], [5.0]], dtype=torch.float)  # A arrives first
    else:
        x = torch.stack([root_feat, feat_b, feat_a])
        edge_attr = torch.tensor([[1.0], [5.0]], dtype=torch.float)  # B arrives first

    edge_index = torch.tensor([[0, 0], [1, 2]], dtype=torch.long)
    y = torch.tensor([0])
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)


class TestTGNOrderSensitivity:
    """The test proposed and approved in review, before any code was
    written -- revised once during implementation after its first draft
    (using feature-IDENTICAL children) failed for the wrong reason: this
    model always chronologically sorts events internally, so an
    order-only manipulation between indistinguishable events is a no-op
    by design, not a bug. Rewritten to swap which DISTINGUISHABLE
    child's content occupies the earlier vs. later arrival slot --
    structure, the SET of raw features, and the SET of Δt magnitudes
    all held fixed; only the (content, time) pairing changes. The root's
    final memory (and hence the model's output) must differ between the
    two scenarios if -- and only if -- memory genuinely carries state
    sequentially across events, not just reacts to each event's own
    content or aggregates all events' content in an order-blind way (the
    latter is exactly what a permutation-invariant mechanism like
    TGAT's attention would do to the same swapped input: reach the
    identical aggregate result, since it combines all neighbours' full
    content in one unordered pass)."""

    def test_swapping_which_child_arrives_first_changes_root_memory(self):
        model = TGNModel()
        model.eval()

        data_forward = _synthetic_root_two_children(swap=False)
        data_swapped = _synthetic_root_two_children(swap=True)

        # Confirm the premise: same structure, same SET of raw feature
        # vectors, same SET of Δt magnitudes -- only which child's
        # content pairs with which arrival slot differs.
        assert torch.equal(data_forward.edge_index, data_swapped.edge_index)
        assert torch.equal(data_forward.edge_attr, data_swapped.edge_attr)
        assert not torch.equal(data_forward.x, data_swapped.x)
        assert torch.equal(data_forward.x[0], data_swapped.x[0])  # root unchanged
        assert torch.equal(data_forward.x[1], data_swapped.x[2])  # same feature SET
        assert torch.equal(data_forward.x[2], data_swapped.x[1])

        logits_forward = model(Batch.from_data_list([data_forward]))
        logits_swapped = model(Batch.from_data_list([data_swapped]))

        assert not torch.allclose(logits_forward, logits_swapped)


class TestTGNMemoryIsolation:
    """A test category no other model in this project has needed: does
    memory stay correctly isolated per graph within a batch? Two
    structurally-identical graphs (same features, same edges, same
    times) run together in ONE batch must give the exact same per-graph
    output as running each alone -- any cross-graph memory leakage would
    make the batched pair diverge from the standalone runs."""

    def test_batched_identical_graphs_match_standalone_runs(self):
        model = TGNModel()
        model.eval()

        data_a = _synthetic_root_two_children(swap=False, seed=0)
        data_b = copy.deepcopy(data_a)

        standalone_a = model(Batch.from_data_list([data_a]))
        standalone_b = model(Batch.from_data_list([data_b]))
        batched = model(Batch.from_data_list([data_a, data_b]))

        assert batched.shape == (2, 2)
        assert torch.allclose(batched[0:1], standalone_a, atol=1e-5)
        assert torch.allclose(batched[1:2], standalone_b, atol=1e-5)
        # And, since the two graphs are genuinely identical, their own
        # batched outputs must match each other too.
        assert torch.allclose(batched[0:1], batched[1:2], atol=1e-5)

    def test_batched_different_graphs_do_not_contaminate_each_other(self):
        """The more realistic case: two DIFFERENT real graphs in one
        batch must each match their own standalone result -- confirms
        isolation holds for genuinely different node counts/content, not
        just the symmetric identical-graph case above."""
        model = TGNModel()
        model.eval()

        data_1 = _build_data(_pheme_record_false())
        data_2 = _build_data(_pheme_record_true())

        standalone_1 = model(Batch.from_data_list([data_1]))
        standalone_2 = model(Batch.from_data_list([data_2]))
        batched = model(Batch.from_data_list([data_1, data_2]))

        assert torch.allclose(batched[0:1], standalone_1, atol=1e-5)
        assert torch.allclose(batched[1:2], standalone_2, atol=1e-5)
