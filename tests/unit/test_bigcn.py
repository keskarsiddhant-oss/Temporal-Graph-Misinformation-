"""
Unit tests for src/models/bigcn.py (README Section 5.1/6.4/7.2).

Same discipline as test_gcn.py/test_graphsage.py, plus tests specific to
Bi-GCN's actual distinguishing mechanism (two directional branches with
root feature enhancement), per this session's explicit review
instruction: carry forward the star-vs-chain edge-structure test, and
add a test confirming BOTH branches genuinely contribute, not just one.

**Two different tests for "both branches contribute," not one -- and a
note on why, since they catch different things:**
1. `test_reversing_all_edges_changes_output` -- exactly the test
   requested in review: reverses every edge in a real fixture graph and
   confirms the output changes. This is real, useful evidence the model
   is edge-*direction*-sensitive (neither branch is symmetric/undirected).
2. `test_both_branches_independently_affect_output` -- an additional
   test, not requested but added because analysing test 1 surfaced a
   real gap worth flagging rather than silently deciding alone: a model
   whose BU branch is computed but never actually used in the final
   output (e.g. `concat([s_td, s_td])` instead of `concat([s_td,
   s_bu])`) would *still* pass test 1, because TD-GCN alone is already
   edge-direction-sensitive -- reversing the input's edges changes
   `s_td` regardless of whether `s_bu` is wired in at all. Test 2 zeroes
   each branch's pooled representation in turn (via
   `branch_representations()`, exposed on the model specifically for
   this) and confirms the final output changes in both cases -- this is
   what actually pins down "both branches are wired into the output,"
   which test 1 does not, on its own, guarantee.
"""

import copy
from pathlib import Path

import torch
from torch_geometric.data import Batch

from src.datasets.pheme_parser import parse_thread
from src.datasets.twitter_parser import parse_claim
from src.graphs.builder import build_graph, get_ordered_nodes
from src.graphs.node_features import EMBEDDING_DIM, compute_feature_matrix
from src.models.bigcn import BiGCNModel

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


class TestBiGCNModel:
    def test_capability_flags(self):
        model = BiGCNModel()
        assert model.is_temporal is False
        assert model.supports_heterogeneous is False

    def test_output_shape_and_finite(self):
        model = BiGCNModel()
        batch = _real_batch()
        logits = model(batch)
        assert logits.shape == (4, 2)
        assert torch.all(torch.isfinite(logits))

    def test_single_graph_batch(self):
        model = BiGCNModel()
        data = _build_data(_pheme_record_false())
        batch = Batch.from_data_list([data])
        logits = model(batch)
        assert logits.shape == (1, 2)

    def test_zero_edge_single_node_graph(self):
        record = _pheme_record_false()
        record.nodes = [n for n in record.nodes if n.parent_id is None]
        data = _build_data(record)
        assert data.edge_index.shape == (2, 0)
        model = BiGCNModel()
        logits = model(Batch.from_data_list([data]))
        assert logits.shape == (1, 2)
        assert torch.all(torch.isfinite(logits))


class TestBiGCNEdgeStructureSensitivity:
    """Carried forward from GCN/GraphSAGE: identical x, different tree
    shape (star vs. chain) over the same 5-node PHEME fixture."""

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
        model = BiGCNModel()
        model.eval()
        star_data, chain_data = self._star_and_chain_graphs()

        star_logits = model(Batch.from_data_list([star_data]))
        chain_logits = model(Batch.from_data_list([chain_data]))

        assert not torch.allclose(star_logits, chain_logits)


class TestBiGCNBothBranchesContribute:
    """Bi-GCN's actual distinguishing mechanism, per this session's
    review instruction -- see module docstring for why two tests, not
    one."""

    def test_reversing_all_edges_changes_output(self):
        """The test as specified in review: take a real fixture graph,
        reverse every edge, confirm the output changes."""
        model = BiGCNModel()
        model.eval()
        data = _build_data(_pheme_record_true())  # germanwings-crash: not a flat star

        reversed_data = copy.deepcopy(data)
        reversed_data.edge_index = data.edge_index.flip(0)

        original_logits = model(Batch.from_data_list([data]))
        reversed_logits = model(Batch.from_data_list([reversed_data]))

        assert not torch.allclose(original_logits, reversed_logits)

    def test_both_branches_independently_affect_output(self):
        """Stronger, additional check (see module docstring): zero each
        branch's pooled representation in turn and confirm the final
        output changes in both cases -- confirms `s_td` and `s_bu` are
        BOTH genuinely wired into `forward()`'s output, which the edge-
        reversal test above does not, by itself, guarantee (TD-GCN alone
        is already direction-sensitive, so that test would still pass
        even if `s_bu` were silently unused).

        Caught a real bug in an earlier version of this test while
        sanity-checking it, worth recording: that version called
        `model.branch_representations()` and `model.classifier()`
        directly and never called `model(batch)` (`forward()`) at all --
        so a deliberately-introduced break in `forward()` itself (making
        it use `s_td` twice instead of `s_td`+`s_bu`) passed this test
        completely unnoticed, and was also NOT caught by the edge-
        reversal test above (confirmed directly: TD-GCN alone is already
        edge-direction-sensitive, so reversing the input still changed
        the -- broken -- output). Fixed by first asserting `forward()`'s
        actual output matches the same computation done manually from
        genuine `s_td`/`s_bu`, so a hidden duplicate/dropped branch
        inside `forward()` itself is what gets caught, not just a
        property of the two pooled vectors in isolation.
        """
        model = BiGCNModel()
        model.eval()
        batch = _real_batch()

        logits = model(batch)  # the actual forward pass under test
        s_td, s_bu = model.branch_representations(batch)
        expected_logits = model.classifier(torch.cat([s_td, s_bu], dim=1))
        # This is the assertion that actually exercises forward() itself:
        # if forward() secretly used s_td twice (or dropped s_bu any
        # other way), logits would diverge from this independently
        # reconstructed expected value.
        assert torch.allclose(logits, expected_logits)

        zero_bu_logits = model.classifier(torch.cat([s_td, torch.zeros_like(s_bu)], dim=1))
        zero_td_logits = model.classifier(torch.cat([torch.zeros_like(s_td), s_bu], dim=1))

        assert not torch.allclose(expected_logits, zero_bu_logits)
        assert not torch.allclose(expected_logits, zero_td_logits)


class TestBiGCNGradientFlow:
    def test_loss_decreases_on_tiny_batch(self):
        """Gradient-flow sanity check ONLY, not a real training run --
        same pattern/rationale as the other three models' test files."""
        torch.manual_seed(0)
        model = BiGCNModel()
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
