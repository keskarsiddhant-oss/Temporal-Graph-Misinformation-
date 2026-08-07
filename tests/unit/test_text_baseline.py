"""
Unit tests for src/models/base.py and src/models/text_baseline.py
(README Section 5.1/6.4/7.2).

Reuses the same real PHEME/Twitter15 fixture cascades already used for
the parser and graph-builder tests, batched via PyG's `Batch`, rather
than inventing new synthetic ones -- same discipline as every module so
far. A deterministic fake embedder (matching `test_graphs.py`'s pattern)
stands in for the real sentence-transformer, so these tests stay fast
and don't depend on network/model-download access; the real embedding
pipeline is exercised separately in `node_features.py`'s own tests and
the full-dataset validation.
"""

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from src.datasets.pheme_parser import parse_thread
from src.datasets.twitter_parser import parse_claim
from src.graphs.builder import build_graph, get_ordered_nodes
from src.graphs.node_features import EMBEDDING_DIM, compute_feature_matrix
from src.models.base import BaseRumourModel
from src.models.text_baseline import TextBaselineModel

PHEME_FIXTURES_ROOT = (
    Path(__file__).parent.parent / "fixtures" / "pheme" / "all-rnr-annotated-threads"
)
TWITTER_FIXTURES_ROOT = Path(__file__).parent.parent / "fixtures" / "twitter1516"


def _pheme_record_false():
    """521358118597689344 (ebola-essien): primary_label=1 (misinformation)."""
    thread_dir = (
        PHEME_FIXTURES_ROOT / "ebola-essien-all-rnr-threads" / "rumours"
        / "521358118597689344"
    )
    return parse_thread(thread_dir, is_rumour_dir=True)


def _pheme_record_true():
    """580347961256837120 (germanwings-crash): primary_label=0 (not misinformation)."""
    thread_dir = (
        PHEME_FIXTURES_ROOT / "germanwings-crash-all-rnr-threads" / "rumours"
        / "580347961256837120"
    )
    return parse_thread(thread_dir, is_rumour_dir=True)


def _twitter_record_false():
    """524317344730869760 (twitter15, false): primary_label=1."""
    claim_id = "524317344730869760"
    tree_path = TWITTER_FIXTURES_ROOT / "twitter15" / "tree" / f"{claim_id}.txt"
    return parse_claim(claim_id, tree_path, "false", "root text A", "twitter15")


def _twitter_record_true():
    """407159686786732032 (twitter15, true): primary_label=0."""
    claim_id = "407159686786732032"
    tree_path = TWITTER_FIXTURES_ROOT / "twitter15" / "tree" / f"{claim_id}.txt"
    return parse_claim(claim_id, tree_path, "true", "root text B", "twitter15")


def _build_data_with_distinct_root(record, root_value: float) -> "torch_geometric.data.Data":
    """Builds a real Data object for `record`, using a fake embedding
    lookup where the root's embedding is a constant `root_value` (so
    root-extraction tests can assert on an exact, known value) and every
    other text-bearing node gets a different constant, so root vs.
    non-root are never accidentally indistinguishable.

    Values are kept small (real `all-MiniLM-L6-v2` output is roughly
    unit-norm per vector, not O(1) *per dimension*) -- filling all 384
    dims with a value in, say, [1, 4] gives a vector norm around 20-80,
    which saturates a freshly-initialised Linear layer and stalls
    training. Small values avoid that scale mismatch without weakening
    any of the assertions that depend on exact, known root values.
    """
    ordered = get_ordered_nodes(record)
    lookup = {}
    for i, node in enumerate(ordered):
        if node.text is not None:
            value = root_value if node.parent_id is None else root_value + 1.0 + 0.01 * i
            lookup[node.node_id] = torch.full((EMBEDDING_DIM,), value)
    x = compute_feature_matrix(record, lookup)
    return build_graph(record, x=x)


def _real_batch() -> Batch:
    """A batch of 4 real graphs (2 PHEME, 2 Twitter15), mixed labels
    (two primary_label=1, two primary_label=0), distinct root values."""
    records_and_values = [
        (_pheme_record_false(), 0.1),
        (_pheme_record_true(), 0.4),
        (_twitter_record_false(), 0.1),
        (_twitter_record_true(), 0.4),
    ]
    data_list = [_build_data_with_distinct_root(r, v) for r, v in records_and_values]
    return Batch.from_data_list(data_list)


class TestBaseRumourModel:
    def test_cannot_instantiate_without_forward(self):
        with pytest.raises(TypeError):
            BaseRumourModel()  # abstract -- forward() not implemented

    def test_default_capability_flags_are_false(self):
        model = TextBaselineModel()
        assert model.is_temporal is False
        assert model.supports_heterogeneous is False


class TestTextBaselineForward:
    def test_output_shape_and_finite(self):
        model = TextBaselineModel()
        batch = _real_batch()
        logits = model(batch)
        assert logits.shape == (4, 2)
        assert torch.all(torch.isfinite(logits))

    def test_root_extraction_uses_ptr_not_batch_mean(self):
        """Direct evidence the MODEL's forward pass reads exactly the
        root row per graph (via `ptr`), not some other node or an
        averaged/pooled representation -- the specific correctness
        property this baseline depends on, since it must see ONLY the
        root's text embedding, structurally nothing else.

        Deliberately calls the model itself (not just inspecting the
        `Batch` object) -- an earlier version of this test only checked
        `batch.x[batch.ptr[:-1]]` directly, which is a true fact about
        the batch regardless of what `forward()` actually does with it,
        and would have passed even if `forward()` used mean/sum pooling
        instead. Confirmed by deliberately breaking `forward()` to
        mean-pool and finding this rewritten version catches it while
        the original, batch-only version did not.
        """
        model = TextBaselineModel()
        model.eval()
        batch = _real_batch()

        logits = model(batch)
        # Compute the expected output by taking the same root rows and
        # running them through the model's own `net` directly -- if
        # `forward()` extracts anything other than exactly these rows
        # (e.g. a mean/sum pool over all of each graph's nodes), this
        # will diverge from `logits` above.
        expected_root_x = batch.x[batch.ptr[:-1]]
        expected_logits = model.net(expected_root_x)
        assert torch.allclose(logits, expected_logits)

        # Sanity: the root rows used above really are 0.1/0.4/0.1/0.4,
        # and really do differ from their graph's non-root rows
        # (root_value + 1.0 + 0.01*i) -- confirms the fixture actually
        # distinguishes root from non-root, so the comparison above
        # isn't vacuously true because everything looks the same.
        expected_values = torch.tensor([0.1, 0.4, 0.1, 0.4]).unsqueeze(1).expand(-1, EMBEDDING_DIM)
        assert torch.allclose(expected_root_x, expected_values)
        assert not torch.allclose(expected_root_x[0], batch.x[1])

    def test_single_graph_batch(self):
        """A batch of exactly one graph -- the ptr-based extraction must
        not assume batch size > 1."""
        model = TextBaselineModel()
        data = _build_data_with_distinct_root(_pheme_record_false(), 5.0)
        batch = Batch.from_data_list([data])
        logits = model(batch)
        assert logits.shape == (1, 2)


class TestTextBaselineGradientFlow:
    def test_loss_decreases_on_tiny_batch(self):
        """Gradient-flow sanity check ONLY -- proves backprop actually
        reaches this model's parameters on a real (if tiny, 4-graph)
        batch. This is NOT a real training run and says nothing about
        generalisation: no train/val/test split, no early stopping, no
        seed protocol (Section 6.6) -- those belong to
        src/training/trainer.py, not this unit test."""
        torch.manual_seed(0)
        model = TextBaselineModel()
        # .eval() disables dropout for this check specifically -- dropout's
        # randomness is irrelevant to (and only adds noise against) the one
        # thing this test verifies, that gradients reach the parameters at
        # all; dropout's actual regularising effect is a training-protocol
        # concern (Section 6.6), not something a gradient-flow check needs.
        model.eval()
        batch = _real_batch()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        loss_fn = torch.nn.CrossEntropyLoss()

        losses = []
        for _ in range(50):
            optimizer.zero_grad()
            logits = model(batch)
            loss = loss_fn(logits, batch.y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert all(torch.isfinite(torch.tensor(losses)))
        assert losses[-1] < losses[0] * 0.5  # meaningfully decreased, not just noisy
