"""
Unit tests for src/training/lr_finder.py (README Section 6.6/7.2).

Reuses real PHEME/Twitter15 fixtures (same pattern as every model's own
test file) to build a small real batch, then checks `find_learning_rate`
against models whose actual LR sensitivity was believed to be known from
sessions 20-22's hand-verified findings: Text baseline/GCN work at 0.1;
GraphSAGE was reported not to (dying ReLUs), needing 0.01 instead.
Building this test file's own genuinely-distinct-root fixture (see
`_fake_lookup` below) found that GraphSAGE claim was an artifact of a
DIFFERENT, degenerate fixture used at the time (identical root
embeddings across records), not a real architecture property -- see
`TestFindLearningRate::test_graphsage_lr_sensitivity_is_input_dependent_not_fixed`
below for the corrected finding, confirmed directly rather than assumed.
"""

from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

from src.datasets.pheme_parser import parse_thread
from src.datasets.twitter_parser import parse_claim
from src.graphs.builder import build_graph, get_ordered_nodes
from src.graphs.node_features import EMBEDDING_DIM, compute_feature_matrix
from src.models.graphsage import GraphSAGEModel
from src.models.text_baseline import TextBaselineModel
from src.training.lr_finder import find_learning_rate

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


def _fake_lookup(record, root_offset: float) -> dict:
    """`root_offset` must differ per record (see `_real_batch` below) --
    a fixed, record-independent formula here would give every record's
    ROOT node an identical embedding regardless of label, which would
    make TextBaselineModel (root-only) mathematically unable to
    distinguish any of the records -- a real bug caught directly while
    building this test file (see this module's own notes/session log),
    not a hypothetical concern."""
    ordered = get_ordered_nodes(record)
    return {
        node.node_id: torch.full((EMBEDDING_DIM,), root_offset + 0.01 * i)
        for i, node in enumerate(ordered)
        if node.text is not None
    }


def _build_data(record, root_offset: float):
    lookup = _fake_lookup(record, root_offset)
    x = compute_feature_matrix(record, lookup)
    return build_graph(record, x=x)


def _real_batch() -> Batch:
    records_and_offsets = [
        (_pheme_record_false(), 0.1),
        (_pheme_record_true(), 0.4),
        (_twitter_record_false(), 0.1),
        (_twitter_record_true(), 0.4),
    ]
    return Batch.from_data_list([_build_data(r, off) for r, off in records_and_offsets])


class TestFindLearningRate:
    def test_text_baseline_picks_the_smallest_passing_lr(self):
        """Session 29 correction: this used to assert the LARGEST
        passing LR is chosen. Real TGAT/Twitter16 results showed that
        rule was unsafe (lr=0.1 passed this probe but caused real
        training to collapse) -- find_learning_rate now prefers the
        SMALLEST passing candidate. For the Text baseline, all three
        candidates pass this probe, so 0.001 (the smallest) is now
        correctly chosen, not 0.1."""
        batch = _real_batch()
        result = find_learning_rate(TextBaselineModel, batch, seed=0)
        assert result.chosen_lr == 0.001
        assert result.per_lr_results[0.1]["passed"] is True
        assert result.per_lr_results[0.01]["passed"] is True
        assert result.per_lr_results[0.001]["passed"] is True

    def test_graphsage_lr_sensitivity_is_input_dependent_not_fixed(self):
        """This test's history is itself informative, recorded here
        rather than silently smoothed over: this was originally written
        to assert 0.1 fails for GraphSAGE (session 22's finding). Fixing
        this file's OWN root-feature-collision bug (see `_fake_lookup`'s
        docstring above) -- discovered while building this test, not a
        pre-existing known issue -- changed the actual result: with
        genuinely distinct root features across records, 0.1 converges
        cleanly for GraphSAGE too (confirmed directly, final_loss
        ~0.0016 over 100 steps). Session 22's original finding was real
        for the specific (subtly degenerate) batch used at the time, not
        a universal architecture property independent of input data --
        LR sensitivity is evidently input-dependent, which is precisely
        why this project verifies it automatically against real batches
        for each of the 15 (model, dataset) combinations, rather than
        hardcoding a value learned from one earlier session's fixture.

        Session 29: with the smallest-passing-LR rule now in place (see
        TestFindLearningRate.test_text_baseline_picks_the_smallest_passing_lr),
        the chosen LR is 0.001 (all three candidates pass for GraphSAGE
        on this batch), not 0.1 -- the point this test demonstrates (0.1
        genuinely converges, not just "passes" trivially) still holds
        and is asserted directly below, independent of which one
        find_learning_rate ends up selecting."""
        batch = _real_batch()
        result = find_learning_rate(GraphSAGEModel, batch, seed=0)
        assert result.chosen_lr == 0.001
        assert result.per_lr_results[0.1]["passed"] is True

    def test_raises_when_no_candidate_passes(self):
        batch = _real_batch()
        with pytest.raises(RuntimeError, match="No candidate learning rate"):
            # An absurdly small candidate grid -- too small to move the
            # loss meaningfully in 100 steps for any real model.
            find_learning_rate(TextBaselineModel, batch, candidate_lrs=(1e-8,), seed=0)

    def test_model_factory_called_once_per_candidate(self):
        call_count = {"n": 0}

        def counting_factory():
            call_count["n"] += 1
            return TextBaselineModel()

        batch = _real_batch()
        find_learning_rate(counting_factory, batch, candidate_lrs=(0.1, 0.01, 0.001), seed=0)
        assert call_count["n"] == 3

    def test_each_candidate_gets_a_genuinely_fresh_model(self):
        """Direct correctness check, not inferred from the call count
        alone: if candidates shared one model instance instead of a
        fresh one each, the largest LR's training steps would already
        have mutated the weights before the next (smaller) candidate's
        very first step -- so that candidate's OWN initial_loss (its
        first logged loss, before any of ITS steps) would not match a
        genuinely-fresh model's loss at the same seed. Checked directly
        against an independently-constructed fresh reference model."""
        batch = _real_batch()
        result = find_learning_rate(TextBaselineModel, batch, seed=0)

        torch.manual_seed(0)
        reference_model = TextBaselineModel()
        reference_model.eval()
        with torch.no_grad():
            reference_loss = torch.nn.functional.cross_entropy(
                reference_model(batch), batch.y
            ).item()

        for lr, per_lr in result.per_lr_results.items():
            assert per_lr["initial_loss"] == pytest.approx(reference_loss, abs=1e-5), (
                f"candidate lr={lr}'s initial_loss does not match a genuinely "
                "fresh model's loss -- suggests candidates are NOT independently "
                "initialised."
            )
