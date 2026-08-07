"""
Unit tests for src/graphs/builder.py and src/graphs/node_features.py
(README Section 7.2/7.4).

Reuses the SAME real fixture cascades already used for the dataset
parser tests (`tests/fixtures/pheme/...`, `tests/fixtures/twitter1516/...`)
rather than inventing new synthetic ones, per the same discipline applied
throughout this project.

Embedding calls in these tests use a small fake embedder (a callable
matching SentenceTransformer's `.encode()` signature) instead of loading
the real `all-MiniLM-L6-v2` model, so the unit tests stay fast and
deterministic -- the real model is exercised separately in the
full-dataset validation run (not in this file), which is the appropriate
place to catch real-model integration issues.
"""

from pathlib import Path

import pytest
import torch

from src.datasets.pheme_parser import parse_thread
from src.datasets.schema import CascadeNode
from src.datasets.twitter_parser import parse_claim
from src.graphs.builder import build_graph, filter_labeled_records, get_ordered_nodes
from src.graphs.node_features import (
    EMBEDDING_DIM,
    _compute_depths_and_out_degrees,
    _pad_to_embedding_dim,
    _structural_feature_vector,
    compute_feature_matrix,
)

PHEME_FIXTURES_ROOT = (
    Path(__file__).parent.parent / "fixtures" / "pheme" / "all-rnr-annotated-threads"
)
TWITTER_FIXTURES_ROOT = Path(__file__).parent.parent / "fixtures" / "twitter1516"


class _FakeEmbedder:
    """Deterministic stand-in for SentenceTransformer: maps each string
    to a fixed-size vector derived from its own length and character
    codes, so different texts reliably get different (but reproducible)
    vectors without loading any real model."""

    def encode(self, texts, batch_size=32, show_progress_bar=False):
        vectors = []
        for text in texts:
            seed = float(len(text)) + sum(ord(c) for c in text[:8]) / 1000.0
            vectors.append([seed] * EMBEDDING_DIM)
        return vectors


def _pheme_record():
    """521358118597689344 (ebola-essien): real thread, root + 4 flat
    reactions, primary_label=1, all nodes have real text (PHEME full
    coverage) -- the mixed case for the text-vs-structural clarification
    doesn't apply within PHEME alone (every node here has text), so this
    fixture is used for edge/label/ordering checks and to confirm PHEME's
    non-root nodes get real embeddings, not structural features."""
    thread_dir = (
        PHEME_FIXTURES_ROOT / "ebola-essien-all-rnr-threads" / "rumours"
        / "521358118597689344"
    )
    return parse_thread(thread_dir, is_rumour_dir=True)


def _twitter_record():
    """692376812022792196 (twitter15, non-rumor): real claim with root
    text + text-less replies -- the genuine mixed text/structural case."""
    claim_id = "692376812022792196"
    tree_path = TWITTER_FIXTURES_ROOT / "twitter15" / "tree" / f"{claim_id}.txt"
    return parse_claim(claim_id, tree_path, "non-rumor", "some real source text", "twitter15")


# ---------------------------------------------------------------------
# builder.py
# ---------------------------------------------------------------------


class TestGetOrderedNodes:
    def test_root_first_then_lexicographic(self):
        record = _pheme_record()
        ordered = get_ordered_nodes(record)
        assert ordered[0].parent_id is None
        assert ordered[0].node_id == "521358118597689344"
        rest_ids = [n.node_id for n in ordered[1:]]
        assert rest_ids == sorted(rest_ids)

    def test_deterministic_across_calls(self):
        record = _pheme_record()
        first = [n.node_id for n in get_ordered_nodes(record)]
        second = [n.node_id for n in get_ordered_nodes(record)]
        assert first == second

    def test_duplicate_node_id_raises_clearly(self):
        """Confirmed real occurrence in the full PHEME archive (2026-08-05
        full-dataset validation, ~772 threads): the root tweet's own ID
        appears a second time deeper in the reply tree with a different
        parent_id -- almost certainly a self-reply/quote-of-root recorded
        by Twitter's own API. Left unguarded this silently corrupts
        build_graph()'s index_of dict (duplicate key collision -> wrong
        edges) and causes node_features.py's BFS to loop forever on the
        resulting cycle back to the root. Must raise clearly, not hang or
        silently corrupt."""
        record = _pheme_record()
        root = next(n for n in record.nodes if n.parent_id is None)
        duplicate_root = CascadeNode(
            node_id=root.node_id,  # same ID as the real root
            parent_id=record.nodes[1].node_id,  # some real descendant
            relative_time=999.0,
            text="a duplicate root-id node, deeper in the tree",
        )
        record.nodes.append(duplicate_root)
        with pytest.raises(ValueError, match="duplicate node_id"):
            get_ordered_nodes(record)


class TestFilterLabeledRecords:
    def test_splits_by_primary_label(self):
        labeled_record = _pheme_record()
        excluded_record = _pheme_record()
        excluded_record.primary_label = None
        labeled, excluded = filter_labeled_records([labeled_record, excluded_record])
        assert labeled == [labeled_record]
        assert excluded == [excluded_record]


class TestBuildGraph:
    def test_refuses_none_label(self):
        record = _pheme_record()
        record.primary_label = None
        with pytest.raises(ValueError, match="primary_label=None"):
            build_graph(record)

    def test_edge_index_and_edge_attr_shape_and_values(self):
        record = _pheme_record()
        data = build_graph(record)
        # root + 4 flat reactions -> 4 edges, all from root (index 0)
        assert data.edge_index.shape == (2, 4)
        assert data.edge_attr.shape == (4, 1)
        assert torch.all(data.edge_index[0] == 0)
        # every edge's dst is a distinct non-root node index (1..4)
        assert sorted(data.edge_index[1].tolist()) == [1, 2, 3, 4]

    def test_edge_attr_matches_child_relative_time(self):
        """Direct evidence edge_attr is genuinely wired to relative_time
        -- the Stage 1 notebook's core flagged mistake -- not just
        present-but-decorative."""
        record = _pheme_record()
        ordered = get_ordered_nodes(record)
        data = build_graph(record)
        for edge_idx in range(data.edge_index.shape[1]):
            dst = data.edge_index[1, edge_idx].item()
            expected_time = ordered[dst].relative_time
            assert data.edge_attr[edge_idx, 0].item() == pytest.approx(expected_time)

    def test_edge_attr_present_and_non_trivial(self):
        """Dedicated test: edge_attr must not be all-zero/constant --
        i.e. it must carry real, varying temporal information."""
        record = _pheme_record()
        data = build_graph(record)
        values = data.edge_attr.squeeze(1)
        assert values.numel() > 0
        assert not torch.all(values == 0)
        assert len(set(values.tolist())) > 1  # genuinely varying, not constant

    def test_y_from_primary_label(self):
        record = _pheme_record()
        data = build_graph(record)
        assert data.y.tolist() == [1]

    def test_zero_edge_cascade(self):
        record = _pheme_record()
        record.nodes = [n for n in record.nodes if n.parent_id is None]
        data = build_graph(record)
        assert data.edge_index.shape == (2, 0)
        assert data.edge_attr.shape == (0, 1)
        assert data.num_nodes == 1

    def test_x_row_count_mismatch_raises(self):
        record = _pheme_record()
        bad_x = torch.zeros((2, 384))  # record has 5 nodes, not 2
        with pytest.raises(ValueError, match="x has 2 rows"):
            build_graph(record, x=bad_x)

    def test_x_accepted_when_shape_matches(self):
        record = _pheme_record()
        ordered = get_ordered_nodes(record)
        good_x = torch.zeros((len(ordered), 384))
        data = build_graph(record, x=good_x)
        assert data.x.shape == (len(ordered), 384)

    def test_dangling_parent_id_raises(self):
        record = _pheme_record()
        record.nodes[1].parent_id = "does-not-exist-in-this-record"
        with pytest.raises(ValueError, match="not present among"):
            build_graph(record)


# ---------------------------------------------------------------------
# node_features.py
# ---------------------------------------------------------------------


class TestStructuralFeatureVector:
    def test_shape_and_values(self):
        record = _twitter_record()
        ordered = get_ordered_nodes(record)
        non_root = next(n for n in ordered if n.text is None)
        depth_of, out_degree_of = _compute_depths_and_out_degrees(ordered)
        vector = _structural_feature_vector(
            non_root, depth_of[non_root.node_id], out_degree_of[non_root.node_id]
        )
        assert vector.shape == (3,)
        assert vector[0].item() == depth_of[non_root.node_id]
        assert vector[2].item() == out_degree_of[non_root.node_id]

    def test_padding_preserves_first_three_values_and_zeros_rest(self):
        vector = torch.tensor([2.0, 1.5, 3.0])
        padded = _pad_to_embedding_dim(vector)
        assert padded.shape == (EMBEDDING_DIM,)
        assert padded[:3].tolist() == pytest.approx([2.0, 1.5, 3.0])
        assert torch.all(padded[3:] == 0)


class TestComputeDepthsAndOutDegrees:
    def test_disconnected_subtree_raises_clearly(self):
        """Confirmed real occurrence in Twitter15/16 (2026-08-05
        full-dataset validation): twitter_parser.py's own documented
        'unresolved_parent_edges' case -- a node whose stated parent IS
        present somewhere in the file (so builder.py's own referential-
        integrity check passes) but forms a disconnected sub-tree never
        attached to the cascade's true root. This must be caught via
        root-reachability, not left to surface as a bare, unformatted
        KeyError from an unassigned depth."""
        record = _twitter_record()
        ordered = get_ordered_nodes(record)
        # Detach two nodes into their own disconnected mini-tree: make the
        # second-to-last node its own "local root" (parent points to the
        # last node, which in turn points to the second-to-last node --
        # a 2-cycle, fully disconnected from the real root).
        a, b = ordered[-2], ordered[-1]
        a.parent_id = b.node_id
        b.parent_id = a.node_id
        with pytest.raises(ValueError, match="not reachable from the root"):
            _compute_depths_and_out_degrees(ordered)

    def test_dangling_parent_id_raises_clearly(self):
        """Confirmed real occurrence in the full PHEME archive (not
        hypothetical): structure.json declares a reply-tree node whose
        own reaction JSON was never collected (e.g. a deleted
        intermediate tweet), so a child node's parent_id points to an
        ID absent from the record's own nodes. Must raise a clear,
        actionable ValueError -- not a bare KeyError -- mirroring
        builder.build_graph()'s existing referential-integrity check."""
        record = _pheme_record()
        record.nodes[1].parent_id = "does-not-exist-in-this-record"
        ordered = get_ordered_nodes(record)
        with pytest.raises(ValueError, match="not present among this record's own nodes"):
            _compute_depths_and_out_degrees(ordered)

    def test_flat_pheme_star(self):
        record = _pheme_record()
        ordered = get_ordered_nodes(record)
        depth_of, out_degree_of = _compute_depths_and_out_degrees(ordered)
        root = next(n for n in ordered if n.parent_id is None)
        assert depth_of[root.node_id] == 0
        assert out_degree_of[root.node_id] == 4  # 4 direct reactions
        for n in ordered:
            if n.parent_id is not None:
                assert depth_of[n.node_id] == 1  # flat: every reaction is depth 1


class TestComputeFeatureMatrix:
    def test_pheme_all_nodes_use_real_embeddings(self):
        """Direct evidence for the text-vs-structural clarification:
        PHEME's non-root reaction nodes have real text (full coverage,
        README Section 3.2), so ALL rows here must come from the
        embedding lookup, none from the structural/padding path."""
        record = _pheme_record()
        ordered = get_ordered_nodes(record)
        assert all(n.text is not None for n in ordered)  # confirms the premise
        lookup = {n.node_id: torch.full((EMBEDDING_DIM,), 9.0) for n in ordered}
        matrix = compute_feature_matrix(record, lookup)
        assert matrix.shape == (len(ordered), EMBEDDING_DIM)
        assert torch.all(matrix == 9.0)

    def test_missing_embedding_raises(self):
        record = _pheme_record()
        with pytest.raises(KeyError, match="no entry in embedding_lookup"):
            compute_feature_matrix(record, {})

    def test_mixed_cascade_root_vs_nonroot_differentiation(self):
        """Dedicated test: for a mixed cascade (real text root +
        text-less replies, the genuine Twitter15/16 case), the root row
        must be the supplied real embedding and every non-root row must
        be the zero-padded structural vector -- not the other way
        around, and not both collapsing to the same thing."""
        record = _twitter_record()
        ordered = get_ordered_nodes(record)
        root = ordered[0]
        assert root.parent_id is None and root.text is not None
        non_root_nodes = ordered[1:]
        assert all(n.text is None for n in non_root_nodes)  # confirms the premise

        fake_embedding = torch.full((EMBEDDING_DIM,), 7.0)
        lookup = {root.node_id: fake_embedding}
        matrix = compute_feature_matrix(record, lookup)

        assert matrix.shape == (len(ordered), EMBEDDING_DIM)
        assert torch.all(matrix[0] == 7.0)  # root: the real embedding, verbatim
        for row_idx in range(1, len(ordered)):
            row = matrix[row_idx]
            assert not torch.all(row == 7.0)  # never the root's embedding
            assert torch.all(row[3:] == 0)  # padded tail
            assert not torch.all(row[:3] == 0)  # real structural values present
