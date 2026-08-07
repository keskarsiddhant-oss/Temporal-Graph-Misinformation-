"""
Unit tests for src/datasets/twitter_parser.py (README Section 7.3).

Uses small REAL data, not synthetic fixtures -- four real Twitter15 claims
(one per label class: non-rumor, false, true, unverified) and one real
Twitter16 claim, copied directly from the acquired archive
(`data/raw/twitter1516/`) into `tests/fixtures/twitter1516/`, chosen as
the smallest real tree files per class for manageable fixture size while
still being genuine data, not constructed.
"""

from pathlib import Path

import pytest

from src.datasets.twitter_parser import parse_claim, parse_dataset

FIXTURES_ROOT = Path(__file__).parent.parent / "fixtures" / "twitter1516"


class TestParseClaimNonRumor:
    """692376812022792196 (twitter15): real non-rumor claim, 233-line tree."""

    CLAIM_ID = "692376812022792196"
    TREE_PATH = FIXTURES_ROOT / "twitter15" / "tree" / f"{CLAIM_ID}.txt"

    def test_root_node_has_text(self):
        record = parse_claim(
            self.CLAIM_ID, self.TREE_PATH, "non-rumor", "some real source text", "twitter15"
        )
        root = next(n for n in record.nodes if n.parent_id is None)
        # node_id is a composite "uid:tid" key (not bare tid) -- see the
        # twitter_parser module docstring for why bare tid is not unique
        # in these tree files. The tid portion must still match the claim.
        assert root.node_id.endswith(f":{self.CLAIM_ID}")
        assert root.relative_time == 0.0
        assert root.text == "some real source text"

    def test_non_root_nodes_have_no_text(self):
        """The explicit text/no-text handoff: every non-root node must
        get text=None, not an empty string or anything else, so the
        downstream structural/positional feature path (Section 2.1, Q2)
        is triggered correctly."""
        record = parse_claim(
            self.CLAIM_ID, self.TREE_PATH, "non-rumor", "some real source text", "twitter15"
        )
        non_root = [n for n in record.nodes if n.parent_id is not None]
        assert len(non_root) > 0  # this real tree does have replies
        assert all(n.text is None for n in non_root)

    def test_native_and_primary_label(self):
        record = parse_claim(
            self.CLAIM_ID, self.TREE_PATH, "non-rumor", "text", "twitter15"
        )
        assert record.native_label == "non-rumor"
        assert record.primary_label == 0


class TestParseClaimFalse:
    """524317344730869760 (twitter15): real false claim, 97-line tree."""

    CLAIM_ID = "524317344730869760"
    TREE_PATH = FIXTURES_ROOT / "twitter15" / "tree" / f"{CLAIM_ID}.txt"

    def test_native_and_primary_label(self):
        record = parse_claim(self.CLAIM_ID, self.TREE_PATH, "false", "text", "twitter15")
        assert record.native_label == "false"
        assert record.primary_label == 1


class TestParseClaimTrue:
    """407159686786732032 (twitter15): real true claim, 90-line tree."""

    CLAIM_ID = "407159686786732032"
    TREE_PATH = FIXTURES_ROOT / "twitter15" / "tree" / f"{CLAIM_ID}.txt"

    def test_native_and_primary_label(self):
        record = parse_claim(self.CLAIM_ID, self.TREE_PATH, "true", "text", "twitter15")
        assert record.native_label == "true"
        assert record.primary_label == 0


class TestParseClaimUnverified:
    """576513463738109954 (twitter15): real unverified claim, 56-line tree."""

    CLAIM_ID = "576513463738109954"
    TREE_PATH = FIXTURES_ROOT / "twitter15" / "tree" / f"{CLAIM_ID}.txt"

    def test_native_label(self):
        record = parse_claim(self.CLAIM_ID, self.TREE_PATH, "unverified", "text", "twitter15")
        assert record.native_label == "unverified"

    def test_primary_label_is_excluded(self):
        """The crux case, at the parser level: unverified must produce
        primary_label=None, not a force-mapped 0 or 1."""
        record = parse_claim(self.CLAIM_ID, self.TREE_PATH, "unverified", "text", "twitter15")
        assert record.primary_label is None


class TestParseClaimTwitter16:
    """626897206717624320 (twitter16): confirms the SAME parser code
    works for twitter16, not just twitter15 -- real false claim."""

    CLAIM_ID = "626897206717624320"
    TREE_PATH = FIXTURES_ROOT / "twitter16" / "tree" / f"{CLAIM_ID}.txt"

    def test_native_and_primary_label(self):
        record = parse_claim(self.CLAIM_ID, self.TREE_PATH, "false", "text", "twitter16")
        assert record.dataset == "twitter16"
        assert record.native_label == "false"
        assert record.primary_label == 1


class TestTreeStructureAndTimestamps:
    """Structural properties checked against the real non-rumor fixture."""

    CLAIM_ID = "692376812022792196"
    TREE_PATH = FIXTURES_ROOT / "twitter15" / "tree" / f"{CLAIM_ID}.txt"

    def test_relative_times_are_nonnegative_seconds(self):
        record = parse_claim(self.CLAIM_ID, self.TREE_PATH, "non-rumor", "t", "twitter15")
        assert all(n.relative_time >= 0 for n in record.nodes)

    def test_every_non_root_node_has_a_parent_in_the_tree(self):
        record = parse_claim(self.CLAIM_ID, self.TREE_PATH, "non-rumor", "t", "twitter15")
        node_ids = {n.node_id for n in record.nodes}
        for n in record.nodes:
            if n.parent_id is not None:
                assert n.parent_id in node_ids

    def test_no_duplicate_node_ids(self):
        record = parse_claim(self.CLAIM_ID, self.TREE_PATH, "non-rumor", "t", "twitter15")
        node_ids = [n.node_id for n in record.nodes]
        assert len(node_ids) == len(set(node_ids))

    def test_retweet_cascade_is_not_collapsed_by_shared_tid(self):
        """Regression test for the exact real-data discovery that first
        broke this parser: this claim's real tree has 232 retweet edges
        but only 9 distinct `tid` values across them (retweets reuse the
        root's tid). If node identity were bare tid, this cascade would
        collapse to ~9 nodes instead of the real 233 (root + 232). This
        confirms the "uid:tid" composite key prevents that collapse."""
        record = parse_claim(self.CLAIM_ID, self.TREE_PATH, "non-rumor", "t", "twitter15")
        assert len(record.nodes) == 233  # 1 root + 232 real retweet edges
        distinct_tids = {n.node_id.split(":", 1)[1] for n in record.nodes}
        assert len(distinct_tids) == 9  # confirms the tid-collapse risk was real


class TestParseClaimRaisesOnMissingRootMarker:
    def test_missing_root_marker_raises(self, tmp_path):
        tree_path = tmp_path / "999.txt"
        tree_path.write_text(
            "['1', '999', '0.0']->['2', '1000', '0.5']\n"
        )
        with pytest.raises(ValueError, match="expected synthetic ROOT edge"):
            parse_claim("999", tree_path, "false", "text", "twitter15")


class TestUnresolvedParentEdgeIsFlaggedNotSilent:
    """Constructed case (real data never exercised this, per the
    full-archive validation below) -- a tree where an edge references a
    parent that hasn't appeared earlier in the file. Must be flagged, not
    silently accepted or silently dropped."""

    def test_out_of_order_parent_is_logged(self, tmp_path, capsys):
        tree_path = tmp_path / "1.txt"
        tree_path.write_text(
            "['ROOT', 'ROOT', '0.0']->['1', '1', '0.0']\n"
            # references parent tid '2', which is never defined as a node
            "['2', '2', '0.5']->['3', '3', '1.0']\n"
        )
        record = parse_claim("1", tree_path, "false", "text", "twitter15")
        captured = capsys.readouterr()
        assert "not well-formed" in captured.out
        assert "2:2" in captured.out  # the unresolved parent's composite key
        # node is still included despite the anomaly
        assert any(n.node_id == "3:3" for n in record.nodes)


class TestParseDataset:
    def test_parses_all_four_fixture_claims(self):
        records = parse_dataset(FIXTURES_ROOT / "twitter15", "twitter15")
        cascade_ids = {r.cascade_id for r in records}
        assert cascade_ids == {
            "692376812022792196",
            "524317344730869760",
            "407159686786732032",
            "576513463738109954",
        }

    def test_parses_twitter16_fixture(self):
        records = parse_dataset(FIXTURES_ROOT / "twitter16", "twitter16")
        assert len(records) == 1
        assert records[0].dataset == "twitter16"

    def test_invalid_dataset_name_raises(self):
        with pytest.raises(ValueError):
            parse_dataset(FIXTURES_ROOT / "twitter15", "twitter17")

    def test_unexpected_label_is_flagged_and_claim_skipped(self, tmp_path, capsys):
        dataset_dir = tmp_path / "toy"
        (dataset_dir / "tree").mkdir(parents=True)
        (dataset_dir / "label.txt").write_text("half-true:42\n")
        (dataset_dir / "source_tweets.txt").write_text("42\tsome text\n")
        (dataset_dir / "tree" / "42.txt").write_text(
            "['ROOT', 'ROOT', '0.0']->['1', '42', '0.0']\n"
        )
        records = parse_dataset(dataset_dir, "twitter15")
        captured = capsys.readouterr()
        assert "unexpected" in captured.out
        assert "half-true" in captured.out
        assert records == []  # skipped, not crashed, not silently mapped

    def test_missing_tree_file_is_flagged_and_claim_skipped(self, tmp_path, capsys):
        dataset_dir = tmp_path / "toy"
        (dataset_dir / "tree").mkdir(parents=True)
        (dataset_dir / "label.txt").write_text("false:42\n")
        (dataset_dir / "source_tweets.txt").write_text("42\tsome text\n")
        # no tree/42.txt written
        records = parse_dataset(dataset_dir, "twitter15")
        captured = capsys.readouterr()
        assert "no matching tree" in captured.out
        assert records == []

    def test_malformed_tree_skips_that_claim_but_continues_the_corpus(self, tmp_path, capsys):
        """Regression test for a genuine real-data anomaly found on the
        full Twitter15 archive (2026-07-08): claim '689719109785907200's
        real tree file does not root at its own claim ID at all -- it is
        rooted at a DIFFERENT valid claim's tweet ID, with a broken
        self-loop and negative relative-time offsets (likely a
        data-assembly bug in the original release). parse_dataset must
        skip that one claim, loudly, and still successfully parse every
        other claim in the corpus -- not abort the whole run."""
        dataset_dir = tmp_path / "toy"
        (dataset_dir / "tree").mkdir(parents=True)
        (dataset_dir / "label.txt").write_text(
            "non-rumor:1\nfalse:2\n"
        )
        (dataset_dir / "source_tweets.txt").write_text(
            "1\tgood claim text\n2\tanother good claim text\n"
        )
        # Claim 1: malformed, rooted at a foreign ID with a self-loop and
        # negative time, mirroring the real discovered anomaly exactly.
        (dataset_dir / "tree" / "1.txt").write_text(
            "['999', '999999', '-10.0']->['999', '999999', '-10.0']\n"
            "['999', '999999', '-10.0']->['888', '888888', '-5.0']\n"
        )
        # Claim 2: well-formed.
        (dataset_dir / "tree" / "2.txt").write_text(
            "['ROOT', 'ROOT', '0.0']->['1', '2', '0.0']\n"
        )
        records = parse_dataset(dataset_dir, "twitter15")
        captured = capsys.readouterr()
        assert "skipping claim '1'" in captured.out
        assert len(records) == 1
        assert records[0].cascade_id == "2"
