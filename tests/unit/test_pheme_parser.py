"""
Unit tests for src/datasets/pheme_parser.py (README Section 7.3).

Uses small REAL data, not synthetic fixtures -- four actual threads copied
directly from the acquired PHEME archive (`data/raw/pheme/`) into
`tests/fixtures/pheme/`, chosen to cover the false/true/unverified/
non-rumour cases with genuinely varied structure (a star topology and a
reply chain), per the same discipline already applied to label_mapping.py
and planned for the Section 7.3 smoke tests.
"""

import json
from pathlib import Path

import pytest

from src.datasets.pheme_parser import parse_all_events, parse_event, parse_thread

FIXTURES_ROOT = (
    Path(__file__).parent.parent / "fixtures" / "pheme" / "all-rnr-annotated-threads"
)


class TestParseThreadFalse:
    """521358118597689344 (ebola-essien): real thread, misinformation-only
    annotation (no 'true' key) -> "false", 4 direct-reply reactions."""

    THREAD_DIR = (
        FIXTURES_ROOT / "ebola-essien-all-rnr-threads" / "rumours"
        / "521358118597689344"
    )

    def test_root_node(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=True)
        root = next(n for n in record.nodes if n.parent_id is None)
        assert root.node_id == "521358118597689344"
        assert root.relative_time == 0.0
        assert root.text is not None
        assert "Ebola" in root.text

    def test_reaction_count_and_structure(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=True)
        assert len(record.nodes) == 1 + 4  # root + 4 reactions
        reactions = [n for n in record.nodes if n.parent_id is not None]
        assert len(reactions) == 4
        # every reaction in this thread replies directly to the root
        # (confirmed via structure.json: a flat star, no nested replies)
        assert all(n.parent_id == "521358118597689344" for n in reactions)

    def test_relative_time_is_nonnegative_and_ordered_by_arrival(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=True)
        reactions = sorted(
            (n for n in record.nodes if n.parent_id is not None),
            key=lambda n: n.relative_time,
        )
        assert all(n.relative_time >= 0 for n in reactions)
        # real confirmed order from created_at inspection: replies arrive
        # 5.5, 7.1, 14.0, 91.7 minutes after the root (~331, 426, 840, 5504s)
        assert reactions[0].relative_time < reactions[-1].relative_time

    def test_native_and_primary_label(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=True)
        assert record.native_label == "false"
        assert record.primary_label == 1  # misinformation

    def test_all_reaction_text_present(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=True)
        for n in record.nodes:
            assert n.text is not None  # PHEME has full text everywhere


class TestParseThreadTrue:
    """580347961256837120 (germanwings-crash): misinformation=0,true=1 ->
    "true", 3 direct-reply reactions."""

    THREAD_DIR = (
        FIXTURES_ROOT / "germanwings-crash-all-rnr-threads" / "rumours"
        / "580347961256837120"
    )

    def test_native_and_primary_label(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=True)
        assert record.native_label == "true"
        assert record.primary_label == 0  # not misinformation

    def test_reaction_count(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=True)
        assert len(record.nodes) == 1 + 3


class TestParseThreadUnverified:
    """580320329203093504 (germanwings-crash): misinformation=0,true=0 ->
    "unverified", excluded from the primary metric."""

    THREAD_DIR = (
        FIXTURES_ROOT / "germanwings-crash-all-rnr-threads" / "rumours"
        / "580320329203093504"
    )

    def test_native_label(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=True)
        assert record.native_label == "unverified"

    def test_primary_label_is_excluded(self):
        """The crux case, at the parser level: unverified must produce
        primary_label=None, not a force-mapped 0 or 1."""
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=True)
        assert record.primary_label is None


class TestParseThreadNonRumour:
    """580322102307373056 (germanwings-crash, non-rumours/): a normal
    is_rumour="nonrumour" thread, star topology, 3 direct-reply reactions."""

    THREAD_DIR = (
        FIXTURES_ROOT / "germanwings-crash-all-rnr-threads" / "non-rumours"
        / "580322102307373056"
    )

    def test_native_and_primary_label(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=False)
        assert record.native_label == "non-rumor"
        assert record.primary_label == 0  # included, not excluded

    def test_reaction_count(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=False)
        assert len(record.nodes) == 1 + 3


class TestParseThreadNonRumourUnclear:
    """580319983676313601 (germanwings-crash, non-rumours/) is, by direct
    inspection of the full acquired archive, the SINGLE thread out of
    4,023 non-rumour threads whose is_rumour value is "unclear" rather
    than the expected "nonrumour" (discovered while building this test
    fixture, not previously documented -- see README Section 3.2). Also
    exercises a real reply CHAIN (not a star): root -> reply -> reply ->
    reply, so this fixture covers multi-level structure.json flattening
    at the same time.
    """

    THREAD_DIR = (
        FIXTURES_ROOT / "germanwings-crash-all-rnr-threads" / "non-rumours"
        / "580319983676313601"
    )

    def test_unclear_is_excluded_not_silently_treated_as_nonrumour(self):
        """The real edge case this parser must not get wrong: 'unclear'
        must produce native_label=None (excluded), not be silently
        folded into 'non-rumor'."""
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=False)
        assert record.native_label is None
        assert record.primary_label is None

    def test_unclear_case_prints_a_diagnostic_warning(self, capsys):
        parse_thread(self.THREAD_DIR, is_rumour_dir=False)
        captured = capsys.readouterr()
        assert "580319983676313601" in captured.out
        assert "unclear" in captured.out

    def test_multilevel_chain_parent_ids(self):
        """Confirms the parser follows the real nested chain
        580319983676313601 -> 580322851850461184 -> 580323127089082368 ->
        580325737619685377, not just root-level replies."""
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=False)
        by_id = {n.node_id: n for n in record.nodes}
        assert by_id["580322851850461184"].parent_id == "580319983676313601"
        assert by_id["580323127089082368"].parent_id == "580322851850461184"
        assert by_id["580325737619685377"].parent_id == "580323127089082368"

    def test_relative_time_increases_down_the_chain(self):
        record = parse_thread(self.THREAD_DIR, is_rumour_dir=False)
        by_id = {n.node_id: n for n in record.nodes}
        t1 = by_id["580322851850461184"].relative_time
        t2 = by_id["580323127089082368"].relative_time
        t3 = by_id["580325737619685377"].relative_time
        assert 0 < t1 < t2 < t3


class TestParseEventAndAllEvents:
    def test_parse_event_covers_both_rumours_and_non_rumours(self):
        event_dir = FIXTURES_ROOT / "germanwings-crash-all-rnr-threads"
        records = parse_event(event_dir)
        cascade_ids = {r.cascade_id for r in records}
        assert "580347961256837120" in cascade_ids  # true, rumours/
        assert "580320329203093504" in cascade_ids  # unverified, rumours/
        assert "580322102307373056" in cascade_ids  # non-rumor, non-rumours/
        assert "580319983676313601" in cascade_ids  # unclear, non-rumours/
        assert len(records) == 4

    def test_parse_all_events_covers_both_fixture_events(self):
        records = parse_all_events(FIXTURES_ROOT)
        cascade_ids = {r.cascade_id for r in records}
        assert "521358118597689344" in cascade_ids  # ebola-essien
        assert "580347961256837120" in cascade_ids  # germanwings-crash
        assert len(records) == 5  # 1 (ebola-essien) + 4 (germanwings-crash)


class TestStructureVsInReplyToCrossCheck:
    """
    Every real thread inspected so far (all fixtures above, plus the
    broader archive scan in README Section 3.2) has its two parent-child
    encodings -- structure.json and in_reply_to_status_id -- agreeing. No
    real disagreement has been observed. This test therefore constructs a
    thread where they deliberately disagree, to confirm the cross-check
    and its warning actually fire if such a case is ever encountered on
    the full 6,425-thread dataset -- an internal safety mechanism, tested
    directly rather than left unverified because real data hasn't
    exercised it.
    """

    def _build_thread(self, tmp_path):
        thread_dir = tmp_path / "100"
        (thread_dir / "source-tweets").mkdir(parents=True)
        (thread_dir / "reactions").mkdir()

        (thread_dir / "source-tweets" / "100.json").write_text(json.dumps({
            "id": 100, "created_at": "Wed Jan 07 11:00:00 +0000 2015", "text": "root",
        }))
        # in_reply_to_status_id says this reaction replies to the root (100),
        # but structure.json (below) nests it under a different node (200)
        # -- a deliberate, constructed disagreement.
        (thread_dir / "reactions" / "300.json").write_text(json.dumps({
            "id": 300, "in_reply_to_status_id": 100,
            "created_at": "Wed Jan 07 11:05:00 +0000 2015", "text": "reaction",
        }))
        (thread_dir / "structure.json").write_text(json.dumps(
            {"100": {"200": {"300": []}}}
        ))
        (thread_dir / "annotation.json").write_text('{"is_rumour": "nonrumour"}')
        return thread_dir

    def test_disagreement_is_logged(self, tmp_path, capsys):
        thread_dir = self._build_thread(tmp_path)
        parse_thread(thread_dir, is_rumour_dir=False)
        captured = capsys.readouterr()
        assert "disagree on parent" in captured.out
        assert "300" in captured.out

    def test_structure_json_wins_the_disagreement(self, tmp_path):
        thread_dir = self._build_thread(tmp_path)
        record = parse_thread(thread_dir, is_rumour_dir=False)
        node_300 = next(n for n in record.nodes if n.node_id == "300")
        # structure.json says 300's parent is 200, not 100 (in_reply_to's
        # claim) -- confirms structure.json's parent wins the fallback,
        # per the documented, deliberate precedence.
        assert node_300.parent_id == "200"


class TestParseThreadRaisesOnMalformedSourceTweets:
    def test_missing_source_tweet_raises(self, tmp_path):
        thread_dir = tmp_path / "999"
        (thread_dir / "source-tweets").mkdir(parents=True)
        (thread_dir / "reactions").mkdir()
        (thread_dir / "structure.json").write_text("{}")
        (thread_dir / "annotation.json").write_text('{"is_rumour": "nonrumour"}')
        with pytest.raises(ValueError, match="Expected exactly one source tweet"):
            parse_thread(thread_dir, is_rumour_dir=False)
