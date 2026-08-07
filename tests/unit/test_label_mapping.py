"""
Unit tests for src/datasets/label_mapping.py (README Section 7.3).

This is flagged in the README as the most important single test in the
pipeline -- every downstream dataset parser depends on this module being
correct. Covers every branch of `pheme_raw_to_native_label` (including the
documented contradictory case and confirmed real mixed int/string field
types), and `map_to_primary_binary` for all four core datasets, with
explicit attention to the non-rumor-included-vs-unverified-excluded
distinction.
"""

import pytest

from src.datasets.label_mapping import (
    map_to_primary_binary,
    pheme_raw_to_native_label,
    pheme_raw_to_native_label_or_raise,
)


# ---------------------------------------------------------------------------
# pheme_raw_to_native_label
# ---------------------------------------------------------------------------

class TestPhemeRawToNativeLabel:
    # --- both keys present, all four documented value combinations,
    #     each exercised with int, string, and mixed int/string types,
    #     since the acquired PHEME archive was directly confirmed to mix
    #     both across real threads (README Section 3.2). ---

    @pytest.mark.parametrize(
        "misinformation, true",
        [
            (0, 1), ("0", "1"), (0, "1"), ("0", 1),
        ],
    )
    def test_misinfo0_true1_maps_to_true(self, misinformation, true):
        annotation = {"misinformation": misinformation, "true": true}
        assert pheme_raw_to_native_label(annotation) == "true"

    @pytest.mark.parametrize(
        "misinformation, true",
        [
            (0, 0), ("0", "0"), (0, "0"), ("0", 0),
        ],
    )
    def test_misinfo0_true0_maps_to_unverified(self, misinformation, true):
        annotation = {"misinformation": misinformation, "true": true}
        assert pheme_raw_to_native_label(annotation) == "unverified"

    @pytest.mark.parametrize(
        "misinformation, true",
        [
            (1, 0), ("1", "0"), (1, "0"), ("1", 0),
        ],
    )
    def test_misinfo1_true0_maps_to_false(self, misinformation, true):
        annotation = {"misinformation": misinformation, "true": true}
        assert pheme_raw_to_native_label(annotation) == "false"

    @pytest.mark.parametrize(
        "misinformation, true",
        [
            (1, 1), ("1", "1"), (1, "1"), ("1", 1),
        ],
    )
    def test_misinfo1_true1_contradictory_case_returns_none(
        self, misinformation, true, capsys
    ):
        """The documented contradictory case: both fields say '1'. The
        original script prints a warning and returns None -- this test
        asserts both the return value AND that the diagnostic prints are
        preserved unchanged, not silently dropped or altered."""
        annotation = {"misinformation": misinformation, "true": true}
        result = pheme_raw_to_native_label(annotation)
        assert result is None

        captured = capsys.readouterr()
        assert "OMG! They both are 1!" in captured.out
        assert str(misinformation) in captured.out
        assert str(true) in captured.out

    # --- only `misinformation` present (no `true` key at all) ---

    @pytest.mark.parametrize("misinformation", [0, "0"])
    def test_misinfo_only_zero_maps_to_unverified(self, misinformation):
        annotation = {"misinformation": misinformation}
        assert pheme_raw_to_native_label(annotation) == "unverified"

    @pytest.mark.parametrize("misinformation", [1, "1"])
    def test_misinfo_only_one_maps_to_false(self, misinformation):
        annotation = {"misinformation": misinformation}
        assert pheme_raw_to_native_label(annotation) == "false"

    # --- only `true` present (no `misinformation` key at all) ---

    def test_true_only_no_misinformation_returns_none(self, capsys):
        annotation = {"true": 1}
        result = pheme_raw_to_native_label(annotation)
        assert result is None
        captured = capsys.readouterr()
        assert "Has true not misinformation" in captured.out

    # --- neither key present ---

    def test_no_annotation_keys_returns_none(self, capsys):
        annotation = {}
        result = pheme_raw_to_native_label(annotation)
        assert result is None
        captured = capsys.readouterr()
        assert "No annotations" in captured.out

    def test_no_annotation_keys_ignores_unrelated_keys(self, capsys):
        """A real annotation.json also carries fields like `category`,
        `is_rumour`, `links`, `is_turnaround` (README Section 3.2) --
        confirm their presence alone does not satisfy the misinformation/
        true branches."""
        annotation = {"is_rumour": "nonrumour", "category": "some story"}
        result = pheme_raw_to_native_label(annotation)
        assert result is None
        captured = capsys.readouterr()
        assert "No annotations" in captured.out


# ---------------------------------------------------------------------------
# pheme_raw_to_native_label_or_raise -- the call-site safeguard
# ---------------------------------------------------------------------------

class TestPhemeRawToNativeLabelOrRaise:
    def test_normal_cases_pass_through_unchanged(self):
        """The wrapper must not change behaviour for any input the raw
        function already handles correctly."""
        assert pheme_raw_to_native_label_or_raise(
            {"misinformation": 0, "true": 1}, thread_id="552783238415265792"
        ) == "true"
        assert pheme_raw_to_native_label_or_raise(
            {"misinformation": 1, "true": 1}, thread_id="552783238415265792"
        ) is None  # the documented contradictory case, still returns None

    def test_out_of_range_value_raises_undiagnosable_error_when_unwrapped(self):
        """First, prove the failure mode is real: calling the RAW function
        directly with an out-of-range value actually raises a bare
        UnboundLocalError with no context -- confirming the wrapper is
        guarding against a genuine failure, not a hypothetical one."""
        with pytest.raises(UnboundLocalError):
            pheme_raw_to_native_label({"misinformation": 2, "true": 0})

    def test_out_of_range_value_raises_clear_diagnosable_error(self):
        """The wrapper must convert that same bare UnboundLocalError into a
        clear, actionable ValueError naming the thread and raw values."""
        with pytest.raises(ValueError) as exc_info:
            pheme_raw_to_native_label_or_raise(
                {"misinformation": 2, "true": 0}, thread_id="999999999999999999"
            )
        message = str(exc_info.value)
        assert "999999999999999999" in message
        assert "misinformation=2" in message
        assert "true=0" in message
        assert "manual review" in message

    def test_out_of_range_on_misinfo_only_branch_also_raises_diagnosably(self):
        """The unhandled combination can also occur on the misinfo-only
        branch (e.g. misinformation=5, no 'true' key) -- confirm the
        wrapper catches that path too, not just the four-way branch."""
        with pytest.raises(UnboundLocalError):
            pheme_raw_to_native_label({"misinformation": 5})

        with pytest.raises(ValueError) as exc_info:
            pheme_raw_to_native_label_or_raise(
                {"misinformation": 5}, thread_id="123"
            )
        assert "123" in str(exc_info.value)
        assert "misinformation=5" in str(exc_info.value)


# ---------------------------------------------------------------------------
# map_to_primary_binary
# ---------------------------------------------------------------------------

# --- MuMiN: REMOVED FROM ACTIVE SCOPE (2026-07-08, README Stage Log) ---
# The original passing tests for MuMiN's mapping are preserved below,
# commented out, not deleted. Do not uncomment without first re-adding
# MuMiN to the active scope in README Section 3 and un-commenting the
# corresponding branch in src/datasets/label_mapping.py.
#
# class TestMapToPrimaryBinaryMuMiN:
#     def test_misinformation_maps_to_1(self):
#         assert map_to_primary_binary("mumin", "misinformation") == 1
#
#     def test_factual_maps_to_0(self):
#         assert map_to_primary_binary("mumin", "factual") == 0
#
#     def test_case_insensitive(self):
#         assert map_to_primary_binary("MuMiN", "MISINFORMATION") == 1
#
#     def test_unrecognised_label_raises(self):
#         with pytest.raises(ValueError):
#             map_to_primary_binary("mumin", "not-a-real-label")


class TestMapToPrimaryBinaryMuMiNDisabled:
    """MuMiN is deliberately excluded from active scope (2026-07-08) --
    this replaces the commented-out TestMapToPrimaryBinaryMuMiN above,
    confirming the exclusion raises clearly rather than silently mapping
    or falling through to the generic 'unknown dataset' error."""

    def test_mumin_raises_deliberate_exclusion_error(self):
        with pytest.raises(ValueError, match="not in the active core dataset set"):
            map_to_primary_binary("mumin", "misinformation")


class TestMapToPrimaryBinaryPheme:
    def test_true_maps_to_not_misinformation(self):
        assert map_to_primary_binary("pheme", "true") == 0

    def test_false_maps_to_misinformation(self):
        assert map_to_primary_binary("pheme", "false") == 1

    def test_unverified_is_excluded_not_mapped(self):
        """The crux case: unverified must be None (excluded), not 0 or 1."""
        assert map_to_primary_binary("pheme", "unverified") is None

    def test_non_rumor_is_included_as_not_misinformation(self):
        """Added alongside the PHEME parser: non-rumour threads (4,023 of
        them in the acquired archive, README Section 3.2) need a primary-
        binary mapping too, not just rumour-thread veracity. Must be 0
        (included), not None -- a thread that was never a rumour is not
        misinformation, and must not be conflated with 'unverified'."""
        assert map_to_primary_binary("pheme", "non-rumor") == 0

    def test_case_insensitive(self):
        assert map_to_primary_binary("PHEME", "FALSE") == 1

    def test_unrecognised_label_raises(self):
        with pytest.raises(ValueError):
            map_to_primary_binary("pheme", "maybe")


class TestMapToPrimaryBinaryTwitter:
    @pytest.mark.parametrize("dataset", ["twitter15", "twitter16"])
    def test_non_rumor_is_included_as_not_misinformation(self, dataset):
        """The specific easy-to-get-wrong case flagged in the review:
        'non-rumor' must map to 0 (included, not misinformation) -- it
        must NOT be excluded (None) the way 'unverified' is. Conflating
        the two would silently shrink the dataset and bias results."""
        assert map_to_primary_binary(dataset, "non-rumor") == 0

    @pytest.mark.parametrize("dataset", ["twitter15", "twitter16"])
    def test_true_maps_to_not_misinformation(self, dataset):
        assert map_to_primary_binary(dataset, "true") == 0

    @pytest.mark.parametrize("dataset", ["twitter15", "twitter16"])
    def test_false_maps_to_misinformation(self, dataset):
        assert map_to_primary_binary(dataset, "false") == 1

    @pytest.mark.parametrize("dataset", ["twitter15", "twitter16"])
    def test_unverified_is_excluded_not_mapped(self, dataset):
        """Twitter15/16's 'unverified' must be excluded (None), exactly
        like PHEME's, and distinctly from 'non-rumor' above."""
        assert map_to_primary_binary(dataset, "unverified") is None

    def test_case_insensitive(self):
        assert map_to_primary_binary("Twitter15", "NON-RUMOR") == 0

    @pytest.mark.parametrize("dataset", ["twitter15", "twitter16"])
    def test_unrecognised_label_raises(self, dataset):
        with pytest.raises(ValueError):
            map_to_primary_binary(dataset, "half-true")


class TestMapToPrimaryBinaryErrorHandling:
    def test_unknown_dataset_raises(self):
        with pytest.raises(ValueError):
            map_to_primary_binary("some-other-dataset", "true")

    def test_none_native_label_raises_typeerror(self):
        """None must never be silently treated as a valid label -- it
        signals 'no label could be derived at all' (e.g. PHEME's
        contradictory/missing-annotation cases), which is a different,
        data-quality exclusion from a legitimately 'unverified' label
        excluded by design. Callers must distinguish the two."""
        with pytest.raises(TypeError):
            map_to_primary_binary("pheme", None)

    def test_none_native_label_raises_for_every_dataset(self):
        for dataset in ("mumin", "pheme", "twitter15", "twitter16"):
            with pytest.raises(TypeError):
                map_to_primary_binary(dataset, None)


# ---------------------------------------------------------------------------
# End-to-end: pheme_raw_to_native_label feeding directly into
# map_to_primary_binary, mirroring how a real parser will chain them.
# ---------------------------------------------------------------------------

class TestPhemeEndToEndChaining:
    def test_true_case_chains_to_0(self):
        annotation = {"misinformation": 0, "true": 1}
        native = pheme_raw_to_native_label(annotation)
        assert map_to_primary_binary("pheme", native) == 0

    def test_false_case_chains_to_1(self):
        annotation = {"misinformation": "1", "true": "0"}
        native = pheme_raw_to_native_label(annotation)
        assert map_to_primary_binary("pheme", native) == 1

    def test_unverified_case_chains_to_none(self):
        annotation = {"misinformation": 0, "true": 0}
        native = pheme_raw_to_native_label(annotation)
        assert map_to_primary_binary("pheme", native) is None

    def test_contradictory_case_must_not_be_chained_directly(self):
        """A parser must check for None from pheme_raw_to_native_label
        BEFORE calling map_to_primary_binary -- chaining it directly must
        raise, not silently succeed, so this failure mode can't slip
        through unnoticed in real parser code."""
        annotation = {"misinformation": 1, "true": 1}
        native = pheme_raw_to_native_label(annotation)
        assert native is None
        with pytest.raises(TypeError):
            map_to_primary_binary("pheme", native)
