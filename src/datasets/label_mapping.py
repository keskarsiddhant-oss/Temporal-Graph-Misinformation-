"""
Label-taxonomy mapping (README Section 3.8, Section 7.2).

Single shared home for the two-layer label logic. Every dataset parser
calls into this module; none of them reimplement any part of it.

- `pheme_raw_to_native_label`: a faithful, behaviour-preserving port of the
  official PHEME veracity-annotation conversion script
  (`convert_veracity_annotations.py`, bundled with the "PHEME dataset for
  Rumour Detection and Veracity Classification" release,
  DOI 10.6084/m9.figshare.6392078.v1, acquired to
  `data/raw/pheme/convert_veracity_annotations.py`).

- `map_to_primary_binary`: the Section 3.8 mapping from each dataset's own
  native label to the primary cross-dataset binary metric (1 =
  misinformation, 0 = not misinformation), excluding `unverified` (and its
  Twitter15/16 equivalent) rather than force-mapping it either way.
"""

from __future__ import annotations


def pheme_raw_to_native_label(annotation: dict) -> str | None:
    """
    Faithful port of the official PHEME `convert_annotations` function,
    string-output branch only (this project has no use for its integer-coded
    alternative). Source, read directly from the acquired archive
    (`data/raw/pheme/convert_veracity_annotations.py`):

        def convert_annotations(annotation, string = True):
            if 'misinformation' in annotation.keys() and 'true'in annotation.keys():
                if int(annotation['misinformation'])==0 and int(annotation['true'])==0:
                    if string:
                        label = "unverified"
                    else:
                        label = 2
                elif int(annotation['misinformation'])==0 and int(annotation['true'])==1 :
                    if string:
                        label = "true"
                    else:
                        label = 1
                elif int(annotation['misinformation'])==1 and int(annotation['true'])==0 :
                    if string:
                        label = "false"
                    else:
                        label = 0
                elif int(annotation['misinformation'])==1 and int(annotation['true'])==1:
                    print ("OMG! They both are 1!")
                    print(annotation['misinformation'])
                    print(annotation['true'])
                    label = None

            elif 'misinformation' in annotation.keys() and 'true' not in annotation.keys():
                # all instances have misinfo label but don't have true label
                if int(annotation['misinformation'])==0:
                    if string:
                        label = "unverified"
                    else:
                        label = 2
                elif int(annotation['misinformation'])==1:
                    if string:
                        label = "false"
                    else:
                        label = 0

            elif 'true' in annotation.keys() and 'misinformation' not in annotation.keys():
                print ('Has true not misinformation')
                label = None
            else:
                print('No annotations')
                label = None

            return label

    Mapping of original branches to this port (in the same order):
      1. `misinformation` AND `true` present, both 0            -> "unverified"
      2. `misinformation` AND `true` present, misinfo=0,true=1  -> "true"
      3. `misinformation` AND `true` present, misinfo=1,true=0  -> "false"
      4. `misinformation` AND `true` present, both 1 (documented
         contradictory case)                                    -> None, with
         the same three diagnostic `print` calls preserved verbatim.
      5. Only `misinformation` present, ==0                     -> "unverified"
      6. Only `misinformation` present, ==1                     -> "false"
      7. Only `true` present (no `misinformation`)               -> None, with
         the same diagnostic `print` preserved verbatim.
      8. Neither key present                                     -> None, with
         the same diagnostic `print` preserved verbatim.

    `int(...)` casts on both fields are kept exactly as in the original,
    because the acquired PHEME archive was directly confirmed (README
    Section 3.2) to mix string ("0"/"1") and int (0/1) values for these
    fields across different threads -- this cast is load-bearing, not
    incidental, and removing it would change behaviour on real data.

    Deliberately NOT changed: if `misinformation`/`true` ever hold a value
    outside {0, 1} once cast to int, the original script has no `else`
    branch and falls through to `return label` with `label` unassigned,
    raising `UnboundLocalError`. This port preserves that exact absence of
    a catch-all rather than inventing more graceful behaviour the original
    does not have -- this is a deliberate faithfulness choice, not an
    oversight, per the instruction to reproduce the original script's
    actual behaviour rather than write an equivalent from scratch. No such
    out-of-range value has been observed in the acquired archive.
    """
    has_misinfo = "misinformation" in annotation
    has_true = "true" in annotation

    if has_misinfo and has_true:
        misinfo = int(annotation["misinformation"])
        true_ = int(annotation["true"])
        if misinfo == 0 and true_ == 0:
            label = "unverified"
        elif misinfo == 0 and true_ == 1:
            label = "true"
        elif misinfo == 1 and true_ == 0:
            label = "false"
        elif misinfo == 1 and true_ == 1:
            print("OMG! They both are 1!")
            print(annotation["misinformation"])
            print(annotation["true"])
            label = None
        # no else: matches the original's lack of a catch-all (see docstring)

    elif has_misinfo and not has_true:
        misinfo = int(annotation["misinformation"])
        if misinfo == 0:
            label = "unverified"
        elif misinfo == 1:
            label = "false"
        # no else: matches the original's lack of a catch-all (see docstring)

    elif has_true and not has_misinfo:
        print("Has true not misinformation")
        label = None

    else:
        print("No annotations")
        label = None

    return label


def pheme_raw_to_native_label_or_raise(annotation: dict, thread_id: str) -> str | None:
    """
    Call-site safeguard around `pheme_raw_to_native_label` (README Section
    3.2/7.3, Stage Log). `pheme_raw_to_native_label` is a deliberately
    unmodified port of the original PHEME script -- including its lack of
    a catch-all for `misinformation`/`true` values outside {0, 1}, which
    causes `label` to never be assigned and `return label` to raise a bare
    `UnboundLocalError` with no diagnostic context.

    `pheme_raw_to_native_label` itself must NOT be changed to add a
    catch-all -- that would stop it being a faithful, provably-unmodified
    reproduction of the original script's actual behaviour, bug included.
    Instead, the PHEME parser (once built) must call THIS wrapper, not the
    raw function directly: it invokes the original faithfully, and if that
    unhandled combination is ever actually hit on the full 6,425-thread
    PHEME dataset, converts the bare `UnboundLocalError` into a clear,
    actionable error naming the offending thread and its raw field values,
    so the full-dataset run fails loudly and diagnosably instead of
    crashing with an unlocalised stack trace.

    `thread_id` is the source-tweet ID the annotation belongs to (the
    directory name under `rumours/`/`non-rumours/`, Section 3.2) -- passed
    in by the caller so it can be included in the error message, since
    `pheme_raw_to_native_label` itself has no notion of which thread it's
    processing.
    """
    try:
        return pheme_raw_to_native_label(annotation)
    except UnboundLocalError as exc:
        raise ValueError(
            f"Unexpected annotation combination encountered for thread "
            f"{thread_id!r}: misinformation="
            f"{annotation.get('misinformation')!r}, true="
            f"{annotation.get('true')!r} -- this combination was not "
            "observed during label-mapping design (README Section "
            "3.2/7.3) and needs manual review before this thread can be "
            "labelled."
        ) from exc


def map_to_primary_binary(dataset: str, native_label: str) -> int | None:
    """
    Section 3.8's finalised two-layer label mapping: maps a dataset's own
    native label to the primary cross-dataset binary metric
    (1 = misinformation, 0 = not misinformation). Returns None for labels
    that are excluded from the primary metric by decision (PHEME's and
    Twitter15/16's `unverified`) -- never force-mapped to either class,
    since an unverified claim's true status is genuinely undetermined
    and mapping it either way would inject label noise into the one
    metric meant to cleanly test the primary hypothesis (Section 3.8).

    `dataset` must be one of: "pheme", "twitter15", "twitter16"
    (case-insensitive). `native_label` is that dataset's own confirmed
    native label value (case-insensitive).

    NOTE (2026-07-08): MuMiN was removed from the active core dataset
    set this session (README Stage Log) -- calling this function with
    `dataset="mumin"` now raises explicitly, below, rather than mapping.
    The MuMiN mapping logic itself is preserved, commented out, not
    deleted; see `src/datasets/mumin_parser.py` (also commented out) and
    git history for the full investigation. Do not uncomment either
    without first re-adding MuMiN to the active scope in README Section 3.

    IMPORTANT: this function must never be called with `native_label=None`.
    A None native label means no label could be derived at all (e.g.
    PHEME's contradictory or missing-annotation cases from
    `pheme_raw_to_native_label`) -- a data-quality exclusion, which is a
    *different* thing from a legitimately "unverified" label excluded by
    design. Callers (dataset parsers) must keep these two exclusion
    reasons separate rather than collapsing them into the same `None`.
    """
    if native_label is None:
        raise TypeError(
            "map_to_primary_binary() received native_label=None. This "
            "function only maps an already-derived native label to the "
            "primary binary metric. A None native label (e.g. from "
            "pheme_raw_to_native_label's contradictory or "
            "missing-annotation cases) is a data-quality exclusion, "
            "distinct from a legitimately 'unverified' label excluded "
            "by design -- handle the two cases separately at the "
            "dataset-parser level before calling this function."
        )

    dataset_key = dataset.lower()
    label_key = native_label.lower()

    # --- MuMiN: REMOVED FROM ACTIVE SCOPE (2026-07-08, README Stage Log) ---
    # The mapping logic below is preserved for the record, commented out,
    # not deleted -- see src/datasets/mumin_parser.py (also commented out)
    # and git history for the full investigation. Do not uncomment without
    # first re-adding MuMiN to the active scope in README Section 3.
    #
    # if dataset_key == "mumin":
    #     # MuMiN ships a binary claim-level `label` natively (README 3.1).
    #     # CONFIRMED 2026-07-08 via a live `_load_dataset()`+`_shrink_dataset()`
    #     # run against the real small-variant claim dataframe: exact string
    #     # values are "misinformation" (2,023 of 2,183 small-variant claims)
    #     # and "factual" (160) -- matching what was previously an assumption.
    #     mumin_map = {"misinformation": 1, "factual": 0}
    #     if label_key not in mumin_map:
    #         raise ValueError(
    #             f"Unrecognised MuMiN native label {native_label!r}; "
    #             "expected 'misinformation' or 'factual' (confirmed exact "
    #             "spelling, README Section 3.1)."
    #         )
    #     return mumin_map[label_key]
    if dataset_key == "mumin":
        raise ValueError(
            "MuMiN is not in the active core dataset set (removed "
            "2026-07-08, README Stage Log) -- its mapping logic is "
            "preserved, commented out, immediately above this check, "
            "not deleted. This is a deliberate scope exclusion, not an "
            "unrecognised-dataset error."
        )

    if dataset_key == "pheme":
        # "non-rumor" added 2026-07-08 during PHEME parser implementation:
        # the finalised Section 3.8 mapping only explicitly covered
        # rumour-thread veracity (true/false/unverified), but PHEME's
        # acquired archive also ships 4,023 non-rumour threads (Section
        # 3.2) that need a primary-binary mapping too. Treated identically
        # to Twitter15/16's "non-rumor" -> not-misinformation, for the same
        # reason: a thread that was never even a rumour is not
        # misinformation by construction. This is a small, necessary
        # addition to the finalised mapping, not a silent revision of it --
        # flagged in the Stage Log/README rather than assumed.
        pheme_map = {"non-rumor": 0, "true": 0, "false": 1, "unverified": None}
        if label_key not in pheme_map:
            raise ValueError(f"Unrecognised PHEME native label {native_label!r}")
        return pheme_map[label_key]

    if dataset_key in ("twitter15", "twitter16"):
        twitter_map = {"non-rumor": 0, "true": 0, "false": 1, "unverified": None}
        if label_key not in twitter_map:
            raise ValueError(
                f"Unrecognised {dataset} native label {native_label!r}"
            )
        return twitter_map[label_key]

    raise ValueError(
        f"Unknown dataset {dataset!r}; expected one of "
        "'pheme', 'twitter15', 'twitter16' (active scope, 2026-07-08 -- "
        "'mumin' is a separate, deliberate exclusion, handled above, "
        "not an unrecognised value)."
    )
