"""
PHEME dataset parser (README Section 3.2, Section 7.2).

Parses the acquired `all-rnr-annotated-threads/` archive into the common
intermediate CascadeRecord format (`src/datasets/schema.py`). Calls
`label_mapping.py` for all label logic and `timestamp_utils.py` for all
timestamp conversion -- this module owns directory/JSON parsing and the
structure.json/in_reply_to_status_id cross-check only, nothing else.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.datasets.label_mapping import (
    map_to_primary_binary,
    pheme_raw_to_native_label_or_raise,
)
from src.datasets.schema import CascadeNode, CascadeRecord
from src.datasets.timestamp_utils import relative_seconds_from_created_at

DATASET_NAME = "pheme"

# Confirmed real-data values (README Section 3.2): 4,022 of 4,023
# non-rumour threads carry is_rumour="nonrumour"; exactly one carries
# "unclear" -- discovered while building this parser's test fixtures, not
# previously documented. "unclear" is treated as excluded from the primary
# metric (like "unverified"), not silently folded into "nonrumour", and a
# warning is printed identifying the thread so this rare case is visible
# if it's ever encountered again.
NON_RUMOUR_LABEL = "nonrumour"
NON_RUMOUR_UNCLEAR_LABEL = "unclear"


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _flatten_structure(structure: dict) -> dict[str, str]:
    """
    Flattens PHEME's nested `structure.json` (README Section 3.2) into a
    flat {node_id: parent_id} map. This is one of two independent
    parent-child encodings this parser cross-checks against the other
    (`in_reply_to_status_id` on each reaction), per instruction.
    """
    parent_map: dict[str, str] = {}

    def _walk(subtree: dict, parent_id: str) -> None:
        for child_id, grandchildren in subtree.items():
            parent_map[child_id] = parent_id
            if isinstance(grandchildren, dict) and grandchildren:
                _walk(grandchildren, child_id)

    for root_id, children in structure.items():
        if isinstance(children, dict) and children:
            _walk(children, root_id)

    return parent_map


def parse_thread(thread_dir: Path, is_rumour_dir: bool) -> CascadeRecord:
    """
    Parses one PHEME thread directory (keyed by its source tweet ID,
    containing `source-tweets/`, `reactions/`, `structure.json`,
    `annotation.json` -- README Section 3.2) into one CascadeRecord.

    `is_rumour_dir` indicates whether this thread came from the
    `rumours/` or `non-rumours/` subfolder -- PHEME's own veracity fields
    (`misinformation`/`true`) only exist for rumour threads; non-rumour
    threads carry only an `is_rumour` field with entirely different
    semantics, so the two must be handled by different logic, not routed
    through the same veracity-conversion function.
    """
    thread_id = thread_dir.name

    source_tweet_files = list((thread_dir / "source-tweets").glob("*.json"))
    if len(source_tweet_files) != 1:
        raise ValueError(
            f"Expected exactly one source tweet for PHEME thread "
            f"{thread_id!r}, found {len(source_tweet_files)}."
        )
    source_tweet = _load_json(source_tweet_files[0])
    root_id = str(source_tweet["id"])
    root_created_at = source_tweet["created_at"]

    nodes = [
        CascadeNode(
            node_id=root_id,
            parent_id=None,
            relative_time=0.0,
            text=source_tweet.get("text"),
        )
    ]

    reactions_dir = thread_dir / "reactions"
    reactions_by_id: dict[str, dict] = {}
    if reactions_dir.exists():
        for reaction_file in sorted(reactions_dir.glob("*.json")):
            reaction = _load_json(reaction_file)
            reactions_by_id[str(reaction["id"])] = reaction

    # Encoding 1: in_reply_to_status_id on each reaction's own tweet object.
    reply_to_parent_map = {
        node_id: str(reaction["in_reply_to_status_id"])
        for node_id, reaction in reactions_by_id.items()
        if reaction.get("in_reply_to_status_id") is not None
    }

    # Encoding 2: structure.json's nested tree.
    structure = _load_json(thread_dir / "structure.json")
    structure_parent_map = _flatten_structure(structure)

    # Cross-check the two encodings against each other; log disagreements
    # rather than silently picking one (per instruction).
    disagreements = []
    for node_id in reactions_by_id:
        parent_from_reply = reply_to_parent_map.get(node_id)
        parent_from_structure = structure_parent_map.get(node_id)
        if (
            parent_from_reply is not None
            and parent_from_structure is not None
            and parent_from_reply != parent_from_structure
        ):
            disagreements.append((node_id, parent_from_reply, parent_from_structure))

    if disagreements:
        print(
            f"WARNING: PHEME thread {thread_id!r} has {len(disagreements)} "
            "node(s) where in_reply_to_status_id and structure.json "
            f"disagree on parent: {disagreements}. Falling back to "
            "structure.json's parent for these nodes (README Section "
            "3.2/7.2 cross-check)."
        )

    for node_id, reaction in reactions_by_id.items():
        parent_id = (
            structure_parent_map.get(node_id)
            or reply_to_parent_map.get(node_id)
            or root_id
        )
        rel_time = relative_seconds_from_created_at(
            reaction["created_at"], root_created_at
        )
        nodes.append(
            CascadeNode(
                node_id=node_id,
                parent_id=parent_id,
                relative_time=rel_time,
                text=reaction.get("text"),
            )
        )

    annotation = _load_json(thread_dir / "annotation.json")

    if is_rumour_dir:
        native_label = pheme_raw_to_native_label_or_raise(
            annotation, thread_id=thread_id
        )
    else:
        is_rumour_value = annotation.get("is_rumour")
        if is_rumour_value == NON_RUMOUR_LABEL:
            native_label = "non-rumor"
        elif is_rumour_value == NON_RUMOUR_UNCLEAR_LABEL:
            print(
                f"WARNING: PHEME non-rumour thread {thread_id!r} has "
                f"is_rumour={is_rumour_value!r} (not the expected "
                f"{NON_RUMOUR_LABEL!r}) -- treating as excluded from the "
                "primary metric, like 'unverified', since its status is "
                "genuinely ambiguous rather than a confirmed non-rumour."
            )
            native_label = None
        else:
            raise ValueError(
                f"PHEME non-rumour thread {thread_id!r} has unexpected "
                f"is_rumour value {is_rumour_value!r} -- expected "
                f"{NON_RUMOUR_LABEL!r} or {NON_RUMOUR_UNCLEAR_LABEL!r}."
            )

    if native_label is None:
        # Either a data-quality exclusion (PHEME's contradictory/missing
        # annotation case) or the rare "unclear" non-rumour case above --
        # both excluded from the primary metric, without ever calling
        # map_to_primary_binary with None (which would raise, correctly,
        # per its own documented guard).
        primary_label = None
    else:
        primary_label = map_to_primary_binary(DATASET_NAME, native_label)

    return CascadeRecord(
        dataset=DATASET_NAME,
        cascade_id=thread_id,
        nodes=nodes,
        native_label=native_label,
        primary_label=primary_label,
    )


def parse_event(event_dir: Path) -> list[CascadeRecord]:
    """Parses one PHEME event directory (e.g. `ebola-essien-all-rnr-threads/`,
    README Section 3.2), covering both its `rumours/` and `non-rumours/`
    subfolders."""
    records: list[CascadeRecord] = []

    rumours_dir = event_dir / "rumours"
    if rumours_dir.exists():
        for thread_dir in sorted(rumours_dir.iterdir()):
            if thread_dir.is_dir():
                record = parse_thread(thread_dir, is_rumour_dir=True)
                record.event = event_dir.name  # session 25: needed for the stratified group split
                records.append(record)

    non_rumours_dir = event_dir / "non-rumours"
    if non_rumours_dir.exists():
        for thread_dir in sorted(non_rumours_dir.iterdir()):
            if thread_dir.is_dir():
                record = parse_thread(thread_dir, is_rumour_dir=False)
                record.event = event_dir.name
                records.append(record)

    return records


def parse_all_events(all_rnr_annotated_threads_dir: Path) -> list[CascadeRecord]:
    """Parses every event directory under the acquired
    `all-rnr-annotated-threads/` root (README Section 3.2 confirms 9
    events)."""
    records: list[CascadeRecord] = []
    for event_dir in sorted(all_rnr_annotated_threads_dir.iterdir()):
        if event_dir.is_dir():
            records.extend(parse_event(event_dir))
    return records
