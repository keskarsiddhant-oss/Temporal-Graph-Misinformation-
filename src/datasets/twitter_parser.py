"""
Twitter15/Twitter16 dataset parser (README Section 3.3/3.4, Section 7.2).

Shared for both datasets, since they are structurally identical (same
`label.txt`/`source_tweets.txt`/`tree/<id>.txt` format, README Section
3.3/3.4) -- the only difference is which dataset name is passed in, used
for the primary-binary label mapping (Section 3.8) and for keeping
Twitter15/Twitter16 results separate downstream (Section 6.5 evaluates
them as two distinct datasets, not pooled).

Calls `label_mapping.py` for all label logic and `timestamp_utils.py` for
all timestamp handling -- this module owns file parsing and tree
well-formedness checking only.

NODE IDENTITY (important, discovered 2026-07-08 via real full-archive
validation, not previously documented in README Section 3.3/3.4): a
node's `tid` (tweet ID) alone is NOT a unique identifier in these tree
files. Retweet edges very often carry the SAME `tid` as the root (a real
fixture claim has 232 real retweet edges but only 9 distinct `tid`
values across them) -- the tree records *who* retweeted via `uid`, not a
new tweet ID per retweet. Every node's identity here is therefore the
composite key `"{uid}:{tid}"`, not bare `tid`; using `tid` alone would
have silently collapsed hundreds of distinct real retweet events into a
handful of nodes.
"""

from __future__ import annotations

import ast
from pathlib import Path

from src.datasets.label_mapping import map_to_primary_binary
from src.datasets.schema import CascadeNode, CascadeRecord
from src.datasets.timestamp_utils import minutes_to_relative_seconds

ROOT_MARKER = ("ROOT", "ROOT", "0.0")


def _parse_tree_line(line: str) -> tuple[tuple[str, str, str], tuple[str, str, str]]:
    """
    Parses one `tree/<id>.txt` line, format (README Section 3.3):
        ['parent_uid','parent_tid','parent_delay']->['child_uid','child_tid','child_delay']
    Each bracketed side is a valid Python list literal (only ever contains
    IDs and numeric-string delays, never free text), so `ast.literal_eval`
    is a safe, exact parse -- not a hand-rolled regex approximation.
    """
    left_str, right_str = line.strip().split("->")
    parent = tuple(ast.literal_eval(left_str))
    child = tuple(ast.literal_eval(right_str))
    return parent, child


def parse_claim(
    claim_id: str,
    tree_path: Path,
    native_label: str,
    source_text: str,
    dataset: str,
) -> CascadeRecord:
    """
    Parses one claim's tree file into a CascadeRecord. `dataset` must be
    "twitter15" or "twitter16" (passed through to map_to_primary_binary).

    The root node gets `source_text` (real text, from `source_tweets.txt`
    -- README confirms only the source/root post has native text).
    Every other node gets `text=None` -- an explicit, deliberate signal
    (README Section 2.1, Q2) consumed downstream by
    `src/graphs/node_features.py` to assign structural/positional
    features instead of a text embedding. This is never left implicit:
    every non-root CascadeNode constructed below passes `text=None`
    explicitly, not by omitting the argument and relying on a default.
    """
    lines = [line for line in tree_path.read_text().strip().split("\n") if line.strip()]
    if not lines:
        raise ValueError(f"Claim {claim_id!r}: tree file {tree_path} is empty.")

    first_parent, first_child = _parse_tree_line(lines[0])
    if first_parent != ROOT_MARKER:
        raise ValueError(
            f"Claim {claim_id!r}: tree file does not start with the "
            f"expected synthetic ROOT edge {ROOT_MARKER} -> ... "
            f"(README Section 3.3); found {first_parent!r} -> "
            f"{first_child!r} instead. Needs manual review."
        )

    root_uid, root_tid, root_delay = first_child
    if root_tid != claim_id:
        print(
            f"WARNING: claim {claim_id!r}'s tree file root node tid "
            f"{root_tid!r} does not match the claim ID from "
            "label.txt/source_tweets.txt. Proceeding with the tree "
            "file's own root ID as the cascade's node ID."
        )

    # IMPORTANT (discovered 2026-07-08 via real full-archive validation,
    # not documented in README Section 3.3 before this): `tid` alone is
    # NOT a unique node identifier in these tree files. For retweets, the
    # child tuple's `tid` is very often the SAME as the root's tid (the
    # tree records who retweeted, not a new tweet ID per retweet) -- a
    # real fixture claim with 232 real retweet edges has only 9 distinct
    # `tid` values across them. Using bare `tid` as node_id would silently
    # collapse hundreds of distinct real retweet events into a handful of
    # nodes. `uid` is what's actually unique per edge/event, so every
    # node's identity here is the composite key "uid:tid", not tid alone.
    def _node_key(uid: str, tid: str) -> str:
        return f"{uid}:{tid}"

    root_key = _node_key(root_uid, root_tid)
    known_node_keys = {root_key}
    parent_of: dict[str, str] = {}
    relative_time_of: dict[str, float] = {root_key: 0.0}
    unresolved_parent_edges: list[tuple[str, str]] = []

    for line in lines[1:]:
        parent, child = _parse_tree_line(line)
        parent_uid, parent_tid, _ = parent
        child_uid, child_tid, child_delay_minutes = child

        parent_key = _node_key(parent_uid, parent_tid)
        child_key = _node_key(child_uid, child_tid)

        if parent_key not in known_node_keys:
            # The parent hasn't appeared as a node earlier in this file --
            # the tree is not well-formed (README's requirement: every
            # non-root node's parent must exist as a prior node in the
            # same file). Logged, not silently ignored; the node is still
            # included using its stated parent, since excluding it would
            # lose real data for a cosmetic ordering issue, and the
            # warning makes the anomaly visible for manual review.
            unresolved_parent_edges.append((parent_key, child_key))

        parent_of[child_key] = parent_key
        relative_time_of[child_key] = minutes_to_relative_seconds(float(child_delay_minutes))
        known_node_keys.add(child_key)

    if unresolved_parent_edges:
        print(
            f"WARNING: claim {claim_id!r}'s tree is not well-formed: "
            f"{len(unresolved_parent_edges)} edge(s) reference a parent "
            f"not yet defined earlier in the file: {unresolved_parent_edges}. "
            "Nodes still included using their stated parent; needs manual review."
        )

    nodes = [
        CascadeNode(node_id=root_key, parent_id=None, relative_time=0.0, text=source_text)
    ]
    for child_key, parent_key in parent_of.items():
        nodes.append(
            CascadeNode(
                node_id=child_key,
                parent_id=parent_key,
                relative_time=relative_time_of[child_key],
                text=None,  # explicit: Twitter15/16 reply/retweet nodes have no native text
            )
        )

    primary_label = map_to_primary_binary(dataset, native_label)

    return CascadeRecord(
        dataset=dataset,
        cascade_id=claim_id,
        nodes=nodes,
        native_label=native_label,
        primary_label=primary_label,
    )


def parse_dataset(dataset_dir: Path, dataset: str) -> list[CascadeRecord]:
    """
    Parses an entire Twitter15 or Twitter16 directory (containing
    `label.txt`, `source_tweets.txt`, `tree/`, README Section 3.3/3.4)
    into a list of CascadeRecords. `dataset` must be "twitter15" or
    "twitter16".

    Flags (prints a warning for, rather than silently skipping) any claim
    present in `label.txt` but missing from `source_tweets.txt` and/or
    `tree/`, and any label value outside the four documented classes,
    per instruction -- these are checked explicitly rather than assumed.
    """
    if dataset not in ("twitter15", "twitter16"):
        raise ValueError(f"dataset must be 'twitter15' or 'twitter16', got {dataset!r}")

    labels_by_id: dict[str, str] = {}
    with open(dataset_dir / "label.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            label, claim_id = line.split(":", 1)
            labels_by_id[claim_id] = label

    texts_by_id: dict[str, str] = {}
    with open(dataset_dir / "source_tweets.txt", "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            claim_id, text = line.split("\t", 1)
            texts_by_id[claim_id] = text

    tree_ids = {p.stem for p in (dataset_dir / "tree").glob("*.txt")}

    label_ids = set(labels_by_id)
    text_ids = set(texts_by_id)

    missing_text = label_ids - text_ids
    missing_tree = label_ids - tree_ids
    extra_text = text_ids - label_ids
    extra_tree = tree_ids - label_ids

    if missing_text:
        print(
            f"WARNING ({dataset}): {len(missing_text)} claim(s) in "
            f"label.txt have no matching source_tweets.txt entry: "
            f"{sorted(missing_text)[:10]}{'...' if len(missing_text) > 10 else ''}"
        )
    if missing_tree:
        print(
            f"WARNING ({dataset}): {len(missing_tree)} claim(s) in "
            f"label.txt have no matching tree/<id>.txt file: "
            f"{sorted(missing_tree)[:10]}{'...' if len(missing_tree) > 10 else ''}"
        )
    if extra_text:
        print(
            f"WARNING ({dataset}): {len(extra_text)} source_tweets.txt "
            f"entries have no matching label.txt claim: "
            f"{sorted(extra_text)[:10]}{'...' if len(extra_text) > 10 else ''}"
        )
    if extra_tree:
        print(
            f"WARNING ({dataset}): {len(extra_tree)} tree/<id>.txt files "
            f"have no matching label.txt claim: "
            f"{sorted(extra_tree)[:10]}{'...' if len(extra_tree) > 10 else ''}"
        )

    known_labels = {"non-rumor", "false", "true", "unverified"}
    records: list[CascadeRecord] = []

    for claim_id, native_label in labels_by_id.items():
        if native_label not in known_labels:
            print(
                f"WARNING ({dataset}): claim {claim_id!r} has unexpected "
                f"label {native_label!r} -- expected one of "
                f"{sorted(known_labels)} (README Section 3.3/3.4). "
                "Skipping this claim rather than silently mapping or "
                "crashing; needs manual review."
            )
            continue
        if claim_id not in texts_by_id or claim_id not in tree_ids:
            print(
                f"WARNING ({dataset}): skipping claim {claim_id!r} -- "
                "missing source text and/or tree file (see warnings above)."
            )
            continue

        try:
            record = parse_claim(
                claim_id=claim_id,
                tree_path=dataset_dir / "tree" / f"{claim_id}.txt",
                native_label=native_label,
                source_text=texts_by_id[claim_id],
                dataset=dataset,
            )
        except ValueError as exc:
            # Discovered on the full real archive (2026-07-08): at least
            # one Twitter15 claim's tree file does not root at its own
            # claim ID at all -- it is rooted (with a broken self-loop
            # and negative relative-time offsets) at a DIFFERENT, otherwise
            # valid claim's tweet ID, suggesting a genuine data-assembly
            # anomaly in the original release, not a parser bug. Such a
            # claim is skipped, loudly and by name, rather than aborting
            # the whole corpus parse or silently swallowing the error.
            print(
                f"WARNING ({dataset}): skipping claim {claim_id!r} -- "
                f"parse_claim raised: {exc}"
            )
            continue

        records.append(record)

    return records
