"""
One-off investigation (not integrated, per instruction: "Do not implement
any salvage logic yet") for the salvage question raised in review:

1. Twitter15/16 disconnected-subtree case: for each flagged record, trace
   every non-root node's parent_id chain to termination. Since every
   node except the true root has a non-None parent_id, and parent_id is
   confirmed present somewhere in the record (builder.py's own check
   passes), a chain that never reaches the true root has nowhere to
   terminate EXCEPT by re-entering a node already on the chain -- i.e. a
   cycle. Confirms (or refutes) this structurally, and reports the size/
   shape of each disconnected component, so the salvage question ("could
   this be its own graph?") can be answered on real evidence, not
   assumption.

2. PHEME dangling-parent case: for each flagged record, find the node(s)
   whose parent_id is not in the record at all (a genuine "ghost" gap,
   not a cycle), and check whether that node (and any of ITS OWN
   descendants that were collected) forms an unambiguous, well-rooted
   sub-tree -- i.e. whether a natural "local root" exists here in a way
   Twitter15/16's cycle case does not.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from src.datasets.pheme_parser import parse_all_events
from src.datasets.twitter_parser import parse_dataset
from src.graphs.builder import filter_labeled_records

RAW_ROOT = Path("data/raw")


def find_components_twitter(record):
    """Returns (reachable_from_root, list_of_disconnected_components) where
    each disconnected component is a list of node_ids forming one weakly-
    connected group not attached to the root."""
    nodes_by_id = {n.node_id: n for n in record.nodes}
    root = next(n for n in record.nodes if n.parent_id is None)

    children_of: dict[str, list[str]] = {n.node_id: [] for n in record.nodes}
    for n in record.nodes:
        if n.parent_id is not None:
            children_of[n.parent_id].append(n.node_id)

    reachable = {root.node_id}
    frontier = [root.node_id]
    while frontier:
        nxt = []
        for nid in frontier:
            for c in children_of.get(nid, []):
                if c not in reachable:
                    reachable.add(c)
                    nxt.append(c)
        frontier = nxt

    unreachable_ids = [n.node_id for n in record.nodes if n.node_id not in reachable]
    if not unreachable_ids:
        return reachable, []

    # Group unreachable nodes into weakly-connected components via
    # parent/child adjacency restricted to the unreachable set.
    unreachable_set = set(unreachable_ids)
    adj: dict[str, set[str]] = {nid: set() for nid in unreachable_ids}
    for nid in unreachable_ids:
        n = nodes_by_id[nid]
        if n.parent_id in unreachable_set:
            adj[nid].add(n.parent_id)
            adj[n.parent_id].add(nid)

    seen = set()
    components = []
    for nid in unreachable_ids:
        if nid in seen:
            continue
        comp = []
        stack = [nid]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp.append(cur)
            stack.extend(adj[cur] - seen)
        components.append(comp)

    return reachable, components


def has_cycle(record, component_ids: list[str]) -> bool:
    """True if the parent_id chain among these nodes contains a cycle
    (as argued: any node here whose parent lies OUTSIDE this component
    would have been reachable from root already, by definition of
    'unreachable component' membership via adjacency restricted to the
    unreachable set -- so within-component chains that don't terminate
    at a genuinely-missing parent must cycle)."""
    nodes_by_id = {n.node_id: n for n in record.nodes}
    comp_set = set(component_ids)
    for start in component_ids:
        visited = set()
        cur = start
        steps = 0
        while cur in comp_set and steps <= len(component_ids) + 1:
            if cur in visited:
                return True
            visited.add(cur)
            cur = nodes_by_id[cur].parent_id
            steps += 1
    return False


def investigate_twitter(dataset_name: str, records) -> None:
    labeled, _ = filter_labeled_records(records)
    total_disconnected_nodes = 0
    total_components = 0
    component_sizes = Counter()
    cyclic_components = 0
    acyclic_components = 0
    flagged_records = 0
    recoverable_records = 0  # records where ALL components are acyclic
    for record in labeled:
        reachable, components = find_components_twitter(record)
        if not components:
            continue
        flagged_records += 1
        all_acyclic = True
        for comp in components:
            total_components += 1
            total_disconnected_nodes += len(comp)
            component_sizes[len(comp)] += 1
            if has_cycle(record, comp):
                cyclic_components += 1
                all_acyclic = False
            else:
                acyclic_components += 1
        if all_acyclic:
            recoverable_records += 1

    print(f"\n=== {dataset_name}: disconnected-subtree salvage check ===")
    print(f"Flagged records: {flagged_records}")
    print(f"Total disconnected components: {total_components}")
    print(f"  of which CYCLIC (no unambiguous local root possible): {cyclic_components}")
    print(f"  of which ACYCLIC (do have a well-defined local root): {acyclic_components}")
    print(f"Component size distribution (size: count), top 10: {component_sizes.most_common(10)}")
    print(f"Records where every component is acyclic: {recoverable_records}/{flagged_records}")


def investigate_pheme(records) -> None:
    labeled, _ = filter_labeled_records(records)
    flagged = 0
    ghost_gap_records = 0
    salvageable_subtree_sizes = Counter()
    for record in labeled:
        node_ids = {n.node_id for n in record.nodes}
        ghost_children = [
            n for n in record.nodes if n.parent_id is not None and n.parent_id not in node_ids
        ]
        if not ghost_children:
            continue
        flagged += 1
        ghost_gap_records += 1
        # For each node whose parent is a ghost, that node is itself an
        # unambiguous local root (no parent within this record at all --
        # not a cycle, a genuine missing edge). Its own subtree size:
        children_of: dict[str, list[str]] = {n.node_id: [] for n in record.nodes}
        for n in record.nodes:
            if n.parent_id is not None and n.parent_id in node_ids:
                children_of[n.parent_id].append(n.node_id)
        for ghost_child in ghost_children:
            size = 0
            stack = [ghost_child.node_id]
            seen = set()
            while stack:
                cur = stack.pop()
                if cur in seen:
                    continue
                seen.add(cur)
                size += 1
                stack.extend(children_of.get(cur, []))
            salvageable_subtree_sizes[size] += 1

    print("\n=== PHEME: dangling-parent salvage check ===")
    print(f"Flagged records with a ghost-parent gap: {ghost_gap_records}")
    print(f"Each ghost-gap child IS an unambiguous local root (no cycle possible here,")
    print(f"since its parent is confirmed absent from the record entirely, not merely")
    print(f"unreachable) -- structurally different from the Twitter15/16 case.")
    print(f"Salvageable orphaned-subtree size distribution (size: count), top 15:")
    print(f"  {salvageable_subtree_sizes.most_common(15)}")
    single_node = salvageable_subtree_sizes.get(1, 0)
    total_subtrees = sum(salvageable_subtree_sizes.values())
    print(f"  ({single_node}/{total_subtrees} of these orphaned subtrees are a single")
    print(f"   isolated node -- i.e. would salvage as a 0-edge, 1-node graph)")


def main() -> None:
    pheme_records = parse_all_events(RAW_ROOT / "pheme" / "all-rnr-annotated-threads")
    investigate_pheme(pheme_records)

    t15 = parse_dataset(RAW_ROOT / "twitter1516" / "rumor_detection_acl2017" / "twitter15", "twitter15")
    investigate_twitter("twitter15", t15)

    t16 = parse_dataset(RAW_ROOT / "twitter1516" / "rumor_detection_acl2017" / "twitter16", "twitter16")
    investigate_twitter("twitter16", t16)


if __name__ == "__main__":
    main()
