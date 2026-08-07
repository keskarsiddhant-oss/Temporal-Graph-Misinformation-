"""
src/graphs/node_features.py (README Section 7.2/7.4).

Produces the per-node feature matrix (`x`) for a cascade, in the same
row order `src/graphs/builder.get_ordered_nodes()` returns.

CLARIFICATION of the root-vs-non-root framing, applied precisely per the
already-resolved Section 2.1, Q2 decision: the real rule is **text-bearing
vs. text-less**, i.e. `node.text is not None` vs. `node.text is None` --
not "root vs. non-root". For Twitter15/16 these happen to coincide (only
the root ever has text there, README Section 3.3/3.4), but **PHEME has
full text on every node, root and reactions alike** (README Section 3.2)
-- so PHEME's non-root reaction nodes get real text embeddings too, not
structural features. Applying a strict root-only rule would have thrown
away real, available PHEME reaction text that Section 2.1's Q2 resolution
never asked to be discarded (Q2 only mandates structural features for
nodes that genuinely have no text, e.g. MuMiN nodes when MuMiN was active,
or Twitter15/16 reply/retweet nodes -- not PHEME's text-bearing reactions).
This module therefore branches on `node.text`, which already encodes
exactly the right condition.

Embedding model: `sentence-transformers/all-MiniLM-L6-v2` -- chosen for
being small (~80MB), fast on CPU (no GPU required, fitting Colab/local
constraints, README Section 8), and a well-established, widely-used
default sentence-embedding model (386M+ downloads on the Hugging Face
Hub at time of writing) rather than an unusual or bespoke choice. This is
a swappable design choice, not hard-locked in: `EMBEDDING_MODEL_NAME`
below is the one place it's named, and nothing else in this module
assumes anything about it beyond "produces a fixed-size vector per
string" -- a later swap to a different sentence-transformers model only
requires changing that one constant (and clearing the embedding cache,
since cached vectors are model-specific).

Feature dimensionality: text embeddings are 384-dim
(`all-MiniLM-L6-v2`'s native output size). Structural features for
text-less nodes are 3 raw values (depth, log1p(relative_time), out-degree)
-- to sit in the same feature matrix as the 384-dim embeddings, they are
zero-padded up to 384 dims, with the 3 real values in the first 3
positions. This is a deliberate, simple, explainable choice for *this*
graph-construction stage, not a claim that it's the best possible
representation -- a model could later replace this with a learned
per-node-type projection layer instead; that's a model-level design
decision (out of scope here, no models exist yet), and zero-padding keeps
this module's output usable in the meantime without pre-empting it.

Embedding caching (README Section 7.4, the direct fix for the Stage 1
notebook's flagged scalability gap -- inline per-node embedding calls
with no caching): embeddings for a dataset's text-bearing nodes are
computed once, in a single batched `.encode()` call over every distinct
text string, and cached to `data/cache/embeddings/<dataset>/embeddings.pt`
as a `{node_id: embedding_tensor}` dict. Subsequent runs load the cache
and only compute embeddings for node IDs not already present, rather
than recomputing everything from scratch. This logic lives directly in
this module for now rather than in a separate `src/utils/caching.py`
(which Section 7.1 sketched but was never built) -- out of scope for this
pass per the given instructions (`src/graphs/builder.py` and
`src/graphs/node_features.py` only); refactoring it out later would not
change its behaviour.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from src.datasets.schema import CascadeNode, CascadeRecord
from src.graphs.builder import get_ordered_nodes

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

DEFAULT_CACHE_ROOT = Path("data/cache/embeddings")


def _structural_feature_vector(node: CascadeNode, depth: int, out_degree: int) -> torch.Tensor:
    """
    The 3 raw structural/positional values for a text-less node (README
    Section 2.1, Q2): cascade depth, arrival delay from root, degree.
    `relative_time` is log1p-transformed before padding -- raw
    relative-time values range from 0 to tens of thousands of seconds
    across real cascades (confirmed, Section 3.2/3.3/3.4), whereas depth
    and out-degree are naturally small integers; log1p compresses that
    wide dynamic range into a comparable scale rather than leaving one
    feature to dominate by magnitude alone. `depth`/`out_degree` are left
    as raw counts, already small-scale, no transform needed.
    """
    time_value = node.relative_time
    if time_value != time_value:  # NaN check without importing math.isnan twice
        raise ValueError(
            f"Node {node.node_id!r} has relative_time=NaN. This is a "
            "real, confirmed regime for MuMiN (README Section 3.1), but "
            "MuMiN is not in active scope (Section 3.1, Stage Log) -- "
            "none of PHEME/Twitter15/Twitter16 should ever produce NaN "
            "here. Needs manual review, not a silently zeroed feature."
        )
    log_time = math.log1p(max(time_value, 0.0))
    return torch.tensor([float(depth), log_time, float(out_degree)], dtype=torch.float)


def _pad_to_embedding_dim(vector: torch.Tensor) -> torch.Tensor:
    """Zero-pads a short feature vector up to EMBEDDING_DIM (see module
    docstring for why padding, not projection, at this stage)."""
    if vector.shape[0] > EMBEDDING_DIM:
        raise ValueError(
            f"Structural feature vector has {vector.shape[0]} dims, "
            f"longer than EMBEDDING_DIM={EMBEDDING_DIM} -- cannot pad a "
            "vector that's already too long; this indicates a bug in "
            "_structural_feature_vector, not a data issue."
        )
    padded = torch.zeros(EMBEDDING_DIM, dtype=torch.float)
    padded[: vector.shape[0]] = vector
    return padded


def _compute_depths_and_out_degrees(
    ordered_nodes: list[CascadeNode],
) -> tuple[dict[str, int], dict[str, int]]:
    """Computes cascade depth (hops from root) and out-degree (direct
    children count) for every node in `ordered_nodes`, keyed by node_id.

    Raises ValueError if a node's `parent_id` is not itself among
    `ordered_nodes` -- confirmed, via the full-dataset validation run,
    to be a genuine (not hypothetical) PHEME archive gap: structure.json
    declares reply-tree nodes for tweets that were later deleted/
    unavailable, so no reaction JSON file for them was ever collected
    (and therefore no CascadeNode is built for them by
    `pheme_parser.py`), while their *children*'s JSON files still exist
    and still declare that missing tweet as `parent_id`. This mirrors
    `builder.build_graph()`'s own referential-integrity check and
    deliberately raises rather than silently dropping the node or
    treating it as a second root -- consistent with this project's
    established "flag, don't silently drop" pattern.
    """
    node_ids = {n.node_id for n in ordered_nodes}
    children_of: dict[str, list[str]] = {n.node_id: [] for n in ordered_nodes}
    for n in ordered_nodes:
        if n.parent_id is not None:
            if n.parent_id not in node_ids:
                raise ValueError(
                    f"Node {n.node_id!r} has parent_id {n.parent_id!r}, "
                    "which is not present among this record's own nodes "
                    "-- confirmed real occurrence in PHEME (structure.json "
                    "declares a reply-tree node whose own reaction JSON "
                    "was never collected, e.g. a deleted intermediate "
                    "tweet). This needs manual review/exclusion upstream "
                    "of model training, not a silently dropped edge or a "
                    "node treated as an extra root."
                )
            children_of[n.parent_id].append(n.node_id)

    out_degree = {node_id: len(children) for node_id, children in children_of.items()}

    depth: dict[str, int] = {}
    root = next(n for n in ordered_nodes if n.parent_id is None)
    depth[root.node_id] = 0
    # BFS from root using the same children_of map -- deterministic,
    # and correct regardless of ordered_nodes' own iteration order.
    frontier = [root.node_id]
    while frontier:
        next_frontier: list[str] = []
        for node_id in frontier:
            for child_id in children_of.get(node_id, []):
                depth[child_id] = depth[node_id] + 1
                next_frontier.append(child_id)
        frontier = next_frontier

    if len(depth) != len(ordered_nodes):
        unreachable = [n.node_id for n in ordered_nodes if n.node_id not in depth]
        raise ValueError(
            f"{len(unreachable)} node(s) are not reachable from the root "
            f"via parent_id chains: {unreachable[:10]}"
            f"{'...' if len(unreachable) > 10 else ''}. Confirmed real "
            "occurrence in Twitter15/16 (2026-08-05 full-dataset "
            "validation): twitter_parser.py's own documented "
            "'unresolved_parent_edges' case -- a node whose stated parent "
            "IS present somewhere in the file but forms a disconnected "
            "sub-tree not attached to the cascade's true root, rather "
            "than a single connected tree (README Section 2.2's "
            "assumption). Each such node's parent_id passes builder.py's "
            "own referential-integrity check (the parent DOES exist "
            "among this record's nodes), so this must be caught here via "
            "root-reachability specifically. Needs manual review, not a "
            "bare KeyError from an unassigned depth."
        )

    return depth, out_degree


def _load_or_create_embedder():
    """Lazily imports and constructs the sentence-transformers model --
    kept inside a function (not a module-level global) so importing this
    module doesn't require the model to load (or the package to even be
    installed) unless embeddings are actually needed, e.g. in tests that
    only exercise the structural-feature path with a pre-supplied lookup."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def _cache_path(dataset: str, cache_root: Path) -> Path:
    return cache_root / dataset / "embeddings.pt"


def load_embedding_cache(dataset: str, cache_root: Path = DEFAULT_CACHE_ROOT) -> dict[str, torch.Tensor]:
    """Loads the cached {node_id: embedding} dict for `dataset`, or an
    empty dict if no cache file exists yet."""
    path = _cache_path(dataset, cache_root)
    if not path.exists():
        return {}
    return torch.load(path, weights_only=True)


def save_embedding_cache(
    dataset: str, cache: dict[str, torch.Tensor], cache_root: Path = DEFAULT_CACHE_ROOT
) -> None:
    path = _cache_path(dataset, cache_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, path)


def compute_embedding_lookup(
    records: list[CascadeRecord],
    dataset: str,
    cache_root: Path = DEFAULT_CACHE_ROOT,
    embedder=None,
) -> dict[str, torch.Tensor]:
    """
    The batched, cache-aware entry point (README Section 7.4): computes
    (or loads from cache) an embedding for every text-bearing node across
    `records`, in ONE batched `.encode()` call for whatever isn't already
    cached -- never one embedding call per node at graph-construction
    time, which is the specific mistake this function exists to avoid.

    `embedder`: optional pre-constructed SentenceTransformer, so tests
    and repeated calls within one process don't reload the model each
    time. If omitted, one is constructed via `_load_or_create_embedder()`
    -- only if there's actually anything uncached to embed.
    """
    cache = load_embedding_cache(dataset, cache_root)

    to_embed: dict[str, str] = {}
    for record in records:
        for node in record.nodes:
            if node.text is not None and node.node_id not in cache:
                to_embed[node.node_id] = node.text

    if to_embed:
        if embedder is None:
            embedder = _load_or_create_embedder()
        node_ids = list(to_embed.keys())
        texts = [to_embed[nid] for nid in node_ids]
        vectors = embedder.encode(texts, batch_size=32, show_progress_bar=False)
        for node_id, vector in zip(node_ids, vectors):
            cache[node_id] = torch.tensor(vector, dtype=torch.float)
        save_embedding_cache(dataset, cache, cache_root)

    return cache


def compute_feature_matrix(
    record: CascadeRecord, embedding_lookup: dict[str, torch.Tensor]
) -> torch.Tensor:
    """
    Builds the `[num_nodes, EMBEDDING_DIM]` feature matrix for one
    record, in `get_ordered_nodes(record)`'s row order (the same order
    `builder.build_graph()` uses for `edge_index`, so a graph and its
    feature matrix always refer to the same node at the same row).

    Text-bearing nodes (`node.text is not None`) use their entry in
    `embedding_lookup` (must already be present -- call
    `compute_embedding_lookup()` first; this function does not compute
    embeddings itself, keeping the expensive batched model call and the
    cheap per-record matrix assembly separate). Text-less nodes get a
    zero-padded structural/positional vector (depth, log-time,
    out-degree) instead of a placeholder or fabricated embedding.
    """
    ordered = get_ordered_nodes(record)
    depth_of, out_degree_of = _compute_depths_and_out_degrees(ordered)

    rows: list[torch.Tensor] = []
    for node in ordered:
        if node.text is not None:
            if node.node_id not in embedding_lookup:
                raise KeyError(
                    f"Node {node.node_id!r} (record "
                    f"{record.dataset}:{record.cascade_id}) has text but "
                    "no entry in embedding_lookup -- call "
                    "compute_embedding_lookup() over this record's "
                    "dataset first; this function never computes "
                    "embeddings itself."
                )
            rows.append(embedding_lookup[node.node_id])
        else:
            structural = _structural_feature_vector(
                node, depth_of[node.node_id], out_degree_of[node.node_id]
            )
            rows.append(_pad_to_embedding_dim(structural))

    return torch.stack(rows, dim=0)
