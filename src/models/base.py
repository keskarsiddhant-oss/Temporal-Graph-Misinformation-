"""
src/models/base.py (README Section 7.2).

The single shared interface every essential/stretch model (Text baseline,
GCN, GraphSAGE, Bi-GCN, TGAT; stretch: TGN, DySAT) implements, so
`src/training/` and `src/evaluation/` can treat every model uniformly --
one training loop, one evaluation path, no per-model special-casing --
and can skip inapplicable (dataset, model) configurations gracefully via
the two capability flags below, rather than hard-coding which model
runs on which dataset somewhere in the training loop itself.

Built now, alongside the first real implementation (`text_baseline.py`),
not speculatively ahead of any concrete model -- an interface with zero
implementations to check it against is exactly the kind of premature
abstraction this project has avoided elsewhere (e.g. `get_ordered_nodes`
in `src/graphs/builder.py` was only factored out once two real callers,
builder and node_features, needed the identical order).
"""

from __future__ import annotations

import abc

import torch
from torch_geometric.data import Batch


class BaseRumourModel(torch.nn.Module, abc.ABC):
    """
    Every model subclasses this and implements `forward()`. The two class
    attributes are capability flags, not configuration -- they describe
    what the architecture *can* do, so a caller (e.g. `experiments/runner.py`,
    not yet built) can decide up front whether a given (dataset, model)
    combination is even applicable, rather than discovering it via a
    runtime crash mid-experiment. Both default to the most restrictive
    value (`False`); a subclass overrides only the ones it actually
    supports.
    """

    #: True only for the temporal arm (TGAT; stretch: TGN). Static models
    #: (Text baseline, GCN, GraphSAGE, Bi-GCN) leave this False -- they
    #: may still receive `edge_attr` on the `Data`/`Batch` object (it's
    #: always populated, README Section 7.2/builder.py), but a static
    #: model choosing to ignore it is correct behaviour, not a bug.
    is_temporal: bool = False

    #: True only if the architecture natively supports multiple node/edge
    #: relation types (`HeteroData`). Currently no essential or stretch
    #: model needs this for the active 3-dataset scope (Section 5.1's
    #: "Heterogeneity note" -- MuMiN's extra relations, the original
    #: escalation trigger, are inactive) -- every model as of this
    #: writing leaves this False.
    supports_heterogeneous: bool = False

    @abc.abstractmethod
    def forward(self, graph_batch: Batch) -> torch.Tensor:
        """
        graph_batch: a PyG `Batch` of `Data` objects built by
        `src/graphs/builder.py`/`node_features.py` -- each with `x`,
        `edge_index`, `edge_attr`, and `y` already populated, and node
        order within each graph root-first (`get_ordered_nodes()`'s
        contract), which a batched graph preserves per-graph (see
        `text_baseline.py` for a model that depends on this specifically).

        Returns logits, shape `[num_graphs_in_batch, num_classes]`
        (`num_classes=2` for the primary binary label, Section 3.8).
        Never a probability distribution -- callers apply their own loss
        (e.g. cross-entropy, which expects raw logits) or softmax as
        needed; returning logits keeps that choice at the call site.
        """
        raise NotImplementedError
