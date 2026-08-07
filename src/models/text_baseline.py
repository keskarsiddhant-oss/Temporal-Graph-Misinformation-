"""
src/models/text_baseline.py (README Section 5.1/6.4/7.2).

The non-graph reference point for the primary hypothesis test (Section
6.1): classifies a cascade using *only* its root/source post's text,
completely ignoring cascade structure and timing by construction. Per
Section 5.1: "Establishes the floor the entire graph-based framework
must clear to be worth building."

**Methodological property, stated explicitly per your instruction, not
left implied:** this model consumes the *exact same* cached
`all-MiniLM-L6-v2` root-node embedding (`src/graphs/node_features.py`,
Section 7.4) that every graph model (GCN/GraphSAGE/Bi-GCN/TGAT) also
uses as its root node's feature vector -- the identical 384-dim vector,
from the identical cache, not a separately-trained or differently-sized
text representation. This is a genuine methodological strength, not just
an implementation convenience: it means the *only* difference between
this baseline and the four graph models is the presence (or absence) of
cascade structure and timing, with no confound from the graph models
having access to a richer or different text representation of the root
post. This directly isolates the variable Section 6.1's primary
hypothesis is actually about -- does structure/timing help beyond text
alone -- rather than conflating "graph models won" with "graph models
happened to get better text features."

Architecture: root embedding (384-dim, frozen -- this model does not
fine-tune the sentence-transformer) -> one hidden ReLU layer -> dropout
-> linear to 2 output logits (the primary binary label, Section 3.8).
Deliberately the simplest possible classifier head, consistent with
"cheapest possible baseline" (Section 5.1) -- the point of this model is
to be a floor, not to be independently optimised.
"""

from __future__ import annotations

import torch
from torch_geometric.data import Batch

from src.models.base import BaseRumourModel


class TextBaselineModel(BaseRumourModel):
    is_temporal = False
    supports_heterogeneous = False

    def __init__(self, input_dim: int = 384, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, 2),
        )

    def forward(self, graph_batch: Batch) -> torch.Tensor:
        """
        Extracts each graph's root-node feature row and classifies it,
        never touching `edge_index`/`edge_attr` -- the structural
        ignorance is the point, not an oversight.

        Root-extraction relies on two guarantees already established
        elsewhere, not assumed fresh here: `get_ordered_nodes()`
        (`src/graphs/builder.py`) puts the root first within each
        record's own node ordering, and PyG's `Batch.from_data_list`
        concatenates each `Data` object's nodes in their original
        per-graph order without interleaving -- so the root of the i-th
        graph in a batch is always at global node index
        `graph_batch.ptr[i]` (`ptr` is PyG's own per-graph node-offset
        tensor). `ptr[:-1]` therefore gives exactly one root-node index
        per graph in the batch, in batch order.
        """
        root_indices = graph_batch.ptr[:-1]
        root_x = graph_batch.x[root_indices]  # [num_graphs, input_dim]
        return self.net(root_x)
