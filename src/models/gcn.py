"""
src/models/gcn.py (README Section 5.1/6.4/7.2).

The first of the four static graph baselines: a plain 2-layer GCN
(Kipf & Welling), the "core static arm" of the primary hypothesis test
(Section 6.1). Per Section 5.1's own characterisation: "Simple, cheap,
standard, ignores edge time by default (correct behaviour for a static
control)." This model reads `x` and `edge_index` only -- `edge_attr`
(the relative-time value, genuinely populated by `builder.py`, Section
7.2) is present on every `Data`/`Batch` object this model receives, and
is deliberately never read here. That is correct behaviour for a static
control, not an oversight: a static baseline that happened to consume
time information would no longer be a clean control for what the
temporal arm (TGAT) adds.

Architecture: two `GCNConv` layers (aggregating over `edge_index`,
self-loops included by PyG's own default) with ReLU + dropout between
them, then global mean-pooling over each graph's nodes (`batch` vector),
then a linear layer to 2 logits (the primary binary label, Section 3.8).
"""

from __future__ import annotations

import torch
from torch_geometric.data import Batch
from torch_geometric.nn import GCNConv, global_mean_pool

from src.models.base import BaseRumourModel


class GCNModel(BaseRumourModel):
    is_temporal = False
    supports_heterogeneous = False

    def __init__(self, input_dim: int = 384, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = torch.nn.Dropout(dropout)
        self.classifier = torch.nn.Linear(hidden_dim, 2)

    def forward(self, graph_batch: Batch) -> torch.Tensor:
        """
        `graph_batch.batch` is PyG's own per-node graph-assignment vector
        (which graph each node in the concatenated batch belongs to) --
        used here only for `global_mean_pool`'s final aggregation, not
        for root extraction (this model has no notion of "the root node"
        specifically; it aggregates over the whole cascade tree, which
        is exactly what distinguishes it from `text_baseline.py`).
        """
        x, edge_index, batch = graph_batch.x, graph_batch.edge_index, graph_batch.batch
        h = torch.relu(self.conv1(x, edge_index))
        h = self.dropout(h)
        h = torch.relu(self.conv2(h, edge_index))
        pooled = global_mean_pool(h, batch)  # [num_graphs, hidden_dim]
        return self.classifier(pooled)
