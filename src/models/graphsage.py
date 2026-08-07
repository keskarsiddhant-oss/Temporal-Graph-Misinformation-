"""
src/models/graphsage.py (README Section 5.1/6.4/7.2).

The second static graph baseline: a plain 2-layer GraphSAGE (Hamilton,
Ying & Leskovec 2017), using PyG's `SAGEConv`. Per Section 5.1: "Naturally
fits 'many independent cascade trees' setting; handles high-degree nodes
via sampling." Like `gcn.py`, this model reads `x`/`edge_index` only and
deliberately never `edge_attr` (the relative-time value) -- correct
behaviour for a static control, not an oversight (see `gcn.py`'s
docstring for the fuller reasoning, which applies identically here).

**Design note on "via sampling" (Section 5.1's table entry), stated
explicitly rather than silently skipped:** GraphSAGE's original
contribution includes a neighbour-*sampling* scheme for scalability on
graphs too large to aggregate over in full. This project's cascades are
small (tens to low hundreds of nodes per graph, confirmed by the
full-dataset validation, README Stage Log session 17) -- full-neighbourhood
aggregation via `SAGEConv` over the complete `edge_index` is exact,
cheap at this scale, and standard practice for graph-classification over
many small graphs (as opposed to node-classification on one huge graph,
which is what neighbour sampling was originally designed for). No
mini-batch neighbour sampling is implemented here; doing so would trade
exactness for a scalability benefit this project's graph sizes don't need.
"""

from __future__ import annotations

import torch
from torch_geometric.data import Batch
from torch_geometric.nn import SAGEConv, global_mean_pool

from src.models.base import BaseRumourModel


class GraphSAGEModel(BaseRumourModel):
    is_temporal = False
    supports_heterogeneous = False

    def __init__(self, input_dim: int = 384, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.conv1 = SAGEConv(input_dim, hidden_dim)
        self.conv2 = SAGEConv(hidden_dim, hidden_dim)
        self.dropout = torch.nn.Dropout(dropout)
        self.classifier = torch.nn.Linear(hidden_dim, 2)

    def forward(self, graph_batch: Batch) -> torch.Tensor:
        x, edge_index, batch = graph_batch.x, graph_batch.edge_index, graph_batch.batch
        h = torch.relu(self.conv1(x, edge_index))
        h = self.dropout(h)
        h = torch.relu(self.conv2(h, edge_index))
        pooled = global_mean_pool(h, batch)  # [num_graphs, hidden_dim]
        return self.classifier(pooled)
