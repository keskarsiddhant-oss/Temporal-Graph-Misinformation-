"""
src/models/bigcn.py (README Section 5.1/6.4/7.2).

Bi-GCN (Bian et al., "Rumor Detection on Social Media with Bi-Directional
Graph Convolutional Networks," AAAI 2020, arXiv:2001.06362 -- verified
directly from the source paper's own equations and figures this session,
not from a secondary description) -- the strongest, literature-matched
static baseline (Section 5.1): "purpose-built for exactly this problem,
literature-validated on Twitter15/16." Unlike GCN/GraphSAGE, this model
is architecturally distinguished by using the cascade's directionality
twice, in opposite ways:

- **TD-GCN (top-down)**: propagates over the tree exactly as given
  (`edge_index`, parent -> child) -- models rumour *propagation* down
  the reply chain.
- **BU-GCN (bottom-up)**: propagates over the *reversed* tree
  (`edge_index.flip(0)`, child -> parent) -- models rumour *dispersion*
  gathering back up towards the root.

Both branches also get **root feature enhancement** (the paper's Eqs.
6-8): at each graph-convolution layer, every node's hidden representation
is concatenated with its own graph's root-node representation from the
previous layer (tiled to every node via `root_features[batch]`) -- this
gives every node direct access to the source post's representation, not
just whatever reaches it through however many hops of message passing.

Deliberately still reads `x`/`edge_index` only, never `edge_attr` --
same static-control reasoning as `gcn.py`/`graphsage.py`: Bi-GCN's own
paper has no temporal mechanism either (Section 5.1's literature table:
"No native timing").
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import GCNConv, global_mean_pool

from src.models.base import BaseRumourModel


class BiGCNModel(BaseRumourModel):
    is_temporal = False
    supports_heterogeneous = False

    def __init__(self, input_dim: int = 384, hidden_dim: int = 64, dropout: float = 0.3):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        # Separate, independently-learned weights per branch -- TD and BU
        # are not the same computation run twice; they are two distinct
        # GCLs, exactly as the paper specifies (Eqs. 4-5, applied
        # separately per branch).
        self.td_conv1 = GCNConv(input_dim, hidden_dim)
        self.td_conv2 = GCNConv(hidden_dim + input_dim, hidden_dim)
        self.bu_conv1 = GCNConv(input_dim, hidden_dim)
        self.bu_conv2 = GCNConv(hidden_dim + input_dim, hidden_dim)

        self.dropout = torch.nn.Dropout(dropout)
        # Each branch pools to hidden_dim*2 (layer-2 output concatenated
        # with the layer-1 root feature, per Eq. 8); the two branches are
        # concatenated (Eq. 11) before the final classifier.
        self.classifier = torch.nn.Linear(hidden_dim * 2 * 2, 2)

    def _branch(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: torch.Tensor,
        ptr: torch.Tensor,
        conv1: GCNConv,
        conv2: GCNConv,
    ) -> torch.Tensor:
        """One TD or BU branch (Eqs. 4-9): two GCLs with root feature
        enhancement between and after them, then mean-pooled per graph.
        Shared between both branches (only `edge_index` and which
        conv1/conv2 weights are passed in differ) since the computation
        itself is identical in shape -- only the direction and the
        learned weights differ, exactly as the paper's Bi-GCN is TD-GCN
        and BU-GCN run over two different adjacency matrices with their
        own separate parameters, not two different formulas.
        """
        root_x = x[ptr[:-1]][batch]  # each node's own graph's root raw features
        h1 = F.relu(conv1(x, edge_index))

        h1_cat = torch.cat([h1, root_x], dim=1)
        h1_cat = self.dropout(h1_cat)
        h2 = F.relu(conv2(h1_cat, edge_index))

        root_h1 = h1[ptr[:-1]][batch]  # each node's own graph's root layer-1 features
        h2_cat = torch.cat([h2, root_h1], dim=1)

        return global_mean_pool(h2_cat, batch)  # [num_graphs, hidden_dim*2]

    def branch_representations(self, graph_batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Exposes the two branches' pooled representations (`s_td`,
        `s_bu`) separately, before the final concat/classifier --
        primarily so tests can directly confirm each branch's genuine,
        independent contribution to the final output (see
        `tests/unit/test_bigcn.py`), not just infer it indirectly."""
        x, edge_index = graph_batch.x, graph_batch.edge_index
        batch, ptr = graph_batch.batch, graph_batch.ptr
        edge_index_bu = edge_index.flip(0)  # the reversed/opposite-direction graph (Eq. per paper)

        s_td = self._branch(x, edge_index, batch, ptr, self.td_conv1, self.td_conv2)
        s_bu = self._branch(x, edge_index_bu, batch, ptr, self.bu_conv1, self.bu_conv2)
        return s_td, s_bu

    def forward(self, graph_batch: Batch) -> torch.Tensor:
        s_td, s_bu = self.branch_representations(graph_batch)
        s = torch.cat([s_td, s_bu], dim=1)
        return self.classifier(s)
