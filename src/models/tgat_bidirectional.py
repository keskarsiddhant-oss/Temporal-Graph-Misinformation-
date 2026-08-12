"""
src/models/tgat_bidirectional.py (README Section 5.1/6.1/6.4/7.2 -- new
model, added after the real 45-run primary hypothesis test, supervisor-
approved).

BiTGAT: a bidirectional variant of `tgat.py`'s TGAT, added specifically
in response to the real finding (Section 9) that Bi-GCN -- which
aggregates in both directions along the propagation tree -- outperforms
TGAT -- which, by this project's own deliberate, documented design
(`tgat.py`'s module docstring), aggregates bottom-up only -- on all
three active datasets, statistically significantly on two of three.
That gap is confounded by the directional asymmetry: TGAT never had
access to top-down information Bi-GCN does. BiTGAT closes that specific
confound, mirroring `bigcn.py`'s own TD-GCN/BU-GCN split exactly:

- **TD branch**: a full stack of top-down attention layers over
  `edge_index` AS-IS (`src/graphs/builder.py` builds edges
  `[parent, child]`, confirmed directly from that module before this
  was written) -- top-down, parent -> child.
- **BU branch**: a full stack of `TGATLayer`s (imported UNCHANGED from
  `tgat.py`) over `edge_index.flip(0)` -- bottom-up, child -> parent --
  identical to the ONLY branch `tgat.py`'s `TGATModel` has.

Both branches share `TimeEncoding` (imported unchanged from `tgat.py`);
each is its own independent stack with its own independently-learned
weights (not the same computation run twice), the same "separate
weights per branch" principle `bigcn.py`'s own docstring states
explicitly for TD-GCN/BU-GCN. The two branches' pooled representations
are **concatenated**, not summed, before the final classifier --
matching Bi-GCN's own combination choice (its paper's Eq. 11) and this
project's own precedent, so the two "bidirectional" models in this
project's essential set don't combine their two directions in silently
different ways.

======================================================================
DEVIATION FROM THE ORIGINAL PLAN, FOUND DURING DESIGN REVIEW BEFORE ANY
CODE RAN -- STATED PLAINLY, NOT SILENTLY ABSORBED
======================================================================
The plan approved before implementation was to reuse `TGATLayer`
UNCHANGED for both branches. That does not work for the TD branch.
`TGATLayer.forward` computes `delta_t = (node_time[src] -
node_time[dst]).clamp(min=0.0)`, which assumes `src` is always the
LATER-arriving node -- true for the BU direction (`src=child`), but for
the TD direction (`src=parent`), `node_time[src] - node_time[dst]` is
`parent_time - child_time`, which is <= 0 by construction. Verified
directly (not assumed): every real TD edge produces a non-positive raw
delta, so `.clamp(min=0.0)` forces every single TD edge's Δt to exactly
0.0 -- the TD branch's temporal signal would be silently dead, not
merely weak.

**Fix, deliberately scoped to this file only**: `_TopDownTGATLayer`
below is a thin subclass of `TGATLayer` that overrides only `forward()`
to use `.abs()` on the raw signed delta instead of `.clamp(min=0.0)`,
duplicating the rest of `TGATLayer.forward`'s body unavoidably (the
delta computation is inline, not factored out) but changing nothing
else. **`tgat.py` itself is NOT modified** -- the original, already-
validated `TGATModel` and its already-published 45-run results (BU
direction, `.clamp(min=0.0)`) are completely untouched by this file.
Confirmed this doesn't just move the bug: `.abs()` is provably
equivalent to `.clamp(min=0.0)` for the BU direction specifically IF
`node_time[src] >= node_time[dst]` always holds there -- which a full
real-archive check (done as part of this same investigation, see
`src/models/tgat.py`'s corrected `TGATLayer` docstring) found is true
for 99.946% of real BU edges, not 100%; the remaining 0.054% is a real,
separately-documented, deliberately-deferred data-quality limitation
affecting the ORIGINAL model too, not something BiTGAT introduces.

A second, related caveat, also stated before any result exists: the TD
branch's *attention* is structurally vacuous regardless of the Δt fix.
`edge_index` as built gives every non-root node exactly one parent -- a
neighbourhood of size one per destination node -- which is exactly the
"softmax over a single element is always 1" degeneracy `tgat.py`'s own
docstring already identified as the reason the original TGAT went
bottom-up-only in the first place. In the TD branch, `alpha` is always
1.0 for every edge; no genuine attention weighting occurs there. This
does NOT make the TD branch useless -- the learned value projection,
the (now-correct) time encoding of Δt from each node's own parent, and
the FFN transform are all still real, learnable signal, the same way
Bi-GCN's own TD-GCN branch (plain graph convolution, no attention
mechanism at all) is still useful -- but the TD branch's attention
weights specifically carry no information. Stated explicitly so it is
never silently implied that both branches perform genuine attention-
based aggregation symmetrically; only the BU branch does.
======================================================================
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax

from src.models.base import BaseRumourModel
from src.models.tgat import TGATLayer


class _TopDownTGATLayer(TGATLayer):
    """`TGATLayer` with ONE change: `.abs()` instead of `.clamp(min=0.0)`
    on the raw signed time delta, so it produces a correct, non-negative
    Δt magnitude for the TD direction (`src=parent`, where the raw
    `node_time[src] - node_time[dst]` is <= 0), not a uniformly-zeroed
    one. See this module's own docstring for why this exists as a
    subclass here rather than a change to `tgat.py`. Everything else
    (weights, attention, FFN) is unavoidably duplicated from
    `TGATLayer.forward` since the delta computation is inline there,
    not factored into its own overridable method.
    """

    def forward(
        self,
        h: torch.Tensor,
        x_raw: torch.Tensor,
        edge_index_td: torch.Tensor,
        node_time: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = h.shape[0]
        src, dst = edge_index_td[0], edge_index_td[1]  # src=parent, dst=child

        delta_t = (node_time[src] - node_time[dst]).abs()  # the one changed line
        delta_t_log = torch.log1p(delta_t)
        time_enc_edges = self.time_encoding(delta_t_log)
        time_enc_self = self.time_encoding(torch.zeros(num_nodes, device=h.device, dtype=h.dtype))

        z_self = torch.cat([h, time_enc_self], dim=-1)
        z_neighbor = torch.cat([h[src], time_enc_edges], dim=-1)

        head_outputs = []
        for w_q, w_k, w_v in zip(self.w_q, self.w_k, self.w_v):
            q = w_q(z_self)
            k = w_k(z_neighbor)
            v = w_v(z_neighbor)

            q_per_edge = q[dst]
            logits = (q_per_edge * k).sum(dim=-1) / (self.head_dim ** 0.5)
            alpha = pyg_softmax(logits, dst, num_nodes=num_nodes)

            weighted = alpha.unsqueeze(-1) * v
            agg = torch.zeros(num_nodes, self.head_dim, device=h.device, dtype=h.dtype)
            agg = agg.index_add(0, dst, weighted)
            head_outputs.append(agg)

        h_neighborhood = torch.cat(head_outputs, dim=-1)
        combined = torch.cat([h_neighborhood, x_raw], dim=-1)
        return F.relu(self.ffn(combined))


class BiTGATModel(BaseRumourModel):
    is_temporal = True
    supports_heterogeneous = False

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 64,
        time_dim: int = 64,
        num_heads: int = 2,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        # Two independent stacks -- separate weights per branch, same
        # principle as bigcn.py's td_conv*/bu_conv* separation, not the
        # same layer instances reused in both directions.
        self.td_layers = torch.nn.ModuleList()
        self.bu_layers = torch.nn.ModuleList()
        in_dim = input_dim
        for _ in range(num_layers):
            self.td_layers.append(
                _TopDownTGATLayer(in_dim=in_dim, raw_dim=input_dim, time_dim=time_dim,
                                   out_dim=hidden_dim, num_heads=num_heads)
            )
            self.bu_layers.append(
                TGATLayer(in_dim=in_dim, raw_dim=input_dim, time_dim=time_dim,
                          out_dim=hidden_dim, num_heads=num_heads)
            )
            in_dim = hidden_dim

        self.dropout = torch.nn.Dropout(dropout)
        # Each branch pools to hidden_dim; concatenated before the
        # classifier (Bi-GCN's Eq. 11 precedent -- see module docstring).
        self.classifier = torch.nn.Linear(hidden_dim * 2, 2)

    @staticmethod
    def reconstruct_node_time(
        edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int
    ) -> torch.Tensor:
        """Identical logic to TGATModel.reconstruct_node_time -- kept as
        its own copy (not imported) since it is a `@staticmethod` with
        no shared state, and duplicating this one small, already-tested
        piece of arithmetic keeps this file fully self-contained without
        reaching into TGATModel itself (only TGATLayer/TimeEncoding, the
        actual reusable primitives, are imported from tgat.py)."""
        node_time = edge_attr.new_zeros(num_nodes)
        if edge_index.shape[1] > 0:
            node_time[edge_index[1]] = edge_attr.squeeze(-1)
        return node_time

    def _run_branch(
        self,
        layers: torch.nn.ModuleList,
        x: torch.Tensor,
        edge_index_dir: torch.Tensor,
        node_time: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        h = x
        for i, layer in enumerate(layers):
            h = layer(h, x, edge_index_dir, node_time)
            if i < len(layers) - 1:
                h = self.dropout(h)
        return global_mean_pool(h, batch)

    def branch_representations(self, graph_batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Exposes the two branches' pooled representations (`s_td`,
        `s_bu`) separately, before the final concat/classifier -- same
        pattern as `BiGCNModel.branch_representations`, so tests can
        directly confirm each branch's genuine, independent contribution
        to `forward()`'s actual output, not just infer it indirectly."""
        x, edge_index, batch = graph_batch.x, graph_batch.edge_index, graph_batch.batch
        num_nodes = x.shape[0]
        node_time = self.reconstruct_node_time(edge_index, graph_batch.edge_attr, num_nodes)
        edge_index_bu = edge_index.flip(0)

        s_td = self._run_branch(self.td_layers, x, edge_index, node_time, batch)
        s_bu = self._run_branch(self.bu_layers, x, edge_index_bu, node_time, batch)
        return s_td, s_bu

    def forward(self, graph_batch: Batch) -> torch.Tensor:
        s_td, s_bu = self.branch_representations(graph_batch)
        s = torch.cat([s_td, s_bu], dim=1)
        return self.classifier(s)
