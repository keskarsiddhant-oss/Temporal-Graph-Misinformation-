"""
src/models/tgat.py (README Section 5.1/6.1/6.4/7.2).

TGAT (Xu et al., "Inductive Representation Learning on Temporal Graphs,"
ICLR 2020, arXiv:2002.07962 -- verified directly against the source
paper's own equations this session, not a secondhand description). The
temporal arm of the primary hypothesis test (Section 6.1) -- the first
and only model in this project's essential set where `edge_attr`'s
relative-time values are genuinely consumed, not deliberately ignored
like every static model (`gcn.py`/`graphsage.py`/`bigcn.py`).

======================================================================
DELIBERATE, JUSTIFIED DEPARTURE FROM THE SOURCE PAPER'S CAUSAL SETTING
======================================================================
Xu et al.'s TGAT is designed for a *streaming* temporal graph and a
*link-prediction* task: given query time `t`, predict a future edge
using only neighbours whose interaction with the target happened
strictly *before* `t` (their Figure 1C's causal constraint -- using a
later interaction to predict an earlier one is a genuine information
leak in that setting). Applied literally to this project's cascades,
"strictly prior neighbours" for any non-root node is just its one
parent -- and self-attention over a neighbourhood of size one is
vacuous (softmax over a single element is always 1; no weighting can
happen at all). That would make TGAT's one signature mechanism
(temporal self-attention over multiple neighbours) inert for nearly
every node.

This project's task is different **in kind, not just in degree**: graph
classification of an already-complete, fully-observed cascade, where
the entire tree exists identically at both train and test time. There
is no future edge to leak from, because nothing about time itself is
being predicted -- the label is a property of the whole finished
object. Given that, this model aggregates **bottom-up** (child -> parent,
`edge_index.flip(0)`), which is the direction with genuine multi-neighbour
structure in a tree (a claim can have many replies; a reply has exactly
one parent) -- the same direction `bigcn.py`'s BU-GCN already uses and
that this project has already validated and accepted. Applying the same
reasoning to TGAT is consistent with that precedent, not a new kind of
departure. Confirmed and approved explicitly (session 24, 2026-08-06)
before implementation, specifically because it changes which
information the model architecturally can and cannot see, not merely
an engineering convenience.
======================================================================

Other deliberate simplifications relative to the source paper, each
kept narrow and stated rather than silently taken:
- No streaming/inductive new-node machinery and no link-prediction
  training objective (the paper's Eq. 8) -- TGAT is used purely as a
  node/graph feature extractor feeding a classification head, which the
  paper itself notes is a valid use ("the TGAT layer can be implemented
  for node classification task").
- Time-encoding dimension (`time_dim`) is set independently of the raw
  384-dim input (the paper fixes `dT = d` "for simplicity" on its own
  100-dim setup); `time_dim=64` here, matching this project's other
  models' `hidden_dim`, to keep parameter count sane against a much
  larger input dimension.
- No neighbourhood dropout/sampling (Section 3.4 of the paper) -- same
  reasoning as `graphsage.py`'s note: these cascades are small enough
  that full-neighbourhood attention is exact and cheap.
- 2 layers, 2 attention heads -- matching the paper's own reported best
  configuration (Section 4.4: "Using two TGAT layers and two attention
  heads... give the best validation performance"), not chosen
  independently.
- `Δt` is `log1p`-transformed before entering the time encoding --
  reusing the exact transform already used in `node_features.py`'s
  structural features for the same reason (compressing real relative-
  time's wide dynamic range, confirmed up to tens of thousands of
  seconds in real PHEME data), not inventing a new convention. Verified
  empirically against real data in this session's smoke test, not just
  asserted (see `scripts/smoke_test_tgat.py`'s output).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax

from src.models.base import BaseRumourModel


class TimeEncoding(torch.nn.Module):
    """The functional time encoding (Xu et al., Eq. 5), derived from
    Bochner's theorem: Φ_d(Δt) = sqrt(2/d) * [cos(ω1 Δt), sin(ω1 Δt),
    ..., cos(ω_{d/2} Δt), sin(ω_{d/2} Δt)]. `ω` are free, learned
    parameters -- the paper's own "non-parametric" choice (Section 3.1),
    preferred over flow-based alternatives for parameter efficiency and
    because it needs no per-batch sampling.

    Exposed as its own module specifically so it can be unit-tested in
    isolation (README-standing-principle: test the specific mechanism a
    new capability depends on, not just its downstream effects) --
    `tests/unit/test_tgat.py::TestTimeEncoding` confirms this function
    itself is non-degenerate (Φ(0) is a fixed reference, Φ(Δt1)≠Φ(Δt2)
    for Δt1≠Δt2), separately from confirming the encoding actually
    reaches the model's output.
    """

    def __init__(self, dim: int = 64):
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"TimeEncoding dim must be even, got {dim}.")
        self.dim = dim
        self.num_freqs = dim // 2
        self.omega = torch.nn.Parameter(torch.randn(self.num_freqs))
        self.scale = (2.0 / dim) ** 0.5

    def forward(self, delta_t: torch.Tensor) -> torch.Tensor:
        """delta_t: [*] (any shape) of already log1p-transformed,
        non-negative time differences. Returns [*, dim]."""
        angles = delta_t.unsqueeze(-1) * self.omega  # [*, num_freqs]
        return self.scale * torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)


class TGATLayer(torch.nn.Module):
    """One temporal graph attention layer (Xu et al., Section 3.2,
    Eqs. 6-9), adapted per this module's docstring: aggregates bottom-up
    (children -> parent) rather than the paper's literal "strictly
    prior interactions" direction.

    `Δt` for edge (child=src, parent=dst) is `node_time[src] -
    node_time[dst]` -- always >= 0, since a child's cascade-relative
    arrival time is always later than its parent's (confirmed by
    construction, `src/graphs/builder.py`/`timestamp_utils.py`).
    """

    def __init__(
        self,
        in_dim: int,
        raw_dim: int,
        time_dim: int,
        out_dim: int,
        num_heads: int = 2,
    ):
        super().__init__()
        if out_dim % num_heads != 0:
            raise ValueError(f"out_dim ({out_dim}) must be divisible by num_heads ({num_heads}).")
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.time_encoding = TimeEncoding(time_dim)

        qkv_in = in_dim + time_dim
        self.w_q = torch.nn.ModuleList(
            [torch.nn.Linear(qkv_in, self.head_dim, bias=False) for _ in range(num_heads)]
        )
        self.w_k = torch.nn.ModuleList(
            [torch.nn.Linear(qkv_in, self.head_dim, bias=False) for _ in range(num_heads)]
        )
        self.w_v = torch.nn.ModuleList(
            [torch.nn.Linear(qkv_in, self.head_dim, bias=False) for _ in range(num_heads)]
        )
        # FFN combining the aggregated neighbourhood representation with
        # the node's own ORIGINAL raw feature (`x_raw`, constant across
        # layers) -- per the paper's literal Eq.: h̃_0^(l)(t) =
        # FFN(h(t)||x0), using "x0" (the raw feature), not the evolving
        # per-layer hidden state, for this specific skip connection.
        self.ffn = torch.nn.Sequential(
            torch.nn.Linear(out_dim + raw_dim, out_dim),
            torch.nn.ReLU(),
            torch.nn.Linear(out_dim, out_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        x_raw: torch.Tensor,
        edge_index_bu: torch.Tensor,
        node_time: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = h.shape[0]
        src, dst = edge_index_bu[0], edge_index_bu[1]  # src=child, dst=parent

        delta_t = (node_time[src] - node_time[dst]).clamp(min=0.0)
        delta_t_log = torch.log1p(delta_t)  # see module docstring on why log1p
        time_enc_edges = self.time_encoding(delta_t_log)  # [E, time_dim]
        time_enc_self = self.time_encoding(torch.zeros(num_nodes, device=h.device, dtype=h.dtype))

        z_self = torch.cat([h, time_enc_self], dim=-1)  # [N, in_dim+time_dim] -- queries
        z_neighbor = torch.cat([h[src], time_enc_edges], dim=-1)  # [E, in_dim+time_dim] -- keys/values

        head_outputs = []
        for w_q, w_k, w_v in zip(self.w_q, self.w_k, self.w_v):
            q = w_q(z_self)  # [N, head_dim]
            k = w_k(z_neighbor)  # [E, head_dim]
            v = w_v(z_neighbor)  # [E, head_dim]

            q_per_edge = q[dst]  # [E, head_dim] -- each edge's target's own query
            logits = (q_per_edge * k).sum(dim=-1) / (self.head_dim ** 0.5)  # [E]
            # Softmax grouped by destination node -- exactly the ragged,
            # per-node-neighbourhood softmax GATConv itself uses
            # internally; a leaf (no children, no incoming bu-edges)
            # simply gets no terms in this softmax and no aggregated
            # contribution below, which is correct (empty neighbourhood
            # -> zero neighbourhood representation, not an error).
            alpha = pyg_softmax(logits, dst, num_nodes=num_nodes)  # [E]

            weighted = alpha.unsqueeze(-1) * v  # [E, head_dim]
            agg = torch.zeros(num_nodes, self.head_dim, device=h.device, dtype=h.dtype)
            agg = agg.index_add(0, dst, weighted)  # [N, head_dim]
            head_outputs.append(agg)

        h_neighborhood = torch.cat(head_outputs, dim=-1)  # [N, out_dim]
        combined = torch.cat([h_neighborhood, x_raw], dim=-1)
        return F.relu(self.ffn(combined))


class TGATModel(BaseRumourModel):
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
        self.layers = torch.nn.ModuleList()
        in_dim = input_dim
        for _ in range(num_layers):
            self.layers.append(
                TGATLayer(
                    in_dim=in_dim,
                    raw_dim=input_dim,
                    time_dim=time_dim,
                    out_dim=hidden_dim,
                    num_heads=num_heads,
                )
            )
            in_dim = hidden_dim
        self.dropout = torch.nn.Dropout(dropout)
        self.classifier = torch.nn.Linear(hidden_dim, 2)

    @staticmethod
    def reconstruct_node_time(
        edge_index: torch.Tensor, edge_attr: torch.Tensor, num_nodes: int
    ) -> torch.Tensor:
        """Reconstructs each node's own cascade-relative-time from
        `edge_attr` (README Section 7.2: `edge_attr` is each edge's
        *child* node's own `relative_time`, per `builder.py`) --
        `node_time[child] = edge_attr` on the child's own incoming edge;
        the root gets 0 implicitly (it never appears as a destination,
        and `relative_time` is always 0.0 for the root by construction,
        `src/datasets/schema.py`). Deliberately reconstructed here,
        inside this model, rather than by modifying `builder.py`/
        `node_features.py` (already reviewed and frozen) -- this is an
        exact reconstruction of a value those modules already computed
        and stored, not an approximation or a new assumption.
        """
        node_time = edge_attr.new_zeros(num_nodes)
        if edge_index.shape[1] > 0:
            node_time[edge_index[1]] = edge_attr.squeeze(-1)
        return node_time

    def forward(self, graph_batch: Batch) -> torch.Tensor:
        x, edge_index, batch = graph_batch.x, graph_batch.edge_index, graph_batch.batch
        num_nodes = x.shape[0]

        node_time = self.reconstruct_node_time(edge_index, graph_batch.edge_attr, num_nodes)
        edge_index_bu = edge_index.flip(0)  # bottom-up: see module docstring

        h = x
        for i, layer in enumerate(self.layers):
            h = layer(h, x, edge_index_bu, node_time)
            if i < len(self.layers) - 1:
                h = self.dropout(h)

        pooled = global_mean_pool(h, batch)
        return self.classifier(pooled)
