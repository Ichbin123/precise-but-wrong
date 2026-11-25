"""
Spatio-Temporal GNN backbone shared by the outcome and propensity heads.

Architecture (proposal §1.6):
    For each timestep t:
        h_t^(0) = Linear([X_{i,t}, A_{i,t}, g_{i,t}])
        h_t^(l+1) = GNN_l(h_t^(l), edge_index_t)        # spatial mixing
    Then a temporal aggregator across t produces the final per-(i,t) embedding,
    which is fed to one of the two heads (outcome_head, propensity_head).
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn

# torch_geometric imports — only used inside forward; if unavailable the file
# still imports so unit tests on data layer can run. We re-import lazily.
try:
    from torch_geometric.nn import GATConv, GCNConv, SAGEConv
    _PYG_AVAILABLE = True
except Exception:  # pragma: no cover
    _PYG_AVAILABLE = False
    GATConv = GCNConv = SAGEConv = None  # type: ignore


class SimpleMeanGraphConv(nn.Module):
    """Small PyTorch fallback used when torch_geometric is unavailable."""

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.neigh_linear = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        if edge_index.numel() == 0:
            neigh = torch.zeros_like(x)
        else:
            src, dst = edge_index[0].long(), edge_index[1].long()
            valid = (src >= 0) & (src < n) & (dst >= 0) & (dst < n)
            src, dst = src[valid], dst[valid]
            neigh = torch.zeros_like(x)
            neigh.index_add_(0, dst, x[src])
            deg = torch.zeros(n, device=x.device, dtype=x.dtype)
            deg.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
            neigh = neigh / deg.clamp(min=1.0).unsqueeze(-1)
        return self.self_linear(x) + self.neigh_linear(neigh)


def _make_gnn_layer(gnn_type: str, in_dim: int, out_dim: int) -> nn.Module:
    if not _PYG_AVAILABLE:
        print("[st_gnn] torch_geometric is not installed; using SimpleMeanGraphConv fallback.")
        return SimpleMeanGraphConv(in_dim, out_dim)
    if gnn_type == "gcn":
        return GCNConv(in_dim, out_dim)
    if gnn_type == "gat":
        # multi-head attention with concat=False so output is (N, out_dim)
        return GATConv(in_dim, out_dim, heads=4, concat=False, dropout=0.1)
    if gnn_type == "sage":
        return SAGEConv(in_dim, out_dim)
    raise ValueError(f"Unknown gnn_type: {gnn_type}")


class STGNNEncoder(nn.Module):
    """
    Spatio-temporal encoder.

    Args:
        input_dim   : dimension of [X, A, g] concatenation.
        hidden_dim  : hidden dimension throughout the network.
        n_gnn_layers: number of GNN layers per timestep.
        gnn_type    : 'gcn' | 'gat' | 'sage'.
        temporal_type: 'gru' | 'transformer'.
        dropout     : dropout rate.

    Forward:
        X:   (T, N, d_x)
        A:   (T, N)
        g:   (T, N)
        edge_index_list: list of (2, E_t) tensors, length T.
    Returns:
        H:   (T, N, hidden_dim)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        n_gnn_layers: int = 2,
        gnn_type: str = "gat",
        temporal_type: str = "gru",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        self.gnn_layers = nn.ModuleList(
            [_make_gnn_layer(gnn_type, hidden_dim, hidden_dim) for _ in range(n_gnn_layers)]
        )
        self.gnn_act = nn.ELU()
        self.gnn_dropout = nn.Dropout(dropout)

        self.temporal_type = temporal_type
        if temporal_type == "gru":
            self.temporal = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        elif temporal_type == "transformer":
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=2 * hidden_dim,
                dropout=dropout,
                batch_first=False,
            )
            self.temporal = nn.TransformerEncoder(enc_layer, num_layers=2)
        else:
            raise ValueError(f"Unknown temporal_type: {temporal_type}")

    def forward(
        self,
        X: torch.Tensor,
        A: torch.Tensor,
        g: torch.Tensor,
        edge_index_list: List[torch.Tensor],
    ) -> torch.Tensor:
        T, N, d_x = X.shape
        device = X.device

        # Step 1: per-timestep spatial encoding
        H_per_t = []
        for t in range(T):
            inp = torch.cat([X[t], A[t].unsqueeze(-1), g[t].unsqueeze(-1)], dim=-1)
            h = self.input_proj(inp)
            ei = edge_index_list[t].to(device)
            for layer in self.gnn_layers:
                h_new = layer(h, ei)
                h_new = self.gnn_act(h_new)
                h_new = self.gnn_dropout(h_new)
                h = h + h_new  # residual
            H_per_t.append(h)
        H_spatial = torch.stack(H_per_t, dim=0)  # (T, N, H)

        # Step 2: temporal aggregation. We want H[t, i] to depend only on info
        # up to time t (causal), so we use a unidirectional GRU or causal mask.
        if self.temporal_type == "gru":
            # GRU expects (T, N, H) with batch_first=False
            H_temporal, _ = self.temporal(H_spatial)
        else:
            # Causal mask for transformer
            mask = torch.triu(
                torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1
            )
            H_temporal = self.temporal(H_spatial, mask=mask)

        return H_temporal  # (T, N, hidden_dim)
