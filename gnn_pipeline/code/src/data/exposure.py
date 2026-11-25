"""
Exposure-mapping functions  φ : {A_{j,t} : j ∈ N_t(i)}  ↦  g_{i,t} ∈ R.

The proposal explicitly varies exposure-mapping choice in the ablation study,
so we keep it pluggable.

All functions take:
    A_t:        (N,) tensor of treatments at time t
    edge_index: (2, E) tensor for the (undirected) graph at time t
and return a (N,) tensor of exposures.
"""

from __future__ import annotations

from typing import Callable, Dict

import torch


def _neighbor_aggregate(A_t: torch.Tensor, edge_index: torch.Tensor, mode: str) -> torch.Tensor:
    """
    Compute per-node aggregate of neighbor treatments.
    Edge index is assumed to contain both directions (i,j) and (j,i).
    `mode` ∈ {'mean', 'sum', 'max', 'fraction_treated'}.
    Isolated nodes get 0.
    """
    n = A_t.shape[0]
    if edge_index.numel() == 0:
        return torch.zeros(n, dtype=A_t.dtype, device=A_t.device)

    src, dst = edge_index[0], edge_index[1]
    nbr_treat = A_t[src]  # value coming from src into dst

    if mode == "sum":
        out = torch.zeros(n, dtype=A_t.dtype, device=A_t.device).scatter_add_(0, dst, nbr_treat)
        return out
    if mode in ("mean", "fraction_treated"):
        # mean and fraction_treated coincide when A is binary
        out_sum = torch.zeros(n, dtype=A_t.dtype, device=A_t.device).scatter_add_(0, dst, nbr_treat)
        deg = torch.zeros(n, dtype=A_t.dtype, device=A_t.device).scatter_add_(
            0, dst, torch.ones_like(nbr_treat)
        )
        deg = deg.clamp(min=1.0)
        return out_sum / deg
    if mode == "max":
        out = torch.full((n,), float("-inf"), dtype=A_t.dtype, device=A_t.device)
        out = out.scatter_reduce(0, dst, nbr_treat, reduce="amax", include_self=True)
        out[out == float("-inf")] = 0.0
        return out
    raise ValueError(f"Unknown exposure mode: {mode}")


def exposure_mean(A_t: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """g_{i,t} = mean of neighbor treatments (default)."""
    return _neighbor_aggregate(A_t, edge_index, "mean")


def exposure_max(A_t: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """g_{i,t} = max of neighbor treatments — i.e. 'any neighbor treated'."""
    return _neighbor_aggregate(A_t, edge_index, "max")


def exposure_fraction(A_t: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Same as mean for binary A; explicit name in the ablation."""
    return _neighbor_aggregate(A_t, edge_index, "fraction_treated")


def exposure_weighted(A_t: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
    """
    Edge-weighted neighbor mean, optional and only used when graph carries weights
    (e.g. days of overlap in the ward).
    """
    n = A_t.shape[0]
    src, dst = edge_index[0], edge_index[1]
    contrib = A_t[src] * edge_weight
    num = torch.zeros(n, dtype=A_t.dtype, device=A_t.device).scatter_add_(0, dst, contrib)
    den = torch.zeros(n, dtype=A_t.dtype, device=A_t.device).scatter_add_(0, dst, edge_weight)
    return num / den.clamp(min=1e-8)



def exposure_global_adjusted_mean(A_t: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Ward/time-adjusted local exposure diagnostic.

    Computes ``0.5 + neighbor_mean(A_t) - mean(A_t)`` and clips to
    ``[0.02, 0.98]``. This preserves local deviations from the time-level
    treatment intensity while keeping the target inside the continuous-support
    interval expected by the current Beta-density DR implementation.

    This is a diagnostic exposure mapping. Do not mix its outputs with the
    baseline ``mean`` exposure in the same aggregate.
    """
    local = exposure_mean(A_t, edge_index)
    valid_mean = A_t.float().mean()
    return (0.5 + local - valid_mean).clamp(0.02, 0.98)


def exposure_centered_neighbor_mean(A_t: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Alias for ``exposure_global_adjusted_mean`` with a descriptive name."""
    return exposure_global_adjusted_mean(A_t, edge_index)


def recompute_panel_exposure(panel, mode: str = "mean"):
    """Recompute ``panel.g`` from ``panel.A`` and ``panel.edge_idx`` in-place.

    Supported modes:
        - ``mean``: baseline neighbor mean treatment exposure.
        - ``fraction``: same as mean for binary treatment.
        - ``max``: any-neighbor-treated exposure.
        - ``global_adjusted_mean``: local neighbor mean minus time-level
          treatment intensity, shifted by +0.5 and clipped to [0.02, 0.98].
        - ``centered_neighbor_mean``: alias of global_adjusted_mean.

    Returns the mutated panel for convenient chaining.
    """
    mode = str(mode or "mean")
    if mode not in EXPOSURE_FUNCS:
        raise ValueError(f"Unknown exposure mode: {mode!r}. Available: {sorted(EXPOSURE_FUNCS)}")
    fn = EXPOSURE_FUNCS[mode]
    g_new = torch.zeros_like(panel.g)
    for t in range(panel.n_timesteps):
        g_new[t] = fn(panel.A[t], panel.edge_idx[t])
    panel.g = g_new
    panel.config = getattr(panel, "config", {}) or {}
    panel.config["exposure_mode"] = mode
    return panel


EXPOSURE_FUNCS: Dict[str, Callable] = {
    "mean": exposure_mean,
    "max": exposure_max,
    "fraction": exposure_fraction,
    "global_adjusted_mean": exposure_global_adjusted_mean,
    "centered_neighbor_mean": exposure_centered_neighbor_mean,
}
