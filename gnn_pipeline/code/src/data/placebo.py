"""Placebo transformations for real-outcome network-interference experiments.

These functions mutate a SyntheticPanel in-place and then recompute exposure g.
They are intended for M4 validation, not for M3 semi-synthetic training.

The transformation respects ``panel.config['exposure_mode']`` when recomputing g, so
structural placebo diagnostics can be run under alternative exposure mappings
such as ``global_adjusted_mean`` without silently reverting to neighbor mean.
"""
from __future__ import annotations

from typing import Literal

import torch

from .exposure import recompute_panel_exposure


def _exposure_mode(panel) -> str:
    cfg = getattr(panel, "config", {}) or {}
    # ``run_semisynth.py`` writes this key before placebo if data.exposure_mode is set.
    return str(cfg.get("exposure_mode", cfg.get("data", {}).get("exposure_mode", "mean")))


def _recompute_exposure(panel) -> None:
    """Recompute panel.g from panel.A and panel.edge_idx using the configured exposure mode."""
    recompute_panel_exposure(panel, _exposure_mode(panel))


def patient_level_permutation(panel, seed: int = 0) -> None:
    """Permute patient treatment trajectories once, preserving within-patient time structure."""
    gen = torch.Generator(device=panel.A.device)
    gen.manual_seed(int(seed))
    perm = torch.randperm(panel.n_nodes, generator=gen, device=panel.A.device)
    panel.A = panel.A[:, perm].clone()
    _recompute_exposure(panel)


def future_treatment_placebo(panel, lag: int = 1) -> None:
    """Replace A_t by future A_{t+lag}; last lag steps repeat the last available future value."""
    lag = max(1, int(lag))
    A = panel.A.clone()
    if A.shape[0] <= lag:
        panel.A = torch.roll(A, shifts=-1, dims=0)
    else:
        A_new = A.clone()
        A_new[:-lag] = A[lag:]
        A_new[-lag:] = A[-1:].expand(lag, -1)
        panel.A = A_new
    _recompute_exposure(panel)


def graph_randomized_placebo(panel, seed: int = 0) -> None:
    """Randomize graph endpoints within each timestep while preserving edge count.

    This is a structural placebo. It preserves the number of directed edges per
    time step but breaks the observed patient-neighborhood structure.
    """
    gen = torch.Generator(device=panel.A.device)
    gen.manual_seed(int(seed))
    new_edges = []
    n = panel.n_nodes
    for edge in panel.edge_idx:
        if edge.numel() == 0:
            new_edges.append(edge.clone())
            continue
        e = edge.shape[1]
        src = torch.randint(0, n, (e,), generator=gen, device=edge.device)
        dst = torch.randint(0, n, (e,), generator=gen, device=edge.device)
        same = src == dst
        dst[same] = (dst[same] + 1) % n
        new_edges.append(torch.stack([src, dst], dim=0).long())
    panel.edge_idx = new_edges
    _recompute_exposure(panel)


def apply_placebo(
    panel,
    placebo_type: Literal["patient_perm", "future_treatment", "graph_randomized"] = "patient_perm",
    seed: int = 0,
    future_lag: int = 1,
) -> None:
    """Apply a named placebo transformation in-place."""
    placebo_type = str(placebo_type)
    if placebo_type == "patient_perm":
        patient_level_permutation(panel, seed=seed)
    elif placebo_type == "future_treatment":
        future_treatment_placebo(panel, lag=future_lag)
    elif placebo_type == "graph_randomized":
        graph_randomized_placebo(panel, seed=seed)
    else:
        raise ValueError(f"Unknown placebo_type={placebo_type!r}")
