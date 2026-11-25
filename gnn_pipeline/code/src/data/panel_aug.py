"""Pre-treatment history-feature augmentation for MIMIC/semi-synthetic panels.

This module appends pre-treatment and lagged history features to ``panel.X``
without changing treatment, exposure, outcome, mask, or graph structure. It is
used only in prespecified diagnostic branches that are rerun from scratch.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch


def _lag(x: torch.Tensor, k: int) -> torch.Tensor:
    """Past lag by k steps for an array shaped (T, N). First k rows are zero."""
    k = int(k)
    out = torch.zeros_like(x)
    if k <= 0:
        return x.clone()
    if x.shape[0] > k:
        out[k:] = x[:-k]
    return out


def _rolling_mean_past(x: torch.Tensor, window: int) -> torch.Tensor:
    """Past-only rolling mean over lags 1..window for x shaped (T, N)."""
    window = int(window)
    if window <= 0:
        return torch.zeros_like(x)
    vals = [_lag(x, k) for k in range(1, window + 1)]
    return torch.stack(vals, dim=0).mean(dim=0)


def _masked_time_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of x across patients at each time among valid cells; shape (T,)."""
    m = mask.float()
    denom = m.sum(dim=1).clamp(min=1.0)
    return (x.float() * m).sum(dim=1) / denom


def _degree_features(edge_idx: Sequence[torch.Tensor], T: int, N: int, device, dtype) -> torch.Tensor:
    """Log-degree per cell, standardized over the panel. Shape: (T, N)."""
    deg = torch.zeros((T, N), device=device, dtype=dtype)
    for t, ei in enumerate(edge_idx):
        if t >= T:
            break
        if ei is None or ei.numel() == 0:
            continue
        dst = ei[1].long().to(device)
        valid = (dst >= 0) & (dst < N)
        dst = dst[valid]
        if dst.numel() == 0:
            continue
        deg[t].index_add_(0, dst, torch.ones_like(dst, dtype=dtype))
    deg = torch.log1p(deg)
    return (deg - deg.mean()) / deg.std().clamp(min=1e-6)


def _standardize_new_block(X_aug: torch.Tensor, old_dim: int, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Standardize appended features without changing the baseline feature block."""
    if X_aug.shape[-1] <= old_dim:
        return X_aug
    new_block = X_aug[..., old_dim:]
    if mask is not None and mask.numel() == new_block.shape[0] * new_block.shape[1]:
        keep = mask.bool().unsqueeze(-1).expand_as(new_block)
        vals = new_block[keep].reshape(-1, new_block.shape[-1])
        if vals.numel() > 0:
            mean = vals.mean(dim=0).view(1, 1, -1)
            std = vals.std(dim=0).clamp(min=1e-6).view(1, 1, -1)
        else:
            mean = new_block.mean(dim=(0, 1), keepdim=True)
            std = new_block.std(dim=(0, 1), keepdim=True).clamp(min=1e-6)
    else:
        mean = new_block.mean(dim=(0, 1), keepdim=True)
        std = new_block.std(dim=(0, 1), keepdim=True).clamp(min=1e-6)
    X_aug[..., old_dim:] = torch.nan_to_num((new_block - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
    return X_aug


def augment_panel_history(panel, cfg: Mapping[str, Any] | None = None):
    """Append lagged-history covariates to ``panel.X`` in-place and return panel.

    Config keys under ``data.history_features``:
        enabled: bool
        lags: list[int], default [1, 2, 3]
        rolling_windows: list[int], default [2, 3]
        include_time_index: bool, default true
        include_time_treatment_intensity: bool, default true
        include_time_exposure_intensity: bool, default true
        include_degree: bool, default true
        standardize_new_features: bool, default true

    All treatment/exposure summaries are past-only. Current A_t and current g_t
    are intentionally not appended, to avoid conditioning on the intervention
    variables being evaluated by the DR score.
    """
    cfg = dict(cfg or {})
    if not bool(cfg.get("enabled", False)):
        return panel

    X = panel.X
    A = panel.A.float().to(X.device)
    g = panel.g.float().to(X.device)
    mask = panel.mask.float().to(X.device)
    T, N = A.shape
    old_dim = int(X.shape[-1])
    device = X.device
    dtype = X.dtype

    lags = [int(x) for x in cfg.get("lags", [1, 2, 3])]
    rolling_windows = [int(x) for x in cfg.get("rolling_windows", [2, 3])]

    extra: list[torch.Tensor] = []
    names: list[str] = []

    for k in lags:
        extra.append(_lag(A, k).unsqueeze(-1).to(dtype)); names.append(f"A_lag{k}")
        extra.append(_lag(g, k).unsqueeze(-1).to(dtype)); names.append(f"g_lag{k}")

    for w in rolling_windows:
        extra.append(_rolling_mean_past(A, w).unsqueeze(-1).to(dtype)); names.append(f"A_rollpast{w}")
        extra.append(_rolling_mean_past(g, w).unsqueeze(-1).to(dtype)); names.append(f"g_rollpast{w}")

    if bool(cfg.get("include_time_index", True)):
        t = torch.linspace(0.0, 1.0, T, device=device, dtype=dtype).view(T, 1).expand(T, N)
        extra.append(t.unsqueeze(-1)); names.append("time_index")

    if bool(cfg.get("include_time_treatment_intensity", True)):
        a_lag1 = _lag(A, 1)
        a_intensity = _masked_time_mean(a_lag1, mask).view(T, 1).expand(T, N)
        extra.append(a_intensity.unsqueeze(-1).to(dtype)); names.append("time_A_lag1_mean")

    if bool(cfg.get("include_time_exposure_intensity", True)):
        g_lag1 = _lag(g, 1)
        g_intensity = _masked_time_mean(g_lag1, mask).view(T, 1).expand(T, N)
        extra.append(g_intensity.unsqueeze(-1).to(dtype)); names.append("time_g_lag1_mean")

    if bool(cfg.get("include_degree", True)):
        deg = _degree_features(panel.edge_idx, T, N, device=device, dtype=dtype)
        extra.append(deg.unsqueeze(-1)); names.append("log_degree_std")

    if not extra:
        return panel

    X_aug = torch.cat([X] + extra, dim=-1)
    if bool(cfg.get("standardize_new_features", True)):
        X_aug = _standardize_new_block(X_aug, old_dim=old_dim, mask=mask)

    panel.X = X_aug
    meta = {
        "enabled": True,
        "old_dim": old_dim,
        "new_dim": int(X_aug.shape[-1]),
        "n_added": int(X_aug.shape[-1] - old_dim),
        "feature_names_added": names,
        "lags": lags,
        "rolling_windows": rolling_windows,
    }
    panel.config = getattr(panel, "config", {}) or {}
    panel.config["history_features"] = meta
    return panel
