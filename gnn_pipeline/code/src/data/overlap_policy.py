"""
Overlap-adaptive exposure-policy targets.

This module defines support-aware exposure interventions used by the
OA-DR-DGNN estimator. The goal is to avoid unsupported pointwise spillover
contrasts and instead evaluate policy-level shifts that remain inside the
empirical exposure support.

The main policy is a local exposure shift:

    g_low(i,t)  = clip(g_obs(i,t) - delta / 2, q_low, q_high)
    g_high(i,t) = clip(g_obs(i,t) + delta / 2, q_low, q_high)

where q_low and q_high are empirical exposure quantiles computed on valid
observation cells only. This produces an overlap-adaptive stochastic policy
contrast rather than a fixed, potentially unsupported SATE contrast.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np


@dataclass
class OverlapPolicyTargets:
    g_low: np.ndarray
    g_high: np.ndarray
    policy_mask: np.ndarray
    metadata: Dict[str, Any]


def _as_numpy(x) -> np.ndarray:
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def compute_overlap_policy_targets(
    g_obs,
    mask,
    cfg: Optional[Mapping[str, Any]] = None,
) -> OverlapPolicyTargets:
    """
    Build overlap-adaptive exposure intervention targets.

    Args:
        g_obs: observed exposure array with shape (T, N).
        mask: valid-observation mask with shape (T, N).
        cfg: mapping with keys:
            - mode: 'local_shift' (default), 'quantile_pair', or 'observed_to_shift'
            - quantile_low: lower support quantile, default 0.20
            - quantile_high: upper support quantile, default 0.80
            - shift_delta: local exposure shift width, default 0.20
            - min_effective_delta: minimum target gap to keep, default 0.03
            - clip_eps: numerical boundary clip, default 0.02

    Returns:
        OverlapPolicyTargets with g_low/g_high arrays, policy_mask, and metadata.
    """
    cfg = dict(cfg or {})
    mode = str(cfg.get("mode", "local_shift"))
    q_low = float(cfg.get("quantile_low", 0.20))
    q_high = float(cfg.get("quantile_high", 0.80))
    delta = float(cfg.get("shift_delta", 0.20))
    min_delta = float(cfg.get("min_effective_delta", 0.03))
    clip_eps = float(cfg.get("clip_eps", 0.02))

    g = _as_numpy(g_obs).astype(np.float64)
    m = _as_numpy(mask).astype(bool)
    finite = np.isfinite(g) & m
    if finite.sum() == 0:
        raise ValueError("No valid exposure cells available for overlap policy.")

    support_low = float(np.quantile(g[finite], q_low))
    support_high = float(np.quantile(g[finite], q_high))
    support_low = max(clip_eps, min(1.0 - clip_eps, support_low))
    support_high = max(support_low + min_delta, min(1.0 - clip_eps, support_high))

    if mode == "local_shift":
        half = 0.5 * delta
        g_low = np.clip(g - half, support_low, support_high)
        g_high = np.clip(g + half, support_low, support_high)
    elif mode == "quantile_pair":
        g_low = np.full_like(g, support_low, dtype=np.float64)
        g_high = np.full_like(g, support_high, dtype=np.float64)
    elif mode == "observed_to_shift":
        g_low = np.clip(g, support_low, support_high)
        g_high = np.clip(g + delta, support_low, support_high)
    else:
        raise ValueError(f"Unknown overlap_policy.mode={mode!r}")

    effective_delta = g_high - g_low
    policy_mask = finite & (effective_delta >= min_delta)

    metadata = {
        "mode": mode,
        "quantile_low": q_low,
        "quantile_high": q_high,
        "support_low": support_low,
        "support_high": support_high,
        "shift_delta": delta,
        "min_effective_delta": min_delta,
        "clip_eps": clip_eps,
        "n_valid": int(finite.sum()),
        "n_policy": int(policy_mask.sum()),
        "policy_coverage_valid": float(policy_mask.sum() / max(finite.sum(), 1)),
        "mean_g_low": float(np.mean(g_low[policy_mask])) if policy_mask.any() else float("nan"),
        "mean_g_high": float(np.mean(g_high[policy_mask])) if policy_mask.any() else float("nan"),
        "mean_delta": float(np.mean(effective_delta[policy_mask])) if policy_mask.any() else float("nan"),
    }
    return OverlapPolicyTargets(
        g_low=g_low.astype(np.float32),
        g_high=g_high.astype(np.float32),
        policy_mask=policy_mask.astype(bool),
        metadata=metadata,
    )



def _sanitize_name(x: str) -> str:
    """Return a compact filesystem/JSON-key safe policy name."""
    import re
    x = str(x).strip().replace(" ", "_")
    x = re.sub(r"[^A-Za-z0-9_.-]+", "_", x)
    return x.strip("_") or "policy"


def policy_name_from_config(cfg: Optional[Mapping[str, Any]], index: int = 0, prefix: str = "grid") -> str:
    """Canonical, pre-specifiable name for an overlap-policy config."""
    cfg = dict(cfg or {})
    if cfg.get("name"):
        return _sanitize_name(str(cfg["name"]))
    mode = str(cfg.get("mode", "local_shift"))
    ql = int(round(100 * float(cfg.get("quantile_low", 0.20))))
    qh = int(round(100 * float(cfg.get("quantile_high", 0.80))))
    d = int(round(100 * float(cfg.get("shift_delta", 0.20))))
    return _sanitize_name(f"{prefix}_{mode}_q{ql:02d}_q{qh:02d}_d{d:02d}")


def policy_key(policy_name: str, estimand: str) -> str:
    """Flat output key. Preserve compatibility keys for the primary policy."""
    if policy_name == "primary":
        return estimand
    return f"{policy_name}__{estimand}"


def build_overlap_policy_config_list(
    cfg: Mapping[str, Any],
    base_key: str = "overlap_policy",
    grid_key: str = "overlap_policy_grid",
) -> List[Tuple[str, Dict[str, Any]]]:
    """Build a list of named policy configs.

    The base policy is emitted as ``("primary", base_cfg)`` when enabled.
    Each grid item inherits from the base config and can override any field.
    Duplicate policy names are made unique deterministically.
    """
    base = dict(cfg.get(base_key, {}) or {})
    out: List[Tuple[str, Dict[str, Any]]] = []
    seen = set()

    if bool(base.get("enabled", False)):
        base.setdefault("name", "primary")
        name = "primary"
        out.append((name, base))
        seen.add(name)

    grid_raw = cfg.get(grid_key, []) or []
    if isinstance(grid_raw, str):
        # Command-line overrides may pass estimator.overlap_policy_grid=[] as a string.
        grid_raw = [] if grid_raw.strip() in ("", "[]", "null", "None") else [grid_raw]
    grid = list(grid_raw)
    for i, item in enumerate(grid):
        if isinstance(item, str):
            # Ignore empty string/list markers; otherwise parse name-only entries
            # as a policy inheriting all base settings.
            if item.strip() in ("", "[]", "null", "None"):
                continue
            item = {"name": item.strip()}
        item = dict(item or {})
        pcfg = dict(base)
        pcfg.update(item)
        pcfg["enabled"] = bool(pcfg.get("enabled", True))
        if not pcfg["enabled"]:
            continue
        name = policy_name_from_config(pcfg, index=i, prefix=f"grid{i}")
        if name == "primary":
            name = policy_name_from_config({**pcfg, "name": f"grid{i}_primary"}, index=i)
        base_name = name
        j = 2
        while name in seen:
            name = f"{base_name}_{j}"
            j += 1
        pcfg["name"] = name
        out.append((name, pcfg))
        seen.add(name)
    return out


# --------------------------------------------------------------------------- #
# Serialization helpers for locked-policy placebo experiments
# --------------------------------------------------------------------------- #

def save_policy_targets(targets_by_name: Mapping[str, OverlapPolicyTargets], path: str) -> None:
    """Save named overlap-policy targets to disk for locked placebo runs."""
    import os
    import pickle
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(dict(targets_by_name), f, protocol=pickle.HIGHEST_PROTOCOL)


def load_policy_targets(path: str) -> Dict[str, OverlapPolicyTargets]:
    """Load named overlap-policy targets saved by :func:`save_policy_targets`."""
    import pickle
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict of policy targets in {path}, got {type(obj)!r}")
    return obj


def compute_policy_targets_for_config(g_obs, mask, estimator_cfg: Mapping[str, Any]) -> Dict[str, OverlapPolicyTargets]:
    """Compute all named primary/grid policy targets for a given estimator config."""
    out: Dict[str, OverlapPolicyTargets] = {}
    for name, pcfg in build_overlap_policy_config_list(estimator_cfg):
        targets = compute_overlap_policy_targets(g_obs, mask, pcfg)
        md = dict(targets.metadata)
        md["policy_name"] = name
        targets.metadata = md
        out[name] = targets
    return out
