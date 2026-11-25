"""Local-constant, local-linear, and local-quadratic aggregation for cross-fitted DR scores.

For each treatment arm and target exposure, the order-p residual correction is the
intercept of a weighted polynomial regression on standardized exposure offsets.
Order 0 is local constant, order 1 is local linear, and order 2 is local quadratic."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch

SMOOTHER_LOCAL_CONSTANT = "local_constant"
SMOOTHER_LOCAL_LINEAR = "local_linear"
SMOOTHER_LOCAL_QUADRATIC = "local_quadratic"
VALID_SMOOTHERS = {
    SMOOTHER_LOCAL_CONSTANT,
    SMOOTHER_LOCAL_LINEAR,
    SMOOTHER_LOCAL_QUADRATIC,
}

# order of each smoother (0=LC, 1=LL, 2=LQ)
SMOOTHER_ORDER = {
    SMOOTHER_LOCAL_CONSTANT: 0,
    SMOOTHER_LOCAL_LINEAR: 1,
    SMOOTHER_LOCAL_QUADRATIC: 2,
}


def normalize_smoother_name(name: str) -> str:
    value = str(name or SMOOTHER_LOCAL_CONSTANT).strip().lower().replace("-", "_")
    aliases = {
        "lc": SMOOTHER_LOCAL_CONSTANT,
        "constant": SMOOTHER_LOCAL_CONSTANT,
        "nw": SMOOTHER_LOCAL_CONSTANT,
        "local_constant": SMOOTHER_LOCAL_CONSTANT,
        "ll": SMOOTHER_LOCAL_LINEAR,
        "linear": SMOOTHER_LOCAL_LINEAR,
        "local_linear": SMOOTHER_LOCAL_LINEAR,
        "lq": SMOOTHER_LOCAL_QUADRATIC,
        "quadratic": SMOOTHER_LOCAL_QUADRATIC,
        "order2": SMOOTHER_LOCAL_QUADRATIC,
        "local_quadratic": SMOOTHER_LOCAL_QUADRATIC,
    }
    if value not in aliases:
        raise ValueError(f"unknown smoother={name!r}; expected one of {sorted(VALID_SMOOTHERS)}")
    return aliases[value]


def _flatten_valid(
    mu_all: torch.Tensor,
    r_all: torch.Tensor,
    iw_all: torch.Tensor,
    u_all: Optional[torch.Tensor],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    mu = mu_all.detach().cpu().flatten().numpy().astype(np.float64, copy=False)
    r = r_all.detach().cpu().flatten().numpy().astype(np.float64, copy=False)
    iw = iw_all.detach().cpu().flatten().numpy().astype(np.float64, copy=False)
    keep = np.isfinite(mu) & np.isfinite(r) & np.isfinite(iw)
    u = None
    if u_all is not None:
        u = u_all.detach().cpu().flatten().numpy().astype(np.float64, copy=False)
        keep &= np.isfinite(u)
    return mu[keep], r[keep], iw[keep], None if u is None else u[keep]


def _local_constant_from_arrays(mu: np.ndarray, r: np.ndarray, iw: np.ndarray) -> Dict[str, float]:
    n = int(mu.size)
    if n == 0:
        return {
            "dr": float("nan"), "se_naive": float("nan"), "n_eff": 0,
            "g_comp": float("nan"), "correction": float("nan"),
            "smoother": SMOOTHER_LOCAL_CONSTANT,
        }
    mu_bar = float(np.mean(mu))
    sum_iw = float(np.sum(iw))
    if not math.isfinite(sum_iw) or sum_iw <= 1e-12:
        return {
            "dr": mu_bar, "se_naive": float("nan"), "n_eff": n,
            "g_comp": mu_bar, "correction": 0.0,
            "smoother": SMOOTHER_LOCAL_CONSTANT,
            "weight_sum": sum_iw, "fallback": True,
            "fallback_reason": "near_zero_weight_sum",
        }
    correction = float(np.sum(r) / sum_iw)
    est = mu_bar + correction
    qbar = sum_iw / n
    phi = (mu - mu_bar) + (r - correction * iw) / qbar
    se = float(np.std(phi, ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return {
        "dr": est,
        "se_naive": se,
        "n_eff": n,
        "g_comp": mu_bar,
        "correction": correction,
        "smoother": SMOOTHER_LOCAL_CONSTANT,
        "weight_sum": sum_iw,
        "fallback": False,
    }


def _local_linear_from_arrays(
    mu: np.ndarray,
    r: np.ndarray,
    iw: np.ndarray,
    u: np.ndarray,
    *,
    condition_max: float = 1.0e8,
    ridge: float = 1.0e-10,
    fallback_to_constant: bool = True,
) -> Dict[str, float]:
    # Use the dedicated local-linear path.
    n = int(mu.size)
    if n == 0:
        return {
            "dr": float("nan"), "se_naive": float("nan"), "n_eff": 0,
            "g_comp": float("nan"), "correction": float("nan"),
            "smoother": SMOOTHER_LOCAL_LINEAR,
            "ll_fallback": True, "fallback": True,
            "fallback_reason": "no_valid_observations",
        }

    mu_bar = float(np.mean(mu))
    m00 = float(np.mean(iw))
    m01 = float(np.mean(iw * u))
    m11 = float(np.mean(iw * u * u))
    M = np.array([[m00, m01], [m01, m11]], dtype=np.float64)
    b = np.array([float(np.mean(r)), float(np.mean(r * u))], dtype=np.float64)

    scale = max(float(np.trace(np.abs(M))) / 2.0, 1e-12)
    ridge_abs = max(float(ridge), 0.0) * scale
    M_reg = M + ridge_abs * np.eye(2)
    try:
        condition = float(np.linalg.cond(M_reg))
        beta = np.linalg.solve(M_reg, b)
        valid_solution = np.all(np.isfinite(beta)) and math.isfinite(condition)
    except np.linalg.LinAlgError:
        condition = float("inf")
        beta = np.array([np.nan, np.nan])
        valid_solution = False

    if (not valid_solution) or condition > float(condition_max) or m00 <= 1e-12:
        if not fallback_to_constant:
            return {
                "dr": float("nan"), "se_naive": float("nan"), "n_eff": n,
                "g_comp": mu_bar, "correction": float("nan"),
                "smoother": SMOOTHER_LOCAL_LINEAR,
                "ll_condition_number": condition,
                "ll_fallback": True, "fallback": True,
                "fallback_reason": "ill_conditioned_local_design",
            }
        base = _local_constant_from_arrays(mu, r, iw)
        base.update({
            "smoother": SMOOTHER_LOCAL_LINEAR,
            "ll_condition_number": condition,
            "ll_slope": float("nan"),
            "ll_fallback": True,
            "fallback": True,
            "fallback_reason": "ill_conditioned_local_design",
        })
        return base

    correction, slope = float(beta[0]), float(beta[1])
    est = mu_bar + correction

    fitted_correction = correction + slope * u
    score_residual = r - iw * fitted_correction
    z0 = score_residual
    z1 = u * score_residual
    M_inv = np.linalg.inv(M_reg)
    ll_if = M_inv[0, 0] * z0 + M_inv[0, 1] * z1
    phi = (mu - mu_bar) + ll_if
    se = float(np.std(phi, ddof=1) / math.sqrt(n)) if n > 1 else float("nan")

    S = M_reg * n
    S_inv = np.linalg.inv(S)
    equiv = iw * (S_inv[0, 0] + S_inv[0, 1] * u)
    active = np.abs(equiv) > 1e-14
    signed_ess = float((np.sum(equiv) ** 2) / max(np.sum(equiv * equiv), 1e-18))
    negative_fraction = float(np.mean(equiv[active] < 0)) if np.any(active) else 0.0

    return {
        "dr": est,
        "se_naive": se,
        "n_eff": n,
        "g_comp": mu_bar,
        "correction": correction,
        "smoother": SMOOTHER_LOCAL_LINEAR,
        "weight_sum": float(np.sum(iw)),
        "ll_condition_number": condition,
        "ll_slope": slope,
        "ll_ridge_absolute": ridge_abs,
        "ll_signed_weight_ess": signed_ess,
        "ll_negative_weight_fraction": negative_fraction,
        "ll_equivalent_weight_sum": float(np.sum(equiv)),
        "ll_fallback": False,
        "fallback": False,
    }


def _local_poly_from_arrays(
    mu: np.ndarray,
    r: np.ndarray,
    iw: np.ndarray,
    u: np.ndarray,
    order: int,
    *,
    condition_max: float = 1.0e8,
    ridge: float = 1.0e-10,
    fallback_to_constant: bool = True,
) -> Dict[str, float]:
    """General order-p local polynomial (NEW). order>=1; order 1 reproduces the
    local-linear routine exactly, order 2 is local quadratic. Diagnostics reuse
    the ``ll_*`` key names for CSV compatibility and add ``poly_order`` /
    ``poly_coefs``."""
    p = int(order)
    if p < 1:
        raise ValueError("order must be >= 1 (order 0 is local_constant)")
    name = {1: SMOOTHER_LOCAL_LINEAR, 2: SMOOTHER_LOCAL_QUADRATIC}.get(p, f"local_poly_order{p}")
    n = int(mu.size)
    if n == 0:
        return {
            "dr": float("nan"), "se_naive": float("nan"), "n_eff": 0,
            "g_comp": float("nan"), "correction": float("nan"),
            "smoother": name, "ll_fallback": True, "fallback": True,
            "fallback_reason": "no_valid_observations", "poly_order": p,
        }

    mu_bar = float(np.mean(mu))
    # Design powers: U[:, j] = u**j for j = 0..p  (columns [1, u, u^2, ..., u^p]).
    U = np.vander(u, N=p + 1, increasing=True)
    # Moment matrix uses means so the influence-function scale matches local linear.
    M = (U * iw[:, None]).T @ U / n            # M[j,k] = mean(iw * u^{j+k})
    b = (U * r[:, None]).sum(axis=0) / n       # b[j]   = mean(r  * u^{j})

    scale = max(float(np.trace(np.abs(M))) / (p + 1), 1e-12)
    ridge_abs = max(float(ridge), 0.0) * scale
    M_reg = M + ridge_abs * np.eye(p + 1)
    try:
        condition = float(np.linalg.cond(M_reg))
        beta = np.linalg.solve(M_reg, b)
        valid_solution = np.all(np.isfinite(beta)) and math.isfinite(condition)
    except np.linalg.LinAlgError:
        condition = float("inf")
        beta = np.full(p + 1, np.nan)
        valid_solution = False

    if (not valid_solution) or condition > float(condition_max) or float(M[0, 0]) <= 1e-12:
        if not fallback_to_constant:
            return {
                "dr": float("nan"), "se_naive": float("nan"), "n_eff": n,
                "g_comp": mu_bar, "correction": float("nan"),
                "smoother": name, "ll_condition_number": condition,
                "ll_fallback": True, "fallback": True,
                "fallback_reason": "ill_conditioned_local_design", "poly_order": p,
            }
        base = _local_constant_from_arrays(mu, r, iw)
        base.update({
            "smoother": name,
            "ll_condition_number": condition,
            "ll_slope": float("nan"),
            "ll_fallback": True,
            "fallback": True,
            "fallback_reason": "ill_conditioned_local_design",
            "poly_order": p,
            "poly_coefs": None,
        })
        return base

    correction = float(beta[0])
    est = mu_bar + correction

    fitted_correction = U @ beta
    score_residual = r - iw * fitted_correction
    M_inv = np.linalg.inv(M_reg)
    ll_if = score_residual * (U @ M_inv[0, :])          # intercept influence function
    phi = (mu - mu_bar) + ll_if
    se = float(np.std(phi, ddof=1) / math.sqrt(n)) if n > 1 else float("nan")

    S = M_reg * n
    S_inv = np.linalg.inv(S)
    equiv = iw * (U @ S_inv[0, :])                       # equivalent intercept weights
    active = np.abs(equiv) > 1e-14
    signed_ess = float((np.sum(equiv) ** 2) / max(np.sum(equiv * equiv), 1e-18))
    negative_fraction = float(np.mean(equiv[active] < 0)) if np.any(active) else 0.0

    return {
        "dr": est,
        "se_naive": se,
        "n_eff": n,
        "g_comp": mu_bar,
        "correction": correction,
        "smoother": name,
        "weight_sum": float(np.sum(iw)),
        "ll_condition_number": condition,
        "ll_slope": float(beta[1]),
        "ll_ridge_absolute": ridge_abs,
        "ll_signed_weight_ess": signed_ess,
        "ll_negative_weight_fraction": negative_fraction,
        "ll_equivalent_weight_sum": float(np.sum(equiv)),
        "ll_fallback": False,
        "fallback": False,
        "poly_order": p,
        "poly_coefs": [float(x) for x in beta],
    }


def aggregate_arm(
    mu_all: torch.Tensor,
    r_all: torch.Tensor,
    iw_all: torch.Tensor,
    u_all: Optional[torch.Tensor],
    *,
    smoother: str,
    condition_max: float = 1.0e8,
    ridge: float = 1.0e-10,
    fallback_to_constant: bool = True,
) -> Dict[str, float]:
    smoother = normalize_smoother_name(smoother)
    mu, r, iw, u = _flatten_valid(mu_all, r_all, iw_all, u_all)
    if smoother == SMOOTHER_LOCAL_CONSTANT:
        return _local_constant_from_arrays(mu, r, iw)
    if u is None:
        raise ValueError(f"{smoother} aggregation requires u_all")
    if smoother == SMOOTHER_LOCAL_LINEAR:
        return _local_linear_from_arrays(
            mu, r, iw, u,
            condition_max=condition_max, ridge=ridge,
            fallback_to_constant=fallback_to_constant,
        )
    # NEW: local quadratic (and any higher order registered above)
    return _local_poly_from_arrays(
        mu, r, iw, u, SMOOTHER_ORDER[smoother],
        condition_max=condition_max, ridge=ridge,
        fallback_to_constant=fallback_to_constant,
    )


def _estimate_numpy(
    mu: np.ndarray,
    r: np.ndarray,
    iw: np.ndarray,
    u: Optional[np.ndarray],
    smoother: str,
    condition_max: float,
    ridge: float,
    fallback_to_constant: bool,
) -> float:
    keep = np.isfinite(mu) & np.isfinite(r) & np.isfinite(iw)
    if u is not None:
        keep &= np.isfinite(u)
    mu, r, iw = mu[keep], r[keep], iw[keep]
    u = None if u is None else u[keep]
    if smoother == SMOOTHER_LOCAL_CONSTANT:
        return float(_local_constant_from_arrays(mu, r, iw)["dr"])
    if smoother == SMOOTHER_LOCAL_LINEAR:
        return float(_local_linear_from_arrays(
            mu, r, iw, u,
            condition_max=condition_max, ridge=ridge,
            fallback_to_constant=fallback_to_constant,
        )["dr"])
    return float(_local_poly_from_arrays(          # NEW
        mu, r, iw, u, SMOOTHER_ORDER[smoother],
        condition_max=condition_max, ridge=ridge,
        fallback_to_constant=fallback_to_constant,
    )["dr"])


def cluster_bootstrap_arm_se(
    mu_mat: torch.Tensor,
    r_mat: torch.Tensor,
    iw_mat: torch.Tensor,
    u_mat: Optional[torch.Tensor],
    *,
    smoother: str,
    n_bootstrap: int,
    seed: int,
    condition_max: float = 1.0e8,
    ridge: float = 1.0e-10,
    fallback_to_constant: bool = True,
) -> Tuple[float, float]:
    smoother = normalize_smoother_name(smoother)
    if mu_mat.dim() != 2:
        raise ValueError(f"expected (T,N), got {tuple(mu_mat.shape)}")
    _, n_nodes = mu_mat.shape
    mu = mu_mat.detach().cpu().numpy().astype(np.float64, copy=False)
    r = r_mat.detach().cpu().numpy().astype(np.float64, copy=False)
    iw = iw_mat.detach().cpu().numpy().astype(np.float64, copy=False)
    u = None if u_mat is None else u_mat.detach().cpu().numpy().astype(np.float64, copy=False)
    point = _estimate_numpy(mu.ravel(), r.ravel(), iw.ravel(), None if u is None else u.ravel(),
                            smoother, condition_max, ridge, fallback_to_constant)
    rng = np.random.default_rng(seed)
    boot = np.full(int(n_bootstrap), np.nan, dtype=np.float64)
    for b in range(int(n_bootstrap)):
        idx = rng.integers(0, n_nodes, size=n_nodes)
        ub = None if u is None else u[:, idx].ravel()
        boot[b] = _estimate_numpy(mu[:, idx].ravel(), r[:, idx].ravel(), iw[:, idx].ravel(), ub,
                                  smoother, condition_max, ridge, fallback_to_constant)
    se = float(np.nanstd(boot, ddof=1)) if np.isfinite(boot).sum() > 1 else float("nan")
    return point, se


def cluster_bootstrap_diff_se(
    high: Dict[str, torch.Tensor],
    low: Dict[str, torch.Tensor],
    *,
    smoother: str,
    n_bootstrap: int,
    seed: int,
    condition_max: float = 1.0e8,
    ridge: float = 1.0e-10,
    fallback_to_constant: bool = True,
) -> Tuple[float, float]:
    smoother = normalize_smoother_name(smoother)
    mu_h = high["mu"].detach().cpu().numpy().astype(np.float64, copy=False)
    r_h = high["r"].detach().cpu().numpy().astype(np.float64, copy=False)
    iw_h = high["iw"].detach().cpu().numpy().astype(np.float64, copy=False)
    u_h = high.get("u")
    u_h = None if u_h is None else u_h.detach().cpu().numpy().astype(np.float64, copy=False)
    mu_l = low["mu"].detach().cpu().numpy().astype(np.float64, copy=False)
    r_l = low["r"].detach().cpu().numpy().astype(np.float64, copy=False)
    iw_l = low["iw"].detach().cpu().numpy().astype(np.float64, copy=False)
    u_l = low.get("u")
    u_l = None if u_l is None else u_l.detach().cpu().numpy().astype(np.float64, copy=False)
    _, n_nodes = mu_h.shape

    def one(idx: Optional[np.ndarray]) -> float:
        if idx is None:
            h_arrays = (mu_h.ravel(), r_h.ravel(), iw_h.ravel(), None if u_h is None else u_h.ravel())
            l_arrays = (mu_l.ravel(), r_l.ravel(), iw_l.ravel(), None if u_l is None else u_l.ravel())
        else:
            h_arrays = (mu_h[:, idx].ravel(), r_h[:, idx].ravel(), iw_h[:, idx].ravel(),
                        None if u_h is None else u_h[:, idx].ravel())
            l_arrays = (mu_l[:, idx].ravel(), r_l[:, idx].ravel(), iw_l[:, idx].ravel(),
                        None if u_l is None else u_l[:, idx].ravel())
        eh = _estimate_numpy(*h_arrays, smoother, condition_max, ridge, fallback_to_constant)
        el = _estimate_numpy(*l_arrays, smoother, condition_max, ridge, fallback_to_constant)
        return eh - el

    point = one(None)
    rng = np.random.default_rng(seed)
    boot = np.full(int(n_bootstrap), np.nan, dtype=np.float64)
    for b in range(int(n_bootstrap)):
        boot[b] = one(rng.integers(0, n_nodes, size=n_nodes))
    se = float(np.nanstd(boot, ddof=1)) if np.isfinite(boot).sum() > 1 else float("nan")
    return point, se
