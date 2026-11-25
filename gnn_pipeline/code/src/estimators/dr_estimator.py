"""Doubly robust network-spillover estimator with K-fold cross-fitting.

The implementation provides continuous-exposure localization, stabilized and raw
orthogonal corrections, adaptive weight clipping, overlap trimming, patient-level
uncertainty calculations, and policy-grid evaluation. Per-run ground truth and
component diagnostics are stored when available."""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.stats as scipy_stats
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from ..data.synthetic import SyntheticPanel
from ..data.overlap_policy import compute_overlap_policy_targets, build_overlap_policy_config_list, policy_key
from ..models.dr_dgnn import DRDGNN
from ..train.trainer import train_one_model
from .local_polynomial import (
    SMOOTHER_LOCAL_CONSTANT,
    SMOOTHER_LOCAL_LINEAR,
    aggregate_arm as _aggregate_local_poly_arm,
    cluster_bootstrap_arm_se as _cluster_bootstrap_local_poly_arm_se,
    cluster_bootstrap_diff_se as _cluster_bootstrap_local_poly_diff_se,
    normalize_smoother_name,
)


# --------------------------------------------------------------------------- #
# Numerical-stability constants
# --------------------------------------------------------------------------- #

BETA_EPS: float = 0.02
DEFAULT_MAX_WEIGHT: float = 10.0
DEFAULT_ESS_WARN_FRAC: float = 0.10
DEFAULT_MIN_ESS_FRAC_FOR_DR: float = 0.10
DEFAULT_GCOMP_COLLAPSE_TOL: float = 1e-2


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #

@dataclass
class DREstimates:
    DATE: Dict[float, Dict[str, float]] = field(default_factory=dict)
    SATE: Dict[str, Dict[str, float]] = field(default_factory=dict)
    TATE: Dict[str, float] = field(default_factory=dict)
    POLICY: Dict[str, Dict[str, float]] = field(default_factory=dict)
    influence: Dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: Dict[str, Dict] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Cross-fitting helpers
# --------------------------------------------------------------------------- #

def _kfold_node_split(n_nodes: int, k: int, seed: int = 0) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_nodes)
    folds = np.array_split(perm, k)
    splits = []
    for i in range(k):
        test_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(k) if j != i])
        splits.append((np.array(train_idx), np.array(test_idx)))
    return splits


def _gauss_kernel(g_obs: torch.Tensor, g_target: float, h: float) -> torch.Tensor:
    diff = (g_obs - g_target) / h
    return torch.exp(-0.5 * diff * diff) / (h * math.sqrt(2 * math.pi))


def _reflection_kernel(g_obs: torch.Tensor, g_target: float, h: float) -> torch.Tensor:
    raw = _gauss_kernel(g_obs, g_target, h)
    if g_target < 2 * h:
        reflected = _gauss_kernel(g_obs, -g_target, h)
        raw = raw + reflected
    if g_target > 1 - 2 * h:
        reflected = _gauss_kernel(g_obs, 2 - g_target, h)
        raw = raw + reflected
    return raw


def _free_mem(device: torch.device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _safe_g(g_val: float) -> float:
    return float(max(min(g_val, 1.0 - BETA_EPS), BETA_EPS))


def _kernel_ess(K: torch.Tensor) -> Tuple[float, float]:
    K = K[torch.isfinite(K)]
    if K.numel() == 0:
        return 0.0, 0.0
    s1 = float(K.sum().cpu())
    s2 = float((K * K).sum().cpu())
    ess = (s1 * s1) / max(s2, 1e-12)
    return ess, float(K.numel())


# --------------------------------------------------------------------------- #
# Per-fold g_comp diagnostic
# --------------------------------------------------------------------------- #

def _quick_g_comp(
    outcome_model: DRDGNN,
    panel: SyntheticPanel,
    device: torch.device,
    g_targets: List[float] = None,
) -> Dict[float, float]:
    if hasattr(outcome_model, 'compute_g_comp'):
        X = panel.X.to(device)
        A = panel.A.to(device)
        g = panel.g.to(device)
        edge_idx = [ei.to(device) for ei in panel.edge_idx]
        result = outcome_model.compute_g_comp(X, A, g, edge_idx, g_targets, mask=panel.mask.to(device))
        del X, A, g, edge_idx
        _free_mem(device)
        return result

    if g_targets is None:
        g_targets = [0.2, 0.4]

    outcome_model.eval()
    X = panel.X.to(device)
    A = panel.A.to(device)
    g = panel.g.to(device)
    edge_idx = [ei.to(device) for ei in panel.edge_idx]

    result = {}
    with torch.no_grad():
        for gv in g_targets:
            g_star = torch.full_like(g, gv)
            out1 = outcome_model(X, A, g, edge_idx,
                                 a_eval=torch.ones_like(A), g_eval=g_star)
            out0 = outcome_model(X, A, g, edge_idx,
                                 a_eval=torch.zeros_like(A), g_eval=g_star)
            p1 = torch.sigmoid(out1["y_logit"])
            p0 = torch.sigmoid(out0["y_logit"])
            result[gv] = float((p1 - p0).mean().cpu())
            del out1, out0, p1, p0, g_star

    del X, A, g, edge_idx
    _free_mem(device)
    return result


# --------------------------------------------------------------------------- #
# Per-fold scoring  (: + adaptive_clip, adaptive_clip_q)
# --------------------------------------------------------------------------- #

def _compute_scores(
    panel: SyntheticPanel,
    outcome_model: DRDGNN,
    propensity_model: DRDGNN,
    test_node_idx: np.ndarray,
    g_levels: List[float],
    g_kernel_bw: float,
    trim_eps: float,
    max_weight: float,
    device: torch.device,
    tate_g_treat: float = 1.0,
    tate_g_ctrl: float = 0.0,
    ess_warn_frac: float = DEFAULT_ESS_WARN_FRAC,
    use_reflection_kernel: bool = True,
    adaptive_clip: bool = False,          # 
    adaptive_clip_q: float = 0.98,        # 
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict]]:
    outcome_model.eval()
    propensity_model.eval()

    X = panel.X.to(device)
    A = panel.A.to(device)
    g = panel.g.to(device)
    Y = panel.Y.to(device)
    edge_idx = [ei.to(device) for ei in panel.edge_idx]

    test_mask = torch.zeros(panel.n_nodes, dtype=torch.bool, device=device)
    test_mask[torch.tensor(test_node_idx, device=device)] = True
    tm_full = test_mask.unsqueeze(0).expand_as(A)
    valid_full = tm_full & panel.mask.to(device).bool()

    scores: Dict[str, torch.Tensor] = {}
    diagnostics: Dict[str, Dict] = {}

    with torch.no_grad():
        prop_out = propensity_model(X, A, g, edge_idx)
        pi_a1 = torch.sigmoid(prop_out["a_logit"]).clamp(trim_eps, 1.0 - trim_eps)
        pi_a0 = 1.0 - pi_a1
        del prop_out
        _free_mem(device)

        prop_out_a1 = propensity_model(X, A, g, edge_idx, a_eval=torch.ones_like(A))
        g_alpha_a1 = prop_out_a1["g_alpha"].clone()
        g_beta_a1  = prop_out_a1["g_beta"].clone()
        del prop_out_a1
        _free_mem(device)

        prop_out_a0 = propensity_model(X, A, g, edge_idx, a_eval=torch.zeros_like(A))
        g_alpha_a0 = prop_out_a0["g_alpha"].clone()
        g_beta_a0  = prop_out_a0["g_beta"].clone()
        del prop_out_a0
        _free_mem(device)

        for g_target in g_levels:
            g_target_safe = _safe_g(float(g_target))
            g_target_t = torch.full_like(g, fill_value=g_target_safe)

            if use_reflection_kernel:
                K_h = _reflection_kernel(g, g_target_safe, g_kernel_bw)
            else:
                K_h = _gauss_kernel(g, g_target_safe, g_kernel_bw)
            # Standardized displacement used only by the local-linear
            # aggregation.  Scaling by h leaves the intercept unchanged and
            # improves numerical conditioning across bandwidths.
            u_h = (g - g_target_safe) / max(float(g_kernel_bw), 1e-12)

            K_test = torch.where(valid_full, K_h, torch.zeros_like(K_h))
            ess, n_tot = _kernel_ess(K_test)
            ess_frac = ess / max(n_tot, 1.0)
            diagnostics[f"g={g_target}"] = {"ess": ess, "n_total": n_tot,
                                            "ess_frac": ess_frac}
            if ess_frac < ess_warn_frac:
                print(f"           [ess-warning] g*={g_target_safe:.2f}  "
                      f"kernel ESS = {ess:.1f} / {int(n_tot)} = {ess_frac:.3f}")

            f_g_a1 = torch.exp(Beta(g_alpha_a1, g_beta_a1).log_prob(g_target_t))
            f_g_a0 = torch.exp(Beta(g_alpha_a0, g_beta_a0).log_prob(g_target_t))

            joint_pi_a1 = (pi_a1 * f_g_a1).clamp(min=trim_eps)
            joint_pi_a0 = (pi_a0 * f_g_a0).clamp(min=trim_eps)

            out_a1 = outcome_model(X, A, g, edge_idx,
                                   a_eval=torch.ones_like(A), g_eval=g_target_t)
            mu_a1 = torch.sigmoid(out_a1["y_logit"])
            del out_a1
            _free_mem(device)

            out_a0 = outcome_model(X, A, g, edge_idx,
                                   a_eval=torch.zeros_like(A), g_eval=g_target_t)
            mu_a0 = torch.sigmoid(out_a0["y_logit"])
            del out_a0
            _free_mem(device)

            ind_a1 = A
            ind_a0 = 1.0 - A
            raw_w1 = K_h / joint_pi_a1
            raw_w0 = K_h / joint_pi_a0

            # ----  Adaptive clipping: Adaptive weight clipping ----
            if adaptive_clip:
                w_combined_raw = torch.maximum(raw_w1, raw_w0)
                test_w = w_combined_raw[valid_full & (K_h > 1e-8)]
                if test_w.numel() > 10:
                    clip_val = float(torch.quantile(test_w, adaptive_clip_q).cpu())
                    clip_val = min(clip_val, max_weight)
                else:
                    clip_val = max_weight
            else:
                clip_val = max_weight

            w1 = raw_w1.clamp(max=clip_val)
            w0 = raw_w0.clamp(max=clip_val)
            # ---- end  Adaptive clipping ----

            r1 = ind_a1 * w1 * (Y - mu_a1)
            r0 = ind_a0 * w0 * (Y - mu_a0)
            iw1 = ind_a1 * w1
            iw0 = ind_a0 * w0
            psi1 = mu_a1 + r1
            psi0 = mu_a0 + r0

            raw_w_max = float(torch.maximum(raw_w1, raw_w0).max().cpu())
            raw_w_combined = torch.maximum(raw_w1, raw_w0)
            raw_w_p99 = float(torch.quantile(raw_w_combined[valid_full], 0.99).cpu())
            frac_clipped = (
                float((((raw_w1 > clip_val) | (raw_w0 > clip_val)) & valid_full).float().sum() / valid_full.float().sum().clamp(min=1.0).cpu())
            )
            diagnostics[f"g={g_target}"].update({
                "max_w_raw": raw_w_max,
                "p99_w_raw": raw_w_p99,
                "frac_clipped": frac_clipped,
                "max_weight": max_weight,
                "clip_val_used": clip_val,       # : record actual clip
                "adaptive_clip": adaptive_clip,  # 
            })
            if raw_w_max > clip_val:
                print(f"           [weight-clip] g*={g_target_safe:.2f}  "
                      f"max_w1={float(raw_w1.max().cpu()):.1f}  "
                      f"max_w0={float(raw_w0.max().cpu()):.1f}  "
                      f"p99={raw_w_p99:.1f}  clip={clip_val:.1f}  "
                      f"frac_clipped={frac_clipped:.3f}")

            scores[f"psi1_g={g_target}"]  = torch.where(valid_full, psi1, torch.nan).cpu()
            scores[f"psi0_g={g_target}"]  = torch.where(valid_full, psi0, torch.nan).cpu()
            scores[f"mu_a1_g={g_target}"] = torch.where(valid_full, mu_a1, torch.nan).cpu()
            scores[f"mu_a0_g={g_target}"] = torch.where(valid_full, mu_a0, torch.nan).cpu()
            scores[f"r1_g={g_target}"]    = torch.where(valid_full, r1, torch.nan).cpu()
            scores[f"r0_g={g_target}"]    = torch.where(valid_full, r0, torch.nan).cpu()
            scores[f"iw1_g={g_target}"]   = torch.where(valid_full, iw1, torch.nan).cpu()
            scores[f"iw0_g={g_target}"]   = torch.where(valid_full, iw0, torch.nan).cpu()
            scores[f"u_g={g_target}"]     = torch.where(valid_full, u_h, torch.nan).cpu()

            del K_h, K_test, u_h, g_target_t, f_g_a1, f_g_a0
            del joint_pi_a1, joint_pi_a0, raw_w1, raw_w0, w1, w0
            del mu_a1, mu_a0, psi1, psi0, r1, r0, iw1, iw0
            _free_mem(device)

        # ---- TATE arms ----
        for tag, (a_val, g_val_raw) in [
            ("tate_treat", (1.0, float(tate_g_treat))),
            ("tate_ctrl",  (0.0, float(tate_g_ctrl))),
        ]:
            g_val_safe = _safe_g(g_val_raw)
            a_t = torch.full_like(A, a_val)
            g_t = torch.full_like(g, g_val_safe)

            out_mu = outcome_model(X, A, g, edge_idx, a_eval=a_t, g_eval=g_t)
            mu = torch.sigmoid(out_mu["y_logit"])
            del out_mu
            _free_mem(device)

            prop_target = propensity_model(X, A, g, edge_idx, a_eval=a_t)
            f_g = torch.exp(Beta(prop_target["g_alpha"], prop_target["g_beta"]).log_prob(g_t))
            del prop_target
            _free_mem(device)

            pi_a = pi_a1 if a_val == 1.0 else pi_a0
            joint = (pi_a * f_g).clamp(min=trim_eps)
            ind = A if a_val == 1.0 else 1.0 - A

            if use_reflection_kernel:
                K_h = _reflection_kernel(g, g_val_safe, g_kernel_bw)
            else:
                K_h = _gauss_kernel(g, g_val_safe, g_kernel_bw)
            u_h = (g - g_val_safe) / max(float(g_kernel_bw), 1e-12)

            K_test = torch.where(valid_full, K_h, torch.zeros_like(K_h))
            ess, n_tot = _kernel_ess(K_test)
            ess_frac = ess / max(n_tot, 1.0)
            diagnostics[tag] = {"ess": ess, "n_total": n_tot, "ess_frac": ess_frac,
                                "g_target": g_val_safe}
            if ess_frac < ess_warn_frac:
                print(f"           [ess-warning] TATE {tag} g*={g_val_safe:.2f}  "
                      f"kernel ESS = {ess:.1f} / {int(n_tot)} = {ess_frac:.3f}")

            raw_w = K_h / joint

            # ----  Adaptive clipping: Adaptive weight clipping for TATE ----
            if adaptive_clip:
                test_w_tate = raw_w[valid_full & (K_h > 1e-8)]
                if test_w_tate.numel() > 10:
                    clip_val_tate = float(torch.quantile(test_w_tate, adaptive_clip_q).cpu())
                    clip_val_tate = min(clip_val_tate, max_weight)
                else:
                    clip_val_tate = max_weight
            else:
                clip_val_tate = max_weight

            w_tate = raw_w.clamp(max=clip_val_tate)
            # ---- end  Adaptive clipping (TATE) ----

            r = ind * w_tate * (Y - mu)
            iw = ind * w_tate
            psi = mu + r

            raw_w_max = float(raw_w.max().cpu())
            raw_w_p99 = float(torch.quantile(raw_w[valid_full], 0.99).cpu())
            frac_clipped = float(((raw_w > clip_val_tate) & valid_full).float().sum() / valid_full.float().sum().clamp(min=1.0).cpu())
            diagnostics[tag].update({"max_w_raw": raw_w_max,
                                     "p99_w_raw": raw_w_p99,
                                     "frac_clipped": frac_clipped,
                                     "max_weight": max_weight,
                                     "clip_val_used": clip_val_tate,
                                     "adaptive_clip": adaptive_clip})
            if raw_w_max > clip_val_tate:
                print(f"           [weight-clip] TATE {tag} g*={g_val_safe:.2f}  "
                      f"max_w={raw_w_max:.1f}  p99={raw_w_p99:.1f}  "
                      f"clip={clip_val_tate:.1f}  "
                      f"frac_clipped={frac_clipped:.3f}")

            scores[f"psi_{tag}"] = torch.where(valid_full, psi, torch.nan).cpu()
            scores[f"mu_{tag}"]  = torch.where(valid_full, mu,  torch.nan).cpu()
            scores[f"r_{tag}"]   = torch.where(valid_full, r,   torch.nan).cpu()
            scores[f"iw_{tag}"]  = torch.where(valid_full, iw,  torch.nan).cpu()
            scores[f"u_{tag}"]   = torch.where(valid_full, u_h, torch.nan).cpu()

            del a_t, g_t, mu, f_g, joint, K_h, K_test, u_h, raw_w, w_tate, r, iw, psi
            _free_mem(device)

    del X, A, g, Y, edge_idx, test_mask, tm_full, valid_full
    del pi_a1, pi_a0, g_alpha_a1, g_beta_a1, g_alpha_a0, g_beta_a0
    _free_mem(device)
    return scores, diagnostics




# --------------------------------------------------------------------------- #
# Overlap-adaptive policy scoring
# --------------------------------------------------------------------------- #

def _compute_policy_arm_score(
    panel: SyntheticPanel,
    outcome_model: DRDGNN,
    propensity_model: DRDGNN,
    test_node_idx: np.ndarray,
    a_val: float,
    g_target_np: np.ndarray,
    policy_mask_np: np.ndarray,
    g_kernel_bw: float,
    trim_eps: float,
    max_weight: float,
    device: torch.device,
    tag: str,
    adaptive_clip: bool = False,
    adaptive_clip_q: float = 0.98,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """Compute AIPW/Hajek ingredients for a vector-valued policy target.

    Unlike pointwise SATE/TATE, the exposure target here can vary by (i,t),
    e.g. a local in-support exposure shift. This is the computational core of
    OA-DR-DGNN's overlap-adaptive stochastic policy effects.
    """
    outcome_model.eval()
    propensity_model.eval()

    X = panel.X.to(device)
    A = panel.A.to(device)
    g = panel.g.to(device)
    Y = panel.Y.to(device)
    edge_idx = [ei.to(device) for ei in panel.edge_idx]

    g_target = torch.as_tensor(g_target_np, dtype=g.dtype, device=device).clamp(BETA_EPS, 1.0 - BETA_EPS)
    policy_mask = torch.as_tensor(policy_mask_np, dtype=torch.bool, device=device)

    test_mask = torch.zeros(panel.n_nodes, dtype=torch.bool, device=device)
    test_mask[torch.tensor(test_node_idx, device=device)] = True
    valid_full = test_mask.unsqueeze(0).expand_as(A) & panel.mask.to(device).bool() & policy_mask

    with torch.no_grad():
        prop_out = propensity_model(X, A, g, edge_idx)
        pi_a1 = torch.sigmoid(prop_out["a_logit"]).clamp(trim_eps, 1.0 - trim_eps)
        pi_a0 = 1.0 - pi_a1
        del prop_out
        _free_mem(device)

        a_t = torch.full_like(A, float(a_val))
        out_mu = outcome_model(X, A, g, edge_idx, a_eval=a_t, g_eval=g_target)
        mu = torch.sigmoid(out_mu["y_logit"])
        del out_mu
        _free_mem(device)

        prop_target = propensity_model(X, A, g, edge_idx, a_eval=a_t)
        f_g = torch.exp(Beta(prop_target["g_alpha"], prop_target["g_beta"]).log_prob(g_target))
        del prop_target
        _free_mem(device)

        pi_a = pi_a1 if float(a_val) >= 0.5 else pi_a0
        joint = (pi_a * f_g).clamp(min=trim_eps)
        ind = A if float(a_val) >= 0.5 else 1.0 - A
        K_h = _gauss_kernel(g, g_target, g_kernel_bw)
        u_h = (g - g_target) / max(float(g_kernel_bw), 1e-12)

        K_test = torch.where(valid_full, K_h, torch.zeros_like(K_h))
        ess, n_tot = _kernel_ess(K_test)
        ess_frac = ess / max(n_tot, 1.0)

        raw_w = K_h / joint
        if adaptive_clip:
            test_w = raw_w[valid_full & (K_h > 1e-8)]
            if test_w.numel() > 10:
                clip_val = min(float(torch.quantile(test_w, adaptive_clip_q).cpu()), max_weight)
            else:
                clip_val = max_weight
        else:
            clip_val = max_weight
        w = raw_w.clamp(max=clip_val)

        r = ind * w * (Y - mu)
        iw = ind * w
        psi = mu + r

        if valid_full.float().sum() > 0:
            raw_valid = raw_w[valid_full]
            raw_w_max = float(raw_valid.max().cpu())
            raw_w_p99 = float(torch.quantile(raw_valid, 0.99).cpu()) if raw_valid.numel() > 5 else raw_w_max
            frac_clipped = float(((raw_w > clip_val) & valid_full).float().sum() / valid_full.float().sum().clamp(min=1.0).cpu())
        else:
            raw_w_max = raw_w_p99 = frac_clipped = float("nan")

        diagnostics = {
            "ess": ess,
            "n_total": n_tot,
            "ess_frac": ess_frac,
            "max_w_raw": raw_w_max,
            "p99_w_raw": raw_w_p99,
            "frac_clipped": frac_clipped,
            "max_weight": max_weight,
            "clip_val_used": clip_val,
            "adaptive_clip": adaptive_clip,
        }
        print(f"           [policy-arm] {tag}: a={a_val:.0f}  ESS={ess:.1f}/{int(n_tot)} "
              f"({ess_frac:.3f})  clip={clip_val:.2f}  frac_clipped={frac_clipped:.3f}")

        scores = {
            "psi": torch.where(valid_full, psi, torch.nan).cpu(),
            "mu":  torch.where(valid_full, mu,  torch.nan).cpu(),
            "r":   torch.where(valid_full, r,   torch.nan).cpu(),
            "iw":  torch.where(valid_full, iw,  torch.nan).cpu(),
            "u":   torch.where(valid_full, u_h, torch.nan).cpu(),
        }

    del X, A, g, Y, edge_idx, g_target, policy_mask, test_mask, valid_full
    del a_t, mu, f_g, pi_a, joint, ind, K_h, K_test, u_h, raw_w, w, r, iw, psi
    _free_mem(device)
    return scores, diagnostics


# --------------------------------------------------------------------------- #
# Cluster bootstrap SE — +
# --------------------------------------------------------------------------- #

def _hajek_estimate_from_arrays(
    mu: np.ndarray, r: np.ndarray, iw: np.ndarray
) -> float:
    if len(mu) == 0:
        return float("nan")
    mu_bar = float(mu.mean())
    sum_iw = float(iw.sum())
    if sum_iw < 1e-8:
        return mu_bar
    ratio = float(r.sum()) / sum_iw
    return mu_bar + ratio


def _cluster_bootstrap_hajek_se(
    mu_mat: torch.Tensor,
    r_mat: torch.Tensor,
    iw_mat: torch.Tensor,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> Tuple[float, float]:
    assert mu_mat.dim() == 2, f"expected (T, N), got {mu_mat.shape}"
    T, N = mu_mat.shape
    mu_np = mu_mat.numpy()
    r_np  = r_mat.numpy()
    iw_np = iw_mat.numpy()

    valid = ~np.isnan(mu_np)
    if valid.sum() == 0:
        return float("nan"), float("nan")
    point = _hajek_estimate_from_arrays(
        mu_np[valid], r_np[valid], iw_np[valid]
    )

    rng = np.random.default_rng(seed)
    boot = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, N, size=N)
        mu_b = mu_np[:, idx]
        r_b  = r_np[:, idx]
        iw_b = iw_np[:, idx]
        v_b = ~np.isnan(mu_b)
        if v_b.sum() == 0:
            boot[b] = np.nan
            continue
        boot[b] = _hajek_estimate_from_arrays(mu_b[v_b], r_b[v_b], iw_b[v_b])
    se = float(np.nanstd(boot, ddof=1))
    return point, se if np.isfinite(se) else float("nan")


def _cluster_bootstrap_diff_se(
    mu_high: torch.Tensor, r_high: torch.Tensor, iw_high: torch.Tensor,
    mu_low: torch.Tensor,  r_low: torch.Tensor,  iw_low: torch.Tensor,
    n_bootstrap: int = 200,
    seed: int = 0,
    use_hajek: bool = True,
) -> Tuple[float, float]:
    assert mu_high.dim() == 2
    T, N = mu_high.shape

    arrs = {
        "muH":  mu_high.numpy(),  "rH":  r_high.numpy(),  "iwH":  iw_high.numpy(),
        "muL":  mu_low.numpy(),   "rL":  r_low.numpy(),   "iwL":  iw_low.numpy(),
    }

    def _single(d, vH, vL):
        muH, rH, iwH = d["muH"][vH], d["rH"][vH], d["iwH"][vH]
        muL, rL, iwL = d["muL"][vL], d["rL"][vL], d["iwL"][vL]
        if len(muH) == 0 or len(muL) == 0:
            return np.nan
        if use_hajek:
            return _hajek_estimate_from_arrays(muH, rH, iwH) \
                 - _hajek_estimate_from_arrays(muL, rL, iwL)
        return float((muH + rH).mean() - (muL + rL).mean())

    vH = ~np.isnan(arrs["muH"]); vL = ~np.isnan(arrs["muL"])
    point = _single(arrs, vH, vL)

    rng = np.random.default_rng(seed)
    boot = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, N, size=N)
        d_b = {k: v[:, idx] for k, v in arrs.items()}
        vH_b = ~np.isnan(d_b["muH"]); vL_b = ~np.isnan(d_b["muL"])
        boot[b] = _single(d_b, vH_b, vL_b)

    se = float(np.nanstd(boot, ddof=1))
    return point, se if np.isfinite(se) else float("nan")


# --------------------------------------------------------------------------- #
# Aggregation helpers
# --------------------------------------------------------------------------- #

def _aggregate_one(
    psi_all: torch.Tensor,
    mu_all: torch.Tensor,
    r_all: torch.Tensor,
    iw_all: torch.Tensor,
    use_hajek: bool,
    cluster_se: bool = False,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> Dict[str, float]:
    psi = psi_all.flatten().numpy()
    mu  = mu_all.flatten().numpy()
    r   = r_all.flatten().numpy()
    iw  = iw_all.flatten().numpy()
    keep = ~np.isnan(psi)
    psi, mu, r, iw = psi[keep], mu[keep], r[keep], iw[keep]
    n = len(psi)
    if n == 0:
        return {"dr": float("nan"), "se_dr": float("nan"), "se_naive": float("nan"),
                "n_eff": 0, "g_comp": float("nan")}

    if not use_hajek:
        est = float(psi.mean())
        se_naive = float(psi.std(ddof=1) / math.sqrt(n))
    else:
        mu_bar = float(mu.mean())
        sum_iw = float(iw.sum())
        if sum_iw < 1e-8:
            est = mu_bar
            se_naive = float("nan")
        else:
            ratio = float(r.sum()) / sum_iw
            est = mu_bar + ratio
            phi = (mu - mu_bar) + (r - ratio * iw) / (sum_iw / n)
            se_naive = float(phi.std(ddof=1) / math.sqrt(n))

    se_cluster = float("nan")
    if cluster_se:
        if mu_all.dim() == 2 and use_hajek:
            _, se_cluster = _cluster_bootstrap_hajek_se(
                mu_all, r_all, iw_all, n_bootstrap=n_bootstrap, seed=seed,
            )

    g_comp = float(mu.mean())
    return {
        "dr": est,
        "se_dr": se_cluster if (cluster_se and math.isfinite(se_cluster)) else se_naive,
        "se_naive": se_naive,
        "se_cluster": se_cluster,
        "n_eff": int(n),
        "g_comp": g_comp,
    }


def _aggregate_sate_direct(
    psi_high: torch.Tensor,
    psi_low: torch.Tensor,
    use_hajek: bool = False,
    mu_high: torch.Tensor = None,
    mu_low: torch.Tensor = None,
    r_high: torch.Tensor = None,
    r_low: torch.Tensor = None,
    iw_high: torch.Tensor = None,
    iw_low: torch.Tensor = None,
    cluster_se: bool = False,
    n_bootstrap: int = 200,
    seed: int = 0,
) -> Dict[str, float]:
    if not use_hajek:
        ph = psi_high.flatten().numpy()
        pl = psi_low.flatten().numpy()
        keep = ~(np.isnan(ph) | np.isnan(pl))
        diff = (ph - pl)[keep]
        n = len(diff)
        if n == 0:
            return {"dr": float("nan"), "se_dr": float("nan"), "n_eff": 0}
        est = float(diff.mean())
        se_naive = float(diff.std(ddof=1) / math.sqrt(n))
        se_cluster = float("nan")
        if cluster_se and psi_high.dim() == 2:
            est_c, se_cluster = _cluster_bootstrap_diff_se(
                mu_high=mu_high if mu_high is not None else psi_high,
                r_high=r_high if r_high is not None else torch.zeros_like(psi_high),
                iw_high=iw_high if iw_high is not None else torch.zeros_like(psi_high),
                mu_low=mu_low if mu_low is not None else psi_low,
                r_low=r_low if r_low is not None else torch.zeros_like(psi_low),
                iw_low=iw_low if iw_low is not None else torch.zeros_like(psi_low),
                n_bootstrap=n_bootstrap, seed=seed, use_hajek=False,
            )
        return {
            "dr": est,
            "se_dr": se_cluster if (cluster_se and math.isfinite(se_cluster)) else se_naive,
            "se_naive": se_naive,
            "se_cluster": se_cluster,
            "n_eff": int(n),
        }
    else:
        est_high = _aggregate_one(psi_high, mu_high, r_high, iw_high,
                                  use_hajek=True, cluster_se=False)
        est_low  = _aggregate_one(psi_low,  mu_low,  r_low,  iw_low,
                                  use_hajek=True, cluster_se=False)
        est = est_high["dr"] - est_low["dr"]
        se_naive = (math.sqrt(est_high["se_naive"]**2 + est_low["se_naive"]**2)
                    if math.isfinite(est_high["se_naive"]) and math.isfinite(est_low["se_naive"])
                    else float("nan"))
        se_cluster = float("nan")
        if cluster_se and mu_high is not None and mu_high.dim() == 2:
            _, se_cluster = _cluster_bootstrap_diff_se(
                mu_high, r_high, iw_high,
                mu_low,  r_low,  iw_low,
                n_bootstrap=n_bootstrap, seed=seed, use_hajek=True,
            )
        n_eff = min(est_high["n_eff"], est_low["n_eff"])
        return {
            "dr": est,
            "se_dr": se_cluster if (cluster_se and math.isfinite(se_cluster)) else se_naive,
            "se_naive": se_naive,
            "se_cluster": se_cluster,
            "n_eff": n_eff,
        }



# --------------------------------------------------------------------------- #
# Paired local-constant / local-linear aggregation
# --------------------------------------------------------------------------- #

def _aggregate_arm_by_smoother(
    mu_all: torch.Tensor,
    r_all: torch.Tensor,
    iw_all: torch.Tensor,
    u_all: torch.Tensor,
    *,
    smoother: str,
    use_hajek: bool,
    cluster_se: bool,
    n_bootstrap: int,
    seed: int,
    ll_cfg: Dict,
) -> Dict[str, float]:
    """Aggregate one treatment/policy arm using the requested smoother.

    The local-constant branch deliberately calls the dedicated implementation so
    the dedicated path is used.  The local-linear branch
    uses the same cross-fitted ``mu``, residual numerator ``r`` and positive
    base weights ``iw``; only the final weighted intercept changes.
    """
    smoother = normalize_smoother_name(smoother)
    if smoother == SMOOTHER_LOCAL_CONSTANT:
        out = _aggregate_one(
            psi_all=mu_all + r_all,
            mu_all=mu_all,
            r_all=r_all,
            iw_all=iw_all,
            use_hajek=use_hajek,
            cluster_se=cluster_se,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        out["smoother"] = SMOOTHER_LOCAL_CONSTANT
        out.setdefault("fallback", False)
        return out

    if not use_hajek:
        raise ValueError(
            "estimator.smoother=local_linear currently requires the corresponding "
            "Hájek option to be enabled (use_hajek/use_hajek_for_sate=true)."
        )

    condition_max = float(ll_cfg.get("condition_max", 1.0e8))
    ridge = float(ll_cfg.get("ridge", 1.0e-10))
    fallback_to_constant = bool(ll_cfg.get("fallback_to_constant", True))
    out = _aggregate_local_poly_arm(
        mu_all, r_all, iw_all, u_all,
        smoother=SMOOTHER_LOCAL_LINEAR,
        condition_max=condition_max,
        ridge=ridge,
        fallback_to_constant=fallback_to_constant,
    )
    se_cluster = float("nan")
    if cluster_se:
        _, se_cluster = _cluster_bootstrap_local_poly_arm_se(
            mu_all, r_all, iw_all, u_all,
            smoother=SMOOTHER_LOCAL_LINEAR,
            n_bootstrap=n_bootstrap,
            seed=seed,
            condition_max=condition_max,
            ridge=ridge,
            fallback_to_constant=fallback_to_constant,
        )
    out["se_cluster"] = se_cluster
    out["se_dr"] = se_cluster if (cluster_se and math.isfinite(se_cluster)) else out.get("se_naive", float("nan"))
    return out


def _aggregate_diff_by_smoother(
    high: Dict[str, torch.Tensor],
    low: Dict[str, torch.Tensor],
    *,
    smoother: str,
    use_hajek: bool,
    cluster_se: bool,
    n_bootstrap: int,
    seed: int,
    ll_cfg: Dict,
) -> Dict[str, float]:
    """Difference of two target/arm estimates with paired node bootstrap."""
    smoother = normalize_smoother_name(smoother)
    if smoother == SMOOTHER_LOCAL_CONSTANT:
        out = _aggregate_sate_direct(
            high["psi"], low["psi"],
            use_hajek=use_hajek,
            mu_high=high["mu"], mu_low=low["mu"],
            r_high=high["r"], r_low=low["r"],
            iw_high=high["iw"], iw_low=low["iw"],
            cluster_se=cluster_se,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        out["smoother"] = SMOOTHER_LOCAL_CONSTANT
        out.setdefault("fallback", False)
        return out

    if not use_hajek:
        raise ValueError(
            "local-linear contrasts require use_hajek/use_hajek_for_sate=true"
        )
    arm_high = _aggregate_arm_by_smoother(
        high["mu"], high["r"], high["iw"], high["u"],
        smoother=SMOOTHER_LOCAL_LINEAR, use_hajek=True,
        cluster_se=False, n_bootstrap=n_bootstrap, seed=seed, ll_cfg=ll_cfg,
    )
    arm_low = _aggregate_arm_by_smoother(
        low["mu"], low["r"], low["iw"], low["u"],
        smoother=SMOOTHER_LOCAL_LINEAR, use_hajek=True,
        cluster_se=False, n_bootstrap=n_bootstrap, seed=seed, ll_cfg=ll_cfg,
    )
    est = float(arm_high["dr"] - arm_low["dr"])
    se_naive = (
        math.sqrt(float(arm_high.get("se_naive", float("nan"))) ** 2 +
                  float(arm_low.get("se_naive", float("nan"))) ** 2)
        if math.isfinite(float(arm_high.get("se_naive", float("nan")))) and
           math.isfinite(float(arm_low.get("se_naive", float("nan"))))
        else float("nan")
    )
    se_cluster = float("nan")
    if cluster_se:
        condition_max = float(ll_cfg.get("condition_max", 1.0e8))
        ridge = float(ll_cfg.get("ridge", 1.0e-10))
        fallback_to_constant = bool(ll_cfg.get("fallback_to_constant", True))
        _, se_cluster = _cluster_bootstrap_local_poly_diff_se(
            high, low,
            smoother=SMOOTHER_LOCAL_LINEAR,
            n_bootstrap=n_bootstrap,
            seed=seed,
            condition_max=condition_max,
            ridge=ridge,
            fallback_to_constant=fallback_to_constant,
        )
    return {
        "dr": est,
        "se_dr": se_cluster if (cluster_se and math.isfinite(se_cluster)) else se_naive,
        "se_naive": se_naive,
        "se_cluster": se_cluster,
        "n_eff": min(int(arm_high.get("n_eff", 0)), int(arm_low.get("n_eff", 0))),
        "smoother": SMOOTHER_LOCAL_LINEAR,
        "fallback": bool(arm_high.get("fallback", False) or arm_low.get("fallback", False)),
        "ll_fallback": bool(arm_high.get("ll_fallback", False) or arm_low.get("ll_fallback", False)),
        "ll_condition_number_high": float(arm_high.get("ll_condition_number", float("nan"))),
        "ll_condition_number_low": float(arm_low.get("ll_condition_number", float("nan"))),
        "ll_condition_number": float(np.nanmax([
            arm_high.get("ll_condition_number", float("nan")),
            arm_low.get("ll_condition_number", float("nan")),
        ])),
        "ll_signed_weight_ess_high": float(arm_high.get("ll_signed_weight_ess", float("nan"))),
        "ll_signed_weight_ess_low": float(arm_low.get("ll_signed_weight_ess", float("nan"))),
        "ll_negative_weight_fraction_high": float(arm_high.get("ll_negative_weight_fraction", float("nan"))),
        "ll_negative_weight_fraction_low": float(arm_low.get("ll_negative_weight_fraction", float("nan"))),
        "arm_high": arm_high,
        "arm_low": arm_low,
    }


def _pack_smoother_results(
    results: Dict[str, Dict[str, float]],
    selected_smoother: str,
) -> Dict[str, float]:
    """Return the selected result while preserving a paired comparison."""
    selected_smoother = normalize_smoother_name(selected_smoother)
    if selected_smoother not in results:
        selected_smoother = next(iter(results))
    out = dict(results[selected_smoother])
    out["selected_smoother"] = selected_smoother
    # Nested dictionaries are JSON serialisable and avoid ambiguous field names.
    out["smoother_comparison"] = {name: dict(value) for name, value in results.items()}
    for name, value in results.items():
        out[f"dr_{name}"] = value.get("dr", float("nan"))
        out[f"se_dr_{name}"] = value.get("se_dr", float("nan"))
    return out


# --------------------------------------------------------------------------- #
# Cluster-bootstrap helper for g-comp / fallback SE
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# Stabilized / shrinkage DR correction ()
# --------------------------------------------------------------------------- #

def _mean_diag_field(
    diagnostics: List[Dict],
    keys: List[str],
    field: str,
    default: float = float("nan"),
    reducer: str = "mean",
) -> float:
    """Aggregate a diagnostic field across folds and possibly multiple keys."""
    vals: List[float] = []
    for d in diagnostics:
        for k in keys:
            if k in d and field in d[k]:
                try:
                    v = float(d[k][field])
                except Exception:
                    continue
                if math.isfinite(v):
                    vals.append(v)
    if not vals:
        return default
    arr = np.asarray(vals, dtype=float)
    if reducer == "min":
        return float(np.nanmin(arr))
    if reducer == "max":
        return float(np.nanmax(arr))
    return float(np.nanmean(arr))


def _stabilization_lambda(
    diagnostics: List[Dict],
    diag_keys: List[str],
    cfg: Dict,
    kind: str,
) -> Tuple[float, Dict[str, float]]:
    """Return lambda for theta_gcomp + lambda * (theta_raw - theta_gcomp)."""
    ess_frac = _mean_diag_field(diagnostics, diag_keys, "ess_frac", default=1.0, reducer="min")
    frac_clipped = _mean_diag_field(diagnostics, diag_keys, "frac_clipped", default=0.0, reducer="max")

    target_ess = float(cfg.get(f"{kind}_target_ess_frac", cfg.get("target_ess_frac", 0.08)))
    clip_threshold = float(cfg.get(f"{kind}_clip_threshold", cfg.get("clip_threshold", 0.05)))
    min_lambda = float(cfg.get(f"{kind}_min_lambda", cfg.get("min_lambda", 0.0)))
    max_lambda = float(cfg.get(f"{kind}_max_lambda", cfg.get("max_lambda", 1.0)))

    if target_ess <= 0 or not math.isfinite(ess_frac):
        ess_factor = 1.0
    else:
        ess_factor = min(1.0, max(0.0, ess_frac / target_ess))

    if clip_threshold <= 0 or not math.isfinite(frac_clipped):
        clip_factor = 1.0
    elif frac_clipped <= clip_threshold:
        clip_factor = 1.0
    else:
        clip_factor = max(0.0, min(1.0, clip_threshold / max(frac_clipped, 1e-12)))

    lam = ess_factor * clip_factor
    lam = min(max_lambda, max(min_lambda, lam))
    lam = float(max(0.0, min(1.0, lam)))
    meta = {
        "lambda": lam,
        "ess_frac_min": ess_frac,
        "frac_clipped_max": frac_clipped,
        "target_ess_frac": target_ess,
        "clip_threshold": clip_threshold,
        "min_lambda": min_lambda,
        "max_lambda": max_lambda,
        "ess_factor": ess_factor,
        "clip_factor": clip_factor,
    }
    return lam, meta


def _stabilize_result(
    result: Dict[str, float],
    diagnostics: List[Dict],
    diag_keys: List[str],
    cfg: Dict,
    kind: str,
    label: str,
) -> Dict[str, float]:
    """Apply finite-sample shrinkage to the DR correction term.

    The raw orthogonal/Hájek estimate is preserved as `dr_raw`; the returned
    `dr` is replaced by the stabilized estimate when `replace_dr=true`.
    Standard errors are intentionally left conservative (raw SE), because the
    shrinkage factor is data-adaptive.
    """
    if not cfg or not bool(cfg.get("enabled", False)):
        return result
    if not bool(cfg.get(f"apply_to_{kind}", True)):
        return result
    if result.get("fallback", False):
        return result

    raw = float(result.get("dr", float("nan")))
    g_comp = float(result.get("g_comp", float("nan")))
    if not (math.isfinite(raw) and math.isfinite(g_comp)):
        return result

    lam, meta = _stabilization_lambda(diagnostics, diag_keys, cfg, kind)
    stable = g_comp + lam * (raw - g_comp)

    result["dr_raw"] = raw
    result["se_dr_raw"] = result.get("se_dr", float("nan"))
    result["ipw_correction_raw"] = raw - g_comp
    result["ipw_correction_stabilized"] = stable - g_comp
    result["dr_stabilized"] = stable
    result["shrinkage_lambda"] = lam
    result["stabilized"] = True
    result["stabilization"] = {
        **meta,
        "kind": kind,
        "label": label,
        "diag_keys": list(diag_keys),
        "replace_dr": bool(cfg.get("replace_dr", True)),
    }
    if bool(cfg.get("replace_dr", True)):
        result["dr"] = stable
    print(
        f"[stabilized-dr] {label}: raw={raw:+.4f}  gcomp={g_comp:+.4f}  "
        f"lambda={lam:.3f}  stable={stable:+.4f}"
    )
    return result


def _cluster_bootstrap_gcomp_se(
    diff_gcomp: torch.Tensor,
    n_bootstrap: int,
    seed: int,
) -> float:
    T, N = diff_gcomp.shape
    rng_b = np.random.default_rng(seed)
    boot = np.empty(n_bootstrap)
    d_np = diff_gcomp.numpy()
    for b in range(n_bootstrap):
        idx = rng_b.integers(0, N, size=N)
        db = d_np[:, idx].flatten()
        db = db[~np.isnan(db)]
        boot[b] = db.mean() if len(db) else np.nan
    return float(np.nanstd(boot, ddof=1))


# --------------------------------------------------------------------------- #
# Top-level estimator  (: + adaptive_clip, sate_a0_overlap_trim)
# --------------------------------------------------------------------------- #

def run_dr_dgnn(panel: SyntheticPanel, cfg: Dict, fixed_policy_targets=None) -> DREstimates:
    device = torch.device(
        cfg["experiment"]["device"]
        if (cfg["experiment"]["device"] == "cpu" or torch.cuda.is_available())
        else "cpu"
    )
    seed = int(cfg.get("model_seed", cfg.get("experiment", {}).get("model_seed", cfg["experiment"]["seed"])))
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    K = int(cfg["train"]["n_folds"])
    est_cfg = cfg["estimator"]
    g_levels = list(est_cfg["exposure_levels"])
    trim_eps = float(est_cfg["trim_eps"])

    max_weight = float(est_cfg.get("max_weight_clip", DEFAULT_MAX_WEIGHT))
    use_hajek  = bool(est_cfg.get("use_hajek", False))
    use_hajek_for_sate = bool(est_cfg.get("use_hajek_for_sate", False))
    ess_warn_frac = float(est_cfg.get("ess_warn_frac", DEFAULT_ESS_WARN_FRAC))
    min_ess_frac_for_dr = float(est_cfg.get("min_ess_frac_for_dr", DEFAULT_MIN_ESS_FRAC_FOR_DR))

    sate_use_gcomp_for_a0 = bool(est_cfg.get("sate_use_gcomp_for_a0", False))

    cluster_se = bool(est_cfg.get("cluster_se", True))
    n_bootstrap = int(est_cfg.get("bootstrap_reps", 200))

    use_reflection_kernel = bool(est_cfg.get("use_reflection_kernel", True))

    # ---- : adaptive weight clipping ----
    adaptive_clip = bool(est_cfg.get("adaptive_clip", False))
    adaptive_clip_q = float(est_cfg.get("adaptive_clip_quantile", 0.98))

    # ---- : SATE(a=0) overlap trimming ----
    sate_a0_trim = float(est_cfg.get("sate_a0_overlap_trim", 0.0))

    # ---- : stabilized / shrinkage DR correction ----
    stabilized_dr_cfg = dict(est_cfg.get("stabilized_dr", {}) or {})

    # ---- : paired smoother-order comparison ----
    selected_smoother = normalize_smoother_name(est_cfg.get("smoother", SMOOTHER_LOCAL_CONSTANT))
    compare_smoothers = bool(est_cfg.get("compare_smoothers", False))
    smoothers_to_run = (
        [SMOOTHER_LOCAL_CONSTANT, SMOOTHER_LOCAL_LINEAR]
        if compare_smoothers else [selected_smoother]
    )
    ll_cfg = dict(est_cfg.get("local_linear", {}) or {})
    if SMOOTHER_LOCAL_LINEAR in smoothers_to_run:
        if not use_hajek or not use_hajek_for_sate:
            raise ValueError(
                "Paired LC/LL comparison requires estimator.use_hajek=true and "
                "estimator.use_hajek_for_sate=true."
            )

    # ---- OA-DR-DGNN: overlap-adaptive policy targets ----
    # : supports a pre-specified grid of policies in estimator.overlap_policy_grid.
    policy_cfgs = build_overlap_policy_config_list(est_cfg)
    policy_enabled = len(policy_cfgs) > 0

    sate_g_high = float(est_cfg.get("sate_g_high", max(g_levels)))
    sate_g_low  = float(est_cfg.get("sate_g_low",  min(g_levels)))
    if sate_g_high not in g_levels or sate_g_low not in g_levels:
        print(f"[dr_dgnn] WARNING: sate_g_high={sate_g_high} or sate_g_low={sate_g_low} "
              f"not in exposure_levels {g_levels}; SATE will be skipped.")
    tate_g_treat = float(est_cfg.get("tate_g_treat", max(g_levels)))
    tate_g_ctrl  = float(est_cfg.get("tate_g_ctrl",  min(g_levels)))

    val_frac = float(cfg["train"].get("val_frac", 0.20))

    valid_g_mask = panel.mask.bool()
    g_obs_flat = panel.g[valid_g_mask].flatten().numpy()
    g_obs_flat = g_obs_flat[~np.isnan(g_obs_flat)]

    bw_override = est_cfg.get("kernel_bandwidth", None)
    if bw_override is not None:
        bw = float(bw_override)
        bw_source = "explicit"
    else:
        bw = max(0.10, 1.06 * np.std(g_obs_flat) * len(g_obs_flat) ** (-1 / 5))
        bw_source = "Silverman"

    g_pcts = np.percentile(g_obs_flat, [5, 25, 50, 75, 95])
    n_zero = int(np.sum(g_obs_flat == 0.0))
    n_pos  = int(np.sum(g_obs_flat > 0.0))
    print(f"[dr_dgnn] kernel bandwidth h={bw:.4f}  ({bw_source})")
    print(f"[dr_dgnn] observed g percentiles [5,25,50,75,95] = "
          f"[{g_pcts[0]:.3f}, {g_pcts[1]:.3f}, {g_pcts[2]:.3f}, {g_pcts[3]:.3f}, {g_pcts[4]:.3f}]")
    print(f"[dr_dgnn] g distribution: {n_zero} (={100*n_zero/len(g_obs_flat):.1f}%) at 0, "
          f"{n_pos} (={100*n_pos/len(g_obs_flat):.1f}%) > 0")
    print(f"[dr_dgnn] DATE g_levels={g_levels}  SATE g_high={sate_g_high} g_low={sate_g_low}  "
          f"TATE g_treat={tate_g_treat} g_ctrl={tate_g_ctrl}")
    print(f"[dr_dgnn] max_weight_clip={max_weight}  use_hajek={use_hajek}  "
          f"ess_warn_frac={ess_warn_frac}  min_ess_frac_for_dr={min_ess_frac_for_dr}")
    print(f"[dr_dgnn] reflection_kernel={use_reflection_kernel}  "
          f"use_hajek_for_sate={use_hajek_for_sate}")
    print(f"[dr_dgnn] sate_use_gcomp_for_a0={sate_use_gcomp_for_a0}  "
          f"cluster_se={cluster_se}  n_bootstrap={n_bootstrap}")
    print(f"[dr_dgnn] adaptive_clip={adaptive_clip}  adaptive_clip_q={adaptive_clip_q}  "
          f"sate_a0_overlap_trim={sate_a0_trim}")
    print(f"[dr_dgnn] smoother={selected_smoother}  compare_smoothers={compare_smoothers}  "
          f"run={smoothers_to_run}")
    if SMOOTHER_LOCAL_LINEAR in smoothers_to_run:
        print(f"[dr_dgnn] local_linear condition_max={ll_cfg.get('condition_max', 1.0e8)}  "
              f"ridge={ll_cfg.get('ridge', 1.0e-10)}  "
              f"fallback_to_constant={ll_cfg.get('fallback_to_constant', True)}")
    if stabilized_dr_cfg.get("enabled", False):
        print(f"[dr_dgnn] stabilized_dr enabled: replace_dr={stabilized_dr_cfg.get('replace_dr', True)}  "
              f"target_ess={stabilized_dr_cfg.get('target_ess_frac', 0.08)}  "
              f"clip_threshold={stabilized_dr_cfg.get('clip_threshold', 0.05)}")
    if sate_use_gcomp_for_a0:
        print("[dr_dgnn] WARNING: sate_use_gcomp_for_a0=True disables DR for SATE(a=0).")

    policy_targets_by_name = {}
    if fixed_policy_targets is not None:
        policy_targets_by_name = dict(fixed_policy_targets)
        policy_enabled = len(policy_targets_by_name) > 0
        print(f"[dr_dgnn] overlap-adaptive policy enabled with LOCKED targets: "
              f"{len(policy_targets_by_name)} target(s)")
        for policy_name, targets in policy_targets_by_name.items():
            md = dict(getattr(targets, "metadata", {}) or {})
            md["locked_policy_target"] = True
            targets.metadata = md
            print(f"           [{policy_name}] LOCKED mode={md.get('mode', 'unknown')}  "
                  f"support=[{float(md.get('support_low', float('nan'))):.3f}, "
                  f"{float(md.get('support_high', float('nan'))):.3f}]  "
                  f"mean_delta={float(md.get('mean_delta', float('nan'))):.3f}  "
                  f"coverage_valid={float(md.get('policy_coverage_valid', float('nan'))):.3f}")
    elif policy_enabled:
        print(f"[dr_dgnn] overlap-adaptive policy enabled: {len(policy_cfgs)} policy target(s)")
        for policy_name, pcfg in policy_cfgs:
            targets = compute_overlap_policy_targets(
                panel.g.detach().cpu().numpy(),
                panel.mask.detach().cpu().numpy(),
                pcfg,
            )
            policy_targets_by_name[policy_name] = targets
            md = targets.metadata
            print(f"           [{policy_name}] mode={md['mode']}  "
                  f"support=[{md['support_low']:.3f}, {md['support_high']:.3f}]  "
                  f"mean_delta={md['mean_delta']:.3f}  coverage_valid={md['policy_coverage_valid']:.3f}")

    if bool(cfg.get("train", {}).get("no_cross_fit_ablation", False)):
        print("[dr_dgnn] WARNING: no_cross_fit_ablation=True. Nuisance models are scored on the same patients used for training/validation; use this only as an ablation, never as a main causal estimate.")
        all_idx = np.arange(panel.n_nodes, dtype=int)
        splits = [(all_idx, all_idx)]
        K = 1
    else:
        splits = _kfold_node_split(panel.n_nodes, K, seed=seed)

    psi1_all = {gl: torch.full(panel.A.shape, float("nan")) for gl in g_levels}
    psi0_all = {gl: torch.full(panel.A.shape, float("nan")) for gl in g_levels}
    mu_a1_all = {gl: torch.full(panel.A.shape, float("nan")) for gl in g_levels}
    mu_a0_all = {gl: torch.full(panel.A.shape, float("nan")) for gl in g_levels}
    r1_all  = {gl: torch.full(panel.A.shape, float("nan")) for gl in g_levels}
    r0_all  = {gl: torch.full(panel.A.shape, float("nan")) for gl in g_levels}
    iw1_all = {gl: torch.full(panel.A.shape, float("nan")) for gl in g_levels}
    iw0_all = {gl: torch.full(panel.A.shape, float("nan")) for gl in g_levels}
    u_g_all = {gl: torch.full(panel.A.shape, float("nan")) for gl in g_levels}
    psi_tate_treat = torch.full(panel.A.shape, float("nan"))
    psi_tate_ctrl  = torch.full(panel.A.shape, float("nan"))
    mu_tate_treat  = torch.full(panel.A.shape, float("nan"))
    mu_tate_ctrl   = torch.full(panel.A.shape, float("nan"))
    r_tate_treat   = torch.full(panel.A.shape, float("nan"))
    r_tate_ctrl    = torch.full(panel.A.shape, float("nan"))
    iw_tate_treat  = torch.full(panel.A.shape, float("nan"))
    iw_tate_ctrl   = torch.full(panel.A.shape, float("nan"))
    u_tate_treat   = torch.full(panel.A.shape, float("nan"))
    u_tate_ctrl    = torch.full(panel.A.shape, float("nan"))

    policy_arm_arrays = {}
    if policy_enabled:
        for policy_name in policy_targets_by_name:
            policy_arm_arrays[policy_name] = {}
            for arm in ["a1_high", "a1_low", "a0_high", "a0_low"]:
                policy_arm_arrays[policy_name][arm] = {
                    "psi": torch.full(panel.A.shape, float("nan")),
                    "mu":  torch.full(panel.A.shape, float("nan")),
                    "r":   torch.full(panel.A.shape, float("nan")),
                    "iw":  torch.full(panel.A.shape, float("nan")),
                    "u":   torch.full(panel.A.shape, float("nan")),
                }

    all_diagnostics: List[Dict] = []

    for fold_i, (train_idx, test_idx) in enumerate(splits):
        rng = np.random.default_rng(seed + fold_i)
        perm = rng.permutation(train_idx)
        n_val = max(1, int(val_frac * len(perm)))
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:]

        print(f"[fold {fold_i + 1}/{K}] train={len(tr_idx)} val={len(val_idx)} test={len(test_idx)}")

        # Make nuisance training seeds explicit and independent of cohort sampling.
        cfg["_current_train_seed"] = int(seed + 1000 * fold_i + 17)
        outcome_model, ov = train_one_model(
            panel,
            torch.tensor(tr_idx, dtype=torch.long),
            torch.tensor(val_idx, dtype=torch.long),
            role="outcome",
            cfg=cfg,
            device=device,
        )
        cfg["_current_train_seed"] = int(seed + 1000 * fold_i + 53)
        prop_model, pv = train_one_model(
            panel,
            torch.tensor(tr_idx, dtype=torch.long),
            torch.tensor(val_idx, dtype=torch.long),
            role="propensity",
            cfg=cfg,
            device=device,
        )
        cfg.pop("_current_train_seed", None)
        print(f"           best_val_outcome={ov:.4f}  best_val_propensity={pv:.4f}")

        g_comp_diag = _quick_g_comp(outcome_model, panel, device, g_targets=[0.2, 0.4])
        g_comp_str = "  ".join(f"g_comp(g*={gv})={gc:.4f}" for gv, gc in g_comp_diag.items())
        print(f"           [g_comp] {g_comp_str}")

        max_abs_gcomp = max(abs(v) for v in g_comp_diag.values()) if g_comp_diag else 0.0
        if max_abs_gcomp < DEFAULT_GCOMP_COLLAPSE_TOL:
            print(f"           [WARNING] Outcome head appears near-constant in (a, g): "
                  f"max|g_comp|={max_abs_gcomp:.5f} < {DEFAULT_GCOMP_COLLAPSE_TOL}.")
            print(f"           Final DR estimate will degenerate toward Hajek-IPW.")
            print(f"           Consider: larger warmup, higher outcome_lr_multiplier, or r_learner head.")

        scores, diagnostics = _compute_scores(
            panel, outcome_model, prop_model, test_idx,
            g_levels=g_levels, g_kernel_bw=float(bw), trim_eps=trim_eps,
            max_weight=max_weight, device=device,
            tate_g_treat=tate_g_treat, tate_g_ctrl=tate_g_ctrl,
            ess_warn_frac=ess_warn_frac,
            use_reflection_kernel=use_reflection_kernel,
            adaptive_clip=adaptive_clip,           # 
            adaptive_clip_q=adaptive_clip_q,       # 
        )
        all_diagnostics.append(diagnostics)

        for gl in g_levels:
            mask = ~torch.isnan(scores[f"psi1_g={gl}"])
            psi1_all[gl][mask]  = scores[f"psi1_g={gl}"][mask]
            psi0_all[gl][mask]  = scores[f"psi0_g={gl}"][mask]
            mu_a1_all[gl][mask] = scores[f"mu_a1_g={gl}"][mask]
            mu_a0_all[gl][mask] = scores[f"mu_a0_g={gl}"][mask]
            r1_all[gl][mask]    = scores[f"r1_g={gl}"][mask]
            r0_all[gl][mask]    = scores[f"r0_g={gl}"][mask]
            iw1_all[gl][mask]   = scores[f"iw1_g={gl}"][mask]
            iw0_all[gl][mask]   = scores[f"iw0_g={gl}"][mask]
            u_g_all[gl][mask]   = scores[f"u_g={gl}"][mask]

        m_treat = ~torch.isnan(scores["psi_tate_treat"])
        psi_tate_treat[m_treat] = scores["psi_tate_treat"][m_treat]
        mu_tate_treat[m_treat]  = scores["mu_tate_treat"][m_treat]
        r_tate_treat[m_treat]   = scores["r_tate_treat"][m_treat]
        iw_tate_treat[m_treat]  = scores["iw_tate_treat"][m_treat]
        u_tate_treat[m_treat]   = scores["u_tate_treat"][m_treat]
        m_ctrl = ~torch.isnan(scores["psi_tate_ctrl"])
        psi_tate_ctrl[m_ctrl] = scores["psi_tate_ctrl"][m_ctrl]
        mu_tate_ctrl[m_ctrl]  = scores["mu_tate_ctrl"][m_ctrl]
        r_tate_ctrl[m_ctrl]   = scores["r_tate_ctrl"][m_ctrl]
        iw_tate_ctrl[m_ctrl]  = scores["iw_tate_ctrl"][m_ctrl]
        u_tate_ctrl[m_ctrl]   = scores["u_tate_ctrl"][m_ctrl]

        if policy_enabled:
            for policy_name, targets in policy_targets_by_name.items():
                arm_specs = {
                    "a1_high": (1.0, targets.g_high),
                    "a1_low":  (1.0, targets.g_low),
                    "a0_high": (0.0, targets.g_high),
                    "a0_low":  (0.0, targets.g_low),
                }
                policy_diag_fold = {}
                for arm, (a_val, gtar) in arm_specs.items():
                    diag_key = f"policy_{policy_name}_{arm}" if policy_name != "primary" else f"policy_{arm}"
                    ps, pd = _compute_policy_arm_score(
                        panel, outcome_model, prop_model, test_idx,
                        a_val=a_val, g_target_np=gtar, policy_mask_np=targets.policy_mask,
                        g_kernel_bw=float(bw), trim_eps=trim_eps, max_weight=max_weight,
                        device=device, tag=diag_key,
                        adaptive_clip=adaptive_clip, adaptive_clip_q=adaptive_clip_q,
                    )
                    for kk in ["psi", "mu", "r", "iw", "u"]:
                        mm = ~torch.isnan(ps[kk])
                        policy_arm_arrays[policy_name][arm][kk][mm] = ps[kk][mm]
                    policy_diag_fold[diag_key] = pd
                all_diagnostics.append(policy_diag_fold)

        del outcome_model, prop_model, scores
        _free_mem(device)

    estimates = DREstimates()

    def _should_fallback(gl: float) -> bool:
        ess_frac = np.nanmean([d.get(f"g={gl}", {}).get("ess_frac", 1.0) for d in all_diagnostics])
        return ess_frac < min_ess_frac_for_dr

    # ==================================================================== #
    # ---- DATE ----
    # ==================================================================== #
    for gl in g_levels:
        fallback = _should_fallback(gl)
        if fallback:
            print(f"[dr_dgnn] DATE(g={gl}): ESS fraction too low, fallback to g-computation")
            diff_gcomp = (mu_a1_all[gl] - mu_a0_all[gl])
            diff_flat = diff_gcomp.flatten()
            diff_flat = diff_flat[~torch.isnan(diff_flat)].numpy()
            est_gcomp = float(diff_flat.mean())
            naive_se = float(diff_flat.std(ddof=1) / math.sqrt(len(diff_flat))) if len(diff_flat) > 1 else float("nan")
            cluster_se_val = float("nan")
            if cluster_se:
                cluster_se_val = _cluster_bootstrap_gcomp_se(diff_gcomp, n_bootstrap, seed)
            fallback_base = {
                "dr": est_gcomp,
                "se_dr": cluster_se_val if math.isfinite(cluster_se_val) else naive_se,
                "se_naive": naive_se,
                "se_cluster": cluster_se_val,
                "g_comp": est_gcomp,
                "n_eff": int(len(diff_flat)),
                "fallback": True,
                "fallback_reason": "low_ess",
            }
            by_smoother = {
                sm: {**fallback_base, "smoother": sm}
                for sm in smoothers_to_run
            }
            estimates.DATE[gl] = _pack_smoother_results(by_smoother, selected_smoother)
            continue

        high = {
            "psi": psi1_all[gl], "mu": mu_a1_all[gl], "r": r1_all[gl],
            "iw": iw1_all[gl], "u": u_g_all[gl],
        }
        low = {
            "psi": psi0_all[gl], "mu": mu_a0_all[gl], "r": r0_all[gl],
            "iw": iw0_all[gl], "u": u_g_all[gl],
        }
        diff_gcomp = (mu_a1_all[gl] - mu_a0_all[gl]).flatten()
        diff_gcomp = diff_gcomp[~torch.isnan(diff_gcomp)].numpy()
        gcomp_value = float(diff_gcomp.mean())
        by_smoother = {}
        for sm in smoothers_to_run:
            date_result = _aggregate_diff_by_smoother(
                high, low,
                smoother=sm,
                use_hajek=use_hajek,
                cluster_se=cluster_se,
                n_bootstrap=n_bootstrap,
                seed=seed,
                ll_cfg=ll_cfg,
            )
            date_result["g_comp"] = gcomp_value
            date_result["fallback"] = bool(date_result.get("fallback", False))
            by_smoother[sm] = _stabilize_result(
                date_result, all_diagnostics, [f"g={gl}"],
                stabilized_dr_cfg, kind="date", label=f"DATE(g={gl}, {sm})"
            )
        estimates.DATE[gl] = _pack_smoother_results(by_smoother, selected_smoother)

    # ==================================================================== #
    # ---- SATE ----  (: + overlap trimming for a=0)
    # ==================================================================== #
    if sate_g_high in psi1_all and sate_g_low in psi1_all:
        for a_val, (psi_dict, mu_dict, r_dict, iw_dict) in [
            (1, (psi1_all, mu_a1_all, r1_all, iw1_all)),
            (0, (psi0_all, mu_a0_all, r0_all, iw0_all)),
        ]:
            high = {
                "psi": psi_dict[sate_g_high], "mu": mu_dict[sate_g_high],
                "r": r_dict[sate_g_high], "iw": iw_dict[sate_g_high],
                "u": u_g_all[sate_g_high],
            }
            low = {
                "psi": psi_dict[sate_g_low], "mu": mu_dict[sate_g_low],
                "r": r_dict[sate_g_low], "iw": iw_dict[sate_g_low],
                "u": u_g_all[sate_g_low],
            }
            diff_gcomp = (mu_dict[sate_g_high] - mu_dict[sate_g_low])
            diff_flat = diff_gcomp.flatten()
            diff_flat = diff_flat[~torch.isnan(diff_flat)].numpy()
            gcomp_value = float(diff_flat.mean()) if len(diff_flat) else float("nan")

            ess_frac_high = np.nanmean([d.get(f"g={sate_g_high}", {}).get("ess_frac", 1.0) for d in all_diagnostics])
            ess_frac_low = np.nanmean([d.get(f"g={sate_g_low}", {}).get("ess_frac", 1.0) for d in all_diagnostics])
            force_gcomp = (a_val == 0 and sate_use_gcomp_for_a0)
            low_ess = min(ess_frac_high, ess_frac_low) < min_ess_frac_for_dr

            if force_gcomp or low_ess:
                reason = "user_requested_gcomp_for_a0" if force_gcomp else "low_ess"
                print(f"[dr_dgnn] SATE(a={a_val}): fallback to g-computation ({reason})")
                naive_se = float(diff_flat.std(ddof=1) / math.sqrt(len(diff_flat))) if len(diff_flat) > 1 else float("nan")
                cluster_se_val = _cluster_bootstrap_gcomp_se(diff_gcomp, n_bootstrap, seed) if cluster_se else float("nan")
                base = {
                    "dr": gcomp_value,
                    "se_dr": cluster_se_val if math.isfinite(cluster_se_val) else naive_se,
                    "se_naive": naive_se,
                    "se_cluster": cluster_se_val,
                    "g_comp": gcomp_value,
                    "n_eff": int(len(diff_flat)),
                    "fallback": True,
                    "fallback_reason": reason,
                }
                by_smoother = {sm: {**base, "smoother": sm} for sm in smoothers_to_run}
            else:
                by_smoother = {}
                for sm in smoothers_to_run:
                    res = _aggregate_diff_by_smoother(
                        high, low,
                        smoother=sm,
                        use_hajek=use_hajek_for_sate,
                        cluster_se=cluster_se,
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                        ll_cfg=ll_cfg,
                    )
                    res["g_comp"] = gcomp_value
                    res = _stabilize_result(
                        res, all_diagnostics, [f"g={sate_g_high}", f"g={sate_g_low}"],
                        stabilized_dr_cfg, kind="sate",
                        label=f"SATE(a={a_val}, g1={sate_g_high}, g0={sate_g_low}, {sm})"
                    )
                    by_smoother[sm] = res

                # Optional patient-level overlap trimming for SATE(a=0).  Apply
                # the identical retained-patient set to both smoothers.
                if a_val == 0 and sate_a0_trim > 0:
                    iw_h, iw_l = iw_dict[sate_g_high], iw_dict[sate_g_low]
                    _, n_patients = iw_h.shape
                    patient_max_w = torch.zeros(n_patients)
                    for n_idx in range(n_patients):
                        vals = torch.cat([
                            iw_h[:, n_idx][~torch.isnan(iw_h[:, n_idx])],
                            iw_l[:, n_idx][~torch.isnan(iw_l[:, n_idx])],
                        ])
                        if vals.numel() > 0:
                            patient_max_w[n_idx] = float(vals.abs().max())
                    nonzero = patient_max_w[patient_max_w > 0]
                    if nonzero.numel() > 10:
                        threshold = float(torch.quantile(nonzero, 1.0 - sate_a0_trim))
                        keep_idx = (patient_max_w <= threshold).nonzero(as_tuple=True)[0]
                        n_kept = int(len(keep_idx))
                        n_dropped = int(n_patients - n_kept)
                        if n_kept > 10:
                            high_trim = {k: v[:, keep_idx] for k, v in high.items()}
                            low_trim = {k: v[:, keep_idx] for k, v in low.items()}
                            for sm in smoothers_to_run:
                                trimmed = _aggregate_diff_by_smoother(
                                    high_trim, low_trim,
                                    smoother=sm,
                                    use_hajek=use_hajek_for_sate,
                                    cluster_se=cluster_se,
                                    n_bootstrap=n_bootstrap,
                                    seed=seed,
                                    ll_cfg=ll_cfg,
                                )
                                by_smoother[sm]["trimmed_dr"] = trimmed["dr"]
                                by_smoother[sm]["trimmed_se"] = trimmed.get("se_dr", float("nan"))
                                by_smoother[sm]["trimmed_n_patients"] = n_kept
                                by_smoother[sm]["trimmed_n_dropped"] = n_dropped
                                by_smoother[sm]["trimmed_frac_dropped"] = float(n_dropped / n_patients)

            estimates.SATE[f"a={a_val}_g1={sate_g_high}_g0={sate_g_low}"] = _pack_smoother_results(
                by_smoother, selected_smoother
            )

    # ==================================================================== #
    # ---- TATE ----
    # ==================================================================== #
    ess_treat = np.nanmean([d.get("tate_treat", {}).get("ess_frac", 1.0) for d in all_diagnostics])
    ess_ctrl = np.nanmean([d.get("tate_ctrl", {}).get("ess_frac", 1.0) for d in all_diagnostics])
    diff_tate_gcomp = (mu_tate_treat - mu_tate_ctrl)
    diff_flat = diff_tate_gcomp.flatten()
    diff_flat = diff_flat[~torch.isnan(diff_flat)].numpy()
    gcomp_tate = float(diff_flat.mean()) if len(diff_flat) else float("nan")
    if min(ess_treat, ess_ctrl) < min_ess_frac_for_dr:
        print("[dr_dgnn] TATE: ESS fallback to g-computation")
        naive_se = float(diff_flat.std(ddof=1) / math.sqrt(len(diff_flat))) if len(diff_flat) > 1 else float("nan")
        cluster_se_val = _cluster_bootstrap_gcomp_se(diff_tate_gcomp, n_bootstrap, seed) if cluster_se else float("nan")
        base = {
            "dr": gcomp_tate,
            "se_dr": cluster_se_val if math.isfinite(cluster_se_val) else naive_se,
            "se_naive": naive_se,
            "se_cluster": cluster_se_val,
            "g_comp": gcomp_tate,
            "n_eff": int(len(diff_flat)),
            "fallback": True,
            "fallback_reason": "low_ess",
        }
        estimates.TATE = _pack_smoother_results(
            {sm: {**base, "smoother": sm} for sm in smoothers_to_run},
            selected_smoother,
        )
    else:
        high = {
            "psi": psi_tate_treat, "mu": mu_tate_treat, "r": r_tate_treat,
            "iw": iw_tate_treat, "u": u_tate_treat,
        }
        low = {
            "psi": psi_tate_ctrl, "mu": mu_tate_ctrl, "r": r_tate_ctrl,
            "iw": iw_tate_ctrl, "u": u_tate_ctrl,
        }
        by_smoother = {}
        for sm in smoothers_to_run:
            res = _aggregate_diff_by_smoother(
                high, low,
                smoother=sm,
                use_hajek=use_hajek,
                cluster_se=cluster_se,
                n_bootstrap=n_bootstrap,
                seed=seed,
                ll_cfg=ll_cfg,
            )
            res["g_comp"] = gcomp_tate
            by_smoother[sm] = _stabilize_result(
                res, all_diagnostics, ["tate_treat", "tate_ctrl"],
                stabilized_dr_cfg, kind="tate", label=f"TATE({sm})"
            )
        estimates.TATE = _pack_smoother_results(by_smoother, selected_smoother)

    # ==================================================================== #
    # ---- Overlap-adaptive policy estimands ----
    # ==================================================================== #
    if policy_enabled:
        def _policy_diff(high, low, label, diag_keys, kind, md):
            diff_gcomp = (high["mu"] - low["mu"]).flatten()
            diff_gcomp = diff_gcomp[~torch.isnan(diff_gcomp)].numpy()
            gcomp_value = float(diff_gcomp.mean()) if len(diff_gcomp) else float("nan")
            by_smoother = {}
            for sm in smoothers_to_run:
                res = _aggregate_diff_by_smoother(
                    high, low,
                    smoother=sm,
                    use_hajek=use_hajek_for_sate,
                    cluster_se=cluster_se,
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                    ll_cfg=ll_cfg,
                )
                res["g_comp"] = gcomp_value
                res["policy_metadata"] = md
                res["estimand"] = label
                res = _stabilize_result(
                    res, all_diagnostics, diag_keys, stabilized_dr_cfg,
                    kind=kind, label=f"{label} [{sm}]"
                )
                by_smoother[sm] = res
            return _pack_smoother_results(by_smoother, selected_smoother)

        for policy_name, targets in policy_targets_by_name.items():
            md = dict(targets.metadata)
            md["policy_name"] = policy_name
            arrays = policy_arm_arrays[policy_name]
            a1H, a1L = arrays["a1_high"], arrays["a1_low"]
            a0H, a0L = arrays["a0_high"], arrays["a0_low"]
            key_prefix = "" if policy_name == "primary" else f"{policy_name}::"
            diag = lambda arm: (f"policy_{policy_name}_{arm}" if policy_name != "primary" else f"policy_{arm}")

            estimates.POLICY[policy_key(policy_name, "OSATE_a1")] = _policy_diff(
                a1H, a1L, f"{key_prefix}OSATE(a=1): high-vs-low feasible exposure shift",
                [diag("a1_high"), diag("a1_low")], "policy_spillover", md
            )
            estimates.POLICY[policy_key(policy_name, "OSATE_a0")] = _policy_diff(
                a0H, a0L, f"{key_prefix}OSATE(a=0): high-vs-low feasible exposure shift",
                [diag("a0_high"), diag("a0_low")], "policy_spillover", md
            )
            estimates.POLICY[policy_key(policy_name, "OP_TATE")]  = _policy_diff(
                a1H, a0L, f"{key_prefix}OP-TATE: treat+high feasible exposure vs control+low feasible exposure",
                [diag("a1_high"), diag("a0_low")], "policy_tate", md
            )
        print("[dr_dgnn] overlap-adaptive policy estimates:")
        for k, v in estimates.POLICY.items():
            print(f"           {k:>30}: dr={v['dr']:+.4f}  se={v.get('se_dr', float('nan')):.4f}  "
                  f"g_comp={v.get('g_comp', float('nan')):+.4f}")

    # ==================================================================== #
    # Influence functions (for conformal / downstream)
    # ==================================================================== #
    estimates.influence = {f"psi1_g={gl}": psi1_all[gl].numpy() for gl in g_levels}
    for gl in g_levels:
        estimates.influence[f"psi0_g={gl}"] = psi0_all[gl].numpy()
    estimates.influence["psi_tate_treat"] = psi_tate_treat.numpy()
    estimates.influence["psi_tate_ctrl"]  = psi_tate_ctrl.numpy()
    if policy_enabled:
        for policy_name, arms in policy_arm_arrays.items():
            for arm, arrs in arms.items():
                suffix = arm if policy_name == "primary" else f"{policy_name}_{arm}"
                estimates.influence[f"psi_policy_{suffix}"] = arrs["psi"].numpy()

    # ==================================================================== #
    # Summarize diagnostics
    # ==================================================================== #
    by_key: Dict[str, Dict[str, List[float]]] = {}
    for d in all_diagnostics:
        for k, v in d.items():
            by_key.setdefault(k, {}).setdefault("ess_frac", []).append(v.get("ess_frac", float("nan")))
            by_key[k].setdefault("frac_clipped", []).append(v.get("frac_clipped", float("nan")))
            by_key[k].setdefault("max_w_raw", []).append(v.get("max_w_raw", float("nan")))
            by_key[k].setdefault("p99_w_raw", []).append(v.get("p99_w_raw", float("nan")))
    summary = {k: {sk: float(np.nanmean(sv)) for sk, sv in inner.items()} for k, inner in by_key.items()}
    estimates.diagnostics = summary

    print("[dr_dgnn] per-g_target diagnostics:")
    print(f"           {'key':>14} | {'ess_frac':>10} | {'frac_clipped':>13} | "
          f"{'max_w_raw':>10} | {'p99_w_raw':>10}")
    for k, v in summary.items():
        print(f"           {k:>14} | {v.get('ess_frac', float('nan')):>10.3f} | "
              f"{v.get('frac_clipped', float('nan')):>13.3f} | "
              f"{v.get('max_w_raw', float('nan')):>10.1f} | "
              f"{v.get('p99_w_raw', float('nan')):>10.2f}")

    return estimates
