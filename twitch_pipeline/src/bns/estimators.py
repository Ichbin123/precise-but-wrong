from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .acquisition import gaussian_kernel, kish_ess
from .graph import cluster_folds
from .inference import cluster_se, iid_se
from .models import (
    exposure_density,
    fit_exposure,
    fit_outcome,
    fit_phase1_regression,
    fit_propensity,
    full_baseline,
    predict_outcome,
    predict_propensity,
)


def _weighted_mean(x, w):
    sw = np.sum(w)
    return float(np.sum(w * x) / max(sw, 1e-12))


def _full_data_scores(
    idx: np.ndarray,
    data: dict,
    *,
    e_model,
    g_model,
    g_sigma: float,
    y_model,
    a: int,
    g_low: float,
    g_high: float,
    bandwidth: float,
    causal_weight_clip: float,
):
    B = data["B"][idx]
    Z = data["Z"][idx]
    A = data["A"][idx]
    G = data["Gexp"][idx]
    Y = data["Y"][idx]
    C = full_baseline(B, Z)
    ea = predict_propensity(e_model, C, a)
    fg = exposure_density(g_model, g_sigma, C, A, G)
    mobs = predict_outcome(y_model, C, A, G)
    ia = (A == int(a)).astype(float)

    phis = []
    weights = []
    for t in (g_low, g_high):
        mt = predict_outcome(y_model, C, np.full(len(idx), a), np.full(len(idx), t))
        kw = gaussian_kernel(G, t, bandwidth)
        cw = ia * kw / (ea * fg)
        clipped = np.clip(cw, 0.0, causal_weight_clip)
        phi = mt + clipped * (Y - mobs)
        phis.append(phi)
        weights.append(clipped)
    return np.column_stack(phis), np.column_stack(weights)


def estimate_selective_kernel_dr(
    data: dict,
    R: np.ndarray,
    q: np.ndarray,
    cluster_labels: np.ndarray,
    *,
    a: int = 1,
    g_low: float = 0.30,
    g_high: float = 0.70,
    bandwidth: float = 0.12,
    n_folds: int = 2,
    seed: int = 0,
    causal_weight_clip: float = 80.0,
    base_weights: np.ndarray | None = None,
    return_influence: bool = False,
) -> dict:
    """Cross-fitted two-phase kernel-DR estimator with selective-observation augmentation."""
    R = np.asarray(R, dtype=int)
    q = np.asarray(q, dtype=float)
    n = len(R)
    if n_folds < 2:
        raise ValueError("n_folds must be >=2")
    if R.sum() < max(20, 4 * n_folds):
        raise ValueError(f"Too few acquired units ({R.sum()}) for stable nuisance fitting")

    bw = np.ones(n, dtype=float) if base_weights is None else np.asarray(base_weights, dtype=float)
    bw = bw / max(np.mean(bw), 1e-12)
    fold_id = cluster_folds(cluster_labels, n_folds, seed)
    score_pair = np.full((n, 2), np.nan, dtype=float)
    phase1_pair = np.full((n, 2), np.nan, dtype=float)
    phase2_pair = np.zeros((n, 2), dtype=float)
    cweights = np.zeros((n, 2), dtype=float)

    for fold in range(n_folds):
        va = np.where(fold_id == fold)[0]
        tr = np.where(fold_id != fold)[0]
        tr_acq = tr[R[tr] == 1]
        va_acq = va[R[va] == 1]
        if len(tr_acq) < 20:
            raise ValueError(f"Fold {fold}: only {len(tr_acq)} acquired training units")

        train_w = bw[tr_acq] / np.clip(q[tr_acq], 1e-4, 1.0)
        Ctr = full_baseline(data["B"][tr_acq], data["Z"][tr_acq])
        e_model = fit_propensity(Ctr, data["A"][tr_acq], sample_weight=train_w)
        g_model, g_sigma = fit_exposure(Ctr, data["A"][tr_acq], data["Gexp"][tr_acq], sample_weight=train_w)
        y_model = fit_outcome(Ctr, data["A"][tr_acq], data["Gexp"][tr_acq], data["Y"][tr_acq], sample_weight=train_w)

        phi_tr, _ = _full_data_scores(
            tr_acq, data,
            e_model=e_model, g_model=g_model, g_sigma=g_sigma, y_model=y_model,
            a=a, g_low=g_low, g_high=g_high, bandwidth=bandwidth,
            causal_weight_clip=causal_weight_clip,
        )
        r_models = [
            fit_phase1_regression(data["V"][tr_acq], phi_tr[:, j], train_w)
            for j in range(2)
        ]
        r_va = np.column_stack([m.predict(data["V"][va]) for m in r_models])
        phase1_pair[va] = r_va
        score_pair[va] = r_va

        if len(va_acq):
            phi_va, cw_va = _full_data_scores(
                va_acq, data,
                e_model=e_model, g_model=g_model, g_sigma=g_sigma, y_model=y_model,
                a=a, g_low=g_low, g_high=g_high, bandwidth=bandwidth,
                causal_weight_clip=causal_weight_clip,
            )
            pos = {int(ix): j for j, ix in enumerate(va)}
            for j, ix in enumerate(va_acq):
                k = pos[int(ix)]
                increment = (phi_va[j] - r_va[k]) / max(q[ix], 1e-4)
                phase2_pair[ix] = increment
                score_pair[ix] = r_va[k] + increment
                cweights[ix] = cw_va[j]

    if np.any(~np.isfinite(score_pair)):
        raise FloatingPointError("Non-finite selective DR scores")

    if np.any(~np.isfinite(phase1_pair)):
        raise FloatingPointError("Non-finite phase-1 regression scores")

    contrast_score = score_pair[:, 1] - score_pair[:, 0]
    phase1_contrast = phase1_pair[:, 1] - phase1_pair[:, 0]
    phase2_contrast = phase2_pair[:, 1] - phase2_pair[:, 0]
    theta = _weighted_mean(contrast_score, bw)
    theta_phase1 = _weighted_mean(phase1_contrast, bw)
    theta_phase2 = _weighted_mean(phase2_contrast, bw)
    influence = bw * (contrast_score - theta)
    influence_phase1 = bw * (phase1_contrast - theta_phase1)
    influence_phase2 = bw * (phase2_contrast - theta_phase2)
    se_iid = iid_se(influence)
    se_iid_phase1 = iid_se(influence_phase1)
    se_iid_phase2 = iid_se(influence_phase2)
    se_cluster, n_clusters = cluster_se(influence, cluster_labels)
    z = float(norm.ppf(0.975))
    ci_low, ci_high = theta - z * se_cluster, theta + z * se_cluster

    acq_w = bw[R == 1] / np.clip(q[R == 1], 1e-4, 1.0)
    q_obs = q[R == 1]
    out = {
        "estimate": float(theta),
        "se_cluster": float(se_cluster),
        "se_iid": float(se_iid),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "ci_width": float(ci_high - ci_low),
        "n_clusters": int(n_clusters),
        "n_acquired": int(R.sum()),
        "budget_realized": float(np.mean(R)),
        "q_mean": float(np.mean(q)),
        "q_min": float(np.min(q)),
        "q_max": float(np.max(q)),
        "acquisition_ess": float(kish_ess(acq_w)),
        "mean_inverse_q_selected": float(np.mean(1.0 / np.clip(q_obs, 1e-4, 1.0))),
        "causal_weight_mean_low": float(np.mean(cweights[R == 1, 0])) if np.any(R == 1) else np.nan,
        "causal_weight_mean_high": float(np.mean(cweights[R == 1, 1])) if np.any(R == 1) else np.nan,
        "causal_weight_clip_rate_low": float(np.mean(cweights[R == 1, 0] >= causal_weight_clip - 1e-10)) if np.any(R == 1) else np.nan,
        "causal_weight_clip_rate_high": float(np.mean(cweights[R == 1, 1] >= causal_weight_clip - 1e-10)) if np.any(R == 1) else np.nan,
        "score_sd": float(np.std(contrast_score, ddof=1)),
        "theta_phase1": float(theta_phase1),
        "theta_phase2": float(theta_phase2),
        "phase_decomposition_error": float(theta - theta_phase1 - theta_phase2),
        "se_iid_phase1": float(se_iid_phase1),
        "se_iid_phase2": float(se_iid_phase2),
        "iid_cross_variance_component": float(se_iid ** 2 - se_iid_phase1 ** 2 - se_iid_phase2 ** 2),
    }
    if return_influence:
        out["_contrast_score"] = contrast_score
        out["_influence"] = influence
        out["_phase1_contrast"] = phase1_contrast
        out["_phase2_contrast"] = phase2_contrast
        out["_influence_phase1"] = influence_phase1
        out["_influence_phase2"] = influence_phase2
    return out


def endpoint_support_diagnostics(data: dict, *, a: int, g_low: float, g_high: float, bandwidth: float) -> dict:
    A = np.asarray(data["A"], dtype=int)
    G = np.asarray(data["Gexp"], dtype=float)
    ia = (A == int(a)).astype(float)
    out = {}
    for name, t in (("low", g_low), ("high", g_high)):
        kw = ia * gaussian_kernel(G, float(t), float(bandwidth))
        out[f"support_kernel_ess_{name}"] = float(kish_ess(kw))
        out[f"support_count_within_h_{name}"] = float(np.sum((A == int(a)) & (np.abs(G - float(t)) <= float(bandwidth))))
        out[f"support_frac_within_h_{name}"] = float(np.mean((A == int(a)) & (np.abs(G - float(t)) <= float(bandwidth))))
    return out
