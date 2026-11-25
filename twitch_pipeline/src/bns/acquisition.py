from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .graph import cluster_folds
from .models import (
    exposure_density,
    fit_exposure,
    fit_outcome,
    fit_propensity,
    predict_outcome,
    predict_propensity,
)


def gaussian_kernel(g: np.ndarray, t: float, bandwidth: float) -> np.ndarray:
    u = (g - t) / bandwidth
    return norm.pdf(u) / bandwidth


def _cheap_proxy_from_models(data: dict, idx: np.ndarray, *, ep, gp, sigma, op, a: int, g_low: float, g_high: float, bandwidth: float):
    B = data["B"][idx]
    A = data["A"][idx]
    G = data["Gexp"][idx]
    Y = data["Y"][idx]
    ea = predict_propensity(ep, B, a)
    fg = exposure_density(gp, sigma, B, A, G)
    mobs = predict_outcome(op, B, A, G)
    ia = (A == int(a)).astype(float)
    out = []
    for t in (g_low, g_high):
        mt = predict_outcome(op, B, np.full(len(idx), a), np.full(len(idx), t))
        w = ia * gaussian_kernel(G, t, bandwidth) / (ea * fg)
        w = np.clip(w, 0.0, 80.0)
        out.append(mt + w * (Y - mobs))
    return out[1] - out[0]


def _cheap_eif_proxy(data: dict, a: int, g_low: float, g_high: float, bandwidth: float) -> np.ndarray:
    B, A, G, Y = data["B"], data["A"], data["Gexp"], data["Y"]
    try:
        ep = fit_propensity(B, A)
        gp, sigma = fit_exposure(B, A, G)
        op = fit_outcome(B, A, G, Y)
        return _cheap_proxy_from_models(
            data, np.arange(len(Y)), ep=ep, gp=gp, sigma=sigma, op=op,
            a=a, g_low=g_low, g_high=g_high, bandwidth=bandwidth,
        )
    except Exception:
        return Y - np.mean(Y)


def crossfitted_eif_acquisition_score(
    data: dict,
    cluster_labels: np.ndarray,
    *,
    a: int,
    g_low: float,
    g_high: float,
    bandwidth: float,
    n_folds: int = 2,
    seed: int = 0,
) -> np.ndarray:
    """Strict out-of-fold cheap-data EIF proxy for phase-2 acquisition.

    Each unit's proxy is predicted using nuisance models trained on other graph-community
    folds.  The centering constant is also computed from the training fold.  The final
    probability calibration is global over the OOF scores only; no phase-2 Z is used.
    """
    n = len(data["Y"])
    fold_id = cluster_folds(cluster_labels, n_folds, seed)
    score = np.full(n, np.nan, dtype=float)
    for fold in range(n_folds):
        va = np.where(fold_id == fold)[0]
        tr = np.where(fold_id != fold)[0]
        try:
            Btr, Atr, Gtr, Ytr = data["B"][tr], data["A"][tr], data["Gexp"][tr], data["Y"][tr]
            ep = fit_propensity(Btr, Atr)
            gp, sigma = fit_exposure(Btr, Atr, Gtr)
            op = fit_outcome(Btr, Atr, Gtr, Ytr)
            phi_tr = _cheap_proxy_from_models(
                data, tr, ep=ep, gp=gp, sigma=sigma, op=op,
                a=a, g_low=g_low, g_high=g_high, bandwidth=bandwidth,
            )
            phi_va = _cheap_proxy_from_models(
                data, va, ep=ep, gp=gp, sigma=sigma, op=op,
                a=a, g_low=g_low, g_high=g_high, bandwidth=bandwidth,
            )
            center = float(np.median(phi_tr))
            score[va] = np.abs(phi_va - center)
        except Exception:
            # Conservative fallback remains fully phase-1 and out-of-fold in spirit.
            center = float(np.mean(data["Y"][tr])) if len(tr) else float(np.mean(data["Y"]))
            score[va] = np.abs(data["Y"][va] - center)
    if np.any(~np.isfinite(score)):
        raise FloatingPointError("Non-finite cross-fitted acquisition score")
    return score


def prepare_acquisition_scores(data: dict, a: int, g_low: float, g_high: float, bandwidth: float) -> dict[str, np.ndarray]:
    B, A, G, Y = data["B"], data["A"], data["Gexp"], data["Y"]
    n = len(Y)
    scores: dict[str, np.ndarray] = {"random": np.zeros(n, dtype=float)}
    try:
        ep = fit_propensity(B, A)
        p1 = ep.predict_proba(B)[:, 1]
        scores["boundary"] = -np.abs(p1 - 0.5)
    except Exception:
        scores["boundary"] = np.zeros(n)
    scores["degree"] = np.asarray(data["degree_z"], dtype=float)
    try:
        op = fit_outcome(B, A, G, Y)
        pred = predict_outcome(op, B, A, G)
        scores["uncertainty"] = np.abs(Y - pred)
    except Exception:
        scores["uncertainty"] = np.abs(Y - np.mean(Y))
    phi = _cheap_eif_proxy(data, a, g_low, g_high, bandwidth)
    scores["eif"] = np.abs(phi - np.median(phi))
    return scores


def prepare_acquisition_scores_crossfit(
    data: dict,
    cluster_labels: np.ndarray,
    a: int,
    g_low: float,
    g_high: float,
    bandwidth: float,
    *,
    n_folds: int = 2,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Return the v4 score dictionary but replace EIF with strict OOF EIF scoring."""
    scores = prepare_acquisition_scores(data, a, g_low, g_high, bandwidth)
    scores["eif"] = crossfitted_eif_acquisition_score(
        data, cluster_labels, a=a, g_low=g_low, g_high=g_high, bandwidth=bandwidth,
        n_folds=n_folds, seed=seed,
    )
    return scores


def _standardize_score(score: np.ndarray) -> np.ndarray:
    s = np.asarray(score, dtype=float)
    finite = np.isfinite(s)
    if not np.all(finite):
        fill = np.nanmedian(s[finite]) if np.any(finite) else 0.0
        s = np.where(finite, s, fill)
    sd = s.std()
    if sd < 1e-12:
        return np.zeros_like(s)
    z = (s - s.mean()) / sd
    return np.clip(z, -6.0, 6.0)


def expected_ipw_design_effect(q: np.ndarray) -> float:
    q = np.asarray(q, dtype=float)
    m = float(np.mean(q))
    return float(m * np.mean(1.0 / np.clip(q, 1e-8, 1.0)))


def _q_bounds(budget: float, q_min_abs: float, q_floor_fraction: float, q_max: float):
    qlo = max(float(q_min_abs), float(q_floor_fraction) * budget)
    qlo = min(qlo, 0.80 * budget)
    qhi = min(float(q_max), 0.999)
    qhi = max(qhi, min(0.999, budget + 0.05))
    return qlo, qhi


def _calibrate_alpha(z: np.ndarray, budget: float, slope: float, qlo: float, qhi: float) -> np.ndarray:
    def mean_q(alpha):
        p = 1.0 / (1.0 + np.exp(-(alpha + slope * z)))
        p = np.clip(p, qlo, qhi)
        return float(p.mean()), p
    lo, hi = -30.0, 30.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        m, _ = mean_q(mid)
        if m < budget:
            lo = mid
        else:
            hi = mid
    _, q = mean_q(0.5 * (lo + hi))
    q = np.clip(q * budget / max(q.mean(), 1e-12), qlo, qhi)
    return q


def inclusion_probabilities(
    score: np.ndarray,
    budget: float,
    *,
    method: str,
    calibration: str = "design_effect",
    target_design_effect: float = 1.50,
    fixed_slope: float = 1.6,
    q_min_abs: float = 0.01,
    q_floor_fraction: float = 0.20,
    q_max: float = 0.90,
) -> np.ndarray:
    n = len(score)
    budget = float(budget)
    if not (0 < budget <= 1):
        raise ValueError("budget must be in (0,1]")
    if budget >= 0.999:
        return np.ones(n)
    if method == "random":
        return np.full(n, budget, dtype=float)
    z = _standardize_score(score)
    if np.std(z) < 1e-12:
        return np.full(n, budget, dtype=float)
    qlo, qhi = _q_bounds(budget, q_min_abs, q_floor_fraction, q_max)
    if calibration == "fixed_slope":
        return _calibrate_alpha(z, budget, float(fixed_slope), qlo, qhi)
    if calibration != "design_effect":
        raise ValueError("calibration must be 'design_effect' or 'fixed_slope'")
    target = max(1.0, float(target_design_effect))
    q0 = _calibrate_alpha(z, budget, 0.0, qlo, qhi)
    if target <= expected_ipw_design_effect(q0) + 1e-8:
        return q0
    slo, shi = 0.0, 12.0
    qhi_s = _calibrate_alpha(z, budget, shi, qlo, qhi)
    if expected_ipw_design_effect(qhi_s) < target:
        return qhi_s
    for _ in range(70):
        smid = 0.5 * (slo + shi)
        qmid = _calibrate_alpha(z, budget, smid, qlo, qhi)
        if expected_ipw_design_effect(qmid) < target:
            slo = smid
        else:
            shi = smid
    return _calibrate_alpha(z, budget, 0.5 * (slo + shi), qlo, qhi)


def draw_acquisition(q: np.ndarray, seed: int | None = None, uniforms: np.ndarray | None = None) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    if np.allclose(q, 1.0):
        return np.ones(len(q), dtype=int)
    if uniforms is None:
        if seed is None:
            raise ValueError("provide seed or uniforms")
        uniforms = np.random.default_rng(seed).random(len(q))
    uniforms = np.asarray(uniforms, dtype=float)
    if len(uniforms) != len(q):
        raise ValueError("uniforms and q must have same length")
    R = (uniforms < q).astype(int)
    if R.sum() == 0:
        R[int(np.argmax(q))] = 1
    return R


def kish_ess(weights: np.ndarray) -> float:
    w = np.asarray(weights, dtype=float)
    s1 = w.sum()
    s2 = np.sum(w ** 2)
    return float((s1 ** 2) / s2) if s2 > 0 else 0.0
