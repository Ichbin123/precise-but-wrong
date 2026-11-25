from __future__ import annotations

"""Finite-sample shrinkage of the orthogonal residual correction (Phase-1 v12).

The v11 audit showed that, for the current semi-synthetic setting, the learned global
outcome model often gives a low-RMSE plug-in contrast while the full one-step residual
correction can add substantial finite-sample variance.  v12 therefore studies the path

    theta_lambda = P_n[m_hat(g_H)-m_hat(g_L)]
                   + lambda * P_n[(w_H-w_L)(Y-m_hat_obs)],

for 0 <= lambda <= 1.

lambda=0 is the plug-in estimator and lambda=1 is the current full one-step estimator.
Fixed lambda values are the primary scientific audit.  Two truth-free adaptive lambda
rules are included as *prototypes* only:

  * SNR positive-part shrinkage: lambda = max(0, 1 - se(C)^2 / C^2)
  * cross-block stability: choose lambda minimizing between-block dispersion of
    plug-in + lambda*correction across graph-community folds.

Neither adaptive rule is claimed to preserve standard double robustness, and the naive
SEs reported for adaptive lambda treat the selected lambda as fixed.  Selection
uncertainty is deliberately flagged in the output.
"""

from dataclasses import dataclass
import numpy as np

from .acquisition import gaussian_kernel
from .dgp import potential_mu
from .graph import cluster_folds
from .inference import cluster_se, iid_se
from .models import exposure_density, fit_exposure, fit_outcome, full_baseline, predict_outcome


@dataclass
class ShrinkageComponents:
    plugin_unit: np.ndarray
    correction_unit: np.ndarray
    plugin_estimate: float
    correction_estimate: float
    correction_se_iid: float
    correction_se_cluster: float
    fold_id: np.ndarray
    g_density: np.ndarray
    weights: np.ndarray
    m_obs: np.ndarray
    m_ep: np.ndarray
    diagnostics: dict


def _oracle_e(data: dict, idx: np.ndarray, a: int) -> np.ndarray:
    p1 = np.asarray(data["propensity_true"][idx], dtype=float)
    ea = p1 if int(a) == 1 else 1.0 - p1
    return np.clip(ea, 0.03, 0.97)


def _true_endpoint_means(data: dict, a: int, g_low: float, g_high: float) -> np.ndarray:
    n = len(data["Y"])
    out = np.zeros((n, 2), dtype=float)
    for j, t in enumerate((float(g_low), float(g_high))):
        out[:, j] = potential_mu(
            np.asarray(data["X"], dtype=float),
            np.asarray(data["Z"], dtype=float),
            np.full(n, int(a), dtype=int),
            np.full(n, t, dtype=float),
            assignment_shift=float(data.get("assignment_shift", 0.0)),
            transport_violation=float(data.get("transport_violation", 0.0)),
            misspecification_strength=float(data.get("misspecification_strength", 1.0)),
        )
    return out


def build_global_ridge_shrinkage_components(
    data: dict,
    cluster_labels: np.ndarray,
    *,
    a: int,
    g_low: float,
    g_high: float,
    bandwidth: float,
    n_folds: int,
    seed: int,
    causal_weight_clip: float,
) -> ShrinkageComponents:
    """Build one shared OOF global-ridge plug-in and residual correction decomposition.

    Treatment propensity is fixed at the semi-synthetic truth. Exposure density and the
    outcome learner are cross-fitted on identical graph-community folds.  All lambda
    values later reuse these exact predictions/weights, so the shrinkage path changes
    only the scalar residual-correction multiplier.
    """
    n = len(data["Y"])
    if int(n_folds) < 2:
        raise ValueError("n_folds must be >=2")
    fold_id = cluster_folds(cluster_labels, int(n_folds), int(seed))

    fg = np.full(n, np.nan, dtype=float)
    w = np.full((n, 2), np.nan, dtype=float)
    m_obs = np.full(n, np.nan, dtype=float)
    m_ep = np.full((n, 2), np.nan, dtype=float)
    clip_flags = np.zeros((n, 2), dtype=float)

    for fold in range(int(n_folds)):
        va = np.where(fold_id == fold)[0]
        tr = np.where(fold_id != fold)[0]
        if len(tr) < 20 or len(va) == 0:
            raise ValueError(f"fold={fold}: insufficient train/validation size")

        Ctr = full_baseline(data["B"][tr], data["Z"][tr])
        Cva = full_baseline(data["B"][va], data["Z"][va])
        Atr = np.asarray(data["A"][tr], dtype=int)
        Ava = np.asarray(data["A"][va], dtype=int)
        Gtr = np.asarray(data["Gexp"][tr], dtype=float)
        Gva = np.asarray(data["Gexp"][va], dtype=float)
        Ytr = np.asarray(data["Y"][tr], dtype=float)

        g_model, g_sigma = fit_exposure(Ctr, Atr, Gtr)
        fg_va = exposure_density(g_model, g_sigma, Cva, Ava, Gva)
        fg[va] = fg_va

        ea = _oracle_e(data, va, int(a))
        ia = (Ava == int(a)).astype(float)
        for j, t in enumerate((float(g_low), float(g_high))):
            raw = ia * gaussian_kernel(Gva, t, float(bandwidth)) / np.clip(ea * fg_va, 1e-12, None)
            w[va, j] = np.clip(raw, 0.0, float(causal_weight_clip))
            clip_flags[va, j] = float(np.mean(raw > float(causal_weight_clip)))

        y_model = fit_outcome(Ctr, Atr, Gtr, Ytr)
        m_obs[va] = predict_outcome(y_model, Cva, Ava, Gva)
        for j, t in enumerate((float(g_low), float(g_high))):
            m_ep[va, j] = predict_outcome(
                y_model,
                Cva,
                np.full(len(va), int(a), dtype=int),
                np.full(len(va), t, dtype=float),
            )

    if np.any(~np.isfinite(fg)) or np.any(~np.isfinite(w)):
        raise FloatingPointError("non-finite exposure nuisance / causal weights")
    if np.any(~np.isfinite(m_obs)) or np.any(~np.isfinite(m_ep)):
        raise FloatingPointError("non-finite outcome predictions")

    Y = np.asarray(data["Y"], dtype=float)
    plugin_unit = m_ep[:, 1] - m_ep[:, 0]
    correction_unit = (w[:, 1] - w[:, 0]) * (Y - m_obs)
    plugin = float(np.mean(plugin_unit))
    correction = float(np.mean(correction_unit))
    corr_if = correction_unit - correction
    cse_iid = float(iid_se(corr_if))
    cse_cluster, _ = cluster_se(corr_if, cluster_labels)

    true_m_obs = np.asarray(data["mu"], dtype=float)
    true_m_ep = _true_endpoint_means(data, int(a), float(g_low), float(g_high))
    delta_obs = m_obs - true_m_obs
    delta_ep = m_ep - true_m_ep

    diag = {
        "g_density_mean": float(np.mean(fg)),
        "g_density_median": float(np.median(fg)),
        "g_density_floor_rate_0015": float(np.mean(fg <= 0.015 + 1e-12)),
        "weight_clip_rate_low": float(np.mean(clip_flags[:, 0])),
        "weight_clip_rate_high": float(np.mean(clip_flags[:, 1])),
        "weight_mean_low": float(np.mean(w[:, 0])),
        "weight_mean_high": float(np.mean(w[:, 1])),
        "outcome_rmse_observed": float(np.sqrt(np.mean(delta_obs ** 2))),
        "outcome_rmse_endpoint_mean": float(
            np.sqrt(0.5 * np.mean(delta_ep[:, 0] ** 2) + 0.5 * np.mean(delta_ep[:, 1] ** 2))
        ),
        "outcome_plugin_contrast_bias": float(np.mean((delta_ep[:, 1] - delta_ep[:, 0]))),
        "outcome_plugin_contrast_rmse": float(np.sqrt(np.mean((delta_ep[:, 1] - delta_ep[:, 0]) ** 2))),
        "correction_unit_sd": float(np.std(correction_unit, ddof=1)),
        "correction_abs_mean": float(abs(correction)),
        "correction_snr_iid": float(abs(correction) / cse_iid) if cse_iid > 0 else np.inf,
        "correction_snr_cluster": float(abs(correction) / cse_cluster) if cse_cluster > 0 else np.inf,
        "fold_seed": int(seed),
    }

    return ShrinkageComponents(
        plugin_unit=np.asarray(plugin_unit, dtype=float),
        correction_unit=np.asarray(correction_unit, dtype=float),
        plugin_estimate=plugin,
        correction_estimate=correction,
        correction_se_iid=cse_iid,
        correction_se_cluster=float(cse_cluster),
        fold_id=np.asarray(fold_id, dtype=int),
        g_density=np.asarray(fg, dtype=float),
        weights=np.asarray(w, dtype=float),
        m_obs=np.asarray(m_obs, dtype=float),
        m_ep=np.asarray(m_ep, dtype=float),
        diagnostics=diag,
    )


def fixed_lambda_estimate(
    comp: ShrinkageComponents,
    cluster_labels: np.ndarray,
    lambda_value: float,
) -> dict:
    lam = float(lambda_value)
    score = comp.plugin_unit + lam * comp.correction_unit
    estimate = float(np.mean(score))
    influence = score - estimate
    se_iid = float(iid_se(influence))
    se_cluster, n_clusters = cluster_se(influence, cluster_labels)
    return {
        "estimate": estimate,
        "lambda_value": lam,
        "plugin_estimate": float(comp.plugin_estimate),
        "correction_estimate": float(comp.correction_estimate),
        "one_step_estimate": float(comp.plugin_estimate + comp.correction_estimate),
        "se_iid": se_iid,
        "se_cluster": float(se_cluster),
        "n_clusters": int(n_clusters),
        "_influence": np.asarray(influence, dtype=float),
        "_score": np.asarray(score, dtype=float),
        **comp.diagnostics,
    }


def snr_lambda(correction_estimate: float, correction_se: float) -> float:
    """Positive-part empirical-Bayes/SNR shrinkage prototype.

    If C = b + noise with Var(noise) ~= se(C)^2, the positive-part estimate of b^2 is
    max(C^2 - se^2, 0).  The resulting signal fraction is max(1 - se^2/C^2, 0).
    """
    c = float(correction_estimate)
    s = float(correction_se)
    if not np.isfinite(c) or not np.isfinite(s) or s < 0:
        return np.nan
    if abs(c) <= 1e-15:
        return 0.0
    return float(np.clip(1.0 - (s * s) / (c * c), 0.0, 1.0))


def stability_lambda(
    plugin_unit: np.ndarray,
    correction_unit: np.ndarray,
    cluster_labels: np.ndarray,
    *,
    n_folds: int,
    seed: int,
) -> tuple[float, dict]:
    """Choose lambda by minimizing between-block dispersion of local estimates.

    This is a truth-free stability heuristic.  Whole graph communities are assigned to
    tuning folds.  Let P_k and C_k be block means.  The weighted between-block variance
    of P_k + lambda C_k is quadratic in lambda, with minimizer -Cov(P,C)/Var(C).
    """
    p = np.asarray(plugin_unit, dtype=float)
    c = np.asarray(correction_unit, dtype=float)
    if len(p) != len(c):
        raise ValueError("plugin/correction length mismatch")
    folds = cluster_folds(cluster_labels, int(n_folds), int(seed))
    stats = []
    n = len(p)
    for k in sorted(np.unique(folds)):
        idx = np.where(folds == k)[0]
        if len(idx) == 0:
            continue
        stats.append((len(idx) / n, float(np.mean(p[idx])), float(np.mean(c[idx]))))
    if len(stats) < 2:
        return 0.0, {"stability_blocks": len(stats), "stability_cov_pc": np.nan, "stability_var_c": np.nan}
    arr = np.asarray(stats, dtype=float)
    wt, pk, ck = arr[:, 0], arr[:, 1], arr[:, 2]
    wt = wt / np.sum(wt)
    pbar = float(np.sum(wt * pk))
    cbar = float(np.sum(wt * ck))
    cov = float(np.sum(wt * (pk - pbar) * (ck - cbar)))
    varc = float(np.sum(wt * (ck - cbar) ** 2))
    if varc <= 1e-15:
        lam = 0.0
    else:
        lam = float(np.clip(-cov / varc, 0.0, 1.0))
    before = float(np.sum(wt * (pk - pbar) ** 2))
    zk = pk + lam * ck
    zbar = float(np.sum(wt * zk))
    after = float(np.sum(wt * (zk - zbar) ** 2))
    return lam, {
        "stability_blocks": int(len(stats)),
        "stability_cov_pc": cov,
        "stability_var_c": varc,
        "stability_var_plugin": before,
        "stability_var_selected": after,
        "stability_variance_reduction_frac": float(1.0 - after / before) if before > 1e-15 else 0.0,
    }


def oracle_seed_lambda(plugin_estimate: float, correction_estimate: float, truth: float) -> float:
    """Truth-dependent per-realization oracle lambda, for diagnostics only."""
    c = float(correction_estimate)
    if abs(c) <= 1e-15:
        return 0.0
    lam = -(float(plugin_estimate) - float(truth)) / c
    return float(np.clip(lam, 0.0, 1.0))
