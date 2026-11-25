from __future__ import annotations

"""Truth-free risk-gradient proxies for v15.

The scalar shrinkage family is

    theta_lambda = P + lambda C,

with retrospective risk gradient at lambda=0

    R'(0)/2 = A = E[(P-theta) C].

A is not directly observable from one data set because theta is unknown.  v15 therefore
studies an *anchor-gradient proxy*.  Whole graph communities are split into outer blocks.
For block k,

    P_k = mean plugin score on block k,
    C_k = mean correction score on block k,
    Q_-k = mean(P_i + C_i) on the complement,

and the raw anchor contribution is

    A_k^anchor = (P_k - Q_-k) C_k.

Q_-k is a truth-free one-step anchor built without observations in block k.  The primary
proxy averages these block contributions.  A composition-adjusted diagnostic additionally
maps the complement anchor onto block k using the plugin contrast P_k-P_-k; this reduces
exactly to -C_-k C_k and is reported only to diagnose graph-block target heterogeneity.

The proposed correction strength is

    lambda = clip( -(A_hat + z * se(A_hat)) / B_hat, 0, 1),

where z=0 is the raw plug-in risk-gradient rule and z>0 is a conservative upper-confidence
version.  B_hat estimates the full-sample second moment E[C^2] using the observed full
correction plus a between-block noise estimate.

These are finite-sample prototypes.  Their point-estimation behavior is the scientific
object of v15; the naive score SEs treat selected lambdas as fixed.
"""

from dataclasses import dataclass
import numpy as np

from .graph import cluster_folds


@dataclass
class GradientProxy:
    A_hat: float
    A_se: float
    A_adjusted_hat: float
    A_adjusted_se: float
    B_hat: float
    correction_mean: float
    correction_mean_se_blocks: float
    correction_signal_sq: float
    lambda_value: float
    z_value: float
    n_blocks: int
    fold_id: np.ndarray
    block_weights: np.ndarray
    block_plugin: np.ndarray
    block_correction: np.ndarray
    block_anchor: np.ndarray
    block_A: np.ndarray
    block_A_adjusted: np.ndarray
    diagnostics: dict


@dataclass
class HonestGradientResult:
    estimate: float
    lambda_value: float
    lambda_sd: float
    lambda_min: float
    lambda_max: float
    lambda_zero_fraction: float
    lambda_one_fraction: float
    A_hat_mean: float
    A_se_mean: float
    B_hat_mean: float
    n_tuning_folds: int
    score: np.ndarray
    influence: np.ndarray
    lambda_by_unit: np.ndarray
    fold_id: np.ndarray
    lambda_by_fold: dict[int, float]
    A_by_fold: dict[int, float]
    A_se_by_fold: dict[int, float]
    B_by_fold: dict[int, float]


def _weighted_mean_se(x: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    """Weighted mean and independent-block SE.

    For equal weights this is exactly sample_sd(x)/sqrt(K).  The formula is used only as
    a block-level uncertainty diagnostic/gating device; graph communities are the atomic
    units upstream.
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    if len(x) != len(w) or len(x) == 0:
        raise ValueError("x/w length mismatch or empty input")
    if np.any(~np.isfinite(x)) or np.any(~np.isfinite(w)) or np.any(w < 0):
        raise ValueError("non-finite or negative weighted-mean inputs")
    sw = float(np.sum(w))
    if sw <= 0:
        raise ValueError("weights must sum to a positive number")
    w = w / sw
    mu = float(np.sum(w * x))
    if len(x) <= 1:
        return mu, np.nan
    denom = 1.0 - float(np.sum(w ** 2))
    if denom <= 1e-15:
        return mu, np.nan
    s2 = float(np.sum(w * (x - mu) ** 2) / denom)
    var_mu = float(s2 * np.sum(w ** 2))
    return mu, float(np.sqrt(max(var_mu, 0.0)))


def _proxy_from_fold_ids(
    plugin_unit: np.ndarray,
    correction_unit: np.ndarray,
    fold_id: np.ndarray,
    *,
    eligible_mask: np.ndarray | None = None,
    z_value: float = 0.0,
) -> GradientProxy:
    p = np.asarray(plugin_unit, dtype=float)
    c = np.asarray(correction_unit, dtype=float)
    f = np.asarray(fold_id, dtype=int)
    if len(p) != len(c) or len(p) != len(f):
        raise ValueError("plugin/correction/fold length mismatch")
    if eligible_mask is None:
        eligible = np.ones(len(p), dtype=bool)
    else:
        eligible = np.asarray(eligible_mask, dtype=bool)
        if len(eligible) != len(p):
            raise ValueError("eligible_mask length mismatch")
    if np.sum(eligible) < 8:
        raise ValueError("too few eligible observations")

    blocks = sorted(np.unique(f[eligible]).tolist())
    if len(blocks) < 3:
        raise ValueError("need at least 3 graph blocks for anchor-gradient proxy")

    n_eligible = int(np.sum(eligible))
    weights, pk, ck, qk, ak, aadj = [], [], [], [], [], []
    for k in blocks:
        va = eligible & (f == k)
        tr = eligible & (f != k)
        nv, nt = int(np.sum(va)), int(np.sum(tr))
        if nv == 0 or nt < 4:
            continue
        p_k = float(np.mean(p[va]))
        c_k = float(np.mean(c[va]))
        p_tr = float(np.mean(p[tr]))
        c_tr = float(np.mean(c[tr]))
        q_tr = float(np.mean(p[tr] + c[tr]))
        # Raw truth-free anchor: one-step estimate on the complement.
        a_raw = float((p_k - q_tr) * c_k)
        # Diagnostic only: map the complement anchor to the held-out block's plugin target.
        q_adj = float(q_tr + (p_k - p_tr))
        a_adj = float((p_k - q_adj) * c_k)
        weights.append(nv / n_eligible)
        pk.append(p_k)
        ck.append(c_k)
        qk.append(q_tr)
        ak.append(a_raw)
        aadj.append(a_adj)

    if len(ak) < 3:
        raise ValueError("fewer than 3 valid blocks")
    weights = np.asarray(weights, dtype=float)
    weights = weights / np.sum(weights)
    pk = np.asarray(pk, dtype=float)
    ck = np.asarray(ck, dtype=float)
    qk = np.asarray(qk, dtype=float)
    ak = np.asarray(ak, dtype=float)
    aadj = np.asarray(aadj, dtype=float)

    A_hat, A_se = _weighted_mean_se(ak, weights)
    A_adj, A_adj_se = _weighted_mean_se(aadj, weights)

    cbar, cbar_se = _weighted_mean_se(ck, weights)
    # Empirical-Bayes decomposition: full-sample E[C^2] ~= signal^2 + sampling variance.
    # Positive-part signal estimate keeps B_hat stable when the observed correction is weak.
    cvar = float(cbar_se ** 2) if np.isfinite(cbar_se) else 0.0
    signal_sq = float(max(cbar * cbar - cvar, 0.0))
    B_hat = float(max(signal_sq + cvar, 1e-12))

    z = float(z_value)
    if z < 0:
        raise ValueError("z_value must be nonnegative")
    A_gate = float(A_hat + z * (A_se if np.isfinite(A_se) else np.inf))
    lam = float(np.clip(-A_gate / B_hat, 0.0, 1.0)) if np.isfinite(A_gate) else 0.0

    pbar, pbar_se = _weighted_mean_se(pk, weights)
    qbar, qbar_se = _weighted_mean_se(qk, weights)
    composition = pk - np.array([
        float(np.average(np.delete(pk, i), weights=np.delete(weights, i) / np.sum(np.delete(weights, i))))
        for i in range(len(pk))
    ])
    diag = {
        "gradient_A_ucb": A_gate,
        "gradient_A_z": z,
        "gradient_A_tstat": float(-A_hat / A_se) if np.isfinite(A_se) and A_se > 1e-15 else np.nan,
        "gradient_anchor_plugin_mean": pbar,
        "gradient_anchor_plugin_se_blocks": pbar_se,
        "gradient_anchor_mean": qbar,
        "gradient_anchor_se_blocks": qbar_se,
        "gradient_block_plugin_sd": float(np.std(pk, ddof=1)),
        "gradient_block_correction_sd": float(np.std(ck, ddof=1)),
        "gradient_block_anchor_sd": float(np.std(qk, ddof=1)),
        "gradient_block_target_shift_sd": float(np.std(composition, ddof=1)),
        "gradient_valid_blocks": int(len(ak)),
    }
    return GradientProxy(
        A_hat=float(A_hat),
        A_se=float(A_se),
        A_adjusted_hat=float(A_adj),
        A_adjusted_se=float(A_adj_se),
        B_hat=B_hat,
        correction_mean=float(cbar),
        correction_mean_se_blocks=float(cbar_se),
        correction_signal_sq=signal_sq,
        lambda_value=lam,
        z_value=z,
        n_blocks=int(len(ak)),
        fold_id=np.asarray(f, dtype=int),
        block_weights=weights,
        block_plugin=pk,
        block_correction=ck,
        block_anchor=qk,
        block_A=ak,
        block_A_adjusted=aadj,
        diagnostics=diag,
    )


def anchor_gradient_lambda(
    plugin_unit: np.ndarray,
    correction_unit: np.ndarray,
    cluster_labels: np.ndarray,
    *,
    n_folds: int,
    seed: int,
    z_value: float = 0.0,
) -> GradientProxy:
    """Truth-free scalar lambda from an outer graph-block anchor-gradient proxy."""
    if int(n_folds) < 3:
        raise ValueError("n_folds must be >=3")
    folds = cluster_folds(np.asarray(cluster_labels), int(n_folds), int(seed))
    return _proxy_from_fold_ids(
        np.asarray(plugin_unit, dtype=float),
        np.asarray(correction_unit, dtype=float),
        folds,
        z_value=float(z_value),
    )


def honest_anchor_gradient_estimate(
    plugin_unit: np.ndarray,
    correction_unit: np.ndarray,
    cluster_labels: np.ndarray,
    *,
    n_folds: int,
    seed: int,
    z_value: float = 0.0,
) -> HonestGradientResult:
    """Score-honest fold-adaptive anchor-gradient estimator.

    The multiplier applied to outer fold k is selected using only units outside k.  The
    already-cross-fitted nuisance predictions are treated as fixed score inputs; v15 does
    not claim a fully nested nuisance-refit construction.
    """
    p = np.asarray(plugin_unit, dtype=float)
    c = np.asarray(correction_unit, dtype=float)
    labels = np.asarray(cluster_labels)
    if len(p) != len(c) or len(p) != len(labels):
        raise ValueError("plugin/correction/cluster length mismatch")
    if int(n_folds) < 4:
        raise ValueError("honest anchor-gradient needs >=4 outer folds")
    folds = cluster_folds(labels, int(n_folds), int(seed))
    lam_unit = np.full(len(p), np.nan, dtype=float)
    lambda_by_fold: dict[int, float] = {}
    A_by_fold: dict[int, float] = {}
    A_se_by_fold: dict[int, float] = {}
    B_by_fold: dict[int, float] = {}

    for k in sorted(np.unique(folds)):
        va = folds == k
        tr = ~va
        if np.sum(va) == 0 or np.sum(tr) < 10:
            continue
        proxy = _proxy_from_fold_ids(p, c, folds, eligible_mask=tr, z_value=float(z_value))
        lam = float(proxy.lambda_value)
        lam_unit[va] = lam
        lambda_by_fold[int(k)] = lam
        A_by_fold[int(k)] = float(proxy.A_hat)
        A_se_by_fold[int(k)] = float(proxy.A_se)
        B_by_fold[int(k)] = float(proxy.B_hat)

    if np.any(~np.isfinite(lam_unit)):
        raise FloatingPointError("honest anchor-gradient failed to assign all units")
    score = p + lam_unit * c
    est = float(np.mean(score))
    infl = score - est
    lam_vals = np.asarray(list(lambda_by_fold.values()), dtype=float)
    A_vals = np.asarray(list(A_by_fold.values()), dtype=float)
    Ase_vals = np.asarray(list(A_se_by_fold.values()), dtype=float)
    B_vals = np.asarray(list(B_by_fold.values()), dtype=float)
    return HonestGradientResult(
        estimate=est,
        lambda_value=float(np.mean(lam_unit)),
        lambda_sd=float(np.std(lam_unit, ddof=1)) if len(lam_unit) > 1 else 0.0,
        lambda_min=float(np.min(lam_unit)),
        lambda_max=float(np.max(lam_unit)),
        lambda_zero_fraction=float(np.mean(lam_unit <= 1e-12)),
        lambda_one_fraction=float(np.mean(lam_unit >= 1 - 1e-12)),
        A_hat_mean=float(np.mean(A_vals)),
        A_se_mean=float(np.mean(Ase_vals)),
        B_hat_mean=float(np.mean(B_vals)),
        n_tuning_folds=int(len(lam_vals)),
        score=np.asarray(score, dtype=float),
        influence=np.asarray(infl, dtype=float),
        lambda_by_unit=np.asarray(lam_unit, dtype=float),
        fold_id=np.asarray(folds, dtype=int),
        lambda_by_fold=lambda_by_fold,
        A_by_fold=A_by_fold,
        A_se_by_fold=A_se_by_fold,
        B_by_fold=B_by_fold,
    )
