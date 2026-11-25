from __future__ import annotations

"""Variance-reduced risk-gradient diagnostics for phase-1 v16.

v15 established that the truth-free anchor proxy can track the population risk-gradient
path in expectation while remaining noisy for a single network realization.  v16 studies
whether that noise is reducible and whether the denominator B=E[C^2] can be calibrated
more faithfully.

For the shrinkage family theta_lambda = P + lambda C,

    A = E[(P-theta) C],        B = E[C^2],
    lambda* = clip(-A/B, 0, 1).

The module provides three A-proxy families:

  1) single-partition anchor (implemented in bns.risk_gradient),
  2) repeated-partition averaged anchor,
  3) covariance/self-calibrated proxies based on graph-cluster delete-one moments.

The covariance identity is diagnostic:

    A = Cov(P,C) + Bias(P) E[C].

If Q=P+C is approximately unbiased, Bias(P)≈-E[C], hence

    A ≈ Cov(P,C) - E[C]^2.

Because a single observed C^2 contains sampling noise, v16 reports both a raw version and
an empirical-Bayes positive-part version that subtracts an estimated sampling variance
before squaring the correction mean.  The same decomposition is used for candidate B
estimators.  None of these single-network proxies is assumed valid a priori; the purpose
of v16 is to test their repeated-sampling calibration against the semi-synthetic truth.
"""

from dataclasses import dataclass
import numpy as np

from .risk_gradient import anchor_gradient_lambda


@dataclass
class RepeatedAnchorResult:
    A_mean: float
    A_sd_partition: float
    A_partition_se: float
    A_median: float
    A_min: float
    A_max: float
    B_mean: float
    B_sd_partition: float
    lambda_ratio_of_means: float
    lambda_mean_of_partitions: float
    n_repeats: int
    A_values: np.ndarray
    B_values: np.ndarray
    lambda_values: np.ndarray


@dataclass
class ClusterMomentProxy:
    plugin_mean: float
    correction_mean: float
    n_clusters: int
    cov_pc_jack: float
    var_p_jack: float
    var_c_jack: float
    cov_pc_sandwich: float
    var_p_sandwich: float
    var_c_sandwich: float
    correction_mean_sq: float
    correction_signal_sq_pp_jack: float
    correction_signal_sq_pp_sandwich: float
    A_cov_raw_jack: float
    A_cov_eb_jack: float
    A_cov_raw_sandwich: float
    A_cov_eb_sandwich: float
    B_direct: float
    B_jack_plus: float
    B_jack_eb: float
    B_sandwich_plus: float
    B_sandwich_eb: float
    lambda_cov_raw_jack_Beb: float
    lambda_cov_eb_jack_Beb: float
    lambda_cov_raw_sandwich_Beb: float
    lambda_cov_eb_sandwich_Beb: float
    loo_plugin: np.ndarray
    loo_correction: np.ndarray
    cluster_sizes: np.ndarray


def implied_lambda(A_hat: float, B_hat: float) -> float:
    """Return clip(-A/B,0,1), guarding against non-finite or degenerate B."""
    a = float(A_hat)
    b = float(B_hat)
    if not np.isfinite(a) or not np.isfinite(b) or b <= 1e-15:
        return 0.0
    return float(np.clip(-a / b, 0.0, 1.0))


def repeated_anchor_gradient(
    plugin_unit: np.ndarray,
    correction_unit: np.ndarray,
    cluster_labels: np.ndarray,
    *,
    n_folds: int,
    seeds: list[int] | np.ndarray,
) -> RepeatedAnchorResult:
    """Average the v15 anchor proxy over repeated community-to-fold assignments.

    Repeats use the same score vectors and graph communities, changing only the random
    assignment of communities to outer folds.  Therefore the across-repeat SD estimates
    *algorithmic partition noise conditional on the observed data*, not full sampling
    uncertainty.
    """
    seeds = [int(s) for s in seeds]
    if len(seeds) < 1:
        raise ValueError("at least one repeated-partition seed is required")
    A, B, L = [], [], []
    for s in seeds:
        out = anchor_gradient_lambda(
            np.asarray(plugin_unit, dtype=float),
            np.asarray(correction_unit, dtype=float),
            np.asarray(cluster_labels),
            n_folds=int(n_folds),
            seed=int(s),
            z_value=0.0,
        )
        A.append(float(out.A_hat))
        B.append(float(out.B_hat))
        L.append(float(out.lambda_value))
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    L = np.asarray(L, dtype=float)
    asd = float(np.std(A, ddof=1)) if len(A) > 1 else 0.0
    bsd = float(np.std(B, ddof=1)) if len(B) > 1 else 0.0
    am = float(np.mean(A)); bm = float(np.mean(B))
    return RepeatedAnchorResult(
        A_mean=am,
        A_sd_partition=asd,
        A_partition_se=float(asd / np.sqrt(len(A))) if len(A) > 0 else np.nan,
        A_median=float(np.median(A)),
        A_min=float(np.min(A)),
        A_max=float(np.max(A)),
        B_mean=bm,
        B_sd_partition=bsd,
        lambda_ratio_of_means=implied_lambda(am, bm),
        lambda_mean_of_partitions=float(np.mean(L)),
        n_repeats=int(len(A)),
        A_values=A,
        B_values=B,
        lambda_values=L,
    )


def _delete_one_cluster_estimates(x: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return leave-one-cluster-out means and cluster sizes."""
    x = np.asarray(x, dtype=float)
    labels = np.asarray(labels)
    if len(x) != len(labels):
        raise ValueError("x/labels length mismatch")
    uniq, inv = np.unique(labels, return_inverse=True)
    m = len(uniq)
    if m < 3:
        raise ValueError("need at least 3 graph clusters")
    counts = np.bincount(inv).astype(float)
    sums = np.bincount(inv, weights=x).astype(float)
    n = float(len(x)); total = float(np.sum(x))
    denom = n - counts
    if np.any(denom <= 0):
        raise ValueError("a cluster contains all observations")
    loo = (total - sums) / denom
    return np.asarray(loo, dtype=float), np.asarray(counts, dtype=float)


def _jackknife_covariance(x_loo: np.ndarray, y_loo: np.ndarray) -> tuple[float, float, float]:
    """Delete-one-group jackknife covariance/variances of full-sample estimators."""
    x = np.asarray(x_loo, dtype=float)
    y = np.asarray(y_loo, dtype=float)
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("invalid jackknife replicate arrays")
    m = float(len(x))
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    factor = (m - 1.0) / m
    cov = float(factor * np.sum(xc * yc))
    vx = float(factor * np.sum(xc * xc))
    vy = float(factor * np.sum(yc * yc))
    return cov, vx, vy


def _cluster_sandwich_covariance(
    p: np.ndarray,
    c: np.ndarray,
    labels: np.ndarray,
) -> tuple[float, float, float]:
    """Cluster-sandwich covariance of two sample means.

    This is included as a robustness diagnostic for unequal graph-community sizes.
    """
    p = np.asarray(p, dtype=float)
    c = np.asarray(c, dtype=float)
    labels = np.asarray(labels)
    if len(p) != len(c) or len(p) != len(labels):
        raise ValueError("p/c/labels length mismatch")
    uniq, inv = np.unique(labels, return_inverse=True)
    m = len(uniq); n = len(p)
    if m < 3 or n < 4:
        raise ValueError("insufficient clusters/observations")
    pc = p - float(np.mean(p)); cc = c - float(np.mean(c))
    sp = np.bincount(inv, weights=pc).astype(float)
    sc = np.bincount(inv, weights=cc).astype(float)
    factor = m / (m - 1.0)
    scale = factor / float(n * n)
    return (
        float(scale * np.sum(sp * sc)),
        float(scale * np.sum(sp * sp)),
        float(scale * np.sum(sc * sc)),
    )


def cluster_moment_proxy(
    plugin_unit: np.ndarray,
    correction_unit: np.ndarray,
    cluster_labels: np.ndarray,
) -> ClusterMomentProxy:
    """Estimate covariance-based A proxies and jackknife/sandwich B diagnostics."""
    p = np.asarray(plugin_unit, dtype=float)
    c = np.asarray(correction_unit, dtype=float)
    labels = np.asarray(cluster_labels)
    if len(p) != len(c) or len(p) != len(labels):
        raise ValueError("plugin/correction/cluster length mismatch")
    if np.any(~np.isfinite(p)) or np.any(~np.isfinite(c)):
        raise ValueError("non-finite score inputs")

    p_loo, sizes = _delete_one_cluster_estimates(p, labels)
    c_loo, sizes2 = _delete_one_cluster_estimates(c, labels)
    if not np.allclose(sizes, sizes2):
        raise AssertionError("cluster-size mismatch")
    cov_j, vp_j, vc_j = _jackknife_covariance(p_loo, c_loo)
    cov_s, vp_s, vc_s = _cluster_sandwich_covariance(p, c, labels)

    pbar = float(np.mean(p)); cbar = float(np.mean(c)); c2 = float(cbar * cbar)
    sig2_j = float(max(c2 - max(vc_j, 0.0), 0.0))
    sig2_s = float(max(c2 - max(vc_s, 0.0), 0.0))

    # Raw self-calibration uses C^2 directly for [E C]^2.  EB versions first remove
    # estimated sampling variance with a positive-part correction.
    A_raw_j = float(cov_j - c2)
    A_eb_j = float(cov_j - sig2_j)
    A_raw_s = float(cov_s - c2)
    A_eb_s = float(cov_s - sig2_s)

    # Candidate B estimators.  "plus" reproduces the intentionally conservative
    # C^2 + Var(C) diagnostic suggested after v15.  "eb" estimates signal^2 + noise
    # using a positive-part signal estimate and is usually less inflated.
    B_direct = float(max(c2, 1e-12))
    B_j_plus = float(max(c2 + max(vc_j, 0.0), 1e-12))
    B_j_eb = float(max(sig2_j + max(vc_j, 0.0), 1e-12))
    B_s_plus = float(max(c2 + max(vc_s, 0.0), 1e-12))
    B_s_eb = float(max(sig2_s + max(vc_s, 0.0), 1e-12))

    return ClusterMomentProxy(
        plugin_mean=pbar,
        correction_mean=cbar,
        n_clusters=int(len(np.unique(labels))),
        cov_pc_jack=float(cov_j),
        var_p_jack=float(max(vp_j, 0.0)),
        var_c_jack=float(max(vc_j, 0.0)),
        cov_pc_sandwich=float(cov_s),
        var_p_sandwich=float(max(vp_s, 0.0)),
        var_c_sandwich=float(max(vc_s, 0.0)),
        correction_mean_sq=c2,
        correction_signal_sq_pp_jack=sig2_j,
        correction_signal_sq_pp_sandwich=sig2_s,
        A_cov_raw_jack=A_raw_j,
        A_cov_eb_jack=A_eb_j,
        A_cov_raw_sandwich=A_raw_s,
        A_cov_eb_sandwich=A_eb_s,
        B_direct=B_direct,
        B_jack_plus=B_j_plus,
        B_jack_eb=B_j_eb,
        B_sandwich_plus=B_s_plus,
        B_sandwich_eb=B_s_eb,
        lambda_cov_raw_jack_Beb=implied_lambda(A_raw_j, B_j_eb),
        lambda_cov_eb_jack_Beb=implied_lambda(A_eb_j, B_j_eb),
        lambda_cov_raw_sandwich_Beb=implied_lambda(A_raw_s, B_s_eb),
        lambda_cov_eb_sandwich_Beb=implied_lambda(A_eb_s, B_s_eb),
        loo_plugin=np.asarray(p_loo, dtype=float),
        loo_correction=np.asarray(c_loo, dtype=float),
        cluster_sizes=np.asarray(sizes, dtype=float),
    )
