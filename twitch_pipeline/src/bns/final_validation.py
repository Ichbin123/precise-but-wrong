from __future__ import annotations

"""Utilities for the v17 manuscript-grade final validation.

v17 freezes the scientific choices established in v12-v16 and asks whether the central
finite-sample findings reproduce across all six Twitch domains.  The four estimators are:

  * plugin: lambda = 0,
  * one_step: lambda = 1,
  * oracle_shrinkage: retrospective domain x rho risk-minimizing scalar lambda,
  * cov_eb_adaptive: truth-free covariance/EB rule from v16.

Only oracle_shrinkage uses repeated-sampling truth and is explicitly a diagnostic upper
benchmark.  The adaptive rule uses no causal truth.
"""

import numpy as np

from .gradient_variance import cluster_moment_proxy


FINAL_ESTIMATORS = (
    "plugin",
    "one_step",
    "oracle_shrinkage",
    "cov_eb_adaptive",
)


def continuous_oracle_lambda(plugin_error: np.ndarray, correction: np.ndarray) -> float:
    """Risk-minimizing scalar lambda on [0,1] for e(lambda)=e_P+lambda*C."""
    e = np.asarray(plugin_error, dtype=float)
    c = np.asarray(correction, dtype=float)
    if len(e) != len(c) or len(e) == 0:
        raise ValueError("plugin_error/correction length mismatch or empty input")
    if np.any(~np.isfinite(e)) or np.any(~np.isfinite(c)):
        raise ValueError("non-finite oracle-lambda inputs")
    A = float(np.mean(e * c))
    B = float(np.mean(c * c))
    if B <= 1e-15:
        return 0.0
    return float(np.clip(-A / B, 0.0, 1.0))


def cov_eb_adaptive_lambda(
    plugin_unit: np.ndarray,
    correction_unit: np.ndarray,
    cluster_labels: np.ndarray,
) -> tuple[float, dict]:
    """Return the frozen v16 covariance/EB adaptive rule and its diagnostics.

    This is intentionally the exact v16 ``cov_eb_jack_Beb`` rule.  v17 does not tune,
    threshold, or otherwise modify the selector after seeing final-validation results.
    """
    out = cluster_moment_proxy(plugin_unit, correction_unit, cluster_labels)
    lam = float(out.lambda_cov_eb_jack_Beb)
    diag = {
        "adaptive_A_hat": float(out.A_cov_eb_jack),
        "adaptive_B_hat": float(out.B_jack_eb),
        "adaptive_cov_pc_jack": float(out.cov_pc_jack),
        "adaptive_var_c_jack": float(out.var_c_jack),
        "adaptive_correction_signal_sq": float(out.correction_signal_sq_pp_jack),
        "adaptive_cluster_count": int(out.n_clusters),
    }
    return lam, diag


def error_metrics(error: np.ndarray) -> dict:
    e = np.asarray(error, dtype=float)
    if len(e) == 0 or np.any(~np.isfinite(e)):
        raise ValueError("invalid error vector")
    mse = float(np.mean(e * e))
    return {
        "n": int(len(e)),
        "rmse": float(np.sqrt(mse)),
        "mse": mse,
        "bias": float(np.mean(e)),
        "mae": float(np.mean(np.abs(e))),
        "error_sd": float(np.std(e, ddof=1)) if len(e) > 1 else 0.0,
    }


def paired_bootstrap_compare(
    error_method: np.ndarray,
    error_reference: np.ndarray,
    *,
    reps: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired seed bootstrap for MSE/RMSE/MAE differences.

    Negative differences favor ``method``.  Resampling is over matched seed indices and
    therefore preserves common-random-number pairing between estimators.
    """
    a = np.asarray(error_method, dtype=float)
    b = np.asarray(error_reference, dtype=float)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("paired bootstrap needs matched vectors of length >=2")
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        raise ValueError("non-finite bootstrap errors")
    reps = int(reps)
    if reps < 10:
        raise ValueError("bootstrap reps must be >=10")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0,1)")

    n = len(a)
    rng = np.random.default_rng(int(seed))
    mse_diff = np.empty(reps, dtype=float)
    rmse_diff = np.empty(reps, dtype=float)
    mae_diff = np.empty(reps, dtype=float)
    for r in range(reps):
        idx = rng.integers(0, n, size=n)
        aa, bb = a[idx], b[idx]
        mse_diff[r] = float(np.mean(aa * aa - bb * bb))
        rmse_diff[r] = float(np.sqrt(np.mean(aa * aa)) - np.sqrt(np.mean(bb * bb)))
        mae_diff[r] = float(np.mean(np.abs(aa) - np.abs(bb)))

    lo = 100.0 * alpha / 2.0
    hi = 100.0 * (1.0 - alpha / 2.0)
    point_mse = float(np.mean(a * a - b * b))
    point_rmse = float(np.sqrt(np.mean(a * a)) - np.sqrt(np.mean(b * b)))
    point_mae = float(np.mean(np.abs(a) - np.abs(b)))
    return {
        "paired_mse_diff": point_mse,
        "paired_mse_diff_ci_low": float(np.percentile(mse_diff, lo)),
        "paired_mse_diff_ci_high": float(np.percentile(mse_diff, hi)),
        "paired_rmse_diff": point_rmse,
        "paired_rmse_diff_ci_low": float(np.percentile(rmse_diff, lo)),
        "paired_rmse_diff_ci_high": float(np.percentile(rmse_diff, hi)),
        "paired_mae_diff": point_mae,
        "paired_mae_diff_ci_low": float(np.percentile(mae_diff, lo)),
        "paired_mae_diff_ci_high": float(np.percentile(mae_diff, hi)),
        "bootstrap_prob_rmse_improvement": float(np.mean(rmse_diff < 0.0)),
        "seed_win_fraction_sqerr": float(np.mean(a * a < b * b)),
        "seed_win_fraction_abserr": float(np.mean(np.abs(a) < np.abs(b))),
    }


def oracle_bootstrap_compare(
    plugin_error: np.ndarray,
    correction: np.ndarray,
    *,
    reps: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Paired bootstrap for the retrospective oracle with lambda re-fit in each resample.

    This avoids pretending that the truth-based domain/rho oracle lambda is externally
    fixed.  The procedure remains a diagnostic upper benchmark, not a feasible method.
    """
    e = np.asarray(plugin_error, dtype=float)
    c = np.asarray(correction, dtype=float)
    if len(e) != len(c) or len(e) < 2:
        raise ValueError("oracle bootstrap needs matched vectors of length >=2")
    if np.any(~np.isfinite(e)) or np.any(~np.isfinite(c)):
        raise ValueError("non-finite oracle-bootstrap inputs")
    reps = int(reps)
    if reps < 10:
        raise ValueError("bootstrap reps must be >=10")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0,1)")

    lam = continuous_oracle_lambda(e, c)
    oe = e + lam * c
    n = len(e)
    rng = np.random.default_rng(int(seed))
    mse_diff = np.empty(reps); rmse_diff = np.empty(reps); mae_diff = np.empty(reps); lams = np.empty(reps)
    for r in range(reps):
        idx = rng.integers(0, n, size=n)
        ee, cc = e[idx], c[idx]
        lb = continuous_oracle_lambda(ee, cc)
        oo = ee + lb * cc
        lams[r] = lb
        mse_diff[r] = float(np.mean(oo * oo - ee * ee))
        rmse_diff[r] = float(np.sqrt(np.mean(oo * oo)) - np.sqrt(np.mean(ee * ee)))
        mae_diff[r] = float(np.mean(np.abs(oo) - np.abs(ee)))
    lo = 100.0 * alpha / 2.0; hi = 100.0 * (1.0 - alpha / 2.0)
    return {
        "paired_mse_diff": float(np.mean(oe * oe - e * e)),
        "paired_mse_diff_ci_low": float(np.percentile(mse_diff, lo)),
        "paired_mse_diff_ci_high": float(np.percentile(mse_diff, hi)),
        "paired_rmse_diff": float(np.sqrt(np.mean(oe * oe)) - np.sqrt(np.mean(e * e))),
        "paired_rmse_diff_ci_low": float(np.percentile(rmse_diff, lo)),
        "paired_rmse_diff_ci_high": float(np.percentile(rmse_diff, hi)),
        "paired_mae_diff": float(np.mean(np.abs(oe) - np.abs(e))),
        "paired_mae_diff_ci_low": float(np.percentile(mae_diff, lo)),
        "paired_mae_diff_ci_high": float(np.percentile(mae_diff, hi)),
        "bootstrap_prob_rmse_improvement": float(np.mean(rmse_diff < 0.0)),
        "seed_win_fraction_sqerr": float(np.mean(oe * oe < e * e)),
        "seed_win_fraction_abserr": float(np.mean(np.abs(oe) < np.abs(e))),
        "oracle_lambda_point": float(lam),
        "oracle_lambda_boot_mean": float(np.mean(lams)),
        "oracle_lambda_boot_ci_low": float(np.percentile(lams, lo)),
        "oracle_lambda_boot_ci_high": float(np.percentile(lams, hi)),
        "oracle_lambda_refit_in_bootstrap": 1,
    }


def adaptive_vs_oracle_bootstrap(
    adaptive_error: np.ndarray,
    plugin_error: np.ndarray,
    correction: np.ndarray,
    *,
    reps: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Compare a feasible adaptive error vector with a re-fit retrospective oracle."""
    a = np.asarray(adaptive_error, dtype=float)
    e = np.asarray(plugin_error, dtype=float)
    c = np.asarray(correction, dtype=float)
    if len(a) != len(e) or len(e) != len(c) or len(e) < 2:
        raise ValueError("adaptive/oracle bootstrap length mismatch")
    lam = continuous_oracle_lambda(e, c)
    oe = e + lam * c
    n = len(e); rng = np.random.default_rng(int(seed))
    mse_diff = np.empty(reps); rmse_diff = np.empty(reps); mae_diff = np.empty(reps)
    for r in range(int(reps)):
        idx = rng.integers(0, n, size=n)
        aa, ee, cc = a[idx], e[idx], c[idx]
        lb = continuous_oracle_lambda(ee, cc)
        oo = ee + lb * cc
        mse_diff[r] = float(np.mean(aa * aa - oo * oo))
        rmse_diff[r] = float(np.sqrt(np.mean(aa * aa)) - np.sqrt(np.mean(oo * oo)))
        mae_diff[r] = float(np.mean(np.abs(aa) - np.abs(oo)))
    lo = 100.0 * alpha / 2.0; hi = 100.0 * (1.0 - alpha / 2.0)
    return {
        "paired_mse_diff": float(np.mean(a * a - oe * oe)),
        "paired_mse_diff_ci_low": float(np.percentile(mse_diff, lo)),
        "paired_mse_diff_ci_high": float(np.percentile(mse_diff, hi)),
        "paired_rmse_diff": float(np.sqrt(np.mean(a * a)) - np.sqrt(np.mean(oe * oe))),
        "paired_rmse_diff_ci_low": float(np.percentile(rmse_diff, lo)),
        "paired_rmse_diff_ci_high": float(np.percentile(rmse_diff, hi)),
        "paired_mae_diff": float(np.mean(np.abs(a) - np.abs(oe))),
        "paired_mae_diff_ci_low": float(np.percentile(mae_diff, lo)),
        "paired_mae_diff_ci_high": float(np.percentile(mae_diff, hi)),
        "bootstrap_prob_rmse_improvement": float(np.mean(rmse_diff < 0.0)),
        "seed_win_fraction_sqerr": float(np.mean(a * a < oe * oe)),
        "seed_win_fraction_abserr": float(np.mean(np.abs(a) < np.abs(oe))),
        "oracle_lambda_refit_in_bootstrap": 1,
    }
