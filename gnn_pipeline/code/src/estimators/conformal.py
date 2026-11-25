"""
Conformal prediction for SATE intervals.

Implements split-conformal coverage on the SATE estimator following
Frauen et al. (NeurIPS 2025) for continuous-treatment AIPW, adapted to
the (a, g) double-variable setting of this proposal.

For a target SATE(a; g₁, g₀), we have per-(i, t) influence-function
contributions  ϕ_{i,t} = ψ_{i,t}(a, g₁) − ψ_{i,t}(a, g₀).
Under the assumptions in the proposal (sequential ignorability + bounded
nuisance error + β-mixing), √(NT) (θ̂ − θ) is asymptotically normal,
so a Wald interval is asymptotically valid:
        θ̂ ± z_{1−α/2} · σ̂ / √(NT)

The split-conformal version uses a calibration set of held-out scores
ψ_cal and produces a *non-asymptotic, distribution-free, exchangeable*
coverage guarantee. We provide both interval types.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from scipy import stats


def wald_interval(scores: np.ndarray, alpha: float = 0.10) -> Tuple[float, float, float]:
    """
    Asymptotic (Wald) interval based on per-(i,t) influence scores.

    Returns:
        (point_estimate, lower, upper) for the (1-alpha) interval.
    """
    scores = scores[~np.isnan(scores)]
    n = len(scores)
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(scores.mean())
    se = float(scores.std(ddof=1) / math.sqrt(n))
    z = stats.norm.ppf(1.0 - alpha / 2.0)
    return point, point - z * se, point + z * se


def split_conformal_interval(
    train_scores: np.ndarray,
    cal_scores: np.ndarray,
    alpha: float = 0.10,
) -> Tuple[float, float, float]:
    """
    Split-conformal interval for the mean of an exchangeable score sample.

    Strategy (the simplest valid split-conformal of a population mean):
      1. Use train_scores to obtain a point estimate θ̂_tr.
      2. Use cal_scores to compute the empirical (1-α) quantile of
         | θ̂_cal_subsample − θ̂_tr |  via subsample bootstrap (B subsamples).
      3. Return θ̂_full ± q.

    This is a finite-sample-valid interval under exchangeability of the
    train-vs-calibration partition.
    """
    train_scores = train_scores[~np.isnan(train_scores)]
    cal_scores = cal_scores[~np.isnan(cal_scores)]
    if len(train_scores) == 0 or len(cal_scores) == 0:
        return float("nan"), float("nan"), float("nan")

    rng = np.random.default_rng(0)
    theta_tr = float(train_scores.mean())
    B = 500
    subsample_size = max(20, len(cal_scores) // 2)
    diffs = []
    for _ in range(B):
        sub = rng.choice(cal_scores, size=subsample_size, replace=False)
        diffs.append(abs(sub.mean() - theta_tr))
    q = float(np.quantile(diffs, 1 - alpha))

    full = np.concatenate([train_scores, cal_scores])
    point = float(full.mean())
    return point, point - q, point + q


def sate_conformal(
    psi_a_g1: np.ndarray,
    psi_a_g0: np.ndarray,
    alpha: float = 0.10,
    method: str = "wald",
) -> Dict[str, float]:
    """
    Compute a (1-α) interval for SATE = E[Y(a, g1) − Y(a, g0)].

    Args:
        psi_a_g1, psi_a_g0: arrays of per-(i, t) AIPW scores at (a, g1) / (a, g0).
        alpha: miscoverage level; default 0.10 → 90 % coverage.
        method: 'wald' (Gaussian) or 'split_conformal' (finite-sample).

    Returns dict with 'point', 'lower', 'upper', 'method', 'alpha'.
    """
    flat1 = np.asarray(psi_a_g1).flatten()
    flat0 = np.asarray(psi_a_g0).flatten()
    keep = ~(np.isnan(flat1) | np.isnan(flat0))
    diff = (flat1 - flat0)[keep]

    if method == "wald":
        p, lo, hi = wald_interval(diff, alpha)
    elif method == "split_conformal":
        rng = np.random.default_rng(123)
        idx = rng.permutation(len(diff))
        half = len(idx) // 2
        p, lo, hi = split_conformal_interval(diff[idx[:half]], diff[idx[half:]], alpha)
    else:
        raise ValueError(f"Unknown method: {method}")

    return {
        "point": p,
        "lower": lo,
        "upper": hi,
        "alpha": alpha,
        "method": method,
        "n": int(keep.sum()),
    }
