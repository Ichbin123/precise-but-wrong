from __future__ import annotations

import numpy as np
from scipy.stats import norm


def iid_se(influence: np.ndarray) -> float:
    z = np.asarray(influence, dtype=float)
    n = len(z)
    return float(np.std(z, ddof=1) / np.sqrt(n)) if n > 1 else np.nan


def cluster_se(influence: np.ndarray, cluster_labels: np.ndarray) -> tuple[float, int]:
    z = np.asarray(influence, dtype=float)
    labels = np.asarray(cluster_labels)
    n = len(z)
    clusters = np.unique(labels)
    if len(clusters) <= 1:
        return iid_se(z), int(len(clusters))
    sums = np.array([np.sum(z[labels == c]) for c in clusters], dtype=float)
    G = len(clusters)
    var = (G / (G - 1.0)) * np.sum(sums ** 2) / (n ** 2)
    return float(np.sqrt(max(var, 0.0))), int(G)


def graph_hac_variance(
    influence: np.ndarray,
    pairs_by_distance: dict[int, tuple[np.ndarray, np.ndarray]],
    bandwidth: int,
    *,
    kernel: str = "bartlett",
) -> tuple[float, float]:
    """Network-HAC quadratic form from exact graph-distance shells.

    Returns `(variance_clipped, variance_raw)`.  The Bartlett graph-distance kernel is a
    diagnostic/sensitivity estimator here; PSD and asymptotic validity are not claimed for
    arbitrary graphs.  Negative raw values are retained in diagnostics and clipped only for
    forming a real-valued SE.
    """
    z = np.asarray(influence, dtype=float)
    n = len(z)
    raw_num = float(np.sum(z ** 2))
    for d in range(1, int(bandwidth) + 1):
        ii, jj = pairs_by_distance.get(d, (np.empty(0, dtype=int), np.empty(0, dtype=int)))
        if kernel == "bartlett":
            w = 1.0 - d / (bandwidth + 1.0)
        elif kernel == "uniform":
            w = 1.0
        else:
            raise ValueError("kernel must be 'bartlett' or 'uniform'")
        if len(ii):
            raw_num += 2.0 * w * float(np.sum(z[ii] * z[jj]))
    raw = raw_num / (n ** 2)
    # HC-style finite-n multiplier; negligible at n~4000, useful in smoke tests.
    if n > 1:
        raw *= n / (n - 1.0)
    clipped = max(raw, 0.0)
    return float(clipped), float(raw)


def graph_hac_se(
    influence: np.ndarray,
    pairs_by_distance: dict[int, tuple[np.ndarray, np.ndarray]],
    bandwidth: int,
    *,
    kernel: str = "bartlett",
) -> tuple[float, float]:
    var, raw = graph_hac_variance(influence, pairs_by_distance, bandwidth, kernel=kernel)
    return float(np.sqrt(var)), float(raw)


def ci_from_se(theta: float, se: float, alpha: float = 0.05) -> tuple[float, float]:
    z = float(norm.ppf(1 - alpha / 2))
    return float(theta - z * se), float(theta + z * se)
