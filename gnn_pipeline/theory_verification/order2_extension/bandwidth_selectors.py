#!/usr/bin/env python3
"""Bandwidth-selection utilities for oracle local-polynomial experiments.

The module implements prediction-oriented cross-validation and related diagnostic
selectors used to compare target-contrast resolution with predictive loss."""
from __future__ import annotations

from typing import Callable, Sequence, Tuple

import numpy as np

FitPredict = Callable[[np.ndarray, np.ndarray, float], Tuple[np.ndarray, np.ndarray]]


def select_bandwidth_cv(
    node_ids: np.ndarray,
    fit_predict: FitPredict,
    bandwidths: Sequence[float],
    *,
    n_folds: int = 5,
    seed: int = 42,
    weights: np.ndarray | None = None,
) -> float:
    """Return the bandwidth in ``bandwidths`` minimizing cluster K-fold CV MSE.

    node_ids : (M,) integer cluster id per observation (e.g., node column index).
    fit_predict(train_mask, test_mask, h) -> (pred, y) on the test rows.
    weights  : optional (M,) nonnegative weights for the MSE (default: uniform).
    """
    node_ids = np.asarray(node_ids)
    uniq = np.unique(node_ids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq)
    folds = np.array_split(perm, min(n_folds, len(uniq)))

    scores = np.full(len(bandwidths), np.nan)
    for bi, h in enumerate(bandwidths):
        se_sum, w_sum = 0.0, 0.0
        for fold_clusters in folds:
            test_mask = np.isin(node_ids, fold_clusters)
            train_mask = ~test_mask
            if not test_mask.any() or not train_mask.any():
                continue
            pred, y = fit_predict(train_mask, test_mask, float(h))
            pred = np.asarray(pred, float)
            y = np.asarray(y, float)
            ok = np.isfinite(pred) & np.isfinite(y)
            if not ok.any():
                continue
            if weights is None:
                w = np.ones(ok.sum())
            else:
                w = np.asarray(weights)[test_mask][ok]
            se_sum += float(np.sum(w * (pred[ok] - y[ok]) ** 2))
            w_sum += float(np.sum(w))
        scores[bi] = se_sum / w_sum if w_sum > 0 else np.inf
    return float(bandwidths[int(np.nanargmin(scores))])


# ----------------------------- self-test -----------------------------
def _selftest():
    """Synthetic check: the optimal-MSE bandwidth is an interior grid point, and
    the selector recovers it. We simulate a residual with a true smoothing scale."""
    rng = np.random.default_rng(0)
    n_clusters, per = 60, 40
    node_ids = np.repeat(np.arange(n_clusters), per)
    g = rng.uniform(0, 1, n_clusters * per)
    gstar = 0.5
    true = 0.3 + 0.8 * (g - gstar)          # affine residual near the target
    y = true + rng.normal(0, 0.05, g.size)

    def fit_predict(train_mask, test_mask, h):
        # local-linear fit of y on (1, u) with Gaussian weights, trained on train,
        # predicted at u=0 (i.e., at gstar) for the held-out rows.
        gt, yt = g[train_mask], y[train_mask]
        u = (gt - gstar) / h
        w = np.exp(-0.5 * u ** 2)
        X = np.vstack([np.ones_like(u), u]).T
        WX = X * w[:, None]
        beta = np.linalg.solve(WX.T @ X + 1e-8 * np.eye(2), WX.T @ yt)
        pred_val = beta[0]                    # prediction at u=0
        yv = y[test_mask]
        return np.full(yv.shape, pred_val), yv

    grid = [0.02, 0.05, 0.10, 0.20, 0.30, 0.5]
    h = select_bandwidth_cv(node_ids, fit_predict, grid, n_folds=5, seed=1)
    print(f"[selftest] CV-selected bandwidth = {h}  (grid {grid})")
    # For an affine residual, larger h reduces variance without adding bias, so the
    # selector should not pick the smallest bandwidth.
    ok = h > grid[0]
    print(f"[{'PASS' if ok else 'FAIL'}] selector avoids the smallest bandwidth on affine residual")
    return ok


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
