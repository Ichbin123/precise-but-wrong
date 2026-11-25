"""
Mask-aware baseline estimators for comparison with DR-DGNN.

All baselines use panel.mask so discharged / invalid patient-time cells do not
enter either point estimates or bootstrap standard errors. This is necessary for
semi-synthetic and real EHR panels where the natural admission mask can cover
only a minority of the rectangular (T, N) tensor.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

from ..data.synthetic import SyntheticPanel


def _valid_flatten(
    X: np.ndarray,
    A: np.ndarray,
    Y: np.ndarray,
    mask: Optional[np.ndarray] = None,
    extra: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Flatten panel arrays and retain only mask-valid rows."""
    T, N, d = X.shape
    if mask is None:
        mask = np.ones((T, N), dtype=bool)
    keep = mask.reshape(T * N).astype(bool)
    keep &= np.isfinite(Y.reshape(T * N))
    Xflat = np.nan_to_num(X.reshape(T * N, d)[keep], nan=0.0)
    Aflat = A.reshape(T * N)[keep].astype(int)
    Yflat = Y.reshape(T * N)[keep].astype(int)
    Eflat = None if extra is None else extra.reshape(T * N)[keep]
    return Xflat, Aflat, Yflat, Eflat, keep


def _can_fit_binary(y: np.ndarray) -> bool:
    return len(y) >= 8 and len(np.unique(y)) == 2


def _cluster_bootstrap_se(point_fn, n_patients: int, n_bootstrap: int = 200, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    boot = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_patients, size=n_patients)
        try:
            boot[b] = point_fn(idx)
        except Exception:
            boot[b] = np.nan
    return float(np.nanstd(boot, ddof=1)) if np.isfinite(boot).any() else float("nan")


def _fit_predict_proba(model: LogisticRegression, X: np.ndarray) -> np.ndarray:
    p = model.predict_proba(X)
    if p.shape[1] == 1:
        return np.full(X.shape[0], float(model.classes_[0]))
    cls = list(model.classes_)
    return p[:, cls.index(1)] if 1 in cls else np.zeros(X.shape[0])


def _naive_dr_scores(
    X: np.ndarray,
    A: np.ndarray,
    Y: np.ndarray,
    mask: Optional[np.ndarray],
    n_folds: int = 5,
    trim_eps: float = 0.05,
    rs: int = 0,
) -> np.ndarray:
    Xf, Af, Yf, _, _ = _valid_flatten(X, A, Y, mask)
    n = len(Yf)
    if n < 8 or not _can_fit_binary(Yf) or not _can_fit_binary(Af):
        return np.array([np.nan])
    n_splits = max(2, min(int(n_folds), n))
    psi1 = np.full(n, np.nan)
    psi0 = np.full(n, np.nan)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=rs)
    for tr, te in kf.split(Xf):
        if not _can_fit_binary(Yf[tr]) or not _can_fit_binary(Af[tr]):
            continue
        feat_tr = np.concatenate([Xf[tr], Af[tr, None]], axis=1)
        mu_model = LogisticRegression(max_iter=500).fit(feat_tr, Yf[tr])
        p_model = LogisticRegression(max_iter=500).fit(Xf[tr], Af[tr])
        feat_te1 = np.concatenate([Xf[te], np.ones((len(te), 1))], axis=1)
        feat_te0 = np.concatenate([Xf[te], np.zeros((len(te), 1))], axis=1)
        mu1 = _fit_predict_proba(mu_model, feat_te1)
        mu0 = _fit_predict_proba(mu_model, feat_te0)
        pa1 = np.clip(_fit_predict_proba(p_model, Xf[te]), trim_eps, 1.0 - trim_eps)
        psi1[te] = mu1 + (Af[te] == 1).astype(float) / pa1 * (Yf[te] - mu1)
        psi0[te] = mu0 + (Af[te] == 0).astype(float) / (1.0 - pa1) * (Yf[te] - mu0)
    return psi1 - psi0


def _naive_dr_point(X: np.ndarray, A: np.ndarray, Y: np.ndarray,
                    mask: Optional[np.ndarray] = None, n_folds: int = 5,
                    trim_eps: float = 0.05, rs: int = 0) -> float:
    diff = _naive_dr_scores(X, A, Y, mask, n_folds=n_folds, trim_eps=trim_eps, rs=rs)
    diff = diff[np.isfinite(diff)]
    return float(diff.mean()) if len(diff) else float("nan")


def naive_dr(panel: SyntheticPanel, n_folds: int = 5, trim_eps: float = 0.05,
             n_bootstrap: int = 200) -> Dict[str, float]:
    X = panel.X.numpy()
    A = panel.A.numpy().astype(int)
    Y = panel.Y.numpy()
    M = panel.mask.numpy().astype(bool)
    T, N, _ = X.shape

    diff = _naive_dr_scores(X, A, Y, M, n_folds=n_folds, trim_eps=trim_eps)
    diff_valid = diff[np.isfinite(diff)]
    point = float(diff_valid.mean()) if len(diff_valid) else float("nan")
    se_naive = float(diff_valid.std(ddof=1) / math.sqrt(len(diff_valid))) if len(diff_valid) > 1 else float("nan")

    def _eval(idx):
        return _naive_dr_point(X[:, idx, :], A[:, idx], Y[:, idx], M[:, idx],
                               n_folds=n_folds, trim_eps=trim_eps)

    se_cluster = _cluster_bootstrap_se(_eval, N, n_bootstrap=n_bootstrap, seed=0)
    return {
        "DATE": point,
        "se": se_cluster if math.isfinite(se_cluster) else se_naive,
        "se_naive": se_naive,
        "se_cluster": se_cluster,
        "n_eff": int(M.sum()),
        "n_bootstrap": int(n_bootstrap),
    }


def _exposure_mean_np(A_t: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    n = len(A_t)
    if edge_index.shape[1] == 0:
        return np.zeros(n, dtype=np.float64)
    src, dst = edge_index[0], edge_index[1]
    valid = (src < n) & (dst < n)
    src, dst = src[valid], dst[valid]
    out_sum = np.zeros(n, dtype=np.float64)
    deg = np.zeros(n, dtype=np.float64)
    np.add.at(out_sum, dst, A_t[src])
    np.add.at(deg, dst, 1.0)
    return out_sum / np.maximum(deg, 1.0)


def _static_dr_scores(
    X: np.ndarray,
    A: np.ndarray,
    Y: np.ndarray,
    G_static: np.ndarray,
    mask: Optional[np.ndarray],
    n_folds: int = 5,
    trim_eps: float = 0.05,
    rs: int = 0,
) -> np.ndarray:
    Xf, Af, Yf, Gf, _ = _valid_flatten(X, A, Y, mask, extra=G_static)
    n = len(Yf)
    if n < 8 or not _can_fit_binary(Yf) or not _can_fit_binary(Af):
        return np.array([np.nan])
    n_splits = max(2, min(int(n_folds), n))
    psi1 = np.full(n, np.nan)
    psi0 = np.full(n, np.nan)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=rs)
    XG = np.concatenate([Xf, Gf[:, None]], axis=1)
    for tr, te in kf.split(Xf):
        if not _can_fit_binary(Yf[tr]) or not _can_fit_binary(Af[tr]):
            continue
        feat_tr = np.concatenate([Xf[tr], Af[tr, None], Gf[tr, None]], axis=1)
        mu_model = LogisticRegression(max_iter=500).fit(feat_tr, Yf[tr])
        p_model = LogisticRegression(max_iter=500).fit(XG[tr], Af[tr])
        feat_te1 = np.concatenate([Xf[te], np.ones((len(te), 1)), Gf[te, None]], axis=1)
        feat_te0 = np.concatenate([Xf[te], np.zeros((len(te), 1)), Gf[te, None]], axis=1)
        mu1 = _fit_predict_proba(mu_model, feat_te1)
        mu0 = _fit_predict_proba(mu_model, feat_te0)
        pa1 = np.clip(_fit_predict_proba(p_model, XG[te]), trim_eps, 1.0 - trim_eps)
        psi1[te] = mu1 + (Af[te] == 1).astype(float) / pa1 * (Yf[te] - mu1)
        psi0[te] = mu0 + (Af[te] == 0).astype(float) / (1.0 - pa1) * (Yf[te] - mu0)
    return psi1 - psi0


def _static_dr_point(X: np.ndarray, A: np.ndarray, Y: np.ndarray,
                     G_static: np.ndarray, mask: Optional[np.ndarray] = None,
                     n_folds: int = 5, trim_eps: float = 0.05, rs: int = 0) -> float:
    diff = _static_dr_scores(X, A, Y, G_static, mask, n_folds=n_folds, trim_eps=trim_eps, rs=rs)
    diff = diff[np.isfinite(diff)]
    return float(diff.mean()) if len(diff) else float("nan")


def static_graph_dr(panel: SyntheticPanel, n_folds: int = 5, trim_eps: float = 0.05,
                    n_bootstrap: int = 200) -> Dict[str, float]:
    X = panel.X.numpy()
    A = panel.A.numpy().astype(int)
    Y = panel.Y.numpy()
    M = panel.mask.numpy().astype(bool)
    T, N, _ = X.shape
    edge_index_0 = panel.edge_idx[0].numpy()
    G_static = np.stack([_exposure_mean_np(A[t], edge_index_0) for t in range(T)], axis=0)

    diff = _static_dr_scores(X, A, Y, G_static, M, n_folds=n_folds, trim_eps=trim_eps)
    diff_valid = diff[np.isfinite(diff)]
    point = float(diff_valid.mean()) if len(diff_valid) else float("nan")
    se_naive = float(diff_valid.std(ddof=1) / math.sqrt(len(diff_valid))) if len(diff_valid) > 1 else float("nan")

    def _eval(idx):
        return _static_dr_point(X[:, idx, :], A[:, idx], Y[:, idx], G_static[:, idx], M[:, idx],
                                n_folds=n_folds, trim_eps=trim_eps)

    se_cluster = _cluster_bootstrap_se(_eval, N, n_bootstrap=n_bootstrap, seed=0)
    return {
        "DATE": point,
        "se": se_cluster if math.isfinite(se_cluster) else se_naive,
        "se_naive": se_naive,
        "se_cluster": se_cluster,
        "n_eff": int(M.sum()),
        "n_bootstrap": int(n_bootstrap),
    }


def _lr_marginal_effect(Xflat: np.ndarray, Aflat: np.ndarray, Yflat: np.ndarray) -> float:
    if len(Yflat) < 8 or not _can_fit_binary(Yflat) or not _can_fit_binary(Aflat):
        return float("nan")
    feat = np.concatenate([Xflat, Aflat[:, None]], axis=1)
    mod = LogisticRegression(max_iter=500).fit(feat, Yflat)
    feat1 = np.concatenate([Xflat, np.ones((len(Xflat), 1))], axis=1)
    feat0 = np.concatenate([Xflat, np.zeros((len(Xflat), 1))], axis=1)
    return float((_fit_predict_proba(mod, feat1) - _fit_predict_proba(mod, feat0)).mean())


def logistic_baseline(panel: SyntheticPanel, n_bootstrap: int = 200,
                      random_state: int = 0) -> Dict[str, float]:
    X = panel.X.numpy()
    A = panel.A.numpy().astype(int)
    Y = panel.Y.numpy()
    M = panel.mask.numpy().astype(bool)
    T, N, d = X.shape
    Xf, Af, Yf, _, _ = _valid_flatten(X, A, Y, M)
    point = _lr_marginal_effect(Xf, Af, Yf)

    rng = np.random.default_rng(random_state)
    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, N, size=N)
        Xb, Ab, Yb, _, _ = _valid_flatten(X[:, idx, :], A[:, idx], Y[:, idx], M[:, idx])
        try:
            boot_vals[b] = _lr_marginal_effect(Xb, Ab, Yb)
        except Exception:
            boot_vals[b] = np.nan
    se_cluster = float(np.nanstd(boot_vals, ddof=1)) if np.isfinite(boot_vals).any() else float("nan")
    return {
        "DATE": point,
        "se": se_cluster,
        "se_naive": float("nan"),
        "se_cluster": se_cluster,
        "n_eff": int(M.sum()),
        "n_bootstrap": int(n_bootstrap),
    }


def netest_stub(panel: SyntheticPanel) -> Dict[str, float]:
    raise NotImplementedError("NetEst wrapper is not included in this release.")


def deepace_stub(panel: SyntheticPanel) -> Dict[str, float]:
    raise NotImplementedError("DeepACE wrapper is not included in this release.")


BASELINE_FUNCS = {
    "naive_dr": naive_dr,
    "static_graph_dr": static_graph_dr,
    "logistic_regression": logistic_baseline,
    "netest": netest_stub,
    "deepace": deepace_stub,
}


def run_baselines(panel: SyntheticPanel, names: List[str], **kwargs) -> Dict[str, Dict[str, float]]:
    out = {}
    for name in names:
        if name not in BASELINE_FUNCS:
            print(f"[baselines] skipping unknown baseline: {name}")
            continue
        try:
            print(f"[baselines] running {name}...")
            out[name] = BASELINE_FUNCS[name](panel, **kwargs)
        except TypeError:
            out[name] = BASELINE_FUNCS[name](panel)
        except NotImplementedError as e:
            print(f"[baselines] {name}: not implemented ({e})")
            out[name] = {"DATE": float("nan"), "se": float("nan"), "n_eff": 0}
    return out
