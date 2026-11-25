from __future__ import annotations

import numpy as np
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def full_baseline(B: np.ndarray, Z: np.ndarray) -> np.ndarray:
    return np.column_stack([B, Z])


def exposure_features(C: np.ndarray, A: np.ndarray) -> np.ndarray:
    return np.column_stack([C, A])


def outcome_features(C: np.ndarray, A: np.ndarray, G: np.ndarray) -> np.ndarray:
    A = np.asarray(A, dtype=float)
    G = np.asarray(G, dtype=float)
    k = min(4, C.shape[1])
    return np.column_stack([
        C,
        A,
        G,
        G ** 2,
        G ** 3,
        np.sin(np.pi * G),
        A * G,
        A * (G ** 2),
        C[:, :k] * G[:, None],
    ])


def fit_propensity(C, A, sample_weight=None):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=2.0, solver="lbfgs"))
    model.fit(C, A, logisticregression__sample_weight=sample_weight)
    return model


def predict_propensity(model, C, a: int, clip: float = 0.03):
    p1 = model.predict_proba(C)[:, 1]
    pa = p1 if int(a) == 1 else 1.0 - p1
    return np.clip(pa, clip, 1.0 - clip)


def fit_exposure(C, A, G, sample_weight=None):
    M = exposure_features(C, A)
    model = make_pipeline(StandardScaler(), Ridge(alpha=2.0))
    model.fit(M, G, ridge__sample_weight=sample_weight)
    pred = model.predict(M)
    if sample_weight is None:
        var = np.mean((G - pred) ** 2)
    else:
        w = np.asarray(sample_weight, dtype=float)
        var = np.sum(w * (G - pred) ** 2) / max(np.sum(w), 1e-12)
    sigma = float(np.sqrt(max(var, 0.015 ** 2)))
    return model, sigma


def exposure_density(model, sigma: float, C, A, G, floor: float = 0.015):
    mean = model.predict(exposure_features(C, A))
    dens = norm.pdf((G - mean) / sigma) / sigma
    return np.maximum(dens, floor)


def fit_outcome(C, A, G, Y, sample_weight=None):
    M = outcome_features(C, A, G)
    model = make_pipeline(StandardScaler(), Ridge(alpha=4.0))
    model.fit(M, Y, ridge__sample_weight=sample_weight)
    return model


def predict_outcome(model, C, A, G):
    return model.predict(outcome_features(C, A, G))


def fit_phase1_regression(V, target, sample_weight=None, alpha: float = 8.0):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    model.fit(V, target, ridge__sample_weight=sample_weight)
    return model
