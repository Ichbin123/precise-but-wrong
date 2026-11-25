from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from .graph import graph_baseline_features, graph_exposure


def _sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def potential_mu(
    Xs, Z, A, Gexp,
    assignment_shift=0.0,
    transport_violation=0.0,
    misspecification_strength: float = 1.0,
):
    A = np.asarray(A, dtype=float)
    g = np.asarray(Gexp, dtype=float)
    x0 = Xs[:, 0]
    x1 = Xs[:, 1]
    x3 = Xs[:, 3]
    # v13 misspecification axis.  The global Ridge outcome learner contains the
    # constant A x G interaction but not tanh(X0) x A x G or tanh(Z) x A x G.
    # rho=1 exactly reproduces the historical v4-v12 DGP; rho=0 removes only
    # these omitted nonlinear effect-modification terms.
    rho = float(misspecification_strength)
    hetero = 0.65 + rho * (0.15 * np.tanh(x0) + 0.10 * np.tanh(Z))
    mu = (
        0.35 * A
        + 1.10 * np.sin(np.pi * g)
        + hetero * A * (g - 0.5)
        + 0.20 * x1 * (g - 0.5)
        + 0.45 * Z
        + 0.25 * x3
        + transport_violation * (g - 0.4) ** 2
    )
    return mu


def semisynthetic_dgp(
    G,
    ids,
    X,
    *,
    assignment_shift: float = 0.0,
    transport_violation: float = 0.0,
    misspecification_strength: float = 1.0,
    seed: int = 0,
    x_mean: np.ndarray | None = None,
    x_scale: np.ndarray | None = None,
):
    """Semi-synthetic network-interference DGP used in v4/v5.

    Z is an expensive confounder affecting both treatment and outcome.  The outcome
    mechanism is invariant across domains by default; cross-domain shift comes from real
    graph/covariate distributions and treatment assignment.
    """
    rng = np.random.default_rng(seed)
    if x_mean is None or x_scale is None:
        Xs = StandardScaler().fit_transform(X)
    else:
        x_mean = np.asarray(x_mean, dtype=float)
        x_scale = np.asarray(x_scale, dtype=float)
        Xs = (np.asarray(X, dtype=float) - x_mean) / np.where(x_scale > 1e-8, x_scale, 1.0)

    gf = graph_baseline_features(G, ids, Xs, n_neighbor_features=4)
    degz = gf["degree_z"]
    nx0 = gf["neighbor_x"][:, 0]
    Z = 0.60 * Xs[:, 0] - 0.35 * Xs[:, 1] + 0.20 * nx0 + rng.normal(scale=0.80, size=len(ids))
    logits = -0.20 + 0.35 * Xs[:, 0] - 0.25 * Xs[:, 2] + 0.25 * degz + 0.45 * Z + 0.15 * assignment_shift
    p = _sigmoid(logits)
    A = rng.binomial(1, p)
    Gexp, isolate = graph_exposure(G, ids, A)
    mu = potential_mu(
        Xs, Z, A, Gexp,
        assignment_shift=assignment_shift,
        transport_violation=transport_violation,
        misspecification_strength=misspecification_strength,
    )
    Y = mu + rng.normal(scale=0.70, size=len(ids))

    B = np.column_stack([Xs[:, :12], degz, isolate, gf["neighbor_x"]])
    V = np.column_stack([B, A, Gexp, Y])
    return {
        "X": Xs,
        "B": B,
        "V": V,
        "Z": Z,
        "A": A.astype(int),
        "Gexp": Gexp,
        "Y": Y,
        "propensity_true": p,
        "mu": mu,
        "degree": gf["degree"],
        "degree_z": degz,
        "isolate": isolate,
        "neighbor_x": gf["neighbor_x"],
        "assignment_shift": float(assignment_shift),
        "transport_violation": float(transport_violation),
        "misspecification_strength": float(misspecification_strength),
    }


def unit_truth_contrast(data: dict, a: int, g_low: float, g_high: float) -> np.ndarray:
    n = len(data["Y"])
    aa = np.full(n, int(a), dtype=int)
    glo = np.full(n, float(g_low))
    ghi = np.full(n, float(g_high))
    mu_lo = potential_mu(
        data["X"], data["Z"], aa, glo,
        assignment_shift=data.get("assignment_shift", 0.0),
        transport_violation=data.get("transport_violation", 0.0),
        misspecification_strength=data.get("misspecification_strength", 1.0),
    )
    mu_hi = potential_mu(
        data["X"], data["Z"], aa, ghi,
        assignment_shift=data.get("assignment_shift", 0.0),
        transport_violation=data.get("transport_violation", 0.0),
        misspecification_strength=data.get("misspecification_strength", 1.0),
    )
    return mu_hi - mu_lo


def truth_contrast(data: dict, a: int, g_low: float, g_high: float) -> float:
    return float(np.mean(unit_truth_contrast(data, a, g_low, g_high)))
