from __future__ import annotations

"""Utilities for the v13 misspecification phase diagram.

v13 keeps the graph, treatment assignment, exposure, and outcome-noise realization fixed
within a (domain, seed) block and changes only the strength rho of nonlinear outcome
heterogeneity omitted by the global Ridge outcome learner.  This common-random-number
construction isolates the finite-sample geometry of the residual correction.
"""

from copy import deepcopy
import numpy as np

from .dgp import potential_mu


def outcome_omitted_component(data: dict) -> np.ndarray:
    """Return mu(rho=1)-mu(rho=0) for each unit.

    This is exactly the nonlinear effect-modification component controlled by rho.
    """
    X = np.asarray(data["X"], dtype=float)
    Z = np.asarray(data["Z"], dtype=float)
    A = np.asarray(data["A"], dtype=int)
    G = np.asarray(data["Gexp"], dtype=float)
    common = dict(
        assignment_shift=float(data.get("assignment_shift", 0.0)),
        transport_violation=float(data.get("transport_violation", 0.0)),
    )
    mu0 = potential_mu(X, Z, A, G, misspecification_strength=0.0, **common)
    mu1 = potential_mu(X, Z, A, G, misspecification_strength=1.0, **common)
    return np.asarray(mu1 - mu0, dtype=float)


def with_misspecification_strength(anchor: dict, rho: float) -> dict:
    """Clone an anchor DGP realization and change only the outcome mean via rho.

    The residual epsilon = Y-mu from the anchor is preserved exactly.  Therefore all rho
    values within a (domain, seed) block share Z, A, G, the graph-derived covariates, and
    outcome noise.  This is stronger common-random-number control than rerunning the DGP.
    """
    rho = float(rho)
    d = deepcopy(anchor)
    eps = np.asarray(anchor["Y"], dtype=float) - np.asarray(anchor["mu"], dtype=float)
    mu = potential_mu(
        np.asarray(anchor["X"], dtype=float),
        np.asarray(anchor["Z"], dtype=float),
        np.asarray(anchor["A"], dtype=int),
        np.asarray(anchor["Gexp"], dtype=float),
        assignment_shift=float(anchor.get("assignment_shift", 0.0)),
        transport_violation=float(anchor.get("transport_violation", 0.0)),
        misspecification_strength=rho,
    )
    y = np.asarray(mu, dtype=float) + eps
    d["mu"] = np.asarray(mu, dtype=float)
    d["Y"] = y
    d["V"] = np.column_stack([d["B"], d["A"], d["Gexp"], y])
    d["misspecification_strength"] = rho
    return d


def misspecification_diagnostics(data: dict) -> dict:
    comp = outcome_omitted_component(data)
    rho = float(data.get("misspecification_strength", 1.0))
    scaled = rho * comp
    return {
        "rho": rho,
        "omitted_component_rmse_rho1": float(np.sqrt(np.mean(comp ** 2))),
        "scaled_omitted_component_rmse": float(np.sqrt(np.mean(scaled ** 2))),
        "scaled_omitted_component_mean_abs": float(np.mean(np.abs(scaled))),
    }
