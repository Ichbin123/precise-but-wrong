"""Population and sample tools for finite-bandwidth resolution/aliasing.

The functions in this module implement the objects used in the paper:
1. population local-polynomial projection under a Gaussian design;
2. the exact leading-degree retention coefficient;
3. Gaussian Hermite projection limits as bandwidth diverges;
4. finite-sample equivalent weights and the local-constant large-h expansion.
"""
from __future__ import annotations

from math import comb, factorial
from typing import Callable

import numpy as np
from numpy.polynomial.hermite_e import hermeval
from numpy.polynomial.hermite import hermgauss


def theta_from_rho(rho: float | np.ndarray) -> np.ndarray:
    rho_arr = np.asarray(rho, dtype=float)
    return rho_arr**2 / (1.0 + rho_arr**2)


def leading_gain(p: int, q: int, rho: float | np.ndarray) -> np.ndarray:
    """Coefficient retained on the degree-q term by an order-p Gaussian smoother."""
    if p < 0 or q < 0:
        raise ValueError("p and q must be nonnegative")
    rho_arr = np.asarray(rho, dtype=float)
    if p >= q:
        return np.ones_like(rho_arr)
    theta = theta_from_rho(rho_arr)
    lam = 1.0 - theta
    out = np.zeros_like(rho_arr)
    for k in range(p + 1):
        out += comb(q, k) * theta**k * lam ** (q - k)
    return out


def gaussian_projection_monomial_coefficients(q: int, p: int, sigma: float = 1.0) -> np.ndarray:
    """Power-basis coefficients of L2[N(0,sigma^2)] projection of x^q onto degree p.

    Coefficients are returned in ascending order.  The calculation uses the identity
    z^q = sum_j q!/(2^j j! (q-2j)!) He_{q-2j}(z).
    """
    if q < 0 or p < 0 or sigma <= 0:
        raise ValueError("q,p must be nonnegative and sigma positive")
    # Build projection in probabilists' Hermite basis, then convert by evaluating
    # each He_k power coefficient using numpy.polynomial.hermite_e.herme2poly.
    from numpy.polynomial.hermite_e import herme2poly

    out = np.zeros(p + 1, dtype=float)
    for j in range(q // 2 + 1):
        k = q - 2 * j
        if k > p:
            continue
        hermite_coef = factorial(q) / (2**j * factorial(j) * factorial(k))
        # x^q = sigma^q z^q, He_k(z)=He_k(x/sigma).
        h = np.zeros(k + 1)
        h[k] = 1.0
        poly_z = herme2poly(h)
        # Substitute z=x/sigma.
        poly_x = np.array([coef / sigma**r for r, coef in enumerate(poly_z)])
        term = sigma**q * hermite_coef * poly_x
        if len(term) > len(out):
            term = term[: len(out)]
        out[: len(term)] += term
    return out


def evaluate_power_polynomial(coefficients: np.ndarray, x: float | np.ndarray) -> np.ndarray:
    return np.polynomial.polynomial.polyval(x, coefficients)


def _normal_expectations(func: Callable[[np.ndarray], np.ndarray], mean: float, sd: float,
                         nodes: int = 120) -> tuple[np.ndarray, np.ndarray]:
    """Return Gauss-Hermite nodes and normalized weights for N(mean,sd^2)."""
    z, w = hermgauss(nodes)  # integrates exp(-z^2)
    g = mean + np.sqrt(2.0) * sd * z
    weights = w / np.sqrt(np.pi)
    return g, weights


def gaussian_population_local_polynomial(
    func: Callable[[np.ndarray], np.ndarray],
    x: float,
    rho: float,
    order: int,
    mu: float = 0.0,
    sigma: float = 1.0,
    nodes: int = 120,
) -> float:
    """Population order-p local-polynomial fit evaluated at x.

    Product of a N(mu,sigma^2) design and Gaussian kernel with h=rho*sigma is
    proportional to N(m_x,s_x^2).  We solve the weighted moment equations in the
    centered basis (g-x)^j.
    """
    if rho <= 0 or sigma <= 0 or order < 0:
        raise ValueError("rho and sigma must be positive; order nonnegative")
    lam = 1.0 / (1.0 + rho**2)
    mean = mu + lam * (x - mu)
    sd = sigma * rho / np.sqrt(1.0 + rho**2)
    g, w = _normal_expectations(func, mean, sd, nodes=nodes)
    u = g - x
    design = np.column_stack([u**j for j in range(order + 1)])
    gram = design.T @ (w[:, None] * design)
    rhs = design.T @ (w * func(g))
    beta = np.linalg.solve(gram, rhs)
    return float(beta[0])


def local_polynomial_equivalent_weights(
    g: np.ndarray,
    x: float,
    h: float,
    order: int,
    ridge: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Gaussian-kernel equivalent weights for the fitted intercept at x."""
    g = np.asarray(g, dtype=float)
    if g.ndim != 1 or len(g) <= order or h <= 0:
        raise ValueError("invalid sample/order/bandwidth")
    u = (g - x) / h
    kernel = np.exp(-0.5 * u**2)
    design = np.column_stack([u**j for j in range(order + 1)])
    gram = design.T @ (kernel[:, None] * design)
    if ridge > 0:
        gram = gram + ridge * np.eye(order + 1)
    cond = float(np.linalg.cond(gram))
    inv = np.linalg.pinv(gram)
    weights = (np.eye(order + 1)[0] @ inv @ design.T) * kernel
    return weights, cond


def lc_contrast_weights(g: np.ndarray, a: float, b: float, h: float) -> np.ndarray:
    wa, _ = local_polynomial_equivalent_weights(g, a, h, order=0)
    wb, _ = local_polynomial_equivalent_weights(g, b, h, order=0)
    return wa - wb


def lc_large_h_leading_weights(g: np.ndarray, a: float, b: float, h: float) -> np.ndarray:
    """Leading fixed-sample expansion D_i=(a-b)(g_i-gbar)/(n h^2)."""
    g = np.asarray(g, dtype=float)
    return (a - b) * (g - g.mean()) / (len(g) * h**2)


def signed_weight_ess(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    denom = float(np.sum(weights**2))
    return float((np.sum(np.abs(weights)) ** 2) / denom) if denom > 0 else 0.0
