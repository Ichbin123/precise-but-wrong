#!/usr/bin/env python3
"""Executable checks for the resolution--aliasing theorem."""
from __future__ import annotations

import sys
import numpy as np

from resolution_aliasing import (
    evaluate_power_polynomial,
    gaussian_population_local_polynomial,
    gaussian_projection_monomial_coefficients,
    lc_contrast_weights,
    lc_large_h_leading_weights,
    leading_gain,
    local_polynomial_equivalent_weights,
)

CHECKS: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" | {detail}" if detail else ""))


def population_polynomial_coefficients(q: int, p: int, rho: float) -> np.ndarray:
    xs = np.linspace(-2.0, 2.0, q + 3)
    ys = np.array([
        gaussian_population_local_polynomial(lambda z, q=q: z**q, x, rho, p)
        for x in xs
    ])
    return np.polynomial.polynomial.polyfit(xs, ys, deg=q)


def c1_leading_gain() -> None:
    worst = 0.0
    for q in range(1, 9):
        for p in range(q):
            for rho in (0.15, 0.5, 1.0, 2.0, 5.0):
                coeff = population_polynomial_coefficients(q, p, rho)[q]
                err = abs(coeff - float(leading_gain(p, q, rho)))
                worst = max(worst, err)
    check("Gaussian leading-degree coefficient equals binomial-tail gain (q<=8)",
          worst < 2e-7, f"max abs error={worst:.2e}")


def c2_exact_low_degree_contrasts() -> None:
    a, b = 1.1, -0.3
    worst = 0.0
    for rho in (0.2, 0.8, 1.7, 4.0):
        # q=1,p=0
        est = (gaussian_population_local_polynomial(lambda z: z, a, rho, 0)
               - gaussian_population_local_polynomial(lambda z: z, b, rho, 0))
        worst = max(worst, abs(est / (a - b) - leading_gain(0, 1, rho)))
        # q=2,p=0/1
        truth = a*a - b*b
        for p in (0, 1):
            est = (gaussian_population_local_polynomial(lambda z: z*z, a, rho, p)
                   - gaussian_population_local_polynomial(lambda z: z*z, b, rho, p))
            worst = max(worst, abs(est / truth - leading_gain(p, 2, rho)))
    check("For q<=2 the gain is the complete endpoint-contrast attenuation",
          worst < 2e-8, f"max abs error={worst:.2e}")


def c3_aliasing_limit() -> None:
    rho = 200.0
    grid = np.array([-1.3, -0.2, 0.7, 1.4])
    worst = 0.0
    cases = [(3, 1), (3, 2), (4, 2)]
    for q, p in cases:
        coef = gaussian_projection_monomial_coefficients(q, p)
        for x in grid:
            got = gaussian_population_local_polynomial(lambda z, q=q: z**q, x, rho, p)
            want = evaluate_power_polynomial(coef, x)
            worst = max(worst, abs(got - want))
    check("Large bandwidth converges to the global Gaussian polynomial projection",
          worst < 8e-4, f"max abs error at rho=200: {worst:.2e}")


def c4_cubic_counterexample() -> None:
    a, b = 1.0, 0.0
    truth = a**3 - b**3
    est = (gaussian_population_local_polynomial(lambda z: z**3, a, 200.0, 1)
           - gaussian_population_local_polynomial(lambda z: z**3, b, 200.0, 1))
    check("Unresolved cubic curvature aliases into a nonzero linear contrast",
          abs(est - 3.0) < 5e-4 and abs(est - truth) > 1.5,
          f"truth={truth:.3f}, order-1 large-h limit={est:.3f}")


def c5_lc_large_h_expansion() -> None:
    rng = np.random.default_rng(12)
    g = rng.normal(size=300)
    a, b = 0.8, -0.4
    hs = np.geomspace(4, 80, 15)
    errs = []
    norms = []
    for h in hs:
        exact = lc_contrast_weights(g, a, b, h)
        lead = lc_large_h_leading_weights(g, a, b, h)
        errs.append(np.linalg.norm(exact - lead))
        norms.append(np.linalg.norm(exact))
    err_slope = np.polyfit(np.log(hs), np.log(errs), 1)[0]
    norm_slope = np.polyfit(np.log(hs), np.log(norms), 1)[0]
    check("LC contrast weights are O(h^-2) with O(h^-4) expansion remainder",
          abs(norm_slope + 2) < 0.05 and abs(err_slope + 4) < 0.15,
          f"weight slope={norm_slope:.3f}, remainder slope={err_slope:.3f}")


def c6_ll_global_limit() -> None:
    rng = np.random.default_rng(21)
    g = rng.normal(size=250)
    a, b = 0.7, -0.2
    d_large = (local_polynomial_equivalent_weights(g, a, 500.0, 1)[0]
               - local_polynomial_equivalent_weights(g, b, 500.0, 1)[0])
    x = np.column_stack([np.ones(len(g)), g])
    global_contrast = np.array([1.0, a]) @ np.linalg.inv(x.T @ x) @ x.T
    global_contrast -= np.array([1.0, b]) @ np.linalg.inv(x.T @ x) @ x.T
    rel = np.linalg.norm(d_large - global_contrast) / np.linalg.norm(global_contrast)
    check("LL does not superconcentrate: its weights converge to global OLS contrast weights",
          rel < 2e-5, f"relative error={rel:.2e}")


def main() -> None:
    print("=" * 78)
    print("Resolution--aliasing theorem verification")
    print("=" * 78)
    for fn in (c1_leading_gain, c2_exact_low_degree_contrasts, c3_aliasing_limit,
               c4_cubic_counterexample, c5_lc_large_h_expansion, c6_ll_global_limit):
        fn()
    print("-" * 78)
    print(f"{sum(CHECKS)}/{len(CHECKS)} checks passed")
    sys.exit(0 if all(CHECKS) else 1)


if __name__ == "__main__":
    main()
