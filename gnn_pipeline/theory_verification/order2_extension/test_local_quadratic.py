#!/usr/bin/env python3
"""NumPy-based correctness checks for local-quadratic aggregation.

The checks compare the general order-1 routine with the dedicated local-linear
implementation, verify order-2 output structure and quadratic reproduction, and
report conditioning behavior."""
import sys
import types

# The tested functions are numpy-only; stub torch just so the module imports
# in a torch-less environment.
try:
    import torch  # noqa: F401
except ImportError:
    sys.modules["torch"] = types.ModuleType("torch")

import numpy as np

from local_polynomial import (
    _local_constant_from_arrays,
    _local_linear_from_arrays,
    _local_poly_from_arrays,
)

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  |  {detail}" if detail else ""))


def make_data(n=4000, a0=0.03, a1=0.15, a2=0.40, noise=0.02, seed=0):
    """DR residual e_i = a0 + a1 u + a2 u^2 + noise; r_i = iw_i * e_i; positive iw."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1.0, 1.0, n)                 # standardized offset (g - g*)/h
    iw = rng.gamma(shape=2.0, scale=0.5, size=n)  # positive base weights
    e = a0 + a1 * u + a2 * u * u + rng.normal(0, noise, n)
    mu = rng.normal(0.5, 0.1, n)                  # g-computation piece (irrelevant to correction)
    r = iw * e
    return mu, r, iw, u, a0


def test_order1_matches_ll():
    mu, r, iw, u, _ = make_data()
    ll = _local_linear_from_arrays(mu, r, iw, u)
    p1 = _local_poly_from_arrays(mu, r, iw, u, order=1)
    keys = ["dr", "se_naive", "ll_condition_number",
            "ll_signed_weight_ess", "ll_negative_weight_fraction"]
    worst = max(abs(ll[k] - p1[k]) for k in keys)
    check("1. general order-1 reproduces local-linear exactly",
          worst < 1e-9, f"max abs diff over {keys} = {worst:.2e}")


def test_lq_shape():
    mu, r, iw, u, _ = make_data()
    lq = _local_poly_from_arrays(mu, r, iw, u, order=2)
    ok = (lq.get("poly_order") == 2 and isinstance(lq.get("poly_coefs"), list)
          and len(lq["poly_coefs"]) == 3 and not lq["fallback"])
    check("2. local quadratic returns poly_order=2 and 3 coefficients", ok,
          f"coefs={[round(c,4) for c in lq['poly_coefs']]}")


def test_curvature_recovery():
    mu, r, iw, u, a0 = make_data(a2=0.40, noise=0.005)
    lc = _local_constant_from_arrays(mu, r, iw)["correction"]
    ll = _local_linear_from_arrays(mu, r, iw, u)["correction"]
    lq = _local_poly_from_arrays(mu, r, iw, u, order=2)["correction"]
    e_lc, e_ll, e_lq = abs(lc - a0), abs(ll - a0), abs(lq - a0)
    # On a symmetric interior design LL~=LC (both leave the u^2 curvature bias);
    # only order 2 removes it when the failure is symmetric curvature.
    check("3. curvature: LQ removes the bias that both LC and LL leave (|LQ| << both)",
          e_lq < 0.2 * e_ll and e_lq < 0.2 * e_lc,
          f"errors LC={e_lc:.4f} LL={e_ll:.4f} LQ={e_lq:.4f} (LL~=LC on symmetric curvature)")


def test_conditioning():
    mu, r, iw, u, _ = make_data()
    cll = _local_linear_from_arrays(mu, r, iw, u)["ll_condition_number"]
    clq = _local_poly_from_arrays(mu, r, iw, u, order=2)["ll_condition_number"]
    check("4. local quadratic is more ill-conditioned than local linear",
          clq >= cll, f"cond(LL)={cll:.1f}  cond(LQ)={clq:.1f}")


def main():
    print("=" * 68)
    print("test_local_quadratic.py")
    print("=" * 68)
    test_order1_matches_ll()
    test_lq_shape()
    test_curvature_recovery()
    test_conditioning()
    print("-" * 68)
    print(f"{sum(results)}/{len(results)} checks passed.")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
