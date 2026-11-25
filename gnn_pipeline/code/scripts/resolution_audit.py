#!/usr/bin/env python3
"""Reusable exposure-resolution audit for continuous network exposures.

Example:
  python code/scripts/resolution_audit.py --csv exposures.csv --column g \
      --low 0.3 --high 0.6 --bandwidths 0.05,0.10,0.20 --orders 0,1,2
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MOD = ROOT / "theory_verification" / "order_resolution"
sys.path.insert(0, str(MOD))
from resolution_aliasing import leading_gain, local_polynomial_equivalent_weights, signed_weight_ess  # noqa:E402


def kernel_ess(g: np.ndarray, x: float, h: float) -> float:
    w = np.exp(-0.5 * ((g - x) / h) ** 2)
    return float(w.sum() ** 2 / np.sum(w**2)) if np.sum(w**2) else 0.0


def audit(g: np.ndarray, low: float, high: float, bandwidths: list[float],
          orders: list[int], q_reference: int = 1) -> pd.DataFrame:
    g = np.asarray(g, dtype=float)
    g = g[np.isfinite(g)]
    if len(g) < 5 or np.std(g) <= 0:
        raise ValueError("exposure sample must contain at least five nonconstant finite values")
    sd = float(np.std(g, ddof=0))
    delta = abs(high - low)
    rows = []
    for h in bandwidths:
        for p in orders:
            wh, cond_h = local_polynomial_equivalent_weights(g, high, h, p)
            wl, cond_l = local_polynomial_equivalent_weights(g, low, h, p)
            rows.append({
                "bandwidth": h,
                "order": p,
                "sd_g": sd,
                "rho": h / sd,
                "delta_over_h": delta / h,
                "kernel_ess_min": min(kernel_ess(g, low, h), kernel_ess(g, high, h)),
                "signed_weight_ess_min": min(signed_weight_ess(wl), signed_weight_ess(wh)),
                "negative_weight_fraction_max": max(np.mean(wl < 0), np.mean(wh < 0)),
                "condition_number_max": max(cond_l, cond_h),
                "gaussian_leading_gain_qref": float(leading_gain(p, q_reference, h / sd)),
            })
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--column", required=True)
    ap.add_argument("--low", type=float, required=True)
    ap.add_argument("--high", type=float, required=True)
    ap.add_argument("--bandwidths", required=True, help="comma-separated positive values")
    ap.add_argument("--orders", default="0,1", help="comma-separated nonnegative integers")
    ap.add_argument("--q-reference", type=int, default=1)
    ap.add_argument("--output", type=Path)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    g = pd.read_csv(args.csv)[args.column].to_numpy()
    bws = [float(x) for x in args.bandwidths.split(",")]
    orders = [int(x) for x in args.orders.split(",")]
    out = audit(g, args.low, args.high, bws, orders, args.q_reference)
    if args.output:
        out.to_csv(args.output, index=False)
    print(out.to_string(index=False, float_format=lambda x: f"{x:.5g}"))


if __name__ == "__main__":
    main()
