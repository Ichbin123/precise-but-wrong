#!/usr/bin/env python3
"""Monte Carlo demonstration of large-bandwidth aliasing for a cubic response."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from resolution_aliasing import local_polynomial_equivalent_weights


def run(seed: int = 2027, reps: int = 300, n: int = 1000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rhos = np.array([0.15, 0.30, 0.60, 1.0, 2.0, 4.0])
    orders = [0, 1, 2, 3]
    a, b = 1.0, 0.0
    truth = 1.0
    rows: list[dict[str, float | int]] = []
    for rep in range(reps):
        g = rng.normal(size=n)
        y = g**3 + rng.normal(scale=0.5, size=n)
        for rho in rhos:
            h = rho * np.std(g, ddof=0)
            for p in orders:
                wa, cond_a = local_polynomial_equivalent_weights(g, a, h, p)
                wb, cond_b = local_polynomial_equivalent_weights(g, b, h, p)
                est = float((wa - wb) @ y)
                rows.append({
                    "rep": rep,
                    "rho": rho,
                    "order": p,
                    "estimate": est,
                    "bias": est - truth,
                    "abs_error": abs(est - truth),
                    "sq_error": (est - truth) ** 2,
                    "condition_number": max(cond_a, cond_b),
                })
    return pd.DataFrame(rows)


def main() -> None:
    here = Path(__file__).resolve().parent
    raw = run()
    summary = (raw.groupby(["rho", "order"], as_index=False)
               .agg(mean_estimate=("estimate", "mean"),
                    bias=("bias", "mean"),
                    rmse=("sq_error", lambda x: float(np.sqrt(np.mean(x)))),
                    median_abs_error=("abs_error", "median"),
                    q90_abs_error=("abs_error", lambda x: float(np.quantile(x, 0.9))),
                    median_condition=("condition_number", "median"),
                    reps=("rep", "nunique")))
    raw.to_csv(here / "aliasing_cubic_raw.csv", index=False)
    summary.to_csv(here / "aliasing_cubic_summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
