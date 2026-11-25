#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="outputs/learned_smoother_compare")
    p.add_argument("--out", default="outputs/learned_smoother_compare/summary")
    a = p.parse_args()
    files = sorted(Path(a.input).glob("learned_smoother_*.csv"))
    if not files:
        raise SystemExit(f"no learned_smoother_*.csv under {a.input}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    key = ["graph", "bandwidth", "policy", "estimand", "smoother"]
    summary = (
        df.groupby(key, dropna=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_estimate=("estimate", "mean"),
            mean_truth=("truth", "mean"),
            mean_bias=("bias", "mean"),
            mean_abs_bias=("abs_bias", "mean"),
            rmse=("bias", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            mean_recovery=("recovery", "mean"),
            median_recovery=("recovery", "median"),
            coverage=("cover95", "mean"),
            empirical_sd=("estimate", "std"),
            mean_se=("se", "mean"),
            mean_rho=("rho", "mean"),
            mean_delta_over_h=("delta_over_h", "mean"),
            ll_condition_mean=("ll_condition_number", "mean"),
            ll_condition_max=("ll_condition_number", "max"),
            ll_fallback_rate=("ll_fallback", "mean"),
        )
        .reset_index()
    )
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_perseed.csv", index=False)
    summary.to_csv(out / "summary_by_policy.csv", index=False)

    pooled = (
        df.groupby(["graph", "bandwidth", "estimand", "smoother"], dropna=False)
        .agg(
            n_independent_seeds=("seed", "nunique"),
            n_correlated_policy_rows=("seed", "size"),
            mean_abs_bias=("abs_bias", "mean"),
            rmse=("bias", lambda x: float(np.sqrt(np.mean(np.square(x))))),
            mean_recovery=("recovery", "mean"),
            coverage=("cover95", "mean"),
            mean_se=("se", "mean"),
            ll_fallback_rate=("ll_fallback", "mean"),
        )
        .reset_index()
    )
    pooled.to_csv(out / "summary_pooled_exploratory.csv", index=False)
    print(f"wrote {out / 'all_perseed.csv'} ({len(df)} rows)")
    print(f"wrote {out / 'summary_by_policy.csv'}")
    print(f"wrote {out / 'summary_pooled_exploratory.csv'}")


if __name__ == "__main__":
    main()
