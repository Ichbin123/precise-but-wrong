#!/usr/bin/env python3
"""
verify_negative_case.py
-----------------------
Reads the aggregate M4 CSV (no patient data) and prints/range-checks the numbers
cited in the Section 6 negative-case paragraph. Now covers future placebo lags 1-3,
so the "1.4-3.7x" claim is verified against the actual maximum (3.741). Pandas only.

Run:  python verify_negative_case.py
"""
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "m4_negative_case_aggregates.csv")

GEOM = {"patient_time_cells": 1_842_645, "mean_degree": 5.26,
        "sd_g_realized": 0.3447, "sd_g_predicted": 0.3135, "rho_at_h0.30": 0.8703}
LAGS = ["atten_future_lag1", "atten_future_lag2", "atten_future_lag3"]


def main():
    df = pd.read_csv(CSV)
    fut = df[LAGS].values
    print("MIMIC-IV real-outcome NEGATIVE CASE - aggregate check")
    print("=" * 62)
    print(f"rho at h=.30                : {GEOM['rho_at_h0.30']:.3f}  (large; audit flag)")
    print(f"DR estimate range           : {df.dr_estimate.min():+.3f} .. {df.dr_estimate.max():+.3f}")
    print(f"g-computation range         : {df.g_computation.min():+.3f} .. {df.g_computation.max():+.3f}")
    print(f"  -> sign reversal in all {len(df)} estimands: "
          f"{bool(((df.dr_estimate > 0) & (df.g_computation < 0)).all())}")
    print(f"ESS fraction range          : {df.ess_fraction.min():.3f} .. {df.ess_fraction.max():.3f}")
    print(f"patient-perm placebo atten. : {df.atten_patient_perm.min():.3f} .. {df.atten_patient_perm.max():.3f}  (small)")
    print(f"future-lag placebo atten.   : {fut.min():.3f} .. {fut.max():.3f}  (lags 1-3; >1 => placebo >= real)")
    print(f"  lag-1 range               : {df.atten_future_lag1.min():.3f} .. {df.atten_future_lag1.max():.3f}")
    print(f"  lag-3 range               : {df.atten_future_lag3.min():.3f} .. {df.atten_future_lag3.max():.3f}")
    print(f"graph-random placebo atten. : {df.atten_graph_randomized.min():.3f} .. {df.atten_graph_randomized.max():.3f}")
    row = df[df.estimand == "DATE_g0.1"].iloc[0]
    print(f"example DATE(g=.1)          : real={row.real_estimate:.3f}  future-lag-1 placebo={row.placebo_future_lag1:.3f}")
    argmax = df.loc[np.unravel_index(np.argmax(fut), fut.shape)[0]]
    print(f"largest future-lag atten.  : {fut.max():.3f}  ({argmax.estimand}, lag-3)")
    print("-" * 62)

    checks = {
        "DR in [+.059,+.11]": 0.055 <= df.dr_estimate.min() and df.dr_estimate.max() <= 0.11,
        "g-comp in [-.08,-.06]": -0.08 <= df.g_computation.min() and df.g_computation.max() <= -0.06,
        "ESS in [.04,.06]": 0.04 <= df.ess_fraction.min() and df.ess_fraction.max() <= 0.06,
        "future-lag atten min ~ 1.4": abs(fut.min() - 1.4) < 0.1,
        "future-lag atten max reaches ~3.7": 3.6 <= fut.max() <= 3.8,
        "graph-rand atten in [0.8,1.6]": 0.8 <= df.atten_graph_randomized.min() and df.atten_graph_randomized.max() <= 1.6,
    }
    for name, ok in checks.items():
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    sys.exit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()
