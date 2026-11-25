#!/usr/bin/env python3
"""Taylor-class bias bounds, bias-aware intervals and guard variants from a raw CSV written with --taylor.

Usage:
    python analyze_taylor.py RAW.csv [--M1 4.1 --M2 10.9 --M3 34.1] [--scales 0.1,0.25,0.5,1] [--cubic A3] [--out DIR]

For an order-p target-anchored candidate, the worst-case smoothing bias of the contrast over
{f : |f^(p+1)| <= M_{p+1}} is  B = M_{p+1}/(p+1)! * taylor_k{p+1}  (exact for this class, outcome-free).
Default M_k are sup-norms of the derivatives of the common part of the Twitch response, 1.1 sin(pi g) + 0.65 a (g - 0.5),
over g in [0, 1]; --cubic A3 adds the derivatives of A3 (g - 0.5)^3. Because sup-norm bounds are worst-case, results
are reported for a grid of scales s * M (sensitivity in the spirit of Armstrong and Kolesar, 2020).

Selection rules compared on the same candidate grid (TA-LC, TA-LL, TA-LQ at all bandwidths):
    legacy-q2   paper's design guard (q_max = 2, delta = 0.2) + running-intersection ICI
    strict-q2   as legacy but candidates without any probe (p = q_max) are refused
    cubic-q3    q_max = 3
    maxMSE(s)   argmin over candidates of B^2 + se^2, reported with the bias-aware interval
"""
from __future__ import annotations

import argparse
from math import factorial
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

ORD = {"TA-LC": 0, "TA-LL": 1, "TA-LQ": 2}
KEY = ["domain", "seed", "eta"]


def cv_alpha(t: float, alpha: float = 0.05) -> float:
    """(1 - alpha) quantile of |N(t, 1)|: half-length multiplier of a bias-aware interval with bias/se = t."""
    t = abs(float(t))
    f = lambda c: norm.cdf(c - t) - norm.cdf(-c - t) - (1 - alpha)
    return float(brentq(f, 0.0, t + 10.0))


def ici_pick(cands, z=1.96):
    cands = sorted(cands, key=lambda r: -r["se_cluster"])
    lo, hi, chosen = -np.inf, np.inf, None
    for r in cands:
        lo2, hi2 = max(lo, r["estimate"] - z * r["se_cluster"]), min(hi, r["estimate"] + z * r["se_cluster"])
        if lo2 > hi2:
            break
        lo, hi, chosen = lo2, hi2, r
    return chosen


def admitted(r, qmax, delta=0.2, strict=False):
    probes = [r[f"mono_err_q{q}"] for q in range(ORD[r["estimator"]] + 1, qmax + 1)]
    if strict and not probes:
        return False
    return (max(probes) if probes else 0.0) <= delta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--M1", type=float, default=1.1 * np.pi + 0.65)
    ap.add_argument("--M2", type=float, default=1.1 * np.pi ** 2)
    ap.add_argument("--M3", type=float, default=1.1 * np.pi ** 3)
    ap.add_argument("--cubic", type=float, default=0.0, help="a3 of an added a3*(g-0.5)^3 component")
    ap.add_argument("--scales", default="0.1,0.25,0.5,1")
    ap.add_argument("--out", default="taylor_analysis")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    M = {1: a.M1 + 0.75 * abs(a.cubic), 2: a.M2 + 3.0 * abs(a.cubic), 3: a.M3 + 6.0 * abs(a.cubic)}
    scales = [float(s) for s in a.scales.split(",")]
    raw = pd.read_csv(a.raw)
    need = {"taylor_k1", "taylor_k2", "taylor_k3", "mono_err_q3"}
    if not need <= set(raw.columns):
        raise SystemExit(f"missing columns {sorted(need - set(raw.columns))}: rerun with src/run_rebuttal_experiment.py --taylor")
    ta = raw[raw.estimator.isin(ORD)].copy()
    ta["p"] = ta.estimator.map(ORD)
    ta["err"] = ta.estimate - ta.truth
    ta["tk"] = [row[f"taylor_k{p + 1}"] for p, (_, row) in zip(ta.p, ta.iterrows())]
    ta["B1"] = [M[p + 1] / factorial(p + 1) * tk for p, tk in zip(ta.p, ta.tk)]   # bound at scale 1
    lines = [f"M_k used at scale 1: {M}; scales {scales}"]

    # 1. does the bound track realised bias (unlike fixed-delta probes)?
    cell = ta.groupby(["domain", "estimator", "bandwidth"]).agg(
        abs_bias=("err", lambda e: abs(e.mean())), B=("B1", "mean"), se=("se_cluster", "mean"),
        e_next=("mono_err_q3", "median")).reset_index()
    for est, d in cell.groupby("estimator"):
        lines.append(f"[1] {est}: corr(B, |bias|) = {np.corrcoef(d.B, d.abs_bias)[0, 1]:.3f} over {len(d)} domain x bandwidth cells; "
                     f"mean B/|bias| = {(d.B / d.abs_bias.clip(lower=1e-4)).median():.1f} (median ratio)")
    cell.to_csv(out / "1_bound_vs_bias_cells.csv", index=False)

    # 2. bias-aware intervals for fixed candidates, by scale
    rows = []
    for s in scales:
        t = (s * ta.B1 / ta.se_cluster).to_numpy()
        cv = np.array([cv_alpha(x) for x in t])
        cover = (ta.err.abs() <= cv * ta.se_cluster).to_numpy()
        d = ta.assign(cov_ba=cover, width_ba=2 * cv * ta.se_cluster)
        g = d.groupby(["estimator", "bandwidth"]).agg(cov_conventional=("covered", "mean"), cov_bias_aware=("cov_ba", "mean"),
                                                      width_conventional=("se_cluster", lambda x: (3.92 * x).mean()),
                                                      width_bias_aware=("width_ba", "mean")).reset_index().assign(scale=s)
        rows.append(g)
    fixed = pd.concat(rows)
    fixed.to_csv(out / "2_bias_aware_fixed.csv", index=False)
    lines.append("[2] bias-aware intervals for fixed TA-LQ (coverage / mean width) by scale:")
    for s, d in fixed[fixed.estimator == "TA-LQ"].groupby("scale"):
        lines.append("    s=%.2f  " % s + "  ".join(f"h={h:.2f}: {c:.3f}/{w:.3f}" for h, c, w in zip(d.bandwidth, d.cov_bias_aware, d.width_bias_aware)))

    # 3. selection rules on the same grid
    recs = []
    for k, g in ta.groupby(KEY):
        cand = g.to_dict("records")
        fb = [min(cand, key=lambda r: r["bandwidth"])]
        picks = {"legacy-q2": ici_pick([r for r in cand if admitted(r, 2)] or fb),
                 "strict-q2": ici_pick([r for r in cand if admitted(r, 2, strict=True)] or fb),
                 "cubic-q3": ici_pick([r for r in cand if admitted(r, 3)] or fb)}
        for name, r in picks.items():
            recs.append(dict(zip(KEY, k), rule=name, estimator=r["estimator"], bandwidth=r["bandwidth"], err=r["err"],
                             covered=float(abs(r["err"]) <= 1.96 * r["se_cluster"]), width=3.92 * r["se_cluster"]))
        for s in scales:
            r = min(cand, key=lambda r: (s * r["B1"]) ** 2 + r["se_cluster"] ** 2)
            c = cv_alpha(s * r["B1"] / r["se_cluster"])
            recs.append(dict(zip(KEY, k), rule=f"maxMSE s={s}", estimator=r["estimator"], bandwidth=r["bandwidth"], err=r["err"],
                             covered=float(abs(r["err"]) <= c * r["se_cluster"]), width=2 * c * r["se_cluster"]))
    sel = pd.DataFrame(recs)
    sel.to_csv(out / "3_selection_picks.csv", index=False)
    summ = sel.groupby("rule").agg(rmse=("err", lambda e: np.sqrt((e ** 2).mean())), bias=("err", "mean"),
                                   coverage=("covered", "mean"), width=("width", "mean"))
    picked_lq = sel.assign(lq=sel.estimator == "TA-LQ").groupby("rule").lq.mean()
    summ["share_TA_LQ"] = picked_lq
    summ.to_csv(out / "3_selection_summary.csv")
    lines.append("[3] selection rules (RMSE, bias, coverage of the reported interval, mean width, share TA-LQ):")
    lines.append(summ.round(4).to_string())
    (out / "taylor_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
