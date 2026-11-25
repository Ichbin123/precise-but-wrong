#!/usr/bin/env python3
"""Collect the numbers of the supplementary rebuttal experiments (E1, E2, E3, E5) into one text file.
Run from twitch_pipeline/ after scripts/run_rebuttal_experiments.sh:  PYTHONPATH=src python src/summarize_rebuttal_experiments.py"""
from pathlib import Path
import numpy as np
import pandas as pd

D = Path("results/rebuttal_experiments")
L = []
say = lambda s="": (print(s), L.append(str(s)))
pd.set_option("display.width", 200)
K = ["domain", "seed", "eta", "bandwidth", "estimator"]

# E3 reproduces the rebuttal rerun
e3 = pd.read_csv(D / "e3_taylor_raw.csv")
ref = Path("results/rebuttal_ta_ht_50seed.csv")
if ref.exists():
    m = e3.merge(pd.read_csv(ref), on=K, suffixes=("", "_ref"))
    say(f"[check] E3 vs results/rebuttal_ta_ht_50seed.csv: {len(m)}/{len(e3)} rows, max|d estimate| = {(m.estimate - m.estimate_ref).abs().max():.1e}")

# E1
e1 = pd.read_csv(D / "e1_large_h_raw.csv")
w = e1.pivot_table(index=["domain", "seed", "eta", "bandwidth"], columns="estimator", values="estimate").reset_index()
t = w.groupby("bandwidth")[["plug-in", "TA-LC", "TA-HT", "OA-HT", "OA-LC"]].mean()
ms = e1[e1.estimator == "TA-HT"].groupby("bandwidth")[["weight_sum_lo", "weight_sum_hi"]].mean()
say("[E1] mean estimates and TA weight mass by bandwidth (10 seeds, eta = 1)")
say(pd.concat([e1.groupby("bandwidth").truth.mean().rename("truth"), t, ms], axis=1).round(3).to_string())
lim = w[w.bandwidth == w.bandwidth.max()].groupby("domain")["TA-LC"].mean()
say(f"      TA-LC at h = {w.bandwidth.max():g} by network: " + ", ".join(f"{k} {v:.2f}" for k, v in lim.items()))

# E2
parts = [p for p in [D / "e2_inference_A.csv", D / "e2_inference_B.csv", D / "e2_inference.csv"] if p.exists()]
c2 = pd.concat([pd.read_csv(p) for p in parts]).drop_duplicates(["domain", "seed", "eta", "estimator", "bandwidth"])
s2 = pd.concat([pd.read_csv(p.with_name(p.stem + "_selection.csv")) for p in parts]).drop_duplicates(["domain", "seed", "eta", "rule"])
sel_ref = Path("results/rebuttal_ta_ht_50seed_selection.csv")
if sel_ref.exists():
    r = pd.read_csv(sel_ref)
    r = r[r.rule == "design-guarded ICI"]
    g = s2[s2.rule == "guard, cluster SE (paper)"].merge(r, on=["domain", "seed", "eta"], suffixes=("", "_ref"))
    say(f"[check] E2 split 0 vs archived design-guarded ICI: {len(g)} configurations, max|d estimate| = {(g.estimate - g.estimate_ref).abs().max():.1e}")
lq = c2[c2.estimator == "TA-LQ"]
say("[E2] fixed TA-LQ coverage by SE type (rows) and bandwidth (columns), " + f"{lq[['domain','seed','eta']].drop_duplicates().shape[0]} configurations")
rows = {}
for se, est in [("se_s0", "est_s0"), ("se_med", "est_med"), ("se_hac1", "est_s0"), ("se_hac2", "est_s0")]:
    rows[se] = lq.assign(c=(lq[est] - lq.truth).abs() <= 1.96 * lq[se]).groupby("bandwidth").c.mean()
say(pd.DataFrame(rows).T.round(3).to_string())
say(f"      split-to-split SD of TA-LQ (h=0.30) / mean cluster SE: {(lq[lq.bandwidth == .3].split_sd / lq[lq.bandwidth == .3].se_s0).mean():.2f}")
s2["err"] = s2.estimate - s2.truth
summ = s2.groupby("rule").apply(lambda x: pd.Series(dict(rmse=np.sqrt((x.err ** 2).mean()), coverage=(x.err.abs() <= 1.96 * x.se).mean(),
                                                        width=(3.92 * x.se).mean())), include_groups=False)
say("[E2] guarded rule with different standard errors")
say(summ.round(4).to_string())
dom = s2.assign(c=s2.err.abs() <= 1.96 * s2.se).groupby(["rule", "domain"]).c.mean().unstack()
say(dom.round(3).to_string())

# E3 and E5
from analyze_taylor import cv_alpha  # noqa: E402

def taylor_rules(path, a3, seeds=None, etas=None):
    raw = pd.read_csv(path)
    if seeds is not None:
        raw = raw[raw.seed.isin(seeds) & raw.eta.isin(etas)]
    out = Path(path).parent / (Path(path).stem.replace("_raw", "") + "_analysis") / "3_selection_summary.csv"
    return raw, out

for name in ["e3_analysis"] + [f"e5_cubic{a}_analysis" for a in ("0.5", "1", "2")]:
    f = D / name / "3_selection_summary.csv"
    if f.exists():
        say(f"[{name}] " + pd.read_csv(f).set_index("rule")[["rmse", "coverage", "width"]].round(4).to_string().replace("\n", "\n    "))
# a3 = 0 baseline on the same seeds and eta as E5 (seeds 0-19, eta 1 and 6), recomputed with analyze_taylor's rules
import subprocess, sys  # noqa: E401,E402
sub = e3[e3.seed < 20][e3.eta.isin([1.0, 6.0])]
sub.to_csv(D / "e5_cubic0_raw.csv", index=False)
subprocess.run([sys.executable, "src/analyze_taylor.py", str(D / "e5_cubic0_raw.csv"), "--out", str(D / "e5_cubic0_analysis")],
               check=True, capture_output=True)
say("[E5 baseline a3 = 0, same seeds and eta] " + pd.read_csv(D / "e5_cubic0_analysis" / "3_selection_summary.csv").set_index("rule")[["rmse", "coverage", "width"]].round(4).to_string().replace("\n", "\n    "))
# probes versus bound: correlation with realised |bias| (E3)
ta = e3[e3.estimator.isin(["TA-LC", "TA-LL", "TA-LQ"])].copy()
ta["err"] = ta.estimate - ta.truth
cell = ta.groupby(["domain", "estimator", "bandwidth"]).agg(b=("err", lambda e: abs(e.mean())), e1=("mono_err_q1", "median"),
                                                           e2=("mono_err_q2", "median"), e3=("mono_err_q3", "median"),
                                                           k1=("taylor_k1", "mean"), k2=("taylor_k2", "mean"), k3=("taylor_k3", "mean")).reset_index()
for est, probe, kk in [("TA-LC", "e1", "k1"), ("TA-LL", "e2", "k2"), ("TA-LQ", "e3", "k3")]:
    d = cell[cell.estimator == est]
    say(f"[E3] {est}: corr(|bias|, monomial probe {probe}) = {np.corrcoef(d.b, d[probe])[0, 1]:.2f}; corr(|bias|, Taylor sum {kk}) = {np.corrcoef(d.b, d[kk])[0, 1]:.2f}")
(D / "summary.txt").write_text("\n".join(L), encoding="utf-8")
print(f"wrote {D / 'summary.txt'}")
