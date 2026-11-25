#!/usr/bin/env python3
"""Truth-blind bandwidth-only Lepski/ICI and fixed-estimator diagnostics.

Reads *existing* per-seed Twitch candidate CSV and selection CSV. Does not fit models,
change any submitted method, or use simulation truth for selection. Truth is used ONLY
for scoring after selection. Lepski is an ICI bandwidth selector at a fixed order;
it is NOT cross-validation and does NOT fix post-selection inference.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

KEY = ["domain", "seed", "eta"]
FIXED = {
    "fixed plug-in (h=0.12)": ("plug-in", 0.12),
    "fixed OA-HT (h=0.12)": ("OA-HT", 0.12),
    "fixed OA-LC (h=0.30)": ("OA-LC", 0.30),
    "fixed TA-LQ (h=0.30)": ("TA-LQ", 0.30),
    "fixed TA-LQ (h=0.12)": ("TA-LQ", 0.12),
}
RULES = ["naive ICI", "Gaussian-guarded ICI", "design-guarded ICI"]


def ici_pick(candidates: pd.DataFrame, z: float=1.96) -> pd.Series:
    """Replicates submitted running-intersection ICI, restricted to one polynomial order."""
    ordered = candidates.sort_values("se_cluster", ascending=False, kind="stable")
    low, high = -np.inf, np.inf
    chosen = None
    for _, r in ordered.iterrows():
        lo = max(low, float(r.estimate)-z*float(r.se_cluster))
        hi = min(high, float(r.estimate)+z*float(r.se_cluster))
        if lo > hi:
            break
        low, high = lo, hi
        chosen = r
    if chosen is None:
        raise ValueError("no ICI pick: check se_cluster")
    return chosen


def coverage_interval(p: float, n: int, z: float=1.96) -> tuple[float,float]:
    den = 1.0+z*z/n
    cen = (p+z*z/(2*n))/den
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return cen-half, cen+half


def check_raw(raw: pd.DataFrame, sel: pd.DataFrame) -> pd.MultiIndex:
    want_raw = KEY+["bandwidth","estimator","estimate","truth","se_cluster"]
    want_sel = KEY+["rule","bandwidth","estimator","estimate","truth","se_cluster"]
    for d,need,label in [(raw,want_raw,"raw"),(sel,want_sel,"selection")]:
        miss=set(need)-set(d.columns)
        if miss: raise ValueError(f"{label} missing: {sorted(miss)}")
        if not np.isfinite(d[["estimate","truth","se_cluster","bandwidth"]].to_numpy(dtype=float)).all():
            raise ValueError(f"{label} has non-finite required numeric fields")
        if (d.se_cluster < 0).any():raise ValueError(f"{label} has negative se_cluster")
    if raw.duplicated(KEY+["estimator","bandwidth"]).any():
        raise ValueError("raw has duplicate candidate keys")
    if sel.duplicated(KEY+["rule"]).any():
        raise ValueError("selection has duplicate rule keys")
    keys=pd.MultiIndex.from_frame(raw[KEY].drop_duplicates().sort_values(KEY))
    sel_keys=pd.MultiIndex.from_frame(sel[KEY].drop_duplicates().sort_values(KEY))
    if not keys.equals(sel_keys):
        raise ValueError("raw vs selection (domain,seed,eta) keys do not match")
    if not (raw.groupby(KEY).truth.nunique()==1).all():
        raise ValueError("truth differs among estimators for same experiment cell")
    # Check selection records really came from the same candidate archive.
    joined=sel.merge(raw[KEY+["estimator","bandwidth","estimate","truth","se_cluster"]],
                     on=KEY+["estimator","bandwidth"],how="left",indicator=True,
                     suffixes=("_selection","_raw"),validate="many_to_one")
    if (joined._merge != "both").any():
        raise ValueError("selected candidates are missing from raw data")
    for c in ["estimate","truth","se_cluster"]:
        if not np.allclose(joined[f"{c}_selection"],joined[f"{c}_raw"],rtol=0,atol=1e-10):
            raise ValueError(f"selection.{c} differs from raw.{c}")
    for rule in RULES:
        if set(sel[sel.rule==rule].set_index(KEY).index) != set(keys):
            raise ValueError(f"incomplete selection rule: {rule}")
    return keys


def make_picks(raw: pd.DataFrame, sel: pd.DataFrame) -> pd.DataFrame:
    keys=check_raw(raw,sel)
    keep=KEY+["method","estimator","bandwidth","estimate","se_cluster","truth"]
    pieces=[]
    for label,(est,h) in FIXED.items():
        d=raw[(raw.estimator==est)&np.isclose(raw.bandwidth,h,atol=1e-9,rtol=0)].copy()
        if len(d)!=len(keys):
            raise ValueError(f"fixed baseline {label}: got {len(d)} rows; expected {len(keys)}")
        d["method"]=label
        pieces.append(d[keep])
    for rule in RULES:
        d=sel[sel.rule==rule].copy()
        d["method"]=rule
        pieces.append(d[keep])
    for order in ["TA-LC","TA-LL","TA-LQ"]:
        subset=raw[raw.estimator==order]
        if subset.empty: raise ValueError(f"no {order} candidates")
        rows=[]
        for _,candidates in subset.groupby(KEY,sort=True):
            chosen=ici_pick(candidates)
            rows.append(chosen.to_dict())
        d=pd.DataFrame(rows)
        d["method"]=f"{order} bandwidth-only Lepski/ICI"
        pieces.append(d[keep])
    # Common but weak precision-only heuristic; NOT a CV benchmark.
    rows=[]
    for _,candidates in raw[raw.estimator=="TA-LQ"].groupby(KEY,sort=True):
        chosen=candidates.sort_values(["se_cluster","bandwidth"],kind="stable").iloc[0]
        rows.append(chosen.to_dict())
    d=pd.DataFrame(rows);d["method"]="TA-LQ min estimated SE (heuristic)"
    pieces.append(d[keep])
    all_picks=pd.concat(pieces,ignore_index=True)
    if all_picks.duplicated(KEY+["method"]).any(): raise AssertionError("duplicate picks")
    all_picks["error"]=all_picks.estimate-all_picks.truth
    all_picks["covered"]=((all_picks.error.abs()<=1.96*all_picks.se_cluster)).astype(int)
    all_picks["ci_width"]=2*1.96*all_picks.se_cluster
    return all_picks


def summary(df: pd.DataFrame, keys: list[str], per_cell_uncertainty: bool=False) -> pd.DataFrame:
    out=[]
    for key,g in df.groupby(keys,sort=True,dropna=False):
        key=(key,) if not isinstance(key,tuple) else key
        row=dict(zip(keys,key))
        n=len(g);cv=float(g.covered.mean())
        lo,hi=coverage_interval(cv,n)
        row.update(n=n,bias=float(g.error.mean()),rmse=float(np.sqrt(np.mean(g.error**2))),
                   mae=float(g.error.abs().mean()),mse=float(np.mean(g.error**2)),
                   coverage=cv,mean_ci_width=float(g.ci_width.mean()),
                   mean_bandwidth=float(g.bandwidth.mean()),
                   coverage_mc_se=float(np.sqrt(cv*(1-cv)/n)) if per_cell_uncertainty else float('nan'),
                   coverage_wilson_lo=lo if per_cell_uncertainty else float('nan'),
                   coverage_wilson_hi=hi if per_cell_uncertainty else float('nan'))
        out.append(row)
    return pd.DataFrame(out)


def paired_boot(df: pd.DataFrame, base: str="design-guarded ICI", B: int=2000, seed: int=2027) -> pd.DataFrame:
    rng=np.random.default_rng(seed)
    rows=[]
    for (domain,eta),g in df.groupby(["domain","eta"],sort=True):
        tab=g.pivot(index="seed",columns="method",values="error")
        if tab.isna().any().any(): raise ValueError("paired seed results missing")
        reference=tab[base].to_numpy()**2
        for method in tab.columns:
            if method==base:continue
            dif=reference-tab[method].to_numpy()**2
            n=len(dif)
            sampled=rng.integers(0,n,size=(B,n))
            bs=dif[sampled].mean(axis=1)
            rows.append(dict(domain=domain,eta=eta,method=method,reference=base,
                             n=n,mean_delta_mse_guard_minus_baseline=float(dif.mean()),
                             delta_mse_mc_se=float(dif.std(ddof=1)/np.sqrt(n)) if n>1 else np.nan,
                             bootstrap_ci_lo=float(np.quantile(bs,.025)),
                             bootstrap_ci_hi=float(np.quantile(bs,.975))))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw",required=True,help="same-run candidate CSV")
    p.add_argument("--selection",required=True,help="same-run ICI selections CSV")
    p.add_argument("--outdir",required=True)
    p.add_argument("--boot-reps",type=int,default=2000)
    a=p.parse_args()
    raw=pd.read_csv(a.raw);sel=pd.read_csv(a.selection)
    if "propensity" in raw.columns and len(set(raw["propensity"].astype(str))) > 1:
        raise ValueError("Do not mix oracle and learned nuisance rows in one input")
    df=make_picks(raw,sel)
    out=Path(a.outdir);out.mkdir(exist_ok=True,parents=True)
    tables={
        "all_method_picks.csv":df,
        "overall_pooled.csv":summary(df,["method"]),
        "overall_by_eta.csv":summary(df,["eta","method"]),
        "network_by_eta.csv":summary(df,["domain","eta","method"],True),
        "paired_mse_vs_guard.csv":paired_boot(df,B=a.boot_reps),
    }
    for name,t in tables.items():
        t.to_csv(out/name,index=False)
        print(f"[saved] {out/name}  ({len(t)} rows)")
    print("\nOverall pooled (descriptive, NOT a formal cross-network CI):")
    print(tables["overall_pooled.csv"][["method","n","rmse","coverage","mean_ci_width"]].round(4).to_string(index=False))
    print("\nCAUTION: Lepski is bandwidth-only ICI (not CV). Coverage uses naive cluster SE; Wilson/MC SE measure simulation error, not adjusted inference.")

if __name__=="__main__": main()
