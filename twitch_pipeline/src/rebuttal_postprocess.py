"""Rebuttal diagnostics on ARCHIVED Twitch candidates: no training, no raw graph data.

Runs three *distinct* guard policies over exactly the same candidate estimates:
    legacy-q2  : the submitted code, p>=qmax admitted without testing
    strict-q2  : unchecked candidates excluded (sensitivity analysis)
    cubic-q3   : q=3 explicitly checked for TA-LQ (sensitivity analysis)
All use the submitted running-intersection ICI and the submitted smallest-rho
fallback. A fallback means the reported candidate did NOT satisfy the guard.

Outputs per-seed picks, summary RMSE/coverage, domain-wise coverage with
Monte Carlo uncertainty, and paired MSE differences. These are point-estimate
and NAIVE interval diagnostics; they do not establish selection-aware coverage.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bns.anchoring import TA_ORDERS, guard_diagnostic_status, ici_pick

POLICIES = (("legacy-q2", 2, True), ("strict-q2", 2, False), ("cubic-q3", 3, False))
KEYS = ["domain", "seed", "eta"]


def wilson_interval(coverage: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    d = 1 + z*z/n
    ctr = (coverage + z*z/(2*n))/d
    rad = z*np.sqrt(coverage*(1-coverage)/n + z*z/(4*n*n))/d
    return float(ctr-rad), float(ctr+rad)


def recompute_picks(raw: pd.DataFrame, label: str) -> pd.DataFrame:
    if not {"mono_err_q1", "mono_err_q2", "mono_err_q3"}.issubset(raw.columns):
        raise ValueError("raw candidates need mono_err_q1, q2 and q3")
    ta = raw[raw["estimator"].isin(TA_ORDERS)].copy()
    if ta.empty:
        raise ValueError("no TA candidates")
    picks=[]
    for (dom, seed, eta), group in ta.groupby(KEYS, sort=False):
        rows=group.to_dict("records")
        for name, qmax, admit_unchecked in POLICIES:
            statuses = [guard_diagnostic_status(r, TA_ORDERS[r["estimator"]], qmax, 0.2) for r in rows]
            eligible = [r for r,s in zip(rows,statuses) if s == "pass" or (admit_unchecked and s == "unchecked")]
            fallback_used = not bool(eligible)
            # Exact submitted fallback: the first candidate at the smallest rho.
            if fallback_used:
                eligible = [min(rows, key=lambda r: r["rho_bw"])]
            pick = ici_pick(eligible, z=1.96)
            if pick is None:
                raise AssertionError("ICI unexpectedly returned no candidate")
            selected_status = guard_diagnostic_status(pick,TA_ORDERS[pick["estimator"]],qmax,0.2)
            picks.append(dict(dataset=label,domain=dom,seed=int(seed),eta=float(eta),
                              policy=name, estimator=pick["estimator"], bandwidth=float(pick["bandwidth"]),
                              estimate=float(pick["estimate"]), truth=float(pick["truth"]),
                              error=float(pick["estimate"]-pick["truth"]),
                              se_cluster=float(pick["se_cluster"]),
                              covered=float(abs(pick["estimate"]-pick["truth"]) <= 1.96*pick["se_cluster"]),
                              selected_status=selected_status, fallback_used=int(fallback_used),
                              n_admitted=len(eligible) if not fallback_used else 0,
                              n_unchecked=int(statuses.count("unchecked")),
                              n_checked=int(statuses.count("pass")+statuses.count("fail")),
                              n_missing=int(statuses.count("missing"))))
    return pd.DataFrame(picks)


def verify_legacy(picks: pd.DataFrame, archived_path: Path) -> None:
    archived=pd.read_csv(archived_path)
    archived=archived[archived["rule"] == "design-guarded ICI"]
    x=picks[picks.policy == "legacy-q2"]
    columns=KEYS+["estimator", "bandwidth", "estimate", "se_cluster"]
    a=x[columns].sort_values(KEYS).reset_index(drop=True)
    b=archived[columns].sort_values(KEYS).reset_index(drop=True)
    if a.shape != b.shape:
        raise AssertionError(f"legacy result row count mismatch {a.shape} != {b.shape}")
    if not (a[KEYS+["estimator"]].values == b[KEYS+["estimator"]].values).all():
        raise AssertionError("legacy candidate identities do not reproduce archive")
    np.testing.assert_allclose(a[["bandwidth","estimate","se_cluster"]],
                               b[["bandwidth","estimate","se_cluster"]], rtol=0, atol=1e-11)
    print(f"[verified] legacy-q2 reproduces {len(a)} archived selections")


def aggregate(picks: pd.DataFrame) -> pd.DataFrame:
    result=[]
    for (dataset, eta, policy), g in picks.groupby(["dataset","eta","policy"],sort=True):
        result.append(dict(dataset=dataset,eta=eta,policy=policy,n=len(g),
                           rmse=float(np.sqrt(np.mean(np.square(g.error)))),
                           coverage=float(g.covered.mean()),
                           avg_interval_width=float((2*1.96*g.se_cluster).mean()),
                           picked_lq=float((g.estimator=="TA-LQ").mean()),
                           picked_lc=float((g.estimator=="TA-LC").mean()),
                           unchecked_selection=float((g.selected_status=="unchecked").mean()),
                           fallback_rate=float(g.fallback_used.mean()),
                           mean_admitted=float(g.n_admitted.mean())))
    return pd.DataFrame(result)


def domain_coverage(picks: pd.DataFrame) -> pd.DataFrame:
    out=[]
    for (dataset,eta,policy,domain),g in picks.groupby(["dataset","eta","policy","domain"],sort=True):
        n=len(g); cv=float(g.covered.mean()); lo,hi=wilson_interval(cv,n)
        out.append(dict(dataset=dataset,eta=eta,policy=policy,domain=domain,n=n,coverage=cv,
                        coverage_mc_se=float(np.sqrt(cv*(1-cv)/n)),
                        coverage_wilson_lo=lo,coverage_wilson_hi=hi,
                        mean_interval_width=float((2*1.96*g.se_cluster).mean()),
                        rmse=float(np.sqrt(np.mean(np.square(g.error))))))
    return pd.DataFrame(out)


def paired_mse(picks: pd.DataFrame) -> pd.DataFrame:
    out=[]
    for (dataset,eta,domain),g in picks.groupby(["dataset","eta","domain"],sort=True):
        x=g.pivot(index="seed",columns="policy",values="error")
        ref=np.square(x["legacy-q2"].to_numpy())
        for policy in ("strict-q2","cubic-q3"):
            delta=np.square(x[policy].to_numpy())-ref
            n=len(delta)
            out.append(dict(dataset=dataset,eta=eta,domain=domain,policy=policy,n=n,
                            paired_mse_delta=float(np.mean(delta)),
                            paired_mse_delta_mc_se=float(np.std(delta,ddof=1)/np.sqrt(n)) if n>1 else float("nan")))
    return pd.DataFrame(out)


def guard_admission(raw: pd.DataFrame, label: str) -> pd.DataFrame:
    """Design-only admission rates; computed without Y or any selection labels."""
    rows=[]
    ta=raw[raw["estimator"].isin(TA_ORDERS)]
    for name, qmax, allow_unchecked in POLICIES:
        for item in ta.to_dict("records"):
            status=guard_diagnostic_status(item,TA_ORDERS[item["estimator"]],qmax,0.2)
            rows.append(dict(dataset=label,eta=item["eta"],domain=item["domain"],
                             policy=name,estimator=item["estimator"],bandwidth=item["bandwidth"],
                             admitted=float(status=="pass" or (status=="unchecked" and allow_unchecked)),
                             unchecked=float(status=="unchecked")))
    d=pd.DataFrame(rows)
    return (d.groupby(["dataset","eta","domain","policy","estimator","bandwidth"],as_index=False)
              .agg(admission_rate=("admitted","mean"),unchecked_rate=("unchecked","mean")))


def selection_frequency(picks: pd.DataFrame) -> pd.DataFrame:
    d=(picks.groupby(["dataset","eta","policy","estimator","bandwidth"],as_index=False)
             .agg(n_selected=("seed","size")))
    d["selection_rate"] = d.n_selected / d.groupby(["dataset","eta","policy"]).n_selected.transform("sum")
    return d


def ablation_summary(raw_path: Path) -> pd.DataFrame:
    d=pd.read_csv(raw_path)
    needed={"OA-LC","OA-HT","TA-LC","TA-HT"}
    present=set(d.estimator.unique())
    if not needed.issubset(present):
        raise ValueError(f"not a full 2x2: missing {needed-present}. Re-run with --include-ta-ht")
    d=d[d.estimator.isin(needed)].copy()
    return (d.groupby(["domain","eta","estimator","bandwidth"],as_index=False)
            .agg(n=("error","size"), rmse=("error",lambda x:float(np.sqrt(np.mean(np.square(x))))),
                 bias=("error","mean"),coverage=("covered","mean"),
                 se=("se_cluster","mean"),
                 weight_sum_hi=("weight_sum_hi","mean"),weight_sum_lo=("weight_sum_lo","mean")))


def main():
    p=argparse.ArgumentParser(description="Rebuttal reanalysis with reproducibility checks")
    p.add_argument("--known-raw",default="results/anchoring_resolution_raw_50seed.csv")
    p.add_argument("--known-selection",default="results/anchoring_resolution_selection_50seed.csv")
    p.add_argument("--learned-raw",default="results/anchoring_resolution_raw_learned_spline_20seed.csv")
    p.add_argument("--learned-selection",default="results/anchoring_resolution_selection_learned_spline_20seed.csv")
    p.add_argument("--ablation-raw",default=None,help="optional NEW raw CSV from --include-ta-ht")
    p.add_argument("--outdir",default="results/rebuttal_analysis")
    args=p.parse_args()
    od=Path(args.outdir);od.mkdir(parents=True,exist_ok=True)
    all_picks=[]
    all_admissions=[]
    for label,raw,sel in [("known",args.known_raw,args.known_selection),
                          ("learned",args.learned_raw,args.learned_selection)]:
        d=pd.read_csv(raw)
        picks=recompute_picks(d,label)
        verify_legacy(picks,Path(sel))
        all_picks.append(picks)
        all_admissions.append(guard_admission(d,label))
    picks=pd.concat(all_picks,ignore_index=True)
    summary=aggregate(picks)
    tables={"guard_picks.csv":picks,"guard_summary.csv":summary,
            "network_coverage.csv":domain_coverage(picks),
            "paired_mse_differences.csv":paired_mse(picks),
            "guard_admission.csv":pd.concat(all_admissions,ignore_index=True),
            "selection_frequency.csv":selection_frequency(picks)}
    if args.ablation_raw:
        tables["anchoring_normalization_ablation.csv"]=ablation_summary(Path(args.ablation_raw))
    for name,d in tables.items():
        path=od/name;d.to_csv(path,index=False)
        print(f"[saved] {path} ({len(d)} rows)")
    print("\nSummary (aggregate over six networks, per eta):")
    print(summary.round(4).to_string(index=False))
    print("\nIMPORTANT: these are fixed-archive, naive-interval diagnostics, not selection-aware coverage.")


if __name__=="__main__":
    main()
