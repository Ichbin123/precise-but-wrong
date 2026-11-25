#!/usr/bin/env python3
"""Supplementary experiment E2: do split-, dependence- or selection-aware standard errors restore coverage?

For each domain x seed x eta the authors' nuisances are fitted S times with different community fold splits (split 0
uses the archived fold seed, so split-0 results reproduce the original run). For every target-anchored candidate it
records: the split-0 estimate and Louvain cluster SE; the median-over-splits estimate and SE of Chernozhukov et al.
(2018) (sqrt(se_s^2 + (est_s - median)^2), medianed over splits); graph-HAC SEs (bns.inference.graph_hac_se, distances
1 and 2) from the split-0 influence functions. It then applies the paper's design guard + ICI with each SE and adds a
selection-aware cluster multiplier bootstrap that re-runs the guard and ICI in every draw.

Run from twitch_pipeline/, e.g.
    PYTHONPATH=src python src/run_inference_experiment.py --data-root data/raw/twitch --seeds 20 --etas 1 6 --splits 5 --boot 300 \
        --output results/inference_experiment.csv
Smoke test on the pipeline's synthetic graphs: add --synthetic --synthetic-n 1500 --domains DE EN.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import rebuttal_patches as X  # provides InfluenceCapture; enables nothing
from bns import anchoring as A
from bns.benchmark_utils import stable_seed
from bns.data import load_twitch_domain, make_synthetic_domain
from bns.dgp import semisynthetic_dgp, truth_contrast
from bns.graph import louvain_graph_clusters, precompute_distance_pairs
from bns.inference import graph_hac_se
from bns.phase_diagram import with_misspecification_strength

DOMS = ["DE", "EN", "ES", "FR", "PT", "RU"]
IDX = {d: i for i, d in enumerate(DOMS)}
TA = A.TA_ORDERS


def ici(cands, z=1.96):
    cands = sorted(cands, key=lambda r: -r[1])
    lo, hi, ch = -np.inf, np.inf, None
    for c in cands:
        lo2, hi2 = max(lo, c[0] - z * c[1]), min(hi, c[0] + z * c[1])
        if lo2 > hi2:
            break
        lo, hi, ch = lo2, hi2, c
    return ch


def guard_ok(order, row, qmax, delta):
    probes = [row[f"mono_err_q{q}"] for q in range(order + 1, qmax + 1)]
    return (max(probes) if probes else 0.0) <= delta


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="data/raw/twitch")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--synthetic-n", type=int, default=1500)
    p.add_argument("--domains", nargs="+", default=DOMS)
    p.add_argument("--scaler-domains", nargs="+", default=DOMS, help="domains used to standardize covariates (as in the archive)")
    p.add_argument("--n-nodes-max", type=int, default=4000)
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--etas", nargs="+", type=float, default=[1.0, 6.0])
    p.add_argument("--bandwidths", nargs="+", type=float, default=[0.05, 0.08, 0.12, 0.20, 0.30])
    p.add_argument("--g-low", type=float, default=0.30)
    p.add_argument("--g-high", type=float, default=0.70)
    p.add_argument("--ego-treatment", type=int, default=1)
    p.add_argument("--folds", type=int, default=2)
    p.add_argument("--louvain-resolution", type=float, default=2.0)
    p.add_argument("--clip", type=float, default=80.0)
    p.add_argument("--propensity", default="oracle", choices=["oracle", "learned"])
    p.add_argument("--outcome-basis", default="default", choices=["default", "spline"])
    p.add_argument("--qmax", type=int, default=2)
    p.add_argument("--delta", type=float, default=0.2)
    p.add_argument("--splits", type=int, default=5)
    p.add_argument("--hac", nargs="+", type=int, default=[1, 2])
    p.add_argument("--boot", type=int, default=300)
    p.add_argument("--output", default="results/inference_experiment.csv")
    a = p.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(2027)
    base = {}
    for d in dict.fromkeys(list(a.scaler_domains) + list(a.domains)):
        j = IDX.get(d, 0)
        base[d] = (*make_synthetic_domain(a.synthetic_n, j, 2027), j) if a.synthetic else (*load_twitch_domain(a.data_root, d, a.n_nodes_max), j)
    Xall = np.vstack([base[d][2] for d in a.scaler_domains])
    x_mean, x_scale = Xall.mean(0), np.where(Xall.std(0) > 1e-8, Xall.std(0), 1.0)
    cand_rows, sel_rows = [], []
    for d in a.domains:
        G, ids, Xd, _, j = base[d]
        clusters = louvain_graph_clusters(G, ids, resolution=a.louvain_resolution, seed=2027 + j, isolate_chunk=120)
        pairs = precompute_distance_pairs(G, ids, max_distance=max(a.hac))
        uniq, cl_index = np.unique(clusters, return_inverse=True)
        for seed in range(a.seeds):
            anchor = semisynthetic_dgp(G, ids, Xd, assignment_shift=(j - 2.5) / 1.5, misspecification_strength=1.0,
                                       seed=stable_seed("dgp", d, seed), x_mean=x_mean, x_scale=x_scale)
            for eta in a.etas:
                data = with_misspecification_strength(anchor, eta)
                truth = truth_contrast(data, a.ego_treatment, a.g_low, a.g_high)
                per = {}  # (estimator, h) -> dict(est=[...], se=[...], z0, errs0)
                for s in range(a.splits):
                    fold_seed = stable_seed("nuisance_fold_v1", d, seed) if s == 0 else stable_seed("nuisance_fold_split", d, seed, s)
                    nu = A.fit_shared_nuisance(data, clusters, a=a.ego_treatment, targets=(a.g_low, a.g_high), n_folds=a.folds,
                                               seed=fold_seed, propensity=a.propensity, outcome_basis=a.outcome_basis)
                    for h in a.bandwidths:
                        with X.InfluenceCapture() as cap:
                            rows = A.estimate_all(nu, clusters, g_lo=a.g_low, g_hi=a.g_high, h=h, clip=a.clip)
                        for r, z in zip(rows, cap.z):
                            if r["estimator"] not in TA:
                                continue
                            e = per.setdefault((r["estimator"], h), dict(est=[], se=[], z0=None, errs0=None))
                            e["est"].append(r["estimate"])
                            e["se"].append(r["se_cluster"])
                            if s == 0:
                                e["z0"] = z
                                e["errs0"] = {q: r[f"mono_err_q{q}"] for q in range(4)}
                cands = []
                for (est, h), e in per.items():
                    th = np.array(e["est"])
                    sv = np.array(e["se"])
                    med = float(np.median(th))
                    se_med = float(np.median(np.sqrt(sv ** 2 + (th - med) ** 2)))
                    hac = {L: float(graph_hac_se(e["z0"], pairs, L)[0]) for L in a.hac}
                    row = dict(domain=d, seed=seed, eta=eta, estimator=est, bandwidth=h, truth=truth, est_s0=th[0], se_s0=sv[0],
                               est_med=med, se_med=se_med, split_sd=float(th.std(ddof=1)) if len(th) > 1 else np.nan,
                               **{f"se_hac{L}": v for L, v in hac.items()}, **{f"mono_err_q{q}": v for q, v in e["errs0"].items()})
                    row["rho_bw"] = float(h / np.std(data["Gexp"]))
                    cand_rows.append(row)
                    cands.append((row, e["z0"]))
                # selection with different SEs (design errors from split 0)
                adm = [c for c in cands if guard_ok(TA[c[0]["estimator"]], c[0], a.qmax, a.delta)] or \
                      [min(cands, key=lambda c: c[0]["bandwidth"])]
                variants = {"guard, cluster SE (paper)": ("est_s0", "se_s0"), "guard, median-split": ("est_med", "se_med")}
                for L in a.hac:
                    variants[f"guard, graph-HAC d<={L}"] = ("est_s0", f"se_hac{L}")
                for name, (ce, cs) in variants.items():
                    ch = ici([(c[0][ce], c[0][cs], c[0]) for c in adm])
                    sel_rows.append(dict(domain=d, seed=seed, eta=eta, rule=name, estimator=ch[2]["estimator"], bandwidth=ch[2]["bandwidth"],
                                         estimate=ch[0], se=ch[1], truth=truth))
                # selection-aware cluster multiplier bootstrap (split 0): re-run guard + ICI in every draw
                S = np.array([np.bincount(cl_index, weights=c[1], minlength=len(uniq)) for c in cands]) / len(cl_index)
                th0 = np.array([c[0]["est_s0"] for c in cands])
                se0 = np.array([c[0]["se_s0"] for c in cands])
                adm_idx = [i for i, c in enumerate(cands) if any(c is x for x in adm)]
                draws = th0[None, :] + rng.standard_normal((a.boot, len(uniq))) @ S.T
                picked = []
                for b in range(a.boot):
                    ch = ici([(draws[b, i], se0[i], i) for i in adm_idx])
                    picked.append(draws[b, ch[2]])
                base_pick = ici([(th0[i], se0[i], i) for i in adm_idx])
                sel_rows.append(dict(domain=d, seed=seed, eta=eta, rule="guard, selection-aware bootstrap",
                                     estimator=cands[base_pick[2]][0]["estimator"], bandwidth=cands[base_pick[2]][0]["bandwidth"],
                                     estimate=th0[base_pick[2]], se=float(np.std(picked, ddof=1)), truth=truth))
            print(f"[{d}] seed {seed} done, {(time.time() - t0) / 60:.1f} min", flush=True)
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    cr = pd.DataFrame(cand_rows)
    sr = pd.DataFrame(sel_rows)
    cr.to_csv(out, index=False)
    sr.to_csv(out.with_name(out.stem + "_selection.csv"), index=False)
    # summary
    lines = []
    lq = cr[cr.estimator == "TA-LQ"].copy()
    for se_col, est_col in [("se_s0", "est_s0"), ("se_med", "est_med")] + [(f"se_hac{L}", "est_s0") for L in a.hac]:
        cov = lq.assign(c=(lq[est_col] - lq.truth).abs() <= 1.96 * lq[se_col]).groupby("bandwidth").c.mean()
        lines.append(f"fixed TA-LQ coverage with {se_col:8s}: " + "  ".join(f"h={h:.2f}: {v:.3f}" for h, v in cov.items()))
    sr["err"] = sr.estimate - sr.truth
    summ = sr.groupby("rule").apply(lambda x: pd.Series(dict(rmse=np.sqrt((x.err ** 2).mean()),
                                                             coverage=((x.err.abs() <= 1.96 * x.se).mean()),
                                                             mean_width=(3.92 * x.se).mean())), include_groups=False)
    lines.append(summ.round(4).to_string())
    (out.with_name(out.stem + "_summary.txt")).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
