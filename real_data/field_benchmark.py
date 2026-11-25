#!/usr/bin/env python3
"""E4: design-based references for the field experiment (Cai, de Janvry and Sadoulet, 2015).

(a) Stratified exact-match contrast. Exposure is discrete and randomized within village x number of friends named, so
    within each such stratum the mean outcome at G = g_hi minus the mean at G = g_lo (own arm a) is design-unbiased for
    the stratum contrast. Strata are weighted by their number of eligible households; the share of arm-a households
    in strata that contain both levels is reported (positivity). Village-cluster bootstrap SE.
(b) The same contrast by OLS with stratum fixed effects and the covariates of the config, CR1 SE clustered by village.
(c) Optional assignment-based conditional randomization test (an assignment-level sensitivity test): the focal
    (second-round) households keep their own assignment; the intensive-session labels of first-round households are
    re-randomized within village (counts preserved), each focal household's exposure is recomputed from its named
    friends, and statistic (a) is recomputed. Sharp null: focal outcomes do not depend on others' assignments.
    Needs --households (hh_id, village, delay, intensive) and --links (hh_id, friend_id); the analysis file must
    carry the household id (--id-col). Confirm the original randomization protocol before relying on (c).

Usage (from the archive root):
    python real_data/field_benchmark.py --config real_data/cai2015.yaml [--strata village network_obs] [--boot 2000] \
        [--households hh.csv --links links.csv --id-col id --reps 2000] [--out results/field_benchmark]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import sparse

ROOT_GUESS = Path(__file__).resolve().parent


def stratified_contrast(y, g, strata, g_lo, g_hi, tol=1e-9):
    hi, lo = np.abs(g - g_hi) < tol, np.abs(g - g_lo) < tol
    df = pd.DataFrame(dict(y=y, hi=hi, lo=lo, s=strata))
    df = df[df.hi | df.lo]
    st = df.groupby("s").agg(n_hi=("hi", "sum"), n_lo=("lo", "sum"))
    ok = st[(st.n_hi > 0) & (st.n_lo > 0)].index
    d = df[df.s.isin(ok)]
    if d.empty:
        return np.nan, 0, 0
    m_hi = d[d.hi].groupby("s").y.mean()
    m_lo = d[d.lo].groupby("s").y.mean()
    w = d.groupby("s").size()
    diff = (m_hi - m_lo).reindex(w.index)
    return float(np.average(diff, weights=w)), int(len(d)), int(len(ok))


def cr1_ols(y, X, cl):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    bread = np.linalg.pinv(X.T @ X)
    meat = sum(np.outer(X[cl == k].T @ e[cl == k], X[cl == k].T @ e[cl == k]) for k in np.unique(cl))
    G, n, k = len(np.unique(cl)), len(y), np.linalg.matrix_rank(X)
    V = bread @ meat @ bread * (G / (G - 1)) * ((n - 1) / (n - k))
    return float(beta[0]), float(np.sqrt(V[0, 0]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", default=None, help="archive root containing real_data/ (default: guessed)")
    ap.add_argument("--strata", nargs="+", default=None, help="default: permutation strata of the config")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--households", default=None)
    ap.add_argument("--links", default=None)
    ap.add_argument("--id-col", default="id")
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--out", default="results/field_benchmark")
    a = ap.parse_args()
    root = Path(a.root) if a.root else next((p for p in [Path.cwd(), *Path.cwd().parents] if (p / "real_data").exists()), Path.cwd())
    sys.path.insert(0, str(root / "real_data"))
    sys.path.insert(0, str(root / "twitch_pipeline" / "src"))
    from run_real_anchoring import build, load_table  # noqa: E402

    cfg = yaml.safe_load(Path(a.config).read_text())
    path = Path(cfg["data_file"])
    path = path if path.is_absolute() else root / path
    raw = load_table(path)
    data, clusters, df = build(cfg, raw)
    strata_cols = a.strata or cfg.get("permutation", {}).get("strata") or [cfg["cluster"]]
    strata = pd.factorize(df[strata_cols].astype(str).agg("|".join, axis=1))[0]
    g_lo, g_hi = float(cfg["g_lo"]), float(cfg["g_hi"])
    rng = np.random.default_rng(2027)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for arm in cfg["arms"]:
        m = data["A"] == arm
        y, g, s, cl, B = data["Y"][m], data["Gexp"][m], strata[m], clusters[m], data["B"][m]
        est, n_used, n_strata = stratified_contrast(y, g, s, g_lo, g_hi)
        # village-cluster bootstrap
        ucl = np.unique(cl)
        idx_by = {k: np.flatnonzero(cl == k) for k in ucl}
        boots = []
        for _ in range(a.boot):
            pick = rng.choice(ucl, size=len(ucl), replace=True)
            ii = np.concatenate([idx_by[k] for k in pick])
            # relabel strata per draw so duplicated villages stay separate strata
            rep = np.concatenate([np.full(len(idx_by[k]), j) for j, k in enumerate(pick)])
            bs = pd.factorize(pd.Series(s[ii]).astype(str) + "|" + pd.Series(rep).astype(str))[0]
            boots.append(stratified_contrast(y[ii], g[ii], bs, g_lo, g_hi)[0])
        se_boot = float(np.nanstd(boots, ddof=1))
        # stratum fixed effects + covariates
        keep = (np.abs(g - g_hi) < 1e-9) | (np.abs(g - g_lo) < 1e-9)
        D = (np.abs(g[keep] - g_hi) < 1e-9).astype(float)
        FE = pd.get_dummies(pd.Series(s[keep]).astype(str), drop_first=True, dtype=float).to_numpy()
        X = np.column_stack([D, FE, B[keep], np.ones(keep.sum())])
        coef, se_ols = cr1_ols(y[keep], X, cl[keep])
        row = dict(arm=int(arm), contrast=f"m({g_hi}) - m({g_lo})", exact_match=est, exact_match_se_boot=se_boot,
                   fe_ols=coef, fe_ols_se=se_ols, n_arm=int(m.sum()), n_used=n_used, strata_used=n_strata,
                   share_in_support=n_used / max(int(m.sum()), 1))
        # (c) conditional randomization test
        if a.households and a.links:
            hh = pd.read_csv(a.households)
            ln = pd.read_csv(a.links)
            first = hh[hh.delay == 0].reset_index(drop=True)
            pos = {h: i for i, h in enumerate(first.hh_id)}
            focal_ids = df.loc[m, a.id_col].to_numpy()
            fpos = {h: i for i, h in enumerate(focal_ids)}
            named = ln.groupby("hh_id").size().reindex(focal_ids).fillna(0).to_numpy()
            lk = ln[ln.hh_id.isin(fpos) & ln.friend_id.isin(pos)]
            F = sparse.csr_matrix((np.ones(len(lk)), (lk.hh_id.map(fpos), lk.friend_id.map(pos))),
                                  shape=(len(focal_ids), len(first)))
            lab = first.intensive.to_numpy().astype(float)
            g_obs = np.divide(F @ lab, named, out=np.zeros(len(named)), where=named > 0)
            row["exposure_rebuild_max_abs_diff"] = float(np.max(np.abs(g_obs - g)))
            vill = first.village.to_numpy()
            groups = [np.flatnonzero(vill == v) for v in np.unique(vill)]
            null = []
            for _ in range(a.reps):
                perm = lab.copy()
                for ix in groups:
                    perm[ix] = lab[rng.permutation(ix)]
                gp = np.divide(F @ perm, named, out=np.zeros(len(named)), where=named > 0)
                null.append(stratified_contrast(y, gp, s, g_lo, g_hi)[0])
            null = np.array(null)
            ok = np.isfinite(null)
            row["randomization_p"] = float((1 + np.sum(np.abs(null[ok]) >= abs(est))) / (1 + ok.sum()))
            row["randomization_reps_used"] = int(ok.sum())
        res.append(row)
        print(json.dumps(row, indent=2))
    pd.DataFrame(res).to_csv(out / "field_benchmark.csv", index=False)
    print(f"wrote {out / 'field_benchmark.csv'}")


if __name__ == "__main__":
    main()
