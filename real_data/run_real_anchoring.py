#!/usr/bin/env python3
"""Seven corrections, the resolution guard, a design-based benchmark and placebo checks on real network data.

Usage: python real_data/run_real_anchoring.py --config real_data/cai2015.yaml [--out results/real_data]
Reuses the estimators of twitch_pipeline/src/bns/anchoring.py: plug-in, OA-HT, OA-LC, OA-LL, TA-LC, TA-LL, TA-LQ,
computed from one set of cross-fitted nuisances per split seed, with folds and standard errors clustered by `cluster`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "twitch_pipeline" / "src"))
from bns.anchoring import estimate_all, fit_shared_nuisance, select_rules  # noqa: E402


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".dta":
        return pd.read_stata(path, convert_categoricals=False)
    return pd.read_csv(path, sep="\t" if path.suffix.lower() in (".tab", ".tsv") else ",")


def build(cfg: dict, df: pd.DataFrame, outcome: str | None = None):
    bad = [k for k, v in cfg.items() if isinstance(v, str) and "CHANGE_ME" in v]
    if bad:
        raise SystemExit(f"fill in {bad} in the config (see describe_dataset.py)")
    if cfg.get("sample_query"):
        df = df.query(cfg["sample_query"])
    y = outcome or cfg["outcome"]
    covs = [c for c in cfg.get("covariates", []) if c != y]            # a placebo outcome is never its own predictor
    cats = [c for c in cfg.get("categorical_covariates", []) if c != y]
    need = [y, cfg["treatment"], cfg["exposure"], cfg["cluster"]] + covs + cats
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"columns not found: {missing}")
    df = df.dropna(subset=need).copy()
    G = df[cfg["exposure"]].astype(float).to_numpy()
    if G.min() < 0 or G.max() > 1:
        raise SystemExit(f"exposure must lie in [0, 1]; got [{G.min()}, {G.max()}]")
    A = (df[cfg["treatment"]] == cfg.get("treated_value", 1)).astype(int).to_numpy()
    num = df[covs].astype(float)
    num = (num - num.mean()) / num.std(ddof=0).replace(0, 1)
    cat = pd.get_dummies(df[cats].astype(str), drop_first=True, dtype=float)
    B = np.column_stack([num.to_numpy(), cat.to_numpy()]) if (num.shape[1] + cat.shape[1]) else np.zeros((len(df), 1))
    clusters = pd.factorize(df[cfg["cluster"]])[0]
    share = pd.Series(A).groupby(clusters).transform("mean").to_numpy()
    data = dict(Y=df[y].astype(float).to_numpy(), A=A, Gexp=G, B=B, Z=np.zeros((len(df), 1)),
                propensity_true=np.clip(share, 0.03, 0.97))
    return data, clusters, df


def run_split(data, clusters, cfg, arm, seed):
    nu = fit_shared_nuisance(data, clusters, a=int(arm), targets=(cfg["g_lo"], cfg["g_hi"]), n_folds=int(cfg["folds"]),
                             seed=int(seed), propensity="oracle" if cfg["propensity"] == "design" else "learned",
                             outcome_basis=cfg.get("outcome_basis", "default"))
    sd_g = float(np.std(data["Gexp"]))
    rows = []
    for h in cfg["bandwidths"]:
        for r in estimate_all(nu, clusters, g_lo=cfg["g_lo"], g_hi=cfg["g_hi"], h=float(h), clip=float(cfg.get("clip", 80.0))):
            r.update(arm=int(arm), split_seed=int(seed), sd_g=sd_g, rho_bw=float(h) / sd_g)
            rows.append(r)
    picks = select_rules(rows, qmax=int(cfg["qmax"]), delta=float(cfg["delta"]))
    for p in picks:
        p.update(arm=int(arm), split_seed=int(seed))
    return rows, picks


def median_aggregate(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Median over split seeds (Chernozhukov et al., 2018): estimate and median-adjusted standard error."""
    def agg(x):
        med = float(np.median(x.estimate))
        se = float(np.median(np.sqrt(x.se_cluster ** 2 + (x.estimate - med) ** 2)))
        return pd.Series(dict(estimate=med, se=se, lo=med - 1.96 * se, hi=med + 1.96 * se, splits=len(x)))
    return df.groupby(keys).apply(agg, include_groups=False).reset_index()


def benchmark(data, clusters, arm, delta):
    """Linear probability model within the arm with cluster fixed effects and covariates; CR1 cluster-robust SE."""
    m = data["A"] == arm
    y, g, X, c = data["Y"][m], data["Gexp"][m], data["B"][m], clusters[m]
    Z = np.column_stack([g, X])
    dm = lambda v: v - pd.DataFrame(v).groupby(c).transform("mean").to_numpy()
    Zt, yt = dm(Z.reshape(len(y), -1)), dm(y.reshape(-1, 1)).ravel()
    keep = Zt.std(axis=0) > 1e-12
    keep[0] = True
    Zt = Zt[:, keep]
    beta, *_ = np.linalg.lstsq(Zt, yt, rcond=None)
    e = yt - Zt @ beta
    bread = np.linalg.pinv(Zt.T @ Zt)
    meat = sum(np.outer(Zt[c == k].T @ e[c == k], Zt[c == k].T @ e[c == k]) for k in np.unique(c))
    G_, n_, k_ = len(np.unique(c)), len(yt), Zt.shape[1]
    V = bread @ meat @ bread * (G_ / (G_ - 1)) * ((n_ - 1) / (n_ - k_))
    return dict(arm=int(arm), coef=float(beta[0]), se_coef=float(np.sqrt(V[0, 0])), contrast=float(beta[0] * delta),
                se_contrast=float(np.sqrt(V[0, 0]) * delta), n=int(n_), clusters=int(G_))


def permute_within(G, strata, rng):
    Gp = G.copy()
    for s in np.unique(strata):
        idx = np.flatnonzero(strata == s)
        Gp[idx] = G[rng.permutation(idx)]
    return Gp


def headline(rows_df: pd.DataFrame, picks_df: pd.DataFrame, cfg: dict, arm: int) -> dict:
    ref = rows_df[(rows_df.arm == arm) & (rows_df.estimator == "OA-HT") & np.isclose(rows_df.bandwidth, cfg["reference_bandwidth"])]
    gd = picks_df[(picks_df.arm == arm) & (picks_df.rule == "design-guarded ICI")]
    return dict(oa_ht=float(np.median(ref.estimate)), oa_ht_se=float(np.median(ref.se_cluster)),
                guarded=float(np.median(gd.estimate)), guarded_se=float(np.median(gd.se_cluster)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", default=None, help="overrides data_file in the config")
    ap.add_argument("--out", default="results/real_data")
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    path = Path(a.data or cfg["data_file"]); path = path if path.is_absolute() else ROOT / path
    raw = load_table(path)
    data, clusters, df = build(cfg, raw)
    out = Path(a.out) / cfg["name"]; out = out if out.is_absolute() else ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    G = data["Gexp"]
    print(f"[{cfg['name']}] n={len(G)} clusters={len(np.unique(clusters))} treated share={data['A'].mean():.3f} "
          f"exposure quantiles (5,25,50,75,95%) = {np.round(np.quantile(G, [.05, .25, .5, .75, .95]), 3)} sd={G.std():.3f}")
    for h in cfg["bandwidths"]:
        print(f"   h={h:.2f}: rho={h / G.std():.2f}, kappa={(cfg['g_hi'] - cfg['g_lo']) / h:.2f}")

    rows, picks = [], []
    for arm in cfg["arms"]:
        for s in range(int(cfg["split_seeds"])):
            r, p = run_split(data, clusters, cfg, arm, 1000 + s)
            rows += r; picks += p
    rows_df, picks_df = pd.DataFrame(rows), pd.DataFrame(picks)
    rows_df.to_csv(out / "rows.csv", index=False); picks_df.to_csv(out / "picks.csv", index=False)
    est = median_aggregate(rows_df, ["arm", "estimator", "bandwidth"])
    mono = rows_df.groupby(["arm", "estimator", "bandwidth"])[["mono_err_q1", "mono_err_q2"]].median().reset_index()
    est = est.merge(mono, on=["arm", "estimator", "bandwidth"], how="left")
    est.to_csv(out / "estimates.csv", index=False)
    sel = median_aggregate(picks_df, ["arm", "rule"])
    sel.to_csv(out / "selection.csv", index=False)
    bench = [benchmark(data, clusters, arm, cfg["g_hi"] - cfg["g_lo"]) for arm in cfg["arms"]]
    (out / "benchmark.json").write_text(json.dumps(bench, indent=2))
    pd.set_option("display.width", 200)
    print(est.round(4).to_string(index=False))
    print(sel.round(4).to_string(index=False))
    print("benchmark (within-arm LPM, cluster FE, CR1):", json.dumps(bench))

    placebo = []
    for var in cfg.get("placebo_outcomes", []):
        pdata, pcl, _ = build(cfg, raw, outcome=var)
        pdata["Y"] = (pdata["Y"] - pdata["Y"].mean()) / (pdata["Y"].std() or 1.0)
        for arm in cfg["arms"]:
            r, p = run_split(pdata, pcl, cfg, arm, 1000)
            hd = headline(pd.DataFrame(r), pd.DataFrame(p), cfg, arm)
            placebo.append(dict(kind="placebo outcome", variable=var, arm=arm, **hd,
                                z_oa_ht=hd["oa_ht"] / hd["oa_ht_se"], z_guarded=hd["guarded"] / hd["guarded_se"]))
    reps = int(cfg.get("permutation", {}).get("reps", 0))
    if reps:
        cols = cfg["permutation"].get("strata") or [cfg["cluster"]]
        strata = pd.factorize(df[cols].astype(str).agg("|".join, axis=1))[0]
        rng = np.random.default_rng(2027)
        for arm in cfg["arms"]:
            obs = headline(rows_df[rows_df.split_seed == 1000], picks_df[picks_df.split_seed == 1000], cfg, arm)
            null = []
            for b in range(reps):
                pdata = dict(data); pdata["Gexp"] = permute_within(G, strata, rng)
                r, p = run_split(pdata, clusters, cfg, arm, 1000)
                null.append(headline(pd.DataFrame(r), pd.DataFrame(p), cfg, arm))
            nd = pd.DataFrame(null)
            for k in ["oa_ht", "guarded"]:
                pval = (1 + int((nd[k].abs() >= abs(obs[k])).sum())) / (1 + reps)
                placebo.append(dict(kind="exposure permutation", variable=k, arm=arm, observed=obs[k],
                                    null_sd=float(nd[k].std()), p_value=pval))
    if placebo:
        pl = pd.DataFrame(placebo); pl.to_csv(out / "placebo.csv", index=False)
        print(pl.round(3).to_string(index=False))
        po = pl[pl.kind == "placebo outcome"]
        if len(po):
            z = pd.concat([po.z_oa_ht, po.z_guarded]).abs()
            print(f"placebo outcomes: {int((z > 1.96).sum())} of {len(z)} |z| > 1.96 (about {0.05 * len(z):.1f} expected by chance)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
