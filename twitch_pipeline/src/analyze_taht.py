#!/usr/bin/env python3
"""TA-HT analysis (twitch_pipeline/src/analyze_taht.py): four-way table, weight mass, coverage decomposition.

Usage:
    python analyze_rerun.py RAW.csv [--selection SELECTION.csv] [--out DIR] [--taht-name TA-HT]

RAW (one row per domain x seed x eta x bandwidth x estimator) needs the columns
    estimator, bandwidth, estimate, se_cluster, domain, seed, eta, truth
and uses the TA-HT weight_sum_lo / weight_sum_hi columns written by --include-ta-ht (or ta_mass_*). SELECTION (optional) needs
    rule, estimator, bandwidth, estimate, se_cluster, domain, seed, eta, truth.
Only numpy, pandas and scipy are needed. Everything is descriptive Monte Carlo summary, no new fitting.

Effective mass. With shared target weights, TA-HT - plug-in = M(g_hi) c_LC(g_hi) - M(g_lo) c_LC(g_lo) and
TA-LC - plug-in = c_LC(g_hi) - c_LC(g_lo). The ratio
    M_eff = (TA-HT - plug-in) / (TA-LC - plug-in)
equals the common mass when M(g_hi) = M(g_lo), and is a weighted mixture of the two otherwise. It needs only the
stored estimates. When ta_mass_* columns exist, the exact outcome-free masses are reported as well.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

KEY = ["domain", "seed", "eta"]


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = {"estimator", "bandwidth", "estimate", "se_cluster", "domain", "seed", "eta", "truth"}
    miss = need - set(df.columns)
    if miss:
        raise SystemExit(f"{path}: missing columns {sorted(miss)}")
    df["err"] = df.estimate - df.truth
    df["se"] = df.se_cluster
    df["covd"] = (df.err.abs() <= 1.96 * df.se).astype(float)
    df["bandwidth"] = df.bandwidth.round(6)
    return df


def summarize(d: pd.DataFrame) -> pd.Series:
    return pd.Series(dict(n=len(d), mean_truth=d.truth.mean(), mean_estimate=d.estimate.mean(), bias=d.err.mean(),
                          rmse=np.sqrt((d.err ** 2).mean()), coverage=d.covd.mean(), mean_ci_width=(3.92 * d.se).mean()))


def cell_decomposition(d: pd.DataFrame) -> pd.Series:
    rows = []
    for _, g in d.groupby(["domain", "eta"]):
        b, sd, se = g.err.mean(), g.err.std(ddof=1), g.se.mean()
        if not np.isfinite(sd) or sd <= 0:
            continue
        rows.append(dict(se_over_sd=se / sd, bias_over_sd=b / sd, coverage=g.covd.mean(),
                         pred_cov=norm.cdf((1.96 * se - b) / sd) - norm.cdf((-1.96 * se - b) / sd),
                         pred_cov_if_unbiased=2 * norm.cdf(1.96 * se / sd) - 1))
    return pd.DataFrame(rows).mean()


def seed_block(d: pd.DataFrame) -> tuple[float, float, int]:
    blocks = d.groupby(["domain", "seed"]).covd.mean()
    return float(d.covd.mean()), float(blocks.std(ddof=1) / np.sqrt(len(blocks))), int(len(blocks))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("--selection", default=None)
    ap.add_argument("--out", default="rerun_analysis")
    ap.add_argument("--taht-name", default="TA-HT")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    raw = load(Path(a.raw))
    lines: list[str] = []

    def say(s: str = "") -> None:
        print(s)
        lines.append(s)

    pd.set_option("display.width", 220)
    say(f"rows={len(raw)} estimators={sorted(raw.estimator.unique())} bandwidths={sorted(raw.bandwidth.unique())} "
        f"domains={sorted(raw.domain.unique())} seeds={raw.seed.nunique()} etas={sorted(raw.eta.unique())}")

    # 1. four-way anchoring x normalization table
    four = ["TA-LC", a.taht_name, "OA-LC", "OA-HT", "plug-in"]
    tab = raw[raw.estimator.isin(four)].groupby(["bandwidth", "estimator"]).apply(summarize, include_groups=False)
    say("\n[1] Anchoring x normalization, pooled over domains, seeds and eta")
    say(tab.round(4).to_string())
    tab.to_csv(out / "1_fourway_by_bandwidth.csv")
    hmax = raw.bandwidth.max()
    dom = raw[raw.estimator.isin(four[:4]) & (raw.bandwidth == hmax)].groupby(["domain", "estimator"]).apply(
        summarize, include_groups=False)
    say(f"\n[1b] By network at h={hmax}")
    say(dom.round(4).to_string())
    dom.to_csv(out / "1b_fourway_by_network_hmax.csv")

    # 2. effective (and, if logged, exact) weight mass
    if a.taht_name in set(raw.estimator):
        wide = raw.pivot_table(index=KEY + ["bandwidth"], columns="estimator", values="estimate").reset_index()
        wide["den"] = wide["TA-LC"] - wide["plug-in"]
        wide["M_eff"] = (wide[a.taht_name] - wide["plug-in"]) / wide["den"]
        ok = wide[wide.den.abs() > 0.02]  # avoid near-zero denominators at small bandwidths
        meff = ok.groupby(["domain", "bandwidth"]).M_eff.describe(percentiles=[.25, .5, .75])[["count", "25%", "50%", "75%"]]
        say("\n[2] Effective weight mass M_eff = (TA-HT - plug-in)/(TA-LC - plug-in), configurations with |TA-LC - plug-in| > 0.02")
        say(meff.round(3).to_string())
        meff.to_csv(out / "2_effective_mass.csv")
        th = raw[raw.estimator == a.taht_name]
        mcols = next((c for c in (["ta_mass_lo", "ta_mass_hi"], ["weight_sum_lo", "weight_sum_hi"])
                      if set(c) <= set(raw.columns) and th[c[0]].notna().any()), None)
        if mcols:
            th = th.rename(columns=dict(zip(mcols, ["ta_mass_lo", "ta_mass_hi"])))
            raw = raw.drop(columns=[c for c in ["ta_mass_lo", "ta_mass_hi"] if c in raw.columns])
            raw = raw.merge(th[KEY + ["bandwidth", "ta_mass_lo", "ta_mass_hi"]].assign(estimator=a.taht_name),
                            on=KEY + ["bandwidth", "estimator"], how="left")
            m = raw[raw.estimator == a.taht_name].groupby(["domain", "bandwidth"])[["ta_mass_lo", "ta_mass_hi"]].mean()
            say("\n[2b] Exact outcome-free mass M(g) = mean_i omega_i(g) (logged by taht_patch.py)")
            say(m.round(3).to_string())
            m.to_csv(out / "2b_exact_mass.csv")
            mm = raw[raw.estimator == a.taht_name][KEY + ["bandwidth", "ta_mass_lo", "ta_mass_hi"]].merge(
                ok[KEY + ["bandwidth", "M_eff"]], on=KEY + ["bandwidth"])
            if len(mm) > 2:
                mm["M_avg"] = (mm.ta_mass_lo + mm.ta_mass_hi) / 2
                say(f"    corr(M_eff, mean exact mass) = {np.corrcoef(mm.M_eff, mm.M_avg)[0, 1]:.3f} over {len(mm)} configurations")
        pooled = ok[ok.bandwidth == hmax].M_eff
        pt = ok[ok.bandwidth == hmax].groupby("domain").M_eff.median()
        say(f"\n    effective-mass summary: at h={hmax}, the implied weight mass is {pooled.quantile(.25):.2f}-{pooled.quantile(.75):.2f} "
            f"(interquartile range over configurations); by network the median is {pt.min():.2f}-{pt.max():.2f} "
            f"(largest: {pt.idxmax()} {pt.max():.2f}).")

    # 3. coverage decomposition for fixed TA-LQ and, if given, the selection rules
    say("\n[3] Within-cell coverage decomposition (means over domain x eta cells)")
    rows = []
    for h in sorted(raw.bandwidth.unique()):
        d = raw[(raw.estimator == "TA-LQ") & (raw.bandwidth == h)]
        if len(d):
            rows.append(dict(what=f"fixed TA-LQ h={h}", **cell_decomposition(d).to_dict()))
    sel = None
    if a.selection:
        sel = load(Path(a.selection))
        for rule, d in sel.groupby("rule"):
            rows.append(dict(what=rule, **cell_decomposition(d).to_dict()))
    dec = pd.DataFrame(rows).set_index("what")
    say(dec.round(3).to_string())
    dec.to_csv(out / "3_coverage_decomposition.csv")

    if sel is not None and "design-guarded ICI" in set(sel.rule):
        g = sel[sel.rule == "design-guarded ICI"]
        say("\n[4] design-guarded ICI picks:")
        say((g.groupby(["estimator", "bandwidth"]).size() / len(g)).round(3).to_string())
        lq = raw[(raw.estimator == "TA-LQ") & (raw.bandwidth == hmax)].copy()
        pk = g[(g.estimator == "TA-LQ") & (g.bandwidth == hmax)][KEY].assign(picked=1)
        lq = lq.merge(pk, on=KEY, how="left").fillna({"picked": 0})
        lq["se_rel"] = lq.groupby(["domain", "eta"]).se.transform(lambda s: s / s.mean())
        if lq.picked.sum() and (1 - lq.picked).sum():
            say(f"\n[5] TA-LQ at h={hmax}: SE relative to cell mean when picked {lq[lq.picked == 1].se_rel.mean():.3f}, "
                f"not picked {lq[lq.picked == 0].se_rel.mean():.3f}; coverage picked {lq[lq.picked == 1].covd.mean():.3f}, "
                f"not picked {lq[lq.picked == 0].covd.mean():.3f}")
        say("\n[6] design-guarded ICI coverage by network (seed-block Monte Carlo SE):")
        for dname, d in g.groupby("domain"):
            c, se, nb = seed_block(d)
            say(f"    {dname}: {c:.3f} (MC SE {se:.3f}, {nb} blocks), mean CI width {(3.92 * d.se).mean():.3f}")
        c, se, nb = seed_block(g)
        say(f"    pooled: {c:.3f} (MC SE {se:.3f}, {nb} blocks)")
    (out / "rerun_numbers.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nwrote {out}/")


if __name__ == "__main__":
    main()
