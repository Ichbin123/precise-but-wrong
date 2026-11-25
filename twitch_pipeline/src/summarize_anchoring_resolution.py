"""Summaries, LaTeX tables and a figure for the anchoring x order x bandwidth experiment.

Also verifies that the observation-anchored HT estimator at h = 0.12 (oracle
propensity, default basis) reproduces the frozen v17 one-step estimates.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ORDER = ["plug-in", "OA-HT", "OA-LC", "OA-LL", "TA-LC", "TA-LL", "TA-LQ"]
LABEL = {"plug-in": "plug-in", "OA-HT": "OA, HT (one-step)", "OA-LC": "OA, local constant",
         "OA-LL": "OA, local linear", "TA-LC": "TA, local constant", "TA-LL": "TA, local linear",
         "TA-LQ": "TA, local quadratic"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/anchoring_resolution_raw.csv")
    p.add_argument("--selection", default="results/anchoring_resolution_selection.csv")
    p.add_argument("--v17", default="results/final_validation_audit_v17_50seed.csv")
    p.add_argument("--outdir", default="results/anchoring_summary")
    p.add_argument("--paper-tables", default=None, help="optional directory to copy LaTeX tables into")
    p.add_argument("--tag", default="", help="suffix for robustness variants, e.g. _learned_spline")
    return p.parse_args()


def f2(x):
    s = f"{x:.2f}"
    return s[1:] if s.startswith("0.") else ("$-$" + s[2:] if s.startswith("-0.") else s.replace("-", "$-$"))


def f4(x):
    s = f"{x:.4f}"
    return s[1:] if s.startswith("0.") else ("$-$" + s[2:] if s.startswith("-0.") else s)


def main():
    a = parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(a.input)
    d["recovery"] = d["estimate"] / d["truth"]
    d["sq"] = d["error"] ** 2

    summ = (d.groupby(["eta", "estimator", "bandwidth"])
              .agg(recovery=("recovery", "mean"), rmse=("sq", lambda s: float(np.sqrt(np.mean(s)))),
                   coverage=("covered", "mean"), mono1=("mono_err_q1", "mean"), mono2=("mono_err_q2", "mean"),
                   cond=("condition", "median"))
              .reset_index())
    summ.to_csv(out / f"anchoring_summary{a.tag}.csv", index=False)
    per_dom = (d.groupby(["eta", "domain", "estimator", "bandwidth"])
                 .agg(recovery=("recovery", "mean"), rmse=("sq", lambda s: float(np.sqrt(np.mean(s)))),
                      coverage=("covered", "mean"))
                 .reset_index())
    per_dom.to_csv(out / f"anchoring_by_domain{a.tag}.csv", index=False)

    hs = [h for h in (0.05, 0.12, 0.30) if h in set(d["bandwidth"].round(4))]
    etas = sorted(d["eta"].unique())
    show_etas = [e for e in (1.0, 6.0) if e in etas] or etas[:2]
    lines = [r"\begin{tabular}{l" + "cc" * len(hs) * len(show_etas) + "}", r"\toprule"]
    head = " & ".join([rf"\multicolumn{{{2 * len(hs)}}}{{c}}{{$\eta={e:g}$}}" for e in show_etas])
    lines.append(" & " + head + r" \\")
    sub = " & ".join([rf"\multicolumn{{2}}{{c}}{{$h={h:.2f}$}}" for _ in show_etas for h in hs])
    lines.append(" & " + sub + r" \\")
    lines.append("Estimator & " + " & ".join(["rec.", "RMSE"] * len(hs) * len(show_etas)) + r" \\")
    lines.append(r"\midrule")
    for est in ORDER:
        cells = []
        for e in show_etas:
            for h in hs:
                r = summ[(summ.eta == e) & (summ.estimator == est) & (np.isclose(summ.bandwidth, h))]
                cells += [f2(r.recovery.iloc[0]), f4(r.rmse.iloc[0])] if len(r) else ["--", "--"]
        lines.append(LABEL[est] + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / f"tab_twitch_resolution{a.tag}.tex").write_text("\n".join(lines) + "\n")

    sel = pd.read_csv(a.selection)
    sel["sq"] = sel["error"] ** 2
    ss = (sel.groupby(["eta", "rule"])
            .agg(rmse=("sq", lambda s: float(np.sqrt(np.mean(s)))), coverage=("covered", "mean"),
                 lc_share=("estimator", lambda s: float(np.mean(s == "TA-LC"))))
            .reset_index())
    ss.to_csv(out / f"anchoring_selection_summary{a.tag}.csv", index=False)
    rules = ["naive ICI", "Gaussian-guarded ICI", "design-guarded ICI"]
    lines = [r"\begin{tabular}{l" + "ccc" * len(etas) + "}", r"\toprule",
             " & " + " & ".join([rf"\multicolumn{{3}}{{c}}{{$\eta={e:g}$}}" for e in etas]) + r" \\",
             "Rule & " + " & ".join(["RMSE", "cover.", "LC (\\%)"] * len(etas)) + r" \\", r"\midrule"]
    for rule in rules:
        cells = []
        for e in etas:
            r = ss[(ss.eta == e) & (ss.rule == rule)]
            cells += [f4(r.rmse.iloc[0]), f2(r.coverage.iloc[0]), f"{100 * r.lc_share.iloc[0]:.0f}"]
        lines.append(rule + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / f"tab_twitch_selection{a.tag}.tex").write_text("\n".join(lines) + "\n")

    # figure: recovery vs bandwidth, eta = 1 (median across domains, min-max band)
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8})
    fig, axes = plt.subplots(1, len(show_etas), figsize=(6.75, 1.9), squeeze=False)
    cols = {"TA-LC": "#1b6ca8", "TA-LL": "#c0392b", "TA-LQ": "#2e8b57", "OA-HT": "0.2", "plug-in": "#7d3c98"}
    for ax, e in zip(axes[0], show_etas):
        for est, c in cols.items():
            x = per_dom[(per_dom.eta == e) & (per_dom.estimator == est)]
            band = x.groupby("bandwidth").recovery.agg(["min", "max", "median"])
            ax.fill_between(band.index, band["min"], band["max"], color=c, alpha=0.15, lw=0)
            ax.plot(band.index, band["median"], marker="o", ms=3, color=c, label=LABEL[est])
        ax.axhline(1.0, color="0.4", ls=":", lw=0.8)
        ax.set_xlabel("bandwidth $h$")
        ax.set_ylabel("estimate / truth")
        ax.set_title(f"$\\eta={e:g}$")
    axes[0][0].legend(fontsize=6.5, frameon=False, loc="lower left")
    fig.savefig(out / f"fig_twitch_resolution{a.tag}.pdf", bbox_inches="tight")
    fig.savefig(out / f"fig_twitch_resolution{a.tag}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # consistency with the frozen v17 one-step
    check = {"v17_rows_matched": 0, "v17_max_abs_diff": float("nan")}
    v17p = Path(a.v17)
    real_data = ("synthetic" not in d.columns) or (not bool(d["synthetic"].any()))
    if real_data and v17p.exists() and (d["propensity"].iloc[0] == "oracle") and (d["outcome_basis"].iloc[0] == "default"):
        v = pd.read_csv(v17p).rename(columns={"rho": "eta"})
        x = d[(d.estimator == "OA-HT") & np.isclose(d.bandwidth, 0.12)]
        m = x.merge(v[["domain", "seed", "eta", "one_step_estimate"]], on=["domain", "seed", "eta"])
        if len(m):
            check = {"v17_rows_matched": int(len(m)),
                     "v17_max_abs_diff": float(np.max(np.abs(m.estimate - m.one_step_estimate)))}
    pd.DataFrame([check]).to_csv(out / f"v17_consistency{a.tag}.csv", index=False)
    print("v17 consistency:", check)

    if a.paper_tables:
        dst = Path(a.paper_tables)
        dst.mkdir(parents=True, exist_ok=True)
        for f in [f"tab_twitch_resolution{a.tag}.tex", f"tab_twitch_selection{a.tag}.tex"]:
            (dst / f).write_text((out / f).read_text())
        for f in [f"fig_twitch_resolution{a.tag}.pdf", f"fig_twitch_resolution{a.tag}.png"]:
            (dst.parent / "figures").mkdir(parents=True, exist_ok=True)
            (dst.parent / "figures" / f).write_bytes((out / f).read_bytes())
    print(summ[np.isclose(summ.bandwidth, 0.12)].round(4).to_string(index=False))
    print(ss.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
