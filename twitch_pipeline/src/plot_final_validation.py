from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(description="Plot v17 final validation")
    p.add_argument("--summary", required=True)
    p.add_argument("--geometry", required=True)
    p.add_argument("--paired", required=True)
    p.add_argument("--outdir", default="results/figures_v17_50seed")
    return p.parse_args()


def main():
    args = parse_args()
    summary = pd.read_csv(args.summary)
    geom = pd.read_csv(args.geometry)
    paired = pd.read_csv(args.paired)
    out = Path(args.outdir); out.mkdir(parents=True, exist_ok=True)

    domains = [d for d in ["DE", "EN", "ES", "FR", "PT", "RU"] if d in set(summary["domain"])]
    rhos = sorted(summary["rho"].unique())
    methods = ["one_step", "oracle_shrinkage", "cov_eb_adaptive"]

    # Main validation: RMSE ratio relative to plugin, one panel per rho.
    fig, axes = plt.subplots(1, len(rhos), figsize=(5 * len(rhos), 4), sharey=True)
    if len(rhos) == 1:
        axes = [axes]
    x = np.arange(len(domains))
    for ax, rho in zip(axes, rhos):
        sub = summary[summary["rho"] == rho]
        plug = sub[sub["method"] == "plugin"].set_index("domain")["rmse"]
        for method in methods:
            ss = sub[sub["method"] == method].set_index("domain")
            y = np.array([ss.loc[d, "rmse"] / plug.loc[d] for d in domains])
            ax.plot(x, y, marker="o", label=method)
        ax.axhline(1.0, linewidth=1)
        ax.set_xticks(x, domains)
        ax.set_title(f"rho={rho:g}")
        ax.set_xlabel("Twitch domain")
    axes[0].set_ylabel("RMSE / plugin RMSE")
    axes[-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig4_final_validation_relative_rmse.pdf", bbox_inches="tight")
    fig.savefig(out / "fig4_final_validation_relative_rmse.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Oracle phase geometry across six domains at the frozen rho values.
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for d in domains:
        ss = geom[geom["domain"] == d].sort_values("rho")
        ax.plot(ss["rho"], ss["oracle_lambda"], marker="o", label=d)
    ax.set_xlabel("Outcome misspecification strength rho")
    ax.set_ylabel("Retrospective oracle lambda")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig3_oracle_lambda_confirmation.pdf", bbox_inches="tight")
    fig.savefig(out / "fig3_oracle_lambda_confirmation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Paired RMSE differences vs plugin for the two feasible estimators.
    ss = paired[(paired["reference"] == "plugin") & (paired["method"].isin(["one_step", "cov_eb_adaptive"]))].copy()
    fig, ax = plt.subplots(figsize=(9, 5))
    labels, y, lo, hi = [], [], [], []
    for row in ss.sort_values(["rho", "domain", "method"]).itertuples():
        labels.append(f"{row.domain} r{row.rho:g} {row.method}")
        y.append(row.paired_rmse_diff)
        lo.append(row.paired_rmse_diff - row.paired_rmse_diff_ci_low)
        hi.append(row.paired_rmse_diff_ci_high - row.paired_rmse_diff)
    pos = np.arange(len(y))
    ax.errorbar(pos, y, yerr=np.vstack([lo, hi]), fmt="o", capsize=2)
    ax.axhline(0.0, linewidth=1)
    ax.set_xticks(pos, labels, rotation=90, fontsize=7)
    ax.set_ylabel("Paired RMSE difference vs plugin")
    fig.tight_layout()
    fig.savefig(out / "paired_rmse_differences.pdf", bbox_inches="tight")
    fig.savefig(out / "paired_rmse_differences.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"saved final validation figures -> {out}")


if __name__ == "__main__":
    main()
