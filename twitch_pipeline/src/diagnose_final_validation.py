from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bns.benchmark_utils import stable_seed
from bns.final_validation import (
    adaptive_vs_oracle_bootstrap, continuous_oracle_lambda, error_metrics,
    oracle_bootstrap_compare, paired_bootstrap_compare,
)


def parse_args():
    p = argparse.ArgumentParser(description="Diagnose v17 final validation")
    p.add_argument("--input", required=True)
    p.add_argument("--summary-output", default="results/final_validation_summary_v17_50seed.csv")
    p.add_argument("--paired-output", default="results/final_validation_paired_v17_50seed.csv")
    p.add_argument("--geometry-output", default="results/final_validation_geometry_v17_50seed.csv")
    p.add_argument("--macro-output", default="results/final_validation_macro_v17_50seed.csv")
    p.add_argument("--checks-output", default="results/final_validation_checks_v17_50seed.csv")
    p.add_argument("--bootstrap-reps", type=int, default=2000)
    p.add_argument("--alpha", type=float, default=0.05)
    return p.parse_args()


def _save(rows, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"saved {len(rows)} rows -> {path}")


def main():
    args = parse_args()
    df = pd.read_csv(args.input)
    if "status" in df:
        failed = int(np.sum(df["status"] != "ok"))
        if failed:
            print(f"warning: ignoring {failed} failed rows")
        df = df[df["status"] == "ok"].copy()
    required = {
        "domain", "role", "seed", "rho", "plugin_error", "correction_estimate",
        "one_step_error", "adaptive_error", "adaptive_lambda",
    }
    miss = required - set(df.columns)
    if miss:
        raise ValueError(f"missing required columns: {sorted(miss)}")
    if df.duplicated(["domain", "rho", "seed"]).any():
        raise ValueError("input has duplicate domain/rho/seed rows")

    summary_rows, paired_rows, geom_rows = [], [], []
    augmented = []
    for (dom, rho), g0 in df.groupby(["domain", "rho"], sort=True):
        g = g0.sort_values("seed").copy()
        pe = g["plugin_error"].to_numpy(float)
        c = g["correction_estimate"].to_numpy(float)
        oe = g["one_step_error"].to_numpy(float)
        ae = g["adaptive_error"].to_numpy(float)
        lam_oracle = continuous_oracle_lambda(pe, c)
        ore = pe + lam_oracle * c
        A = float(np.mean(pe * c)); B = float(np.mean(c * c))
        errors = {
            "plugin": pe,
            "one_step": oe,
            "oracle_shrinkage": ore,
            "cov_eb_adaptive": ae,
        }
        lambdas = {
            "plugin": np.zeros(len(g)),
            "one_step": np.ones(len(g)),
            "oracle_shrinkage": np.full(len(g), lam_oracle),
            "cov_eb_adaptive": g["adaptive_lambda"].to_numpy(float),
        }
        plugin_mse = float(np.mean(pe * pe))
        oracle_mse = float(np.mean(ore * ore))
        role = str(g["role"].iloc[0])

        for method, err in errors.items():
            m = error_metrics(err)
            mse = m["mse"]
            summary_rows.append({
                "domain": dom, "role": role, "rho": float(rho), "method": method,
                **m,
                "lambda_mean": float(np.mean(lambdas[method])),
                "lambda_sd": float(np.std(lambdas[method], ddof=1)) if len(g) > 1 else 0.0,
                "lambda_median": float(np.median(lambdas[method])),
                "rmse_change_vs_plugin_pct": float(100.0 * (m["rmse"] / np.sqrt(plugin_mse) - 1.0)) if plugin_mse > 0 else np.nan,
                "regret_mse_vs_oracle": float(mse - oracle_mse),
            })

        geom_rows.append({
            "domain": dom, "role": role, "rho": float(rho), "n": int(len(g)),
            "A": A, "B": B, "oracle_lambda": float(lam_oracle),
            "plugin_rmse": float(np.sqrt(plugin_mse)),
            "one_step_rmse": float(np.sqrt(np.mean(oe * oe))),
            "oracle_rmse": float(np.sqrt(oracle_mse)),
            "adaptive_rmse": float(np.sqrt(np.mean(ae * ae))),
            "adaptive_lambda_mean": float(np.mean(g["adaptive_lambda"])),
            "adaptive_lambda_median": float(np.median(g["adaptive_lambda"])),
            "oracle_interior": int(1e-10 < lam_oracle < 1.0 - 1e-10),
            "oracle_beats_plugin": int(oracle_mse < plugin_mse - 1e-15),
            "oracle_beats_one_step": int(oracle_mse < float(np.mean(oe * oe)) - 1e-15),
            "oracle_gain_vs_plugin_pct_mse": float(100.0 * (1.0 - oracle_mse / plugin_mse)) if plugin_mse > 0 else np.nan,
            "adaptive_gain_vs_plugin_pct_mse": float(100.0 * (1.0 - np.mean(ae * ae) / plugin_mse)) if plugin_mse > 0 else np.nan,
            "adaptive_regret_mse": float(np.mean(ae * ae) - oracle_mse),
            "mean_adaptive_A_hat": float(np.mean(g["adaptive_A_hat"])) if "adaptive_A_hat" in g else np.nan,
            "mean_adaptive_B_hat": float(np.mean(g["adaptive_B_hat"])) if "adaptive_B_hat" in g else np.nan,
            "max_crn_epsilon_diff": float(np.max(g["crn_epsilon_maxdiff"])) if "crn_epsilon_maxdiff" in g else np.nan,
        })

        for method in ("one_step", "oracle_shrinkage", "cov_eb_adaptive"):
            seed = stable_seed("v17_paired_bootstrap", dom, int(round(float(rho) * 1000)), method)
            if method == "oracle_shrinkage":
                b = oracle_bootstrap_compare(
                    pe, c, reps=args.bootstrap_reps, seed=seed, alpha=args.alpha,
                )
            else:
                b = paired_bootstrap_compare(
                    errors[method], pe, reps=args.bootstrap_reps, seed=seed, alpha=args.alpha,
                )
                b["oracle_lambda_refit_in_bootstrap"] = 0
            paired_rows.append({
                "domain": dom, "role": role, "rho": float(rho), "method": method,
                "reference": "plugin", "n": int(len(g)), **b,
            })
        # Adaptive-vs-oracle comparison re-fits the retrospective oracle in each resample.
        seed = stable_seed("v17_paired_bootstrap", dom, int(round(float(rho) * 1000)), "adaptive_vs_oracle")
        b = adaptive_vs_oracle_bootstrap(
            ae, pe, c, reps=args.bootstrap_reps, seed=seed, alpha=args.alpha,
        )
        paired_rows.append({
            "domain": dom, "role": role, "rho": float(rho), "method": "cov_eb_adaptive",
            "reference": "oracle_shrinkage", "n": int(len(g)), **b,
        })

        for i, row in g.iterrows():
            augmented.append({
                "domain": dom, "rho": float(rho), "seed": int(row["seed"]),
                "oracle_lambda": float(lam_oracle),
                "oracle_error": float(row["plugin_error"] + lam_oracle * row["correction_estimate"]),
            })

    summary = pd.DataFrame(summary_rows)
    geometry = pd.DataFrame(geom_rows)
    paired = pd.DataFrame(paired_rows)

    macro_rows = []
    for (rho, method), g in summary.groupby(["rho", "method"], sort=True):
        vals = g["rmse"].to_numpy(float)
        plugin = summary[(summary["rho"] == rho) & (summary["method"] == "plugin")].set_index("domain")["rmse"]
        diffs = np.array([row.rmse - plugin.loc[row.domain] for row in g.itertuples()], dtype=float)
        macro_rows.append({
            "rho": float(rho), "method": method, "domains": int(len(g)),
            "mean_domain_rmse": float(np.mean(vals)),
            "median_domain_rmse": float(np.median(vals)),
            "mean_domain_rmse_diff_vs_plugin": float(np.mean(diffs)),
            "mean_domain_rmse_change_vs_plugin_pct": float(np.mean(g["rmse_change_vs_plugin_pct"])),
            "domains_lower_rmse_than_plugin": int(np.sum(diffs < -1e-15)),
            "mean_regret_mse_vs_oracle": float(np.mean(g["regret_mse_vs_oracle"])),
            "mean_lambda": float(np.mean(g["lambda_mean"])),
        })

    checks_rows = []
    for rho, g in geometry.groupby("rho", sort=True):
        checks_rows.append({
            "rho": float(rho), "domains": int(len(g)),
            "domains_plugin_beats_one_step": int(np.sum(g["plugin_rmse"] < g["one_step_rmse"])),
            "domains_oracle_interior": int(np.sum(g["oracle_interior"] == 1)),
            "domains_oracle_beats_both_endpoints": int(np.sum((g["oracle_rmse"] < g["plugin_rmse"]) & (g["oracle_rmse"] < g["one_step_rmse"]))),
            "domains_adaptive_beats_plugin": int(np.sum(g["adaptive_rmse"] < g["plugin_rmse"])),
            "mean_oracle_lambda": float(np.mean(g["oracle_lambda"])),
            "mean_oracle_gain_vs_plugin_pct_mse": float(np.mean(g["oracle_gain_vs_plugin_pct_mse"])),
            "mean_adaptive_gain_vs_plugin_pct_mse": float(np.mean(g["adaptive_gain_vs_plugin_pct_mse"])),
            "mean_adaptive_regret_mse": float(np.mean(g["adaptive_regret_mse"])),
            "max_crn_epsilon_diff": float(np.nanmax(g["max_crn_epsilon_diff"])),
        })

    _save(summary_rows, args.summary_output)
    _save(paired_rows, args.paired_output)
    _save(geom_rows, args.geometry_output)
    _save(macro_rows, args.macro_output)
    _save(checks_rows, args.checks_output)


if __name__ == "__main__":
    main()
