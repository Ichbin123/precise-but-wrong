#!/usr/bin/env python3
"""Finite-sample oracle local-constant vs local-linear benchmark.

This script uses the true structural response surface from the clean synthetic
DGP and the *realized* exposure distribution in each generated panel. It does
not train nuisance models. It isolates the smoothing-order mechanism on the
same ER/BA panels used by the frontier experiments.

Place this file under code/scripts/ and run it from code/.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterable, List

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.synthetic import generate_synthetic_panel  # noqa: E402
from src.data.overlap_policy import compute_overlap_policy_targets  # noqa: E402

GAP_SWEEP = [
    (0.40, 0.60),
    (0.30, 0.70),
    (0.25, 0.75),
    (0.20, 0.80),
    (0.10, 0.90),
    (0.05, 0.95),
]


def parse_num_list(text: str, cast=float) -> List:
    """Parse comma/space lists and inclusive integer ranges such as 42-61."""
    vals = []
    for tok in text.replace(",", " ").split():
        if cast is int and "-" in tok[1:]:
            a, b = tok.split("-", 1)
            vals.extend(range(int(a), int(b) + 1))
        else:
            vals.append(cast(tok))
    return vals


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


def local_poly(g: np.ndarray, y: np.ndarray, g0: float, h: float, order: int):
    if h <= 0:
        raise ValueError("bandwidth must be positive")
    u = (g - g0) / h
    k = np.exp(-0.5 * u * u)
    good = np.isfinite(g) & np.isfinite(y) & np.isfinite(k)
    g, y, u, k = g[good], y[good], u[good], k[good]
    if k.size == 0 or float(k.sum()) <= 1e-12:
        return np.nan, 0.0, np.inf, True

    ess = float(k.sum() ** 2 / max(float(np.square(k).sum()), 1e-12))
    if order == 0:
        return float(np.dot(k, y) / k.sum()), ess, 1.0, False

    s0 = float(k.sum())
    s1 = float(np.dot(k, u))
    s2 = float(np.dot(k, u * u))
    t0 = float(np.dot(k, y))
    t1 = float(np.dot(k * u, y))
    gram = np.array([[s0, s1], [s1, s2]], dtype=float)
    cond = float(np.linalg.cond(gram))
    den = s0 * s2 - s1 * s1
    scale = max(abs(s0 * s2), abs(s1 * s1), 1.0)
    if (not np.isfinite(cond)) or cond > 1e12 or abs(den) <= 1e-12 * scale:
        # Explicitly flag the fallback; do not silently report it as LL.
        est = float(t0 / s0)
        return est, ess, cond, True
    intercept = (s2 * t0 - s1 * t1) / den
    return float(intercept), ess, cond, False


def structural_mean(xsum: np.ndarray, a: float, g0: float, b_a: float, b_g: float, b_x: float):
    return float(sigmoid(b_a * a + b_g * g0 + b_x * xsum).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="YAML under configs/ or an absolute path")
    ap.add_argument("--label", required=True, help="graph label written to the CSV")
    ap.add_argument("--seeds", default="42-61")
    ap.add_argument("--bandwidths", default="0.02,0.05,0.10,0.20,0.30")
    ap.add_argument("--beta-spillover", type=float, default=0.9)
    ap.add_argument("--edge-prob", type=float, default=None)
    ap.add_argument("--graph-type", default=None)
    ap.add_argument("--orders", default="0,1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / "configs" / cfg_path.name
    cfg = yaml.safe_load(cfg_path.read_text())
    data = dict(cfg["data"])
    data["beta_spillover"] = float(args.beta_spillover)
    if args.edge_prob is not None:
        data["edge_prob"] = float(args.edge_prob)
    if args.graph_type is not None:
        data["graph_type"] = str(args.graph_type)

    seeds = parse_num_list(args.seeds, int)
    bws = parse_num_list(args.bandwidths, float)
    orders = parse_num_list(args.orders, int)
    if any(o not in (0, 1) for o in orders):
        raise SystemExit("--orders currently supports only 0 and 1")

    b_a = float(data["beta_treat"])
    b_g = float(data["beta_spillover"])
    b_x = float(data["beta_covariate"])
    rows = []

    for seed in seeds:
        panel = generate_synthetic_panel(data, seed=seed)
        mask = panel.mask.detach().cpu().numpy().astype(bool)
        g_matrix = panel.g.detach().cpu().numpy()
        xsum_matrix = panel.X.detach().cpu().numpy().sum(axis=2)
        g = g_matrix[mask].astype(float)
        xsum = xsum_matrix[mask].astype(float)
        sd_g = float(np.std(g, ddof=0))

        # True response surface evaluated at each cell's observed exposure.
        y_obs = {
            0: sigmoid(b_g * g + b_x * xsum),
            1: sigmoid(b_a + b_g * g + b_x * xsum),
        }

        for pi, (ql, qh) in enumerate(GAP_SWEEP):
            pcfg = {
                "name": f"gap{pi}",
                "enabled": True,
                "mode": "quantile_pair",
                "quantile_low": ql,
                "quantile_high": qh,
                "shift_delta": 0.0,
                "min_effective_delta": 0.005,
                "clip_eps": 0.02,
            }
            targets = compute_overlap_policy_targets(g_matrix, panel.mask.detach().cpu().numpy(), pcfg)
            lo = float(targets.metadata["support_low"])
            hi = float(targets.metadata["support_high"])
            gap = hi - lo

            truth = {
                "osate_a1": structural_mean(xsum, 1, hi, b_a, b_g, b_x)
                            - structural_mean(xsum, 1, lo, b_a, b_g, b_x),
                "osate_a0": structural_mean(xsum, 0, hi, b_a, b_g, b_x)
                            - structural_mean(xsum, 0, lo, b_a, b_g, b_x),
                "op_tate": structural_mean(xsum, 1, hi, b_a, b_g, b_x)
                           - structural_mean(xsum, 0, lo, b_a, b_g, b_x),
            }

            for h in bws:
                for order in orders:
                    fits = {}
                    ess_vals = []
                    cond_vals = []
                    fallbacks = []
                    for a in (0, 1):
                        for side, g0 in (("low", lo), ("high", hi)):
                            est, ess, cond, fallback = local_poly(g, y_obs[a], g0, h, order)
                            fits[(a, side)] = est
                            ess_vals.append(ess)
                            cond_vals.append(cond)
                            fallbacks.append(fallback)
                    estimates = {
                        "osate_a1": fits[(1, "high")] - fits[(1, "low")],
                        "osate_a0": fits[(0, "high")] - fits[(0, "low")],
                        "op_tate": fits[(1, "high")] - fits[(0, "low")],
                    }
                    row = {
                        "graph": args.label,
                        "seed": seed,
                        "beta_spillover": b_g,
                        "policy": f"gap{pi}",
                        "support_low": lo,
                        "support_high": hi,
                        "gap": gap,
                        "bandwidth": h,
                        "order": order,
                        "smoother": "local_constant" if order == 0 else "local_linear",
                        "sd_g": sd_g,
                        "rho": h / sd_g if sd_g > 0 else np.nan,
                        "delta_over_h": gap / h,
                        "kernel_ess_min": min(ess_vals),
                        "condition_number_max": max(cond_vals),
                        "fallback_any": int(any(fallbacks)),
                    }
                    for key in ("osate_a1", "osate_a0", "op_tate"):
                        est = float(estimates[key])
                        tru = float(truth[key])
                        row[f"{key}_estimate"] = est
                        row[f"{key}_truth"] = tru
                        row[f"{key}_bias"] = est - tru
                        row[f"{key}_recovery"] = est / tru if abs(tru) > 1e-12 else np.nan
                    rows.append(row)

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    summary = (
        df.groupby(["graph", "smoother", "bandwidth"], as_index=False)
          .agg(
              n_rows=("seed", "size"),
              n_seeds=("seed", "nunique"),
              rho_mean=("rho", "mean"),
              recovery_mean=("osate_a1_recovery", "mean"),
              recovery_sd=("osate_a1_recovery", "std"),
              abs_bias_mean=("osate_a1_bias", lambda s: float(np.mean(np.abs(s)))),
              ess_min_mean=("kernel_ess_min", "mean"),
              cond_max=("condition_number_max", "max"),
              fallback_rate=("fallback_any", "mean"),
          )
    )
    summary_path = out.with_name(out.stem + "_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"wrote {out} ({len(df)} rows)")
    print(f"wrote {summary_path} ({len(summary)} rows)")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
