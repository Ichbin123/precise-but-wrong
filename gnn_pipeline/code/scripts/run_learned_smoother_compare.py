#!/usr/bin/env python3
"""Paired learned-DR local-constant versus local-linear experiment.

Each invocation trains the nuisance models once.  The same cross-fitted
predictions, residuals, inverse-density weights, policy targets and bootstrap
node resamples are then aggregated with both smoother orders.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.synthetic import generate_synthetic_panel
from src.estimators.dr_estimator import run_dr_dgnn

DENSE_G_LEVELS = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
GAP_SWEEP = [
    (0.40, 0.60),
    (0.30, 0.70),
    (0.25, 0.75),
    (0.20, 0.80),
    (0.10, 0.90),
    (0.05, 0.95),
]
Z95 = 1.959963984540054


def _deep_set(cfg: dict, path: str, value: str) -> None:
    keys = path.split(".")
    cur = cfg
    for key in keys[:-1]:
        cur = cur.setdefault(key, {})
    v: object = value
    if value.lower() in ("true", "false"):
        v = value.lower() == "true"
    else:
        try:
            v = int(value)
        except ValueError:
            try:
                v = float(value)
            except ValueError:
                pass
    cur[keys[-1]] = v


def _policy_grid(limit: int | None = None) -> List[dict]:
    pairs = GAP_SWEEP if limit is None else GAP_SWEEP[:max(1, int(limit))]
    return [
        {
            "name": f"gap{i}",
            "enabled": True,
            "mode": "quantile_pair",
            "quantile_low": float(ql),
            "quantile_high": float(qh),
            "shift_delta": 0.0,
            "min_effective_delta": 0.005,
        }
        for i, (ql, qh) in enumerate(pairs)
    ]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _oracle_policy_truth(panel, data_cfg: dict, metadata: dict) -> Dict[str, float]:
    lo = float(metadata["support_low"])
    hi = float(metadata["support_high"])
    beta_a = float(data_cfg["beta_treat"])
    beta_g = float(data_cfg["beta_spillover"])
    beta_x = float(data_cfg["beta_covariate"])
    x_sum = np.asarray(panel.X, dtype=np.float64).sum(axis=2).reshape(-1)
    lin = beta_x * x_sum
    y_a1_hi = _sigmoid(beta_a + beta_g * hi + lin)
    y_a1_lo = _sigmoid(beta_a + beta_g * lo + lin)
    y_a0_hi = _sigmoid(beta_g * hi + lin)
    y_a0_lo = _sigmoid(beta_g * lo + lin)
    return {
        "OSATE_a1": float(np.mean(y_a1_hi - y_a1_lo)),
        "OSATE_a0": float(np.mean(y_a0_hi - y_a0_lo)),
        "OP_TATE": float(np.mean(y_a1_hi - y_a0_lo)),
    }


def _finite(x, default=float("nan")) -> float:
    try:
        value = float(x)
    except (TypeError, ValueError):
        return float(default)
    return value


def _row_from_result(
    *, graph: str, tag: str, seed: int, bandwidth: float, sd_g: float,
    policy: str, estimand: str, smoother: str, result: dict,
    truth: float, metadata: dict,
) -> dict:
    estimate = _finite(result.get("dr"))
    se = _finite(result.get("se_dr"))
    bias = estimate - truth if math.isfinite(estimate) and math.isfinite(truth) else float("nan")
    recovery = estimate / truth if math.isfinite(bias) and abs(truth) > 1e-12 else float("nan")
    cover95 = float(abs(bias) <= Z95 * se) if math.isfinite(bias) and math.isfinite(se) else float("nan")
    gap = _finite(metadata.get("support_high")) - _finite(metadata.get("support_low"))
    return {
        "graph": graph,
        "tag": tag,
        "seed": seed,
        "bandwidth": bandwidth,
        "sd_g": sd_g,
        "rho": bandwidth / sd_g if sd_g > 0 else float("nan"),
        "policy": policy,
        "estimand": estimand,
        "smoother": smoother,
        "support_low": _finite(metadata.get("support_low")),
        "support_high": _finite(metadata.get("support_high")),
        "gap": gap,
        "delta_over_h": gap / bandwidth if bandwidth > 0 else float("nan"),
        "estimate": estimate,
        "se": se,
        "g_comp": _finite(result.get("g_comp")),
        "truth": truth,
        "bias": bias,
        "abs_bias": abs(bias) if math.isfinite(bias) else float("nan"),
        "recovery": recovery,
        "cover95": cover95,
        "n_eff": _finite(result.get("n_eff")),
        "fallback": bool(result.get("fallback", False)),
        "ll_fallback": bool(result.get("ll_fallback", False)),
        "ll_condition_number": _finite(result.get("ll_condition_number")),
        "ll_signed_weight_ess_high": _finite(result.get("ll_signed_weight_ess_high")),
        "ll_signed_weight_ess_low": _finite(result.get("ll_signed_weight_ess_low")),
        "ll_negative_weight_fraction_high": _finite(result.get("ll_negative_weight_fraction_high")),
        "ll_negative_weight_fraction_low": _finite(result.get("ll_negative_weight_fraction_low")),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--graph", required=True, choices=["ba", "er_dense", "er_sparse"])
    p.add_argument("--seed", required=True, type=int)
    p.add_argument("--tag", required=True)
    p.add_argument("--out-dir", default="outputs/learned_smoother_compare")
    p.add_argument("--set", nargs="*", default=[])
    p.add_argument("--policy-limit", type=int, default=None, help="debug only: run the first K policies")
    p.add_argument("--date-grid", default=None, help="debug only: comma-separated exposure levels")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg.setdefault("experiment", {})["seed"] = int(args.seed)
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set entries must be key=value, got {item!r}")
        key, value = item.split("=", 1)
        _deep_set(cfg, key, value)

    grid = list(DENSE_G_LEVELS) if args.date_grid is None else [float(x) for x in args.date_grid.split(",")]
    est = cfg.setdefault("estimator", {})
    est["exposure_levels"] = grid
    est.setdefault("overlap_policy", {})["enabled"] = False
    est["overlap_policy_grid"] = _policy_grid(args.policy_limit)
    est["sate_g_high"] = max(grid)
    est["sate_g_low"] = min(grid)
    est["tate_g_treat"] = max(grid)
    est["tate_g_ctrl"] = min(grid)
    est["smoother"] = "local_constant"
    est["compare_smoothers"] = True
    est["use_hajek"] = True
    est["use_hajek_for_sate"] = True
    est.setdefault("local_linear", {})
    est["local_linear"].setdefault("condition_max", 1.0e8)
    est["local_linear"].setdefault("ridge", 1.0e-10)
    est["local_linear"].setdefault("fallback_to_constant", True)

    data = cfg.setdefault("data", {})
    data["exposure_levels"] = grid
    data["sate_pair"] = [max(grid), min(grid)]
    data["tate_pair"] = [max(grid), min(grid)]

    bandwidth = float(est["kernel_bandwidth"])
    panel = generate_synthetic_panel(data, seed=args.seed)
    valid = np.asarray(panel.mask, dtype=bool)
    g_obs = np.asarray(panel.g, dtype=np.float64)[valid]
    sd_g = float(np.std(g_obs))
    estimates = run_dr_dgnn(panel, cfg)

    rows: List[dict] = []
    for flat_key, packed in estimates.POLICY.items():
        if "__" in flat_key:
            policy, estimand = flat_key.rsplit("__", 1)
        else:
            policy, estimand = "primary", flat_key
        metadata = dict(packed.get("policy_metadata", {}) or {})
        if not metadata:
            # Metadata is stored inside each paired result.
            comparison = packed.get("smoother_comparison", {})
            if comparison:
                metadata = dict(next(iter(comparison.values())).get("policy_metadata", {}) or {})
        oracle = _oracle_policy_truth(panel, data, metadata)
        truth = float(oracle[estimand])
        comparison = packed.get("smoother_comparison", {})
        if set(comparison) != {"local_constant", "local_linear"}:
            raise RuntimeError(f"missing paired smoother results for {flat_key}: {comparison.keys()}")
        for smoother, result in comparison.items():
            rows.append(_row_from_result(
                graph=args.graph,
                tag=args.tag,
                seed=args.seed,
                bandwidth=bandwidth,
                sd_g=sd_g,
                policy=policy,
                estimand=estimand,
                smoother=smoother,
                result=result,
                truth=truth,
                metadata=metadata,
            ))

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"learned_smoother_{args.tag}.csv"
    json_path = out_dir / f"learned_smoother_{args.tag}.json"
    if not rows:
        raise RuntimeError("no policy rows produced")
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    json_path.write_text(json.dumps({
        "graph": args.graph,
        "tag": args.tag,
        "seed": args.seed,
        "bandwidth": bandwidth,
        "sd_g": sd_g,
        "rho": bandwidth / sd_g if sd_g > 0 else float("nan"),
        "rows": rows,
        "diagnostics": estimates.diagnostics,
    }, indent=2, allow_nan=True))
    print(f"wrote {csv_path} ({len(rows)} rows)")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
