#!/usr/bin/env python
"""Aggregate OA-DR-DGNN per-seed result JSON files.

Fixes in this version:
  * M3 uses each seed's own ground truth when computing bias/RMSE/coverage.
  * M4/real-outcome aggregation no longer tries to read ground_truth.
  * POLICY estimands are aggregated, including OP_TATE and policy-grid rows.
  * The script accepts both --output and --out for compatibility.
  * If --real is omitted for real-outcome files, the script auto-detects the
    missing ground truth and switches to real aggregation instead of crashing.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def _finite_mean(x: np.ndarray) -> float:
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def _finite_std(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.std(ddof=1)) if len(x) > 1 else 0.0


def _row_value(row: Dict[str, Any], *keys: str, default: float = float("nan")) -> float:
    for k in keys:
        if k in row and row[k] is not None:
            try:
                return float(row[k])
            except Exception:
                continue
    return default


def _truth_value(result: Dict[str, Any], section: str, key: Optional[str] = None) -> Optional[float]:
    gt = result.get("ground_truth", {}) or {}
    if section not in gt:
        return None
    try:
        if key is None:
            return float(gt[section])
        return float(gt[section][key])
    except Exception:
        return None


def _has_simulated_truth(results: List[Dict[str, Any]]) -> bool:
    """All files must have DATE truth to be treated as M3/simulated."""
    for r in results:
        gt = r.get("ground_truth", {}) or {}
        if not isinstance(gt.get("DATE"), dict) or not gt.get("DATE"):
            return False
    return True


def _sorted_union_keys(results: List[Dict[str, Any]], path: Iterable[str]) -> List[str]:
    keys = set()
    for r in results:
        cur: Any = r
        for p in path:
            cur = cur.get(p, {}) if isinstance(cur, dict) else {}
        if isinstance(cur, dict):
            keys.update(str(k) for k in cur.keys())
    def _sort_key(k: str):
        try:
            return (0, float(k))
        except Exception:
            return (1, k)
    return sorted(keys, key=_sort_key)


def _aggregate_rows(
    per_seed_results: List[Dict[str, Any]],
    rows: List[Optional[Dict[str, Any]]],
    section: str,
    key: Optional[str],
    use_simulated: bool,
) -> Dict[str, Any]:
    """Aggregate a homogeneous list of per-seed rows."""
    ests = np.array([_row_value(r or {}, "dr", "mean", "estimate") for r in rows], dtype=float)
    ses = np.array([_row_value(r or {}, "se_dr", "mean_se", "se") for r in rows], dtype=float)
    gcomps = np.array([_row_value(r or {}, "g_comp") for r in rows], dtype=float)
    n_eff = np.array([_row_value(r or {}, "n_eff") for r in rows], dtype=float)

    entry: Dict[str, Any] = {
        "mean": _finite_mean(ests),
        "median": float(np.nanmedian(ests)) if np.isfinite(ests).any() else float("nan"),
        "std_across_seeds": _finite_std(ests),
        "min": float(np.nanmin(ests)) if np.isfinite(ests).any() else float("nan"),
        "max": float(np.nanmax(ests)) if np.isfinite(ests).any() else float("nan"),
        "per_seed_estimates": ests.tolist(),
        "per_seed_ses": ses.tolist(),
        "mean_se": _finite_mean(ses),
    }
    if np.isfinite(gcomps).any():
        entry["mean_g_comp"] = _finite_mean(gcomps)
        entry["g_comp"] = _finite_mean(gcomps)
    if np.isfinite(n_eff).any():
        entry["mean_n_eff"] = _finite_mean(n_eff)

    if use_simulated:
        truths_list: List[float] = []
        for r in per_seed_results:
            tv = _truth_value(r, section, key)
            truths_list.append(float("nan") if tv is None else tv)
        truths = np.array(truths_list, dtype=float)
        if np.isfinite(truths).all() and np.isfinite(ests).any():
            per_seed_bias = ests - truths
            entry.update({
                "per_seed_truths": truths.tolist(),
                "mean_truth": _finite_mean(truths),
                "truth": _finite_mean(truths),
                "per_seed_bias": per_seed_bias.tolist(),
                "bias_mean": _finite_mean(per_seed_bias),
                "mean_bias": _finite_mean(per_seed_bias),
                "bias_median": float(np.nanmedian(per_seed_bias)),
                "mad_bias": float(np.nanmedian(np.abs(per_seed_bias))),
                "median_abs_bias": float(np.nanmedian(np.abs(per_seed_bias))),
                "rmse": float(np.sqrt(np.nanmean(per_seed_bias ** 2))),
            })
            z_scores = np.abs(per_seed_bias) / ses
            covered = (z_scores < 1.96) & np.isfinite(z_scores)
            entry["coverage_95"] = float(np.nanmean(covered.astype(float)))
            entry["n_covered"] = int(covered.sum())
            entry["n_total"] = int(np.isfinite(z_scores).sum())
            entry["z_scores"] = z_scores.tolist()
            if np.isfinite(gcomps).any():
                ipw_corr = ests - gcomps
                gc_bias = gcomps - truths
                entry["decomposition"] = {
                    "mean_gcomp": _finite_mean(gcomps),
                    "mean_ipw_correction": _finite_mean(ipw_corr),
                    "mean_gcomp_bias": _finite_mean(gc_bias),
                    "mean_ipw_contribution": _finite_mean(ipw_corr),
                    "ipw_always_positive": bool(np.all(ipw_corr[np.isfinite(ipw_corr)] > 0)) if np.isfinite(ipw_corr).any() else False,
                    "dominant_source": "IPW" if abs(_finite_mean(ipw_corr)) > abs(_finite_mean(gc_bias)) else "g_comp",
                }
        else:
            entry.update({"mean_truth": None, "truth": None, "bias_mean": None, "mean_bias": None, "rmse": None, "coverage_95": None})
    else:
        entry.update({"mean_truth": None, "truth": None, "bias_mean": None, "mean_bias": None, "rmse": None, "coverage_95": None})
    return entry


def _aggregate_baselines(per_seed_results: List[Dict[str, Any]], use_simulated: bool) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    bnames = _sorted_union_keys(per_seed_results, ["baselines"])
    for bname in bnames:
        rows = [(r.get("baselines", {}) or {}).get(bname, {}) for r in per_seed_results]
        ests = np.array([_row_value(row, "DATE", "mean", "estimate") for row in rows], dtype=float)
        ses = np.array([_row_value(row, "se", "mean_se", "se_dr") for row in rows], dtype=float)
        entry: Dict[str, Any] = {
            "mean": _finite_mean(ests),
            "median": float(np.nanmedian(ests)) if np.isfinite(ests).any() else float("nan"),
            "std_across_seeds": _finite_std(ests),
            "min": float(np.nanmin(ests)) if np.isfinite(ests).any() else float("nan"),
            "max": float(np.nanmax(ests)) if np.isfinite(ests).any() else float("nan"),
            "per_seed_estimates": ests.tolist(),
            "per_seed_ses": ses.tolist(),
            "mean_se": _finite_mean(ses),
        }
        if use_simulated:
            avg_truths = []
            for r in per_seed_results:
                date_truth = (r.get("ground_truth", {}) or {}).get("DATE", {})
                if isinstance(date_truth, dict) and date_truth:
                    avg_truths.append(float(np.mean([float(v) for v in date_truth.values()])))
                else:
                    avg_truths.append(float("nan"))
            truths = np.array(avg_truths, dtype=float)
            bias = ests - truths
            if np.isfinite(truths).all():
                entry["mean_truth_avg_g"] = _finite_mean(truths)
                entry["bias_mean"] = _finite_mean(bias)
                entry["mean_bias"] = _finite_mean(bias)
                entry["rmse"] = float(np.sqrt(np.nanmean(bias ** 2)))
        out[bname] = entry
    return out


def _aggregate_across_seeds_v2(per_seed_results: List[Dict[str, Any]], use_simulated: bool) -> Dict[str, Any]:
    if not per_seed_results:
        raise ValueError("No input result files provided.")
    per_seed_results = sorted(per_seed_results, key=lambda r: int(r.get("seed", 0)))
    seeds = [int(r.get("seed", i)) for i, r in enumerate(per_seed_results)]
    n_seeds = len(per_seed_results)

    # Guard against accidentally aggregating M4 without --real.
    if use_simulated and not _has_simulated_truth(per_seed_results):
        print("[aggregate] No per-seed DATE ground truth found; treating inputs as real-outcome results. Use --real explicitly to silence this warning.")
        use_simulated = False

    agg: Dict[str, Any] = {"seeds": seeds, "DATE": {}, "SATE": {}, "TATE": {}, "POLICY": {}, "baselines": {}}

    for gl in _sorted_union_keys(per_seed_results, ["dr_dgnn", "DATE"]):
        rows = [(r.get("dr_dgnn", {}) or {}).get("DATE", {}).get(gl) for r in per_seed_results]
        agg["DATE"][gl] = _aggregate_rows(per_seed_results, rows, "DATE", gl, use_simulated)

    if all(isinstance((r.get("dr_dgnn", {}) or {}).get("TATE"), dict) for r in per_seed_results):
        rows = [(r.get("dr_dgnn", {}) or {}).get("TATE", {}) for r in per_seed_results]
        agg["TATE"] = _aggregate_rows(per_seed_results, rows, "TATE", None, use_simulated)

    for sk in _sorted_union_keys(per_seed_results, ["dr_dgnn", "SATE"]):
        rows = [(r.get("dr_dgnn", {}) or {}).get("SATE", {}).get(sk) for r in per_seed_results]
        entry = _aggregate_rows(per_seed_results, rows, "SATE", sk, use_simulated)
        entry["any_fallback"] = any(bool((row or {}).get("fallback", False)) for row in rows)
        agg["SATE"][sk] = entry

    # Critical v9 fix: aggregate policy estimands, including OP_TATE and policy-grid rows.
    for pk in _sorted_union_keys(per_seed_results, ["dr_dgnn", "POLICY"]):
        rows = [(r.get("dr_dgnn", {}) or {}).get("POLICY", {}).get(pk) for r in per_seed_results]
        entry = _aggregate_rows(per_seed_results, rows, "POLICY", pk, use_simulated)
        entry["any_fallback"] = any(bool((row or {}).get("fallback", False)) for row in rows)
        # Retain representative metadata for table labeling/debugging.
        for row in rows:
            if isinstance(row, dict) and isinstance(row.get("policy_metadata"), dict):
                entry["policy_metadata"] = row["policy_metadata"]
                break
        agg["POLICY"][pk] = entry

    agg["baselines"] = _aggregate_baselines(per_seed_results, use_simulated)

    # Compact console report.
    print("\n" + "=" * 90)
    kind = "simulated/per-seed truth" if use_simulated else "real outcome/no truth"
    print(f"AGGREGATE across {n_seeds} seeds ({kind})")
    print("=" * 90)
    print("\n  DATE across seeds:")
    print(f"    {'g':>6} | {'mean':>10} | {'truth':>10} | {'bias':>10} | {'rmse':>8} | {'cov95':>6}")
    for gl, row in agg["DATE"].items():
        print(f"    {float(gl):>6.2f} | {row['mean']:>+10.4f} | {str(round(row['mean_truth'],4)) if row.get('mean_truth') is not None else '--':>10} | "
              f"{str(round(row['bias_mean'],4)) if row.get('bias_mean') is not None else '--':>10} | {str(round(row['rmse'],4)) if row.get('rmse') is not None else '--':>8} | "
              f"{str(round(row['coverage_95'],2)) if row.get('coverage_95') is not None else '--':>6}")
    if isinstance(agg.get("TATE"), dict):
        tr = agg["TATE"]
        print(f"\n  TATE: mean={tr.get('mean', float('nan')):+.4f}" + (f" truth={tr.get('mean_truth'):.4f} bias={tr.get('bias_mean'):+.4f} rmse={tr.get('rmse'):.4f}" if tr.get('mean_truth') is not None else ""))
    if agg.get("POLICY"):
        print("\n  Policy estimands:")
        for k in ["OP_TATE", "q20_q80_d20__OP_TATE", "q25_q75_d20__OP_TATE", "q20_q80_d15__OP_TATE", "q25_q75_d15__OP_TATE"]:
            if k in agg["POLICY"]:
                r = agg["POLICY"][k]
                extra = f" truth={r.get('mean_truth'):.4f} bias={r.get('bias_mean'):+.4f} rmse={r.get('rmse'):.4f}" if r.get('mean_truth') is not None else ""
                print(f"    {k:>24}: mean={r['mean']:+.4f} se={r['mean_se']:.4f}{extra}")
    print("\n  Baselines:")
    for bname, br in agg["baselines"].items():
        bias_str = f" bias={br['bias_mean']:+.4f}" if br.get("bias_mean") is not None else ""
        print(f"    {bname:>22}: mean={br['mean']:+.4f}{bias_str}")
    return agg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True, help="Per-seed result JSON files")
    ap.add_argument("--output", "--out", dest="output", required=True, help="Output aggregate JSON path")
    ap.add_argument("--real", action="store_true", help="Set for M4 real-outcome/placebo results with no ground truth")
    args = ap.parse_args()

    per_seed: List[Dict[str, Any]] = []
    for p in args.inputs:
        with open(p) as f:
            per_seed.append(json.load(f))
    per_seed.sort(key=lambda r: int(r.get("seed", 0)))

    agg = _aggregate_across_seeds_v2(per_seed, use_simulated=not args.real)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(agg, indent=2, default=str) + "\n")
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
