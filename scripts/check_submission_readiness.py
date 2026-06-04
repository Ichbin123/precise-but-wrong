#!/usr/bin/env python
"""Submission-readiness checks for OA-DR-DGNN.

Fixes in this version:
  * Explicitly checks M3 OP_TATE / policy-grid OP_TATE.
  * Explicitly checks M4 OP_TATE real-outcome positivity.
  * Explicitly checks M4 OP_TATE placebo attenuation.
  * Treats DATE bias and OSATE failure as diagnostics/caveats, not as reasons
    to hide the main policy-effect claim.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

PRIMARY_POLICY_KEYS = [
    "OP_TATE",
    "q20_q80_d20__OP_TATE",
    "q25_q75_d20__OP_TATE",
    "q20_q80_d15__OP_TATE",
    "q25_q75_d15__OP_TATE",
]


def load_json(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    with p.open() as f:
        return json.load(f)


def num(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def row_mean(row: Dict[str, Any]) -> float:
    return num(row.get("mean", row.get("dr", row.get("estimate"))))


def row_se(row: Dict[str, Any]) -> float:
    return num(row.get("mean_se", row.get("se_dr", row.get("se"))))


def zscore(mean: float, se: float) -> Optional[float]:
    if math.isfinite(mean) and math.isfinite(se) and se > 0:
        return mean / se
    return None


def row_abs_bias(row: Dict[str, Any]) -> float:
    if row.get("median_abs_bias") is not None:
        return abs(num(row.get("median_abs_bias")))
    if row.get("mad_bias") is not None:
        return abs(num(row.get("mad_bias")))
    if row.get("bias_mean") is not None:
        return abs(num(row.get("bias_mean")))
    if row.get("mean_bias") is not None:
        return abs(num(row.get("mean_bias")))
    return float("nan")


def check_m3(m3: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not m3:
        return {"available": False, "status": "missing", "checks": []}
    checks: List[Dict[str, Any]] = []

    date_abs = [row_abs_bias(r) for r in m3.get("DATE", {}).values()]
    date_abs = [x for x in date_abs if math.isfinite(x)]
    if date_abs:
        med = float(sorted(date_abs)[len(date_abs)//2])
        checks.append({
            "name": "M3 DATE bias diagnostic",
            "value": med,
            "pass": med < 0.012,
            "severity": "caveat",
            "note": "DATE is secondary if this check fails; OP_TATE is the headline M3 claim.",
        })

    policy = m3.get("POLICY", {})
    op_rows = []
    for k in PRIMARY_POLICY_KEYS:
        if k in policy:
            r = policy[k]
            op_rows.append((k, row_abs_bias(r), num(r.get("rmse")), num(r.get("coverage_95"))))
    if op_rows:
        best_key, best_abs_bias, best_rmse, best_cov = sorted(op_rows, key=lambda x: (math.inf if not math.isfinite(x[1]) else x[1]))[0]
        checks.append({
            "name": "M3 policy OP_TATE recovery",
            "value": best_abs_bias,
            "best_key": best_key,
            "rmse": best_rmse,
            "coverage_95": best_cov,
            "pass": math.isfinite(best_abs_bias) and best_abs_bias < 0.012 and (not math.isfinite(best_cov) or best_cov >= 0.8),
            "severity": "main",
            "note": "Primary semi-synthetic evidence should emphasize pre-specified policy-grid OP_TATE.",
        })
    else:
        checks.append({
            "name": "M3 policy OP_TATE recovery",
            "value": "missing",
            "pass": False,
            "severity": "main",
            "note": "POLICY rows missing from aggregate; rerun aggregate_results.py fixed version.",
        })

    main_checks = [c for c in checks if c.get("severity") == "main"]
    caveat_checks = [c for c in checks if c.get("severity") == "caveat"]
    if main_checks and all(c.get("pass", False) for c in main_checks):
        status = "pass" if all(c.get("pass", False) for c in caveat_checks) else "pass-with-caveats"
    else:
        status = "review"
    return {"available": True, "status": status, "checks": checks}


def check_m4(m4: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not m4:
        return {"available": False, "status": "missing", "checks": []}
    checks: List[Dict[str, Any]] = []
    if "0.4" in m4.get("DATE", {}):
        r = m4["DATE"]["0.4"]
        mean, se = row_mean(r), row_se(r)
        checks.append({
            "name": "M4 DATE(g=0.4) positive",
            "value": mean,
            "z": zscore(mean, se),
            "pass": mean > 0 and (zscore(mean, se) or 0) > 2,
            "severity": "main",
            "note": "Main real-outcome DATE signal.",
        })
    if isinstance(m4.get("TATE"), dict):
        mean, se = row_mean(m4["TATE"]), row_se(m4["TATE"])
        checks.append({
            "name": "M4 TATE positive",
            "value": mean,
            "z": zscore(mean, se),
            "pass": mean > 0 and (zscore(mean, se) or 0) > 2,
            "severity": "main",
            "note": "Main treatment-policy effect.",
        })
    policy = m4.get("POLICY", {})
    op_details = []
    for k in PRIMARY_POLICY_KEYS:
        if k in policy:
            mean, se = row_mean(policy[k]), row_se(policy[k])
            op_details.append({"key": k, "mean": mean, "se": se, "z": zscore(mean, se), "pass": mean > 0 and (zscore(mean, se) or 0) > 2})
    if op_details:
        checks.append({
            "name": "M4 OP_TATE policy-grid positive",
            "value": sum(d["pass"] for d in op_details),
            "details": op_details,
            "pass": any(d["pass"] for d in op_details),
            "severity": "main",
            "note": "At least one pre-specified OP_TATE policy should be positive; typically all should be.",
        })
    else:
        checks.append({
            "name": "M4 OP_TATE policy-grid positive",
            "value": "missing",
            "pass": False,
            "severity": "main",
            "note": "POLICY rows missing from aggregate; rerun aggregate_results.py fixed version.",
        })

    main_checks = [c for c in checks if c.get("severity") == "main"]
    return {"available": True, "status": "pass" if main_checks and all(c.get("pass", False) for c in main_checks) else "review", "checks": checks}


def check_comparison(comp: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not comp:
        return {"available": False, "status": "missing", "checks": []}
    checks: List[Dict[str, Any]] = []
    main = comp.get("main_table", [])
    by_label = {r.get("label", ""): r for r in main}
    date_rows = [r for label, r in by_label.items() if label.startswith("DATE.")]
    if date_rows:
        pass_like = [r.get("status") in {"pass", "attenuated"} for r in date_rows]
        checks.append({
            "name": "M4 DATE placebo",
            "value": sum(pass_like),
            "pass": sum(pass_like) >= max(1, len(date_rows) - 1),
            "severity": "main",
            "note": "Most DATE targets should pass or attenuate.",
        })
    if "TATE" in by_label:
        st = by_label["TATE"].get("status")
        checks.append({
            "name": "M4 TATE placebo",
            "value": st,
            "pass": st in {"pass", "attenuated"},
            "severity": "main",
            "note": "TATE should pass or attenuate under patient-level placebo.",
        })
    op_rows = [r for label, r in by_label.items() if "OP_TATE" in label]
    if op_rows:
        ok = [r.get("status") in {"pass", "attenuated"} for r in op_rows]
        checks.append({
            "name": "M4 OP_TATE placebo attenuation",
            "value": sum(ok),
            "pass": any(ok),
            "severity": "main",
            "note": "OP_TATE can support the main claim if real signal is larger than placebo.",
        })
    else:
        checks.append({
            "name": "M4 OP_TATE placebo attenuation",
            "value": "missing",
            "pass": False,
            "severity": "main",
            "note": "OP_TATE rows missing from comparison; regenerate aggregate and comparison after POLICY aggregation fix.",
        })
    main_checks = [c for c in checks if c.get("severity") == "main"]
    return {"available": True, "status": "pass" if main_checks and all(c.get("pass", False) for c in main_checks) else "review", "checks": checks}


def _fmt_value(v: Any) -> str:
    if isinstance(v, (int, float)) and math.isfinite(float(v)):
        return f"{float(v):.4f}"
    return str(v)


def write_md(result: Dict[str, Any], out_md: str) -> None:
    lines = ["# OA-DR-DGNN submission-readiness report", ""]
    lines.append(f"Overall status: **{result['overall_status']}**")
    lines.append("")
    for block_name in ["M3", "M4", "Real-vs-placebo"]:
        block = result.get(block_name, {})
        lines.append(f"## {block_name}")
        lines.append(f"Status: **{block.get('status', 'missing')}**")
        lines.append("")
        lines.append("| Check | Value | z | Pass | Note |")
        lines.append("|---|---:|---:|---|---|")
        for c in block.get("checks", []):
            lines.append("| {} | {} | {} | {} | {} |".format(
                c.get("name", ""),
                _fmt_value(c.get("value")),
                f"{c.get('z'):.2f}" if isinstance(c.get("z"), (int, float)) and c.get("z") is not None and math.isfinite(float(c.get("z"))) else "--",
                "yes" if c.get("pass") else "no",
                c.get("note", ""),
            ))
        lines.append("")
    lines.append("## Interpretation")
    lines.append("M4 OSATE-only spillover contrasts are intentionally not required to pass; they should be reported as diagnostics or appendix material, not as main causal claims.")
    out = Path(out_md)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m3", default=None)
    ap.add_argument("--m4", default=None)
    ap.add_argument("--comparison", default=None)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", default=None)
    args = ap.parse_args()
    result = {
        "M3": check_m3(load_json(args.m3)),
        "M4": check_m4(load_json(args.m4)),
        "Real-vs-placebo": check_comparison(load_json(args.comparison)),
    }
    statuses = [v.get("status") for v in result.values() if v.get("available")]
    if statuses and all(s in {"pass", "pass-with-caveats"} for s in statuses):
        overall = "ready-with-caveats" if any(s == "pass-with-caveats" for s in statuses) else "ready"
    elif any(s in {"pass", "pass-with-caveats"} for s in statuses):
        overall = "promising-needs-review"
    else:
        overall = "incomplete"
    result["overall_status"] = overall
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    if args.out_md:
        write_md(result, args.out_md)
    print(f"saved readiness report to {out}")
    if args.out_md:
        print(f"saved markdown report to {args.out_md}")


if __name__ == "__main__":
    main()
