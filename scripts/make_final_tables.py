#!/usr/bin/env python
"""Create final OA-DR-DGNN paper tables in Markdown.

Fixes in this version:
  * Explicitly reports OP_TATE and policy-grid OP_TATE when present.
  * Routes OSATE rows to diagnostics only.
  * Handles both aggregate rows and per-seed rows robustly.
  * Makes missing POLICY aggregation obvious rather than silently omitting it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

M3_MAIN_POLICY = [
    "OP_TATE",
    "q20_q80_d20__OP_TATE",
    "q25_q75_d20__OP_TATE",
    "q20_q80_d15__OP_TATE",
    "q25_q75_d15__OP_TATE",
]
M4_MAIN_POLICY = M3_MAIN_POLICY
DIAGNOSTIC_PATTERNS = ("OSATE",)


def load_json(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    with open(path) as f:
        return json.load(f)


def fnum(x: Any, nd: int = 4) -> str:
    try:
        if x is None:
            return "--"
        xf = float(x)
        if xf != xf:
            return "--"
        return f"{xf:.{nd}f}"
    except Exception:
        return "--"


def get_mean(row: Dict[str, Any]) -> Any:
    return row.get("mean", row.get("dr", row.get("estimate")))


def get_se(row: Dict[str, Any]) -> Any:
    return row.get("mean_se", row.get("se_dr", row.get("se")))


def get_truth(row: Dict[str, Any]) -> Any:
    return row.get("mean_truth", row.get("truth"))


def add_result_row(lines: List[str], label: str, row: Dict[str, Any], include_truth: bool = False) -> None:
    if include_truth:
        lines.append(
            f"| {label} | {fnum(get_mean(row))} | {fnum(get_se(row))} | {fnum(get_truth(row))} | "
            f"{fnum(row.get('bias_mean', row.get('mean_bias')))} | {fnum(row.get('rmse'))} | {fnum(row.get('coverage_95'), 2)} |"
        )
    else:
        lines.append(f"| {label} | {fnum(get_mean(row))} | {fnum(get_se(row))} | -- | -- | -- | -- |")


def make_m3_table(m3: Dict[str, Any]) -> str:
    lines = [
        "## M3 semi-synthetic: primary and secondary recovery",
        "",
        "| Estimand | Mean estimate | Mean SE | Truth | Bias | RMSE | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    # Put policy rows first because they are the main semi-synthetic claim.
    policy = m3.get("POLICY", {})
    found_policy = False
    for k in M3_MAIN_POLICY:
        if k in policy:
            add_result_row(lines, k, policy[k], include_truth=True)
            found_policy = True
    if not found_policy:
        lines.append("| **WARNING: POLICY rows missing from aggregate** | -- | -- | -- | -- | -- | -- |")
    if "TATE" in m3 and isinstance(m3["TATE"], dict):
        add_result_row(lines, "TATE", m3["TATE"], include_truth=True)
    for g in ["0.1", "0.2", "0.3", "0.4"]:
        if g in m3.get("DATE", {}):
            add_result_row(lines, f"DATE(g={g})", m3["DATE"][g], include_truth=True)
    return "\n".join(lines)


def make_m4_table(m4: Dict[str, Any]) -> str:
    lines = [
        "## M4 real outcome: main application results",
        "",
        "| Estimand | Mean estimate | Mean SE | Truth | Bias | RMSE | Coverage |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ["0.1", "0.2", "0.3", "0.4"]:
        if g in m4.get("DATE", {}):
            add_result_row(lines, f"DATE(g={g})", m4["DATE"][g], include_truth=False)
    if "TATE" in m4 and isinstance(m4["TATE"], dict):
        add_result_row(lines, "TATE", m4["TATE"], include_truth=False)
    policy = m4.get("POLICY", {})
    found_policy = False
    for k in M4_MAIN_POLICY:
        if k in policy:
            add_result_row(lines, k, policy[k], include_truth=False)
            found_policy = True
    if not found_policy:
        lines.append("| **WARNING: POLICY rows missing from aggregate** | -- | -- | -- | -- | -- | -- |")
    return "\n".join(lines)


def make_comparison_table(comp: Dict[str, Any]) -> str:
    lines = [
        "## M4 real vs locked-policy placebo",
        "",
        "| Estimand | Real | Placebo | Adjusted | Attenuation | Status | Main claim? |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    rows = comp.get("main_table", [])
    preferred_order = [
        "DATE.0.1", "DATE.0.2", "DATE.0.3", "DATE.0.4",
        "TATE",
        "POLICY.OP_TATE",
        "POLICY.q20_q80_d20__OP_TATE",
        "POLICY.q25_q75_d20__OP_TATE",
        "POLICY.q20_q80_d15__OP_TATE",
        "POLICY.q25_q75_d15__OP_TATE",
        "SATE.a=1_g1=0.4_g0=0.2",
        "SATE.a=0_g1=0.4_g0=0.2",
    ]
    by_label = {r.get("label", ""): r for r in rows}
    ordered = [by_label[k] for k in preferred_order if k in by_label]
    ordered += [r for r in rows if r.get("label", "") not in set(preferred_order)]
    for r in ordered:
        label = r.get("label", "")
        if any(p in label for p in DIAGNOSTIC_PATTERNS):
            continue
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            label,
            fnum(r.get("real")),
            fnum(r.get("placebo")),
            fnum(r.get("placebo_adjusted")),
            fnum(r.get("attenuation_ratio_abs"), 3),
            r.get("status", ""),
            "yes" if r.get("use_in_main_claim") else "no",
        ))
    return "\n".join(lines)


def make_diagnostic_table(m3: Optional[Dict[str, Any]], m4: Optional[Dict[str, Any]], comp: Optional[Dict[str, Any]]) -> str:
    lines = [
        "## Diagnostic / appendix-only rows",
        "",
        "| Estimand | Estimate/Real | SE/Placebo | Status | Note |",
        "|---|---:|---:|---|---|",
    ]
    if m3:
        for k, r in m3.get("POLICY", {}).items():
            if any(p in k for p in DIAGNOSTIC_PATTERNS):
                lines.append(f"| M3 {k} | {fnum(get_mean(r))} | {fnum(get_se(r))} | diagnostic | Semi-synthetic spillover-only policy row; not a headline claim. |")
    if m4:
        for k, r in m4.get("POLICY", {}).items():
            if any(p in k for p in DIAGNOSTIC_PATTERNS):
                lines.append(f"| M4 {k} | {fnum(get_mean(r))} | {fnum(get_se(r))} | diagnostic | OSATE-only spillover is not a main M4 claim. |")
    if comp:
        for r in comp.get("diagnostic_table", []):
            lines.append(f"| {r.get('label','')} placebo | {fnum(r.get('real'))} | {fnum(r.get('placebo'))} | {r.get('status','')} | Placebo failure/attenuation reported transparently. |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m3", default=None)
    ap.add_argument("--m4", default=None)
    ap.add_argument("--comparison", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    m3 = load_json(args.m3)
    m4 = load_json(args.m4)
    comp = load_json(args.comparison)
    parts: List[str] = []
    if m3:
        parts.append(make_m3_table(m3))
    if m4:
        parts.append(make_m4_table(m4))
    if comp:
        parts.append(make_comparison_table(comp))
    if m3 or m4 or comp:
        parts.append(make_diagnostic_table(m3, m4, comp))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n\n".join(parts) + "\n")
    print(f"saved final tables to {out}")


if __name__ == "__main__":
    main()
