#!/usr/bin/env python
"""Compare M4 real-outcome estimates against placebo estimates.

The script is intentionally conservative. It reports the raw real estimate,
placebo estimate, placebo-adjusted estimate, conservative adjusted SE, z-scores,
and a qualitative status label.

Status convention:
  pass        : placebo is small relative to real (|placebo|/|real| < 0.25)
  attenuated  : placebo is nonzero but materially smaller than real (< 0.60)
  fail        : placebo is too large relative to real or signs conflict badly
  diagnostic  : estimand is configured as diagnostic-only; not a main claim

Use `placebo_adjusted` as a sensitivity analysis, not as a replacement for the
primary raw-DR estimate.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

DEFAULT_DIAGNOSTIC_PATTERNS = ("OSATE",)
DEFAULT_PRIMARY_PATTERNS = ("DATE", "TATE", "OP_TATE")


def _load(path: str) -> Dict[str, Any]:
    with open(path) as f:
        return json.load(f)


def _to_float(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _mean_row_or_single(row: Mapping[str, Any]) -> tuple[float, float]:
    est = _to_float(row.get("mean", row.get("dr", row.get("estimate"))))
    se = _to_float(row.get("mean_se", row.get("se_dr", row.get("se"))))
    return est, se


def _entry(real_row: Dict[str, Any], plac_row: Dict[str, Any], label: str, diagnostic: bool = False) -> Dict[str, Any]:
    r, rse = _mean_row_or_single(real_row)
    p, pse = _mean_row_or_single(plac_row)
    adj = r - p
    adj_se = math.sqrt(rse * rse + pse * pse) if math.isfinite(rse) and math.isfinite(pse) else float("nan")
    real_z = r / rse if math.isfinite(rse) and rse > 0 else None
    placebo_z = p / pse if math.isfinite(pse) and pse > 0 else None
    adjusted_z = adj / adj_se if math.isfinite(adj_se) and adj_se > 0 else None
    attenuation = abs(p) / abs(r) if math.isfinite(r) and abs(r) > 1e-12 and math.isfinite(p) else None

    if diagnostic:
        status = "diagnostic"
    elif attenuation is None:
        status = "unknown"
    elif attenuation < 0.25:
        status = "pass"
    elif attenuation < 0.60:
        status = "attenuated"
    else:
        status = "fail"

    return {
        "label": label,
        "real": r,
        "placebo": p,
        "placebo_adjusted": adj,
        "real_se": rse,
        "placebo_se": pse,
        "adjusted_se_conservative": adj_se,
        "real_z": real_z,
        "placebo_z": placebo_z,
        "adjusted_z": adjusted_z,
        "attenuation_ratio_abs": attenuation,
        "status": status,
        "use_in_main_claim": (status in {"pass", "attenuated"}) and not diagnostic,
    }


def _is_diagnostic(label: str, diagnostic_patterns: Iterable[str]) -> bool:
    return any(pat in label for pat in diagnostic_patterns)


def compare(real: Dict[str, Any], placebo: Dict[str, Any], diagnostic_patterns: Iterable[str] = DEFAULT_DIAGNOSTIC_PATTERNS) -> Dict[str, Any]:
    out: Dict[str, Any] = {"DATE": {}, "SATE": {}, "TATE": {}, "POLICY": {}, "main_table": [], "diagnostic_table": []}

    for section in ["DATE", "SATE", "POLICY"]:
        for key, rrow in real.get(section, {}).items():
            prow = placebo.get(section, {}).get(key)
            if isinstance(rrow, dict) and isinstance(prow, dict):
                label = f"{section}.{key}"
                diagnostic = _is_diagnostic(label, diagnostic_patterns)
                entry = _entry(rrow, prow, label, diagnostic=diagnostic)
                out[section][key] = entry
                (out["diagnostic_table"] if diagnostic else out["main_table"]).append(entry)

    if isinstance(real.get("TATE"), dict) and isinstance(placebo.get("TATE"), dict):
        entry = _entry(real["TATE"], placebo["TATE"], "TATE", diagnostic=False)
        out["TATE"] = entry
        out["main_table"].append(entry)

    out["metadata"] = {
        "real_seeds": real.get("seeds"),
        "placebo_seeds": placebo.get("seeds"),
        "status_rule": "pass if |placebo|/|real| < 0.25; attenuated if < 0.60; fail otherwise; OSATE diagnostics are not main claims.",
        "interpretation": "Use placebo_adjusted as sensitivity, not as a replacement for the primary raw-DR estimate.",
    }
    return out


def _write_markdown(result: Dict[str, Any], out_md: str) -> None:
    rows = result.get("main_table", []) + result.get("diagnostic_table", [])
    rows = sorted(rows, key=lambda x: (x.get("status") == "diagnostic", x.get("label", "")))
    lines = ["# Real vs placebo comparison", "", "| Estimand | Real | Placebo | Adjusted | Attenuation | Status |", "|---|---:|---:|---:|---:|---|"]
    for r in rows:
        att = r.get("attenuation_ratio_abs")
        lines.append(
            f"| {r['label']} | {r['real']:.4f} | {r['placebo']:.4f} | {r['placebo_adjusted']:.4f} | "
            f"{att:.3f} | {r['status']} |" if att is not None else
            f"| {r['label']} | {r['real']:.4f} | {r['placebo']:.4f} | {r['placebo_adjusted']:.4f} | NA | {r['status']} |"
        )
    Path(out_md).write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True)
    ap.add_argument("--placebo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out-md", default=None)
    ap.add_argument("--diagnostic-patterns", default="OSATE", help="Comma-separated patterns forced to diagnostic status.")
    args = ap.parse_args()

    diagnostic_patterns = tuple(x.strip() for x in args.diagnostic_patterns.split(",") if x.strip())
    result = compare(_load(args.real), _load(args.placebo), diagnostic_patterns=diagnostic_patterns)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        _write_markdown(result, args.out_md)
    print(f"saved comparison to {args.out}")
    if args.out_md:
        print(f"saved markdown table to {args.out_md}")


if __name__ == "__main__":
    main()
