"""
Evaluation metrics for the synthetic and semi-synthetic experiments.

Fix log (v12 — THIS REVISION):
  * AIPW-collapse advice is now context-aware based on y_mean:
    - ȳ < 0.35 (imbalanced, like M4): advises γ=2.0 (NOT higher), longer
      warmup, higher lr multiplier. Warns against γ > 2.5.
    - ȳ > 0.45 (balanced, like M3): advises focal_loss=false.
  * This prevents the misleading advice of "turn on focal loss" when
    the outcome is already balanced (M3 has ȳ=0.58).

Fix log (v7, retained):
  * Updated the AIPW-collapse legend to reference temperature-calibrated
    Brier + warmup + outcome_lr_multiplier.
"""

from __future__ import annotations

import math
import sys
from typing import Dict, List, Optional, Tuple


# --------------------------------------------------------------------------- #
# color helper
# --------------------------------------------------------------------------- #

def _c(s: str, color: str) -> str:
    if not sys.stdout.isatty():
        return s
    codes = {"red": "31", "yellow": "33", "green": "32", "bold": "1", "dim": "2"}
    return f"\033[{codes[color]}m{s}\033[0m"


# --------------------------------------------------------------------------- #
# basic primitives
# --------------------------------------------------------------------------- #

def bias(estimate: float, truth: float) -> float:
    return estimate - truth


def rmse(estimate: float, truth: float, se: float = 0.0) -> float:
    return math.sqrt((estimate - truth) ** 2 + se ** 2)


def coverage(intervals: List[Dict], truth: float) -> float:
    if not intervals:
        return float("nan")
    hit = sum(1 for iv in intervals if iv["lower"] <= truth <= iv["upper"])
    return hit / len(intervals)


# --------------------------------------------------------------------------- #
# Sanity-check helpers
# --------------------------------------------------------------------------- #

def _flag_oob(label: str, est: float, y_mean: Optional[float],
              max_w_clip: Optional[float]) -> str:
    parts = [_c(f"  ✗  {label} = {est:+.4f}  OUT OF [-1, 1]  (impossible for binary Y)", "red")]
    if y_mean is not None and max_w_clip is not None:
        ceil = max_w_clip * y_mean
        parts.append(
            f"     max_w · ȳ = {ceil:.3f}  "
            f"({'≈ estimate → AIPW→IPW collapse' if abs(est) <= ceil * 1.05 else 'differs from estimate'})"
        )
    return "\n".join(parts)


def _flag_collapse(label: str, est: float, g_comp: float) -> Optional[str]:
    if abs(g_comp) >= 1e-2:
        return None
    if abs(est) < 10.0 * max(abs(g_comp), 1e-6):
        return None
    return _c(
        f"  !  {label}: g_comp={g_comp:+.5f} ≈ 0 but |DR|={abs(est):.3f} "
        f"→ outcome head is near-constant; estimate = Hájek-IPW (valid but less efficient).",
        "yellow",
    )


def run_sanity_checks(
    summary: Dict,
    y_kind: str = "binary",
    y_mean: Optional[float] = None,
    max_w_clip: Optional[float] = None,
    raise_on_violation: bool = False,
) -> Tuple[List[str], List[str]]:
    oob_msgs: List[str] = []
    warn_msgs: List[str] = []

    def _check_row(label: str, row: Dict):
        est = row.get("estimate")
        if est is None:
            return
        if y_kind == "binary" and abs(est) > 1.0 + 1e-6:
            oob_msgs.append(_flag_oob(label, est, y_mean, max_w_clip))
        if "g_comp" in row and row["g_comp"] is not None:
            note = _flag_collapse(label, est, row["g_comp"])
            if note:
                warn_msgs.append(note)

    for g, row in summary.get("DATE", {}).items():
        _check_row(f"DATE(g={g})", row)
    for tag, row in summary.get("SATE", {}).items():
        _check_row(f"SATE[{tag}]", row)
    if "TATE" in summary and isinstance(summary["TATE"], dict):
        _check_row("TATE", summary["TATE"])
    for key, row in summary.get("POLICY", {}).items():
        _check_row(f"POLICY[{key}]", row)

    if oob_msgs and raise_on_violation:
        joined = "\n".join(oob_msgs)
        raise ValueError(
            f"Out-of-bounds estimates detected (binary Y ∈ {{0,1}}, "
            f"estimates must be in [-1, 1]):\n{joined}"
        )

    return oob_msgs, warn_msgs


# --------------------------------------------------------------------------- #
# summarize
# --------------------------------------------------------------------------- #

def summarize_estimates(estimates: Dict, ground_truth: Dict) -> Dict:
    summary: Dict = {}
    has_truth = bool(ground_truth)

    summary["DATE"] = {}
    for gl, est in estimates.get("DATE", {}).items():
        est_val = est["dr"] if isinstance(est, dict) else est
        se_val  = est.get("se_dr", 0.0) if isinstance(est, dict) else 0.0
        gcomp   = est.get("g_comp") if isinstance(est, dict) else None
        if has_truth:
            truth = ground_truth.get("DATE", {}).get(gl)
            if truth is None:
                continue
            summary["DATE"][gl] = {
                "estimate": est_val, "se": se_val, "g_comp": gcomp,
                "truth": truth, "bias": bias(est_val, truth),
                "abs_bias": abs(bias(est_val, truth)),
            }
        else:
            summary["DATE"][gl] = {
                "estimate": est_val, "se": se_val, "g_comp": gcomp,
                "truth": None, "bias": None, "abs_bias": None,
            }

    summary["SATE"] = {}
    for key, est in estimates.get("SATE", {}).items():
        est_val = est["dr"] if isinstance(est, dict) else est
        se_val  = est.get("se_dr", 0.0) if isinstance(est, dict) else 0.0
        if has_truth and key in ground_truth.get("SATE", {}):
            truth = ground_truth["SATE"][key]
            summary["SATE"][key] = {
                "estimate": est_val, "se": se_val, "truth": truth,
                "bias": bias(est_val, truth),
                "abs_bias": abs(bias(est_val, truth)),
            }
        elif not has_truth:
            summary["SATE"][key] = {
                "estimate": est_val, "se": se_val,
                "truth": None, "bias": None, "abs_bias": None,
            }

    if "TATE" in estimates:
        est_val = estimates["TATE"]["dr"] if isinstance(estimates["TATE"], dict) else estimates["TATE"]
        se_val  = estimates["TATE"].get("se_dr", 0.0) if isinstance(estimates["TATE"], dict) else 0.0
        g_comp_v = estimates["TATE"].get("g_comp") if isinstance(estimates["TATE"], dict) else None
        if has_truth and "TATE" in ground_truth:
            truth = ground_truth["TATE"]
            summary["TATE"] = {
                "estimate": est_val, "se": se_val, "g_comp": g_comp_v,
                "truth": truth, "bias": bias(est_val, truth),
                "abs_bias": abs(bias(est_val, truth)),
            }
        elif not has_truth:
            summary["TATE"] = {
                "estimate": est_val, "se": se_val, "g_comp": g_comp_v,
                "truth": None, "bias": None, "abs_bias": None,
            }

    summary["POLICY"] = {}
    for key, est in estimates.get("POLICY", {}).items():
        est_val = est["dr"] if isinstance(est, dict) else est
        se_val = est.get("se_dr", 0.0) if isinstance(est, dict) else 0.0
        g_comp_v = est.get("g_comp") if isinstance(est, dict) else None
        if has_truth and key in ground_truth.get("POLICY", {}):
            truth = ground_truth["POLICY"][key]
            summary["POLICY"][key] = {
                "estimate": est_val, "se": se_val, "g_comp": g_comp_v,
                "truth": truth, "bias": bias(est_val, truth),
                "abs_bias": abs(bias(est_val, truth)),
            }
        elif not has_truth:
            summary["POLICY"][key] = {
                "estimate": est_val, "se": se_val, "g_comp": g_comp_v,
                "truth": None, "bias": None, "abs_bias": None,
            }

    return summary


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def _has_truth(summary: Dict) -> bool:
    for key, sub in summary.items():
        if not isinstance(sub, dict):
            continue
        rows = [sub] if "estimate" in sub else list(sub.values())
        for row in rows:
            if isinstance(row, dict) and row.get("truth") is not None:
                return True
    return False


def _row_flag(row: Dict, y_kind: str) -> str:
    est = row.get("estimate")
    if est is None:
        return " "
    if y_kind == "binary" and abs(est) > 1.0 + 1e-6:
        return _c("✗", "red")
    if (
        row.get("g_comp") is not None
        and abs(row["g_comp"]) < 1e-2
        and abs(est) > 10.0 * max(abs(row["g_comp"]), 1e-6)
    ):
        return _c("!", "yellow")
    return _c("✓", "green")


# --------------------------------------------------------------------------- #
# pretty print
# --------------------------------------------------------------------------- #

def pretty_print_summary(
    summary: Dict,
    label: str = "DR-DGNN",
    y_kind: str = "binary",
    y_mean: Optional[float] = None,
    max_w_clip: Optional[float] = None,
    raise_on_violation: bool = False,
):
    print(f"\n=== {label} ===")
    has_truth_any = _has_truth(summary)

    collapse_rows_seen = []

    def _print_date_row(gl, row):
        flag = _row_flag(row, y_kind)
        if flag == _c("!", "yellow"):
            collapse_rows_seen.append(f"DATE(g={gl})")
        if has_truth_any:
            if row.get("truth") is None:
                print(f"  {flag} {gl:>6.2f} | {row['estimate']:>10.4f} | {'--':>10} | {'--':>10} | {'--':>10}")
            else:
                print(f"  {flag} {gl:>6.2f} | {row['estimate']:>10.4f} | {row['truth']:>10.4f} | "
                      f"{row['bias']:>10.4f} | {row['abs_bias']:>10.4f}")
        else:
            print(f"  {flag} {gl:>6.2f} | {row['estimate']:>10.4f} | {row['se']:>10.4f}")

    if "DATE" in summary and summary["DATE"]:
        print("\n  DATE(g):")
        if has_truth_any:
            print(f"      {'g':>6} | {'estimate':>10} | {'truth':>10} | {'bias':>10} | {'|bias|':>10}")
        else:
            print(f"      {'g':>6} | {'estimate':>10} | {'se':>10}")
        for gl, row in sorted(summary["DATE"].items()):
            _print_date_row(gl, row)

    if "SATE" in summary and summary["SATE"]:
        print("\n  SATE:")
        for key, row in summary["SATE"].items():
            flag = _row_flag(row, y_kind)
            if flag == _c("!", "yellow"):
                collapse_rows_seen.append(f"SATE[{key}]")
            if row.get("truth") is None:
                print(f"  {flag} {key}: estimate={row['estimate']:.4f}  se={row['se']:.4f}")
            else:
                print(f"  {flag} {key}: estimate={row['estimate']:.4f}  truth={row['truth']:.4f}  "
                      f"bias={row['bias']:+.4f}")

    if "TATE" in summary and isinstance(summary["TATE"], dict):
        row = summary["TATE"]
        flag = _row_flag(row, y_kind)
        if flag == _c("!", "yellow"):
            collapse_rows_seen.append("TATE")
        if row.get("truth") is None:
            print(f"\n  {flag} TATE: estimate={row['estimate']:.4f}  se={row['se']:.4f}")
        else:
            print(f"\n  {flag} TATE: estimate={row['estimate']:.4f}  truth={row['truth']:.4f}  "
                  f"bias={row['bias']:+.4f}")

    if "POLICY" in summary and summary["POLICY"]:
        print("\n  Overlap-adaptive policy estimands:")
        for key, row in summary["POLICY"].items():
            flag = _row_flag(row, y_kind)
            if row.get("truth") is None:
                print(f"  {flag} {key}: estimate={row['estimate']:.4f}  se={row['se']:.4f}")
            else:
                print(f"  {flag} {key}: estimate={row['estimate']:.4f}  truth={row['truth']:.4f}  bias={row['bias']:+.4f}")

    # ---- sanity-check section ----
    oob_msgs, warn_msgs = run_sanity_checks(
        summary, y_kind=y_kind, y_mean=y_mean,
        max_w_clip=max_w_clip, raise_on_violation=raise_on_violation,
    )

    if oob_msgs:
        print("\n  " + _c("[ERROR — out-of-bounds estimates]", "red"))
        for m in oob_msgs:
            print(m)

    if warn_msgs:
        print("\n  " + _c("[!] AIPW-collapse note:", "yellow"))
        print("  " + _c("    Rows marked ! have |g_comp| ≈ 0, meaning the outcome head", "yellow"))
        print("  " + _c("    μ̂ is near-constant in (a, g). The DR estimate equals Hájek-IPW.", "yellow"))
        print("  " + _c("    To fix: in your cfg.yaml, verify that:", "yellow"))
        print("  " + _c("        model.outcome_head_type: 'r_learner'", "yellow"))
        # v12: context-aware advice based on y_mean
        if y_mean is not None and y_mean < 0.35:
            # Imbalanced case (like M4 with ȳ ≈ 0.23)
            print("  " + _c("        train.use_focal_loss: true", "yellow"))
            print("  " + _c(f"        train.focal_gamma: 2.0              # (ȳ={y_mean:.2f}: avoid γ>2.5, which over-suppresses negatives)", "yellow"))
            print("  " + _c(f"        train.focal_alpha: 0.75             # (ȳ={y_mean:.2f}: moderate class reweighting)", "yellow"))
            print("  " + _c("        train.warmup_epochs: 60              # longer warmup for imbalanced Y", "yellow"))
            print("  " + _c("        train.outcome_lr_multiplier: 5.0     # aggressive head learning", "yellow"))
        elif y_mean is not None and y_mean > 0.45:
            # Balanced case (like M3 with ȳ ≈ 0.58)
            print("  " + _c("        train.use_focal_loss: false           # balanced Y, focal loss unnecessary", "yellow"))
            print("  " + _c("        train.warmup_epochs: 30", "yellow"))
            print("  " + _c("        train.outcome_lr_multiplier: 3.0", "yellow"))
        else:
            print("  " + _c("        train.use_focal_loss: true", "yellow"))
            print("  " + _c("        train.focal_gamma: 2.0", "yellow"))
            print("  " + _c("        train.focal_alpha: 0.75", "yellow"))
            print("  " + _c("        train.warmup_epochs: 30", "yellow"))
            print("  " + _c("        train.outcome_lr_multiplier: 3.0", "yellow"))
        print("  " + _c("        train.early_stop_metric: 'brier'", "yellow"))
        print("  " + _c("    See semi_synthetic.yaml for the full rationale.", "yellow"))
        if y_mean is not None:
            print("  " + _c(f"    (observed ȳ = {y_mean:.4f}, constant-predictor Brier = {y_mean*(1-y_mean):.4f})", "yellow"))
