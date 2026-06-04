#!/usr/bin/env python
"""
Generate paper-/README-ready OA-DR-DGNN result figures from aggregate JSON outputs.

Outputs:
  1. fig_m3_date_bias_diagnostic.{png,pdf,svg}
  2. fig_m3_policy_recovery.{png,pdf,svg}
  3. fig_m4_date_placebo_vs_real.{png,pdf,svg}
  4. fig_m4_policy_placebo_vs_real.{png,pdf,svg}

The default title mode is "compact" for GitHub/slide readability. For paper
manuscripts, use --title-mode none and explain the figure in the caption.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

BLUE = "#1f77b4"
ORANGE = "#ff7f0e"
GRAY = "#6f6f6f"
BLACK = "#222222"
ZERO_LINE = "#666666"
LIGHT_GRID = "#e6e6e6"

POLICY_KEYS = [
    "OP_TATE",
    "q20_q80_d20__OP_TATE",
    "q25_q75_d20__OP_TATE",
    "q20_q80_d15__OP_TATE",
    "q25_q75_d15__OP_TATE",
]


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 10.5,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
        "axes.linewidth": 1.05,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_json(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        print(f"[skip] Missing file: {p}")
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def fnum(x: Any, default: float = float("nan")) -> float:
    try:
        if x is None:
            return default
        y = float(x)
        if math.isnan(y):
            return default
        return y
    except Exception:
        return default


def row_mean(row: Dict[str, Any]) -> float:
    return fnum(row.get("mean", row.get("dr", row.get("estimate"))))


def row_se(row: Dict[str, Any]) -> float:
    return fnum(row.get("mean_se", row.get("se_dr", row.get("se"))))


def row_truth(row: Dict[str, Any]) -> float:
    return fnum(row.get("mean_truth", row.get("truth")))


def row_bias(row: Dict[str, Any]) -> float:
    for key in ("bias_mean", "mean_bias", "bias"):
        if key in row:
            return fnum(row.get(key))
    mean = row_mean(row)
    truth = row_truth(row)
    if math.isfinite(mean) and math.isfinite(truth):
        return mean - truth
    return float("nan")


def ci95(se: float) -> float:
    return 1.96 * se if math.isfinite(se) else float("nan")


def sorted_numeric_keys(d: Dict[str, Any]) -> List[str]:
    def sort_key(k: str) -> Tuple[int, float, str]:
        try:
            return (0, float(k), str(k))
        except Exception:
            return (1, 999.0, str(k))
    return sorted(list(d.keys()), key=sort_key)


def clean_policy_label(key: str) -> str:
    if key == "OP_TATE":
        return "OP-TATE"
    k = key.replace("__OP_TATE", "")
    m = re.match(r"q(\d+)_q(\d+)_d(\d+)", k)
    if m:
        ql, qh, d = m.groups()
        return f"q{ql}/{qh} Δ{d}\nOP-TATE"
    return key.replace("__", "\n").replace("_", "-")


def extract_policy_rows(agg: Dict[str, Any]) -> Tuple[List[str], List[Dict[str, Any]]]:
    policy = agg.get("POLICY", {}) or {}
    keys = [k for k in POLICY_KEYS if k in policy]
    return keys, [policy[k] for k in keys]


def title_pair(kind: str, mode: str) -> Tuple[str, Optional[str]]:
    """Return title/subtitle under the requested verbosity."""
    if mode == "none":
        return "", None
    compact = {
        "m3_date": ("Pointwise DATE bias diagnostic", "Policy estimands are the primary M3 target."),
        "m3_policy": ("M3 policy-effect recovery", "Dots: estimates with 95% CIs; black ticks: oracle ground truth."),
        "m4_date": ("M4 DATE placebo validation", "Patient-permuted placebo estimates attenuate toward zero."),
        "m4_policy": ("Locked-policy OP-TATE placebo validation", "Real and placebo runs evaluate the same support-aware targets."),
    }
    full = {
        "m3_date": ("Pointwise DATE recovery under semi-synthetic ground truth", "Diagnostic only; policy estimands are the primary M3 target."),
        "m3_policy": ("Semi-synthetic recovery of overlap-adaptive policy effects", "Dots show estimates with 95% CIs; black ticks show oracle ground truth."),
        "m4_date": ("Real vs patient-permuted DATE estimates in M4", "Placebo estimates attenuate toward zero under treatment-trajectory permutation."),
        "m4_policy": ("Locked-policy placebo validation for OP-TATE", "Real and placebo runs evaluate the same support-aware policy targets."),
    }
    return (full if mode == "full" else compact)[kind]


def add_figure_title(fig: plt.Figure, title: str, subtitle: Optional[str], mode: str) -> float:
    """Add figure title; return top boundary for tight_layout rect."""
    if mode == "none" or not title:
        return 0.98
    fig.suptitle(title, fontsize=14 if mode == "compact" else 15, fontweight="bold", y=0.965)
    if subtitle:
        fig.text(0.5, 0.908, subtitle, ha="center", va="top", fontsize=9.5, color="#555555")
    return 0.895


def save_figure(fig: plt.Figure, out_png: Path, *, bottom: float = 0.08, top: float = 0.895) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0.03, bottom, 0.98, top])
    fig.savefig(out_png, bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_png.with_suffix(".svg"), bbox_inches="tight")
    print(f"[write] {out_png}")
    plt.close(fig)


def add_zero_line(ax: plt.Axes) -> None:
    ax.axhline(0.0, color=ZERO_LINE, linestyle="--", linewidth=1.1, zorder=0)


def soften_axes(ax: plt.Axes) -> None:
    ax.grid(axis="y", color=LIGHT_GRID, linewidth=0.8, linestyle="--", alpha=0.85)
    ax.set_axisbelow(True)


def make_m3_date_bias_diagnostic(m3: Dict[str, Any], out_dir: Path, title_mode: str) -> None:
    date = m3.get("DATE", {}) or {}
    if not date:
        print("[skip] M3 DATE rows not found.")
        return

    g_keys = sorted_numeric_keys(date)
    dr_labels, dr_biases, dr_errs = [], [], []
    for g in g_keys:
        row = date[g]
        dr_labels.append(f"g={float(g):.2f}")
        dr_biases.append(row_bias(row))
        dr_errs.append(ci95(row_se(row)))

    baselines = m3.get("baselines", {}) or {}
    truth_vals = [row_truth(date[g]) for g in g_keys]
    truth_vals = [x for x in truth_vals if math.isfinite(x)]
    avg_truth = float(np.mean(truth_vals)) if truth_vals else float("nan")

    baseline_labels, baseline_biases, baseline_errs = [], [], []
    for name, row in baselines.items():
        mean, se = row_mean(row), row_se(row)
        if "bias_mean" in row or "mean_bias" in row:
            b = row_bias(row)
        elif math.isfinite(mean) and math.isfinite(avg_truth):
            b = mean - avg_truth
        else:
            b = float("nan")
        baseline_labels.append(name.replace("_", " "))
        baseline_biases.append(b)
        baseline_errs.append(ci95(se))

    x_dr = np.arange(len(dr_labels))
    x_bl = np.arange(len(baseline_labels)) + len(dr_labels) + 1
    fig, ax = plt.subplots(figsize=(9.7, 4.7))
    title, subtitle = title_pair("m3_date", title_mode)
    top = add_figure_title(fig, title, subtitle, title_mode)

    ax.errorbar(x_dr, dr_biases, yerr=dr_errs, fmt="o", color=BLUE, ecolor=BLUE,
                elinewidth=1.6, capsize=4, markersize=5.5, label="DR-DGNN DATE")
    if baseline_labels:
        ax.errorbar(x_bl, baseline_biases, yerr=baseline_errs, fmt="s", color=GRAY, ecolor=GRAY,
                    elinewidth=1.6, capsize=4, markersize=5.5, label="Interference-naive baselines")
    add_zero_line(ax)
    soften_axes(ax)
    ax.set_xticks(list(x_dr) + list(x_bl))
    ax.set_xticklabels(dr_labels + baseline_labels, rotation=28, ha="right")
    ax.set_ylabel("Bias relative to ground truth")
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    save_figure(fig, out_dir / "fig_m3_date_bias_diagnostic.png", bottom=0.16, top=top)


def make_m3_policy_recovery(m3: Dict[str, Any], out_dir: Path, title_mode: str) -> None:
    keys, rows = extract_policy_rows(m3)
    if not keys:
        print("[skip] M3 POLICY rows not found.")
        return
    labels = [clean_policy_label(k) for k in keys]
    estimates = [row_mean(r) for r in rows]
    errs = [ci95(row_se(r)) for r in rows]
    truths = [row_truth(r) for r in rows]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    title, subtitle = title_pair("m3_policy", title_mode)
    top = add_figure_title(fig, title, subtitle, title_mode)

    ax.errorbar(x, estimates, yerr=errs, fmt="o", color=BLUE, ecolor=BLUE,
                elinewidth=1.6, capsize=4, markersize=5.5)
    for xi, truth in zip(x, truths):
        if math.isfinite(truth):
            ax.hlines(truth, xi - 0.20, xi + 0.20, color=BLACK, linewidth=2.1)
    soften_axes(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("OP-TATE")
    truth_proxy = plt.Line2D([0], [0], color=BLACK, linewidth=2.1)
    estimate_proxy = plt.Line2D([0], [0], marker="o", color=BLUE, linestyle="None", markersize=5.5)
    ax.legend([truth_proxy, estimate_proxy], ["Ground truth", "Estimate"], frameon=False, loc="upper right", fontsize=10)
    save_figure(fig, out_dir / "fig_m3_policy_recovery.png", bottom=0.18, top=top)


def make_m4_date_placebo_vs_real(m4: Dict[str, Any], m4_placebo: Dict[str, Any], out_dir: Path, title_mode: str) -> None:
    date_real = m4.get("DATE", {}) or {}
    date_placebo = m4_placebo.get("DATE", {}) or {}
    keys = [k for k in sorted_numeric_keys(date_real) if k in date_placebo]
    if not keys:
        print("[skip] Matching M4 DATE rows not found.")
        return
    labels = [f"g={float(k):.2f}" for k in keys]
    real = [row_mean(date_real[k]) for k in keys]
    real_err = [ci95(row_se(date_real[k])) for k in keys]
    placebo = [row_mean(date_placebo[k]) for k in keys]
    placebo_err = [ci95(row_se(date_placebo[k])) for k in keys]
    x = np.arange(len(labels)); offset = 0.13

    fig, ax = plt.subplots(figsize=(9.0, 4.7))
    title, subtitle = title_pair("m4_date", title_mode)
    top = add_figure_title(fig, title, subtitle, title_mode)
    ax.errorbar(x - offset, real, yerr=real_err, fmt="o", color=BLUE, ecolor=BLUE,
                elinewidth=1.6, capsize=4, markersize=5.5, label="Real treatment")
    ax.errorbar(x + offset, placebo, yerr=placebo_err, fmt="s", color=ORANGE, ecolor=ORANGE,
                elinewidth=1.6, capsize=4, markersize=5.5, label="Patient-permuted placebo")
    add_zero_line(ax); soften_axes(ax)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("DATE estimate")
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    save_figure(fig, out_dir / "fig_m4_date_placebo_vs_real.png", bottom=0.10, top=top)


def comparison_rows_by_label(comp: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    rows = []
    rows.extend(comp.get("main_table", []) or [])
    rows.extend(comp.get("diagnostic_table", []) or [])
    return {str(r.get("label", "")): r for r in rows if r.get("label") is not None}


def make_m4_policy_placebo_from_comparison(comp: Dict[str, Any], out_dir: Path, title_mode: str) -> bool:
    by_label = comparison_rows_by_label(comp)
    labels_raw = [f"POLICY.{k}" for k in POLICY_KEYS if f"POLICY.{k}" in by_label]
    if not labels_raw:
        print("[skip] OP-TATE POLICY rows not found in comparison JSON.")
        return False
    labels = [clean_policy_label(x.replace("POLICY.", "")) for x in labels_raw]
    real = [fnum(by_label[x].get("real")) for x in labels_raw]
    real_err = [ci95(fnum(by_label[x].get("real_se"))) for x in labels_raw]
    placebo = [fnum(by_label[x].get("placebo")) for x in labels_raw]
    placebo_err = [ci95(fnum(by_label[x].get("placebo_se"))) for x in labels_raw]
    _plot_m4_policy_placebo(labels, real, real_err, placebo, placebo_err, out_dir, title_mode)
    return True


def make_m4_policy_placebo_from_aggregates(m4: Dict[str, Any], m4_placebo: Dict[str, Any], out_dir: Path, title_mode: str) -> None:
    policy_real = m4.get("POLICY", {}) or {}
    policy_placebo = m4_placebo.get("POLICY", {}) or {}
    keys = [k for k in POLICY_KEYS if k in policy_real and k in policy_placebo]
    if not keys:
        print("[skip] OP-TATE POLICY rows not found in aggregate JSONs.")
        return
    labels = [clean_policy_label(k) for k in keys]
    real = [row_mean(policy_real[k]) for k in keys]
    real_err = [ci95(row_se(policy_real[k])) for k in keys]
    placebo = [row_mean(policy_placebo[k]) for k in keys]
    placebo_err = [ci95(row_se(policy_placebo[k])) for k in keys]
    _plot_m4_policy_placebo(labels, real, real_err, placebo, placebo_err, out_dir, title_mode)


def _plot_m4_policy_placebo(labels: List[str], real: List[float], real_err: List[float], placebo: List[float], placebo_err: List[float], out_dir: Path, title_mode: str) -> None:
    x = np.arange(len(labels)); offset = 0.13
    fig, ax = plt.subplots(figsize=(9.2, 4.7))
    title, subtitle = title_pair("m4_policy", title_mode)
    top = add_figure_title(fig, title, subtitle, title_mode)
    ax.errorbar(x - offset, real, yerr=real_err, fmt="o", color=BLUE, ecolor=BLUE,
                elinewidth=1.6, capsize=4, markersize=5.5, label="Real treatment")
    ax.errorbar(x + offset, placebo, yerr=placebo_err, fmt="s", color=ORANGE, ecolor=ORANGE,
                elinewidth=1.6, capsize=4, markersize=5.5, label="Patient-permuted placebo")
    add_zero_line(ax); soften_axes(ax)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_ylabel("OP-TATE estimate")
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    save_figure(fig, out_dir / "fig_m4_policy_placebo_vs_real.png", bottom=0.18, top=top)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate OA-DR-DGNN paper figures from aggregate JSON files.")
    p.add_argument("--m3-agg", default=None)
    p.add_argument("--m4-agg", default=None)
    p.add_argument("--m4-placebo", default=None)
    p.add_argument("--comparison", default=None)
    p.add_argument("--out-dir", default="figures")
    p.add_argument("--title-mode", choices=["compact", "full", "none"], default="compact",
                   help="compact is best for README; none is best for manuscript figures with captions.")
    return p.parse_args()


def main() -> None:
    set_style()
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m3 = load_json(args.m3_agg)
    m4 = load_json(args.m4_agg)
    m4_placebo = load_json(args.m4_placebo)
    comparison = load_json(args.comparison)
    if m3 is not None:
        make_m3_date_bias_diagnostic(m3, out_dir, args.title_mode)
        make_m3_policy_recovery(m3, out_dir, args.title_mode)
    if m4 is not None and m4_placebo is not None:
        make_m4_date_placebo_vs_real(m4, m4_placebo, out_dir, args.title_mode)
    made_policy = False
    if comparison is not None:
        made_policy = make_m4_policy_placebo_from_comparison(comparison, out_dir, args.title_mode)
    if not made_policy and m4 is not None and m4_placebo is not None:
        make_m4_policy_placebo_from_aggregates(m4, m4_placebo, out_dir, args.title_mode)
    print("[done] Figure generation complete.")


if __name__ == "__main__":
    main()
