#!/usr/bin/env python3
"""Illustrate overlap-adaptive support-aware policy targets.

This figure is intended for README, slides, or paper supplementary material.
By default it uses synthetic illustrative exposure values, so it contains no
patient-level data. You may optionally load an aggregate/sanitized exposure
vector from .npy/.csv/.json.

Usage:
    python scripts/make_policy_support_fig.py --out figures/support_aware_policy.png

Optional with a saved exposure vector:
    python scripts/make_policy_support_fig.py --observed-g outputs/safe_g_values.npy
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib.pyplot as plt


COLOR_SUPPORT = "#F7E2C6"
COLOR_TARGET = "#1f77b4"
COLOR_LOW = "#2ca02c"
COLOR_HIGH = "#d62728"
COLOR_GRAY = "#666666"


def _flatten_json(obj: Any) -> list[float]:
    vals: list[float] = []
    if isinstance(obj, dict):
        for v in obj.values():
            vals.extend(_flatten_json(v))
    elif isinstance(obj, list):
        for v in obj:
            vals.extend(_flatten_json(v))
    else:
        try:
            vals.append(float(obj))
        except Exception:
            pass
    return vals


def load_numeric_array(path: str | Path) -> np.ndarray:
    """Load numeric values from .npy, .npz, .csv/.txt, or .json."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    suffix = p.suffix.lower()
    if suffix == ".npy":
        arr = np.load(p)
    elif suffix == ".npz":
        z = np.load(p)
        if not z.files:
            raise ValueError(f"empty npz file: {p}")
        arr = z[z.files[0]]
    elif suffix in {".csv", ".txt", ".tsv"}:
        delimiter = "," if suffix == ".csv" else None
        arr = np.genfromtxt(p, delimiter=delimiter)
    elif suffix == ".json":
        with p.open() as f:
            arr = np.asarray(_flatten_json(json.load(f)), dtype=float)
    else:
        raise ValueError(f"unsupported file type: {p.suffix}")
    arr = np.asarray(arr, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    return arr


def synthetic_exposure_values(n: int, seed: int) -> np.ndarray:
    """Generate a non-patient illustrative exposure distribution."""
    rng = np.random.default_rng(seed)
    # A low-to-moderate exposure distribution with a small mass near zero.
    x1 = rng.beta(2.0, 7.0, size=int(n * 0.75))
    x2 = rng.beta(5.0, 5.0, size=int(n * 0.20))
    x0 = rng.uniform(0.0, 0.03, size=n - len(x1) - len(x2))
    g = np.concatenate([x0, x1, x2])
    g = np.clip(g, 0.0, 1.0)
    rng.shuffle(g)
    return g


def compute_policy(g: np.ndarray, q_low: float, q_high: float, shift_delta: float, min_delta: float, clip_eps: float):
    finite = np.isfinite(g)
    if finite.sum() == 0:
        raise ValueError("No finite exposure values available.")
    support_low = float(np.quantile(g[finite], q_low))
    support_high = float(np.quantile(g[finite], q_high))
    support_low = max(clip_eps, min(1.0 - clip_eps, support_low))
    support_high = max(support_low + min_delta, min(1.0 - clip_eps, support_high))

    grid = np.linspace(0.0, 1.0, 500)
    half = shift_delta / 2.0
    g_low = np.clip(grid - half, support_low, support_high)
    g_high = np.clip(grid + half, support_low, support_high)
    valid = (g_high - g_low) >= min_delta
    return grid, g_low, g_high, valid, support_low, support_high


def plot_support_policy(
    out: str | Path,
    observed_g: np.ndarray | None = None,
    *,
    q_low: float = 0.20,
    q_high: float = 0.80,
    shift_delta: float = 0.20,
    min_delta: float = 0.03,
    clip_eps: float = 0.02,
    seed: int = 42,
) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    if observed_g is None:
        g = synthetic_exposure_values(8000, seed)
        distribution_label = "Illustrative exposure distribution"
    else:
        g = np.asarray(observed_g, dtype=float).ravel()
        g = g[np.isfinite(g)]
        if g.size == 0:
            raise ValueError("observed_g contains no finite values")
        g = np.clip(g, 0.0, 1.0)
        distribution_label = "Observed exposure distribution"

    grid, g_low, g_high, valid, support_low, support_high = compute_policy(
        g, q_low=q_low, q_high=q_high, shift_delta=shift_delta, min_delta=min_delta, clip_eps=clip_eps
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax0, ax1 = axes

    # Panel A: exposure support.
    ax0.hist(g, bins=45, density=True, alpha=0.72, color="#B8C7D9", edgecolor="white", linewidth=0.3)
    ax0.axvspan(support_low, support_high, color=COLOR_SUPPORT, alpha=0.65, label="Overlap support")
    ax0.axvline(support_low, color="#444444", linestyle="--", linewidth=1.4)
    ax0.axvline(support_high, color="#444444", linestyle="--", linewidth=1.4)
    ax0.text(support_low, ax0.get_ylim()[1] * 0.92, f"q{int(q_low*100)}", ha="right", va="top", fontsize=9)
    ax0.text(support_high, ax0.get_ylim()[1] * 0.92, f"q{int(q_high*100)}", ha="left", va="top", fontsize=9)
    ax0.set_title("A. Empirical exposure support", loc="left", fontweight="bold", fontsize=12)
    ax0.set_xlabel("Neighbor exposure $g_{it}$")
    ax0.set_ylabel("Density")
    ax0.legend(frameon=False, loc="upper right")
    ax0.text(
        0.02,
        0.98,
        distribution_label,
        transform=ax0.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color=COLOR_GRAY,
    )

    # Panel B: policy map.
    ax1.fill_between(grid, g_low, g_high, where=valid, color=COLOR_SUPPORT, alpha=0.70, label="Feasible policy interval")
    ax1.plot(grid, grid, color="#888888", linestyle="--", linewidth=1.0, label="Observed exposure")
    ax1.plot(grid, g_low, color=COLOR_LOW, linewidth=2.0, label="$g_{low,it}$")
    ax1.plot(grid, g_high, color=COLOR_HIGH, linewidth=2.0, label="$g_{high,it}$")
    ax1.axvline(support_low, color="#444444", linestyle=":", linewidth=1.1)
    ax1.axvline(support_high, color="#444444", linestyle=":", linewidth=1.1)
    ax1.axhline(support_low, color="#444444", linestyle=":", linewidth=1.1)
    ax1.axhline(support_high, color="#444444", linestyle=":", linewidth=1.1)
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_title("B. Local shift clipped to support", loc="left", fontweight="bold", fontsize=12)
    ax1.set_xlabel("Observed exposure $g_{it}$")
    ax1.set_ylabel("Policy targets")
    ax1.legend(frameon=False, loc="lower right")

    # A few illustrative arrows.
    example_x = np.array([support_low + 0.05, (support_low + support_high) / 2.0, support_high - 0.05])
    example_x = np.clip(example_x, 0.03, 0.97)
    half = shift_delta / 2.0
    for x in example_x:
        lo = np.clip(x - half, support_low, support_high)
        hi = np.clip(x + half, support_low, support_high)
        ax1.annotate("", xy=(x, hi), xytext=(x, lo), arrowprops=dict(arrowstyle="<->", lw=1.2, color="#333333"))
        ax1.plot([x], [x], marker="o", color=COLOR_TARGET, markersize=4)

    fig.suptitle("Support-aware exposure-policy targets", fontsize=16, fontweight="bold", y=1.02)
    fig.text(
        0.5,
        -0.02,
        "Policy targets are defined by local exposure shifts, then clipped to empirical overlap support.",
        ha="center",
        fontsize=10,
    )
    plt.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate support-aware policy illustration figure.")
    parser.add_argument("--out", default="figures/support_aware_policy.png")
    parser.add_argument("--observed-g", default=None, help="Optional .npy/.npz/.csv/.json array of exposure values.")
    parser.add_argument("--quantile-low", type=float, default=0.20)
    parser.add_argument("--quantile-high", type=float, default=0.80)
    parser.add_argument("--shift-delta", type=float, default=0.20)
    parser.add_argument("--min-effective-delta", type=float, default=0.03)
    parser.add_argument("--clip-eps", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    g = load_numeric_array(args.observed_g) if args.observed_g else None
    plot_support_policy(
        args.out,
        g,
        q_low=args.quantile_low,
        q_high=args.quantile_high,
        shift_delta=args.shift_delta,
        min_delta=args.min_effective_delta,
        clip_eps=args.clip_eps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
