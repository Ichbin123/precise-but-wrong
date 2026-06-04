#!/usr/bin/env python3
"""Generate a paper/GitHub-ready OA-DR-DGNN workflow diagram.

Usage:
    python scripts/make_method_diagram.py --out figures/method_overview.png

Outputs:
    figures/method_overview.png
    figures/method_overview.pdf
"""
from __future__ import annotations

import argparse
import textwrap
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

COLORS = {
    "input": "#EAF2FF",       # light blue
    "model": "#F2EDFF",       # light purple
    "estimate": "#F7E2C6",    # slightly stronger warm orange
    "validation": "#EAF7EA",  # light green
    "callout": "#FFF7CC",     # light yellow
    "edge": "#222222",
}

INPUT_BOXES = [
    ("Longitudinal panel", "X_it, A_it, Y_it"),
    ("Dynamic graph", "G_t from ward co-location"),
    ("Exposure mapping", "g_it = φ(A_neighbors, G_t)"),
]

MODEL_BOXES = [
    ("Graph encoder", "ST-GNN + causal temporal model"),
    ("Outcome model", "μ(a, g, H_it)"),
    ("Assignment models", "π(a|H_it), f(g|a,H_it)"),
]

VALIDATION_BOXES = [
    ("M3", "Semi-synthetic recovery"),
    ("M4", "Real-outcome effects"),
    ("Placebo", "Locked-policy validation"),
]

Node = Dict[str, float]
Point = Tuple[float, float]


def draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    body: str,
    *,
    facecolor: str,
    linewidth: float = 1.6,
    title_size: int = 12,
    body_size: int = 9,
    wrap_width: int = 26,
    number: int | None = None,
) -> Node:
    """Draw a rounded box and return anchor metadata."""
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        linewidth=linewidth,
        edgecolor=COLORS["edge"],
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(patch)

    if number is not None:
        ax.text(
            x + 0.020,
            y + h - 0.020,
            str(number),
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            bbox=dict(boxstyle="circle,pad=0.22", facecolor="white", edgecolor="#444444", linewidth=1.0),
            zorder=4,
        )

    ax.text(
        x + w / 2,
        y + h * 0.65,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        zorder=3,
    )

    wrapped = "\n".join(textwrap.wrap(body, width=wrap_width))
    ax.text(
        x + w / 2,
        y + h * 0.34,
        wrapped,
        ha="center",
        va="center",
        fontsize=body_size,
        zorder=3,
    )
    return {"x": x, "y": y, "w": w, "h": h}


def left_mid(n: Node) -> Point:
    return (n["x"], n["y"] + n["h"] / 2)


def right_mid(n: Node) -> Point:
    return (n["x"] + n["w"], n["y"] + n["h"] / 2)


def top_mid(n: Node) -> Point:
    return (n["x"] + n["w"] / 2, n["y"] + n["h"])


def bottom_mid(n: Node) -> Point:
    return (n["x"] + n["w"] / 2, n["y"])


def point(n: Node, x_frac: float, y_frac: float) -> Point:
    return (n["x"] + n["w"] * x_frac, n["y"] + n["h"] * y_frac)


def draw_arrow(ax, start: Point, end: Point, *, style: str = "main", rad: float = 0.0) -> None:
    styles = {
        "main": dict(linewidth=2.0, linestyle="-", mutation_scale=18, alpha=0.95),
        "secondary": dict(linewidth=1.4, linestyle="-", mutation_scale=15, alpha=0.80),
        "diagnostic": dict(linewidth=1.4, linestyle="--", mutation_scale=15, alpha=0.85),
    }
    if style not in styles:
        raise ValueError(f"unknown arrow style: {style}")
    s = styles[style]
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="->",
        linewidth=s["linewidth"],
        linestyle=s["linestyle"],
        mutation_scale=s["mutation_scale"],
        color=COLORS["edge"],
        alpha=s["alpha"],
        shrinkA=8,
        shrinkB=8,
        connectionstyle=f"arc3,rad={rad}",
        zorder=1,
    )
    ax.add_patch(arrow)


def add_column_label(ax, x: float, w: float, label: str) -> None:
    ax.text(
        x + w / 2,
        0.865,
        label.upper(),
        ha="center",
        va="center",
        fontsize=10,
        fontweight="bold",
        color="#555555",
        zorder=5,
    )


def add_callout(ax) -> None:
    callout = FancyBboxPatch(
        (0.08, 0.045),
        0.84,
        0.105,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        linewidth=1.5,
        edgecolor="#444444",
        facecolor=COLORS["callout"],
        zorder=2,
    )
    ax.add_patch(callout)
    ax.text(0.105, 0.118, "Main claim", fontsize=13, fontweight="bold", ha="left", va="center", zorder=3)
    claim = (
        "Estimate direct and policy-level effects only where empirical exposure overlap is credible. "
        "Unsupported spillover-only contrasts are reported as diagnostics."
    )
    ax.text(0.105, 0.078, "\n".join(textwrap.wrap(claim, 96)), fontsize=10.5, ha="left", va="center", zorder=3)


def build_figure(out: str | Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(16, 9))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.952, "OA-DR-DGNN workflow", ha="center", va="center", fontsize=25, fontweight="bold")
    ax.text(
        0.5,
        0.915,
        "Support-aware doubly robust estimation under time-varying network interference",
        ha="center",
        va="center",
        fontsize=14,
    )

    # Geometry.
    x_input, w_input = 0.05, 0.19
    x_model, w_model = 0.31, 0.19
    x_est, w_est = 0.57, 0.22
    x_val, w_val = 0.84, 0.13
    y_rows = [0.66, 0.44, 0.22]
    h = 0.13

    add_column_label(ax, x_input, w_input, "Data")
    add_column_label(ax, x_model, w_model, "Nuisance learning")
    add_column_label(ax, x_est, w_est, "Estimation")
    add_column_label(ax, x_val, w_val, "Validation")

    inputs = [
        draw_box(ax, x_input, y, w_input, h, title, body, facecolor=COLORS["input"], number=1 if i == 0 else None)
        for i, ((title, body), y) in enumerate(zip(INPUT_BOXES, y_rows))
    ]
    graph_encoder = draw_box(
        ax,
        x_model,
        y_rows[0],
        w_model,
        h,
        *MODEL_BOXES[0],
        facecolor=COLORS["model"],
        linewidth=2.2,
        number=2,
    )
    outcome_model = draw_box(ax, x_model, y_rows[1], w_model, h, *MODEL_BOXES[1], facecolor=COLORS["model"], linewidth=1.9)
    assignment_models = draw_box(ax, x_model, y_rows[2], w_model, h, *MODEL_BOXES[2], facecolor=COLORS["model"], linewidth=1.6)

    crossfit = draw_box(
        ax,
        x_est,
        0.715,
        w_est,
        0.10,
        "Cross-fitting",
        "K-fold nuisance estimation",
        facecolor=COLORS["estimate"],
        title_size=12,
        body_size=9,
    )
    dr_est = draw_box(
        ax,
        x_est,
        0.475,
        w_est,
        0.15,
        "DR effect estimation",
        "DATE, TATE, OP-TATE",
        facecolor=COLORS["estimate"],
        linewidth=2.4,
        title_size=12,
        body_size=9,
        number=3,
    )
    policy_targets = draw_box(
        ax,
        x_est,
        0.225,
        w_est,
        0.15,
        "Support-aware policy targets",
        "g_low,it and g_high,it within overlap support",
        facecolor=COLORS["estimate"],
        linewidth=2.2,
        title_size=11,
        body_size=8.8,
        wrap_width=30,
    )

    validations = [
        draw_box(ax, x_val, y, w_val, h, title, body, facecolor=COLORS["validation"], number=4 if i == 0 else None, wrap_width=20)
        for i, ((title, body), y) in enumerate(zip(VALIDATION_BOXES, y_rows))
    ]
    m3, m4, placebo = validations

    # Input to representation and nuisance blocks.
    draw_arrow(ax, right_mid(inputs[0]), left_mid(graph_encoder), style="main", rad=0.00)
    draw_arrow(ax, right_mid(inputs[1]), left_mid(graph_encoder), style="main", rad=0.12)
    draw_arrow(ax, right_mid(inputs[2]), left_mid(assignment_models), style="main", rad=0.00)
    draw_arrow(ax, right_mid(inputs[1]), left_mid(assignment_models), style="secondary", rad=-0.12)

    # Encoder to nuisance heads.
    draw_arrow(ax, bottom_mid(graph_encoder), top_mid(outcome_model), style="secondary", rad=0.00)
    draw_arrow(ax, right_mid(graph_encoder), right_mid(assignment_models), style="secondary", rad=-0.23)

    # Nuisance learning to estimation.
    draw_arrow(ax, right_mid(graph_encoder), left_mid(crossfit), style="secondary", rad=0.00)
    draw_arrow(ax, right_mid(outcome_model), left_mid(dr_est), style="main", rad=0.00)
    draw_arrow(ax, right_mid(assignment_models), left_mid(dr_est), style="main", rad=-0.08)
    draw_arrow(ax, bottom_mid(crossfit), top_mid(dr_est), style="main", rad=0.00)
    draw_arrow(ax, right_mid(assignment_models), left_mid(policy_targets), style="main", rad=0.00)
    draw_arrow(ax, top_mid(policy_targets), bottom_mid(dr_est), style="main", rad=0.00)

    # Estimation to validation.
    draw_arrow(ax, right_mid(dr_est), left_mid(m3), style="main", rad=0.00)
    draw_arrow(ax, right_mid(dr_est), left_mid(m4), style="main", rad=0.00)
    draw_arrow(ax, right_mid(dr_est), left_mid(placebo), style="diagnostic", rad=-0.06)
    draw_arrow(ax, right_mid(policy_targets), left_mid(placebo), style="diagnostic", rad=0.00)

    add_callout(ax)

    plt.tight_layout()
    fig.savefig(out, dpi=300, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    print(f"wrote {out.with_suffix('.pdf')}")
    print(f"wrote {out.with_suffix('.svg')}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OA-DR-DGNN method workflow diagram.")
    parser.add_argument("--out", default="figures/method_overview.png", help="Output PNG path.")
    args = parser.parse_args()
    build_figure(args.out)


if __name__ == "__main__":
    main()
