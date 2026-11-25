#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from resolution_aliasing import gaussian_population_local_polynomial, leading_gain

HERE = Path(__file__).resolve().parent
PAPER_FIG = HERE.parents[2] / "paper" / "figures" / "fig_resolution_aliasing.pdf"


def main() -> None:
    summary = pd.read_csv(HERE / "aliasing_cubic_summary.csv")
    rho = np.geomspace(0.08, 6.0, 240)

    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.55))

    ax = axes[0]
    specs = [
        (0, 1, r"$p=0,q=1$"),
        (0, 2, r"$p=0,q=2$"),
        (1, 2, r"$p=1,q=2$"),
        (0, 3, r"$p=0,q=3$"),
        (1, 3, r"$p=1,q=3$"),
        (2, 3, r"$p=2,q=3$"),
    ]
    for p, q, label in specs:
        ax.plot(rho, leading_gain(p, q, rho), label=label)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel(r"relative bandwidth $\rho=h/\mathrm{sd}(G)$")
    ax.set_ylabel(r"leading-degree retention $\gamma_p(q;\rho)$")
    ax.set_title("(a) Resolution of the highest-order component")
    ax.legend(frameon=False, ncol=2, fontsize=7, handlelength=1.6, columnspacing=0.8)
    ax.grid(alpha=0.25)

    ax = axes[1]
    dense = np.geomspace(0.08, 6.0, 120)
    for p, marker in zip([0, 1, 2, 3], ["o", "s", "^", "D"]):
        theory = []
        for r in dense:
            a = gaussian_population_local_polynomial(lambda z: z**3, 1.0, r, p)
            b = gaussian_population_local_polynomial(lambda z: z**3, 0.0, r, p)
            theory.append(a - b)
        ax.plot(dense, theory, label=fr"order $p={p}$")
        cell = summary[summary["order"] == p]
        ax.scatter(cell["rho"], cell["mean_estimate"], marker=marker, s=18, zorder=3)
    ax.axhline(1.0, linestyle="--", linewidth=1.0, label="true cubic contrast")
    ax.axhline(3.0, linestyle=":", linewidth=1.0, label="global linear projection")
    ax.set_xscale("log")
    ax.set_xlabel(r"relative bandwidth $\rho$")
    ax.set_ylabel(r"estimated contrast, $m(1)-m(0)$")
    ax.set_title("(b) Unresolved curvature aliases; it need not vanish")
    ax.set_ylim(-0.15, 3.25)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7, ncol=2, handlelength=1.6, columnspacing=0.8)

    fig.tight_layout(pad=0.6, w_pad=1.0)
    PAPER_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PAPER_FIG, bbox_inches="tight")
    fig.savefig(HERE / "fig_resolution_aliasing.png", dpi=220, bbox_inches="tight")
    print(PAPER_FIG)


if __name__ == "__main__":
    main()
