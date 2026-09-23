"""Recreate the paper's two-panel controlled-QP shift figure from a completed run."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


COLORS = {"pto": "#53565A", "fy_rr": "#1C6094",
          "l2_ro": "#C47729", "box_ro": "#308779"}
LABELS = {"pto": "PTO", "fy_rr": "FY",
          "l2_ro": r"Residual $\ell_2$", "box_ro": "Residual box"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parent / "results/main")
    parser.add_argument("--output", type=Path, help="PDF path; defaults to the run directory")
    args = parser.parse_args()
    run = args.run.resolve()
    output = (args.output or run / "controlled_diagnostic_ab.pdf").resolve()
    data = pd.read_csv(run / "summary.csv")
    data = data[data.method.isin(COLORS)].copy()
    if len(data) != 20 or data.groupby("method").kappa.nunique().to_dict() != dict.fromkeys(COLORS, 5):
        raise ValueError("Expected four methods across five historical shifts")
    if not (data.expected.eq(1000) & data.evaluated.eq(1000) & data.failures.eq(0)).all():
        raise ValueError("Expected 1,000 completed test contexts per shift")

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.95), layout="constrained")
    for method, color in COLORS.items():
        group = data[data.method == method].sort_values("kappa")
        axes[0].plot(group.kappa, group.cvar95_regret * 1000,
                     marker="o", ms=3, color=color, label=LABELS[method])
    axes[0].set(xlabel=r"Historical shift $\kappa$",
                ylabel=r"CVaR95 regret ($\times 10^3$)")
    fy = data[data.method == "fy_rr"].sort_values("kappa")
    axes[1].plot(fy.kappa, fy.mean_movement_l2, marker="o", color=COLORS["fy_rr"])
    axes[1].set(xlabel=r"Historical shift $\kappa$",
                ylabel=r"Mean $\|x_{FY}-x_{PTO}\|_2$")
    for ax, label in zip(axes, ["(a) Out-of-sample tail", "(b) Refinement magnitude"]):
        ax.text(0., 1.04, label, transform=ax.transAxes, va="bottom", fontsize=9)
        ax.grid(alpha=.16)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4,
               frameon=False, fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
