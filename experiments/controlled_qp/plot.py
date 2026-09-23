"""Plot the paper's five-shift controlled QP comparison from a completed run."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path(__file__).resolve().parent / "results/main")
    args = parser.parse_args()
    run = args.run.resolve()
    summary = pd.read_csv(run / "summary.csv")
    labels = {"pto": "PTO", "fy_rr": "FY-RR", "l2_ro": "ConfRO-L2", "box_ro": "ConfRO-Box"}
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), constrained_layout=True)
    for method, label in labels.items():
        rows = summary[summary.method == method].sort_values("kappa")
        for ax, metric in zip(axes, ("mean_regret", "cvar95_regret")):
            ax.plot(rows.kappa, rows[metric], marker="o", label=label)
    for ax, metric in zip(axes, ("Mean regret", "CVaR95 regret")):
        ax.set(xlabel="Historical shift kappa", ylabel=metric)
        ax.grid(alpha=.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(run / "performance.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(4.5, 2.8), constrained_layout=True)
    for method in ("fy_rr", "l2_ro", "box_ro"):
        rows = summary[summary.method == method].sort_values("kappa")
        ax.plot(rows.kappa, 100*rows.coverage, marker="o", label=labels[method])
    ax.axhline(90, color="gray", ls=":")
    ax.set(xlabel="Historical shift kappa", ylabel="Parameter coverage (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(run / "coverage.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
