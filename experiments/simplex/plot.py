"""Recreate the paper's two-panel simplex refinement figure from included data."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fy_confro.calibration import exact_split_conformal
from fy_confro.optimization.simplex_lp import (
    fy_closed_form, fy_difference_interval, interval_certificate,
    interval_optimum, reflected_score,
)
from fy_confro.polynomial_prediction import fit_polynomial_ridge

ALPHA, LAMBDA = 0.05, 2.0
BLUE, GRAY, ACCENT = "#2166A1", "#686868", "#AE493B"


def collect():
    with np.load(HERE / "data/base.npz") as archive:
        base = dict(archive)
    with np.load(HERE / "data/test_5000.npz") as archive:
        test = dict(archive)
    with threadpool_limits(limits=1):
        predictor = fit_polynomial_ridge(
            base["train_features"], base["train_returns"],
            base["tune_features"], base["tune_returns"], [10.], 2)
        cal_hat = predictor.predict(base["calibration_features"])
        test_hat = predictor.predict(test["features"])
    scores = np.array([reflected_score(y, h, LAMBDA) for y, h in
                       zip(base["calibration_returns"], cal_hat, strict=True)])
    eta = exact_split_conformal(scores, ALPHA).threshold
    h = test_hat[:, 0] - test_hat[:, 1]
    pto = (h > 0).astype(float)
    p, robust = np.array([fy_closed_form(value, eta, LAMBDA) for value in h]).T
    endpoints = np.array([fy_difference_interval(value, eta, LAMBDA) for value in h])
    nominal = np.array([interval_certificate(w, lo, hi) for w, (lo, hi) in zip(pto, endpoints)])
    replay_p = np.array([interval_optimum(lo, hi, w) for (lo, hi), w in zip(endpoints, pto)])
    replay_robust = np.array([interval_certificate(w, lo, hi) for w, (lo, hi) in zip(p, endpoints)])
    movement = abs(p - pto)
    margin = LAMBDA * abs(h) / eta
    gain = nominal - robust
    # Check closed-form decisions and gains against interval optimization.
    np.testing.assert_allclose(p, replay_p, atol=1e-10)
    np.testing.assert_allclose(robust, replay_robust, atol=1e-10)
    np.testing.assert_allclose(movement, .5 * np.maximum(1-margin, 0), atol=1e-10)
    np.testing.assert_allclose(gain, .5 * eta * np.maximum(1-margin, 0)**2, atol=1e-10)
    moved = movement > 1e-6
    info = dict(n_test=len(h), threshold=float(eta), moved=int(moved.sum()),
                mean_gain=float(gain.mean()), mean_gain_moved=float(gain[moved].mean()))
    return margin, movement, nominal, robust, info


def draw(margin, movement, nominal, robust, info, output):
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 10, "axes.labelsize": 10.5, "xtick.labelsize": 9,
        "ytick.labelsize": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": .7, "pdf.fonttype": 42})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.3, 3.1))
    fig.subplots_adjust(left=.081, right=.985, bottom=.275, top=.895, wspace=.35)
    a.axvspan(0, 1, color=BLUE, alpha=.045, zorder=0)
    a.axvline(1, color=GRAY, lw=.85, ls=(0, (3, 3)), zorder=1)
    a.scatter(margin, 100*movement, s=9, c=BLUE, alpha=.48,
              edgecolors="none", label="Reflected FY", zorder=3)
    a.scatter(margin, np.zeros_like(margin), s=12, c=GRAY, alpha=.50,
              marker="_", linewidths=.65, label="Direct regret", zorder=4)
    a.set_xscale("symlog", linthresh=1, linscale=1, base=10)
    a.set(xlim=(-.035, margin.max()*1.08), ylim=(-1.3, 52),
          xlabel="Normalized return gap", ylabel="Allocation away from PTO (%)")
    a.set_xticks([v for v in [0, .5, 1, 10, 100, 1000] if v <= margin.max()*1.08])
    a.xaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g}"))
    a.set_yticks([0, 10, 20, 30, 40, 50])
    a.grid(axis="y", alpha=.13, lw=.55)
    legend = a.legend(loc="upper right", fontsize=9, frameon=False,
                      markerscale=1.5, handletextpad=.4)
    for handle in legend.legend_handles:
        handle.set_alpha(1)
    a.annotate("Switching\nthreshold", xy=(1, 1), xytext=(1.8, 16),
               fontsize=9, color=GRAY, arrowprops=dict(arrowstyle="-", color=GRAY, lw=.65))
    a.text(0, 1.075, "(a) Decision refinement", transform=a.transAxes,
           fontsize=11, va="bottom")

    limit = float(nominal.max())*1.065
    b.plot([0, limit], [0, limit], color=GRAY, lw=.9, ls=(0, (4, 3)))
    b.scatter(nominal, robust, s=9, c=BLUE, alpha=.44, edgecolors="none", zorder=3)
    b.set(xlim=(-.025*limit, max(limit, 1.90)), ylim=(-.025*limit, limit),
          xlabel="PTO worst-case regret", ylabel="FY worst-case regret")
    b.set_xticks([0, .4, .8, 1.2, 1.6])
    b.set_yticks([0, .4, .8, 1.2, 1.6])
    b.grid(alpha=.13, lw=.55)
    b.text(0, 1.075, "(b) Regret over the FY set", transform=b.transAxes,
           fontsize=11, va="bottom")
    b.text(.04, .95, f"{info['moved']:,} / {info['n_test']:,} contexts move\n" +
           rf"Mean $G_{{\rm rob}}={info['mean_gain']:.3f}$",
           transform=b.transAxes, fontsize=9.2, va="top", linespacing=1.45)
    b.text(.62, .86, r"$y=x$ (no gain)", transform=b.transAxes,
           fontsize=9, color=GRAY, ha="center")
    b.annotate(f"{info['n_test']-info['moved']:,} at (0, 0)", xy=(0, 0),
               xytext=(.30, .11), textcoords="axes fraction", fontsize=8.6,
               color=GRAY, arrowprops=dict(arrowstyle="-", color=GRAY, lw=.65))
    # The marked point is an observed test context near the reference regret.
    marked = int(np.argmin(abs(nominal-1.27)))
    x, y, gain = float(nominal[marked]), float(robust[marked]), float(nominal[marked]-robust[marked])
    b.annotate("", xy=(x, x), xytext=(x, y), zorder=6,
               arrowprops=dict(arrowstyle="<->", color=ACCENT, lw=1.15,
                               shrinkA=0, shrinkB=0, mutation_scale=9))
    b.scatter([x], [y], s=17, facecolors="white", edgecolors=ACCENT,
              linewidths=.8, zorder=7)
    b.text(x+.06, (x+y)/2, rf"$G_{{\rm rob}}={gain:.2f}$" + "\nWorst-case\nregret reduction",
           color=ACCENT, fontsize=8.7, ha="left", va="center", linespacing=1.12, zorder=7)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results/mechanism_results.pdf")
    args = parser.parse_args()
    margin, movement, nominal, robust, info = collect()
    draw(margin, movement, nominal, robust, info, args.output.resolve())
    print(info)


if __name__ == "__main__":
    main()
