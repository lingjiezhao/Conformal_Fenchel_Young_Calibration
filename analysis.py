"""Rebuild the paper's tables from generated per-instance experiment outputs.

This analyzes newly generated runs; use paper/reproduce.py for the revised frozen replay.
Run the relevant experiments first, then select
one section or all sections. All values remain in their original units; the
paper multiplies controlled-QP and Solar regrets by 1,000 for display.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from fy_confro.evaluation import tail_mean
from fy_confro.optimization.two_asset_qp import TwoAssetQP


def save(frame, output, name):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.csv"
    frame.to_csv(path, index=False)
    print(f"{name}: {len(frame)} rows -> {path}")


def complete(frame, method, count, id_column):
    group = frame[frame.method == method].sort_values(id_column)
    if len(group) != count or not np.array_equal(group[id_column].to_numpy(), np.arange(count)):
        raise ValueError(f"{method}: expected exactly {count} ordered test rows")
    if "status" in group:
        recorded = group.status.notna()
        if not group.loc[recorded, "status"].eq("ok").all():
            raise ValueError(f"{method}: failed or fallback decisions present")
        if (~recorded).any() and ("solver_status" not in group or
                                  not group.loc[~recorded, "solver_status"].eq("OPTIMAL").all()):
            raise ValueError(f"{method}: decision status missing")
    return group


def simplex(args):
    run = args.simplex
    frame = pd.read_csv(run / "per_instance.csv.gz", low_memory=False)
    saved = pd.read_csv(run / "main_comparison.csv").set_index("method")
    protection = pd.read_csv(run / "protection.csv").set_index("method")
    nominal = complete(frame, "pto", 5000, "row_id").w1.to_numpy()
    rows = []
    for method in saved.index:
        group = complete(frame, method, 5000, "row_id")
        regret = group.regret.to_numpy(float)
        movement = np.sqrt(2) * abs(group.w1.to_numpy(float) - nominal)
        coverage = None if method == "pto" else float(group.parameter_covered.mean())
        row = dict(method=method, mean_regret=regret.mean(), q95_regret=np.quantile(regret, .95),
                   cvar95_regret=tail_mean(regret), mean_movement_l2=movement.mean(), coverage=coverage)
        if max(abs(row[key] - saved.loc[method, key]) for key in
               ("mean_regret", "q95_regret", "cvar95_regret")) > 1e-7:
            raise ValueError(f"{method}: per-instance regret disagrees with saved main table")
        if method != "pto" and abs(coverage - protection.loc[method, "parameter_coverage"]) > 1e-12:
            raise ValueError(f"{method}: coverage disagrees with saved protection table")
        rows.append(row)
    save(pd.DataFrame(rows), args.output, "simplex_main")
    sensitivity = pd.read_csv(args.simplex_sensitivity)
    fy = sensitivity[sensitivity.method.eq("fy_rr")].copy()
    fy = fy[(fy.axis.eq("alpha")) | (fy.axis.eq("lambda") & fy.lambda_.ne(2))]
    if len(fy) != 9:
        raise ValueError("Expected five alpha and four additional lambda settings")
    save(fy[["alpha", "lambda_", "threshold", "coverage", "mean_regret",
             "cvar95_regret", "movement_rate", "mean_G_rob"]], args.output, "simplex_sensitivity")


def bootstrap(values, indices):
    sample = values[indices]
    return sample.mean(axis=1), np.partition(sample, -50, axis=1)[:, -50:].mean(axis=1)


def controlled(args):
    main, baselines = args.controlled, args.controlled_baselines
    frame = pd.read_csv(main / "per_instance_metrics.csv")
    supplement = pd.read_csv(baselines / "per_instance.csv.gz")
    case = "learned_k2p0"
    main_k2 = frame[frame.case_id.eq(case)]
    expected = ["pto", "fy_rr", "l2_ro", "box_ro"]
    extra = ["residual_ellipsoid_objective_ro", "knn_ellipsoid_objective_ro"]
    values, rows = {}, []
    for method in [*expected, *extra]:
        source = main_k2 if method in expected else supplement
        group = complete(source, method, 1000, "index")
        regret = group.regret.to_numpy(float)
        values[method] = regret
        rows.append(dict(method=method, mean_regret=regret.mean(),
                         q95_regret=np.quantile(regret, .95), cvar95_regret=tail_mean(regret),
                         mean_movement_l2=float(group.movement_l2.mean()),
                         coverage=None if method == "pto" else float(group.parameter_covered.mean())))
    summary = pd.read_csv(main / "summary.csv").set_index(["case_id", "method"])
    for row in rows[:4]:
        saved = summary.loc[(case, row["method"])]
        if max(abs(row[k]-saved[k]) for k in ("mean_regret", "cvar95_regret")) > 1e-10:
            raise ValueError("Controlled per-instance results disagree with run summary")
    save(pd.DataFrame(rows), args.output, "controlled_main_kappa2")

    # Shared indices preserve pairing across all six methods.
    indices = np.random.default_rng(20260925).integers(0, 1000, size=(2000, 1000))
    fy_mean, fy_tail = bootstrap(values["fy_rr"], indices)
    paired = []
    for method in [*expected, *extra]:
        if method == "fy_rr":
            continue
        base_mean, base_tail = bootstrap(values[method], indices)
        for metric, point, replicates in (
            ("mean", np.mean(values["fy_rr"]-values[method]), fy_mean-base_mean),
            ("cvar95", tail_mean(values["fy_rr"])-tail_mean(values[method]), fy_tail-base_tail),
        ):
            low, high = np.quantile(replicates, [.025, .975])
            paired.append(dict(reference=method, metric=metric, FY_minus_reference=point,
                               CI_low=low, CI_high=high, n=1000, replicates=2000))
    save(pd.DataFrame(paired), args.output, "controlled_paired_kappa2")

    sensitivity = pd.read_csv(args.controlled_alpha / "summary.csv")
    sensitivity = sensitivity[sensitivity.method.isin(expected)].copy()
    if len(sensitivity) != 80 or sensitivity.groupby(["kappa", "alpha"]).size().ne(4).any():
        raise ValueError("Expected five shifts, four alpha values, and four methods")
    save(sensitivity[["kappa", "alpha", "method", "mean_regret", "cvar95_regret",
                      "coverage", "mean_movement_l2"]].sort_values(["kappa", "alpha", "method"]),
         args.output, "controlled_alpha")


def solver(args):
    geometry = pd.read_csv(args.geometry / "per_instance.csv").query("kind == 'geometry'")
    formal = pd.read_csv(args.two_asset / "per_instance.csv").query("kind == 'data'")
    if len(geometry) != 27 or len(formal) != 1000:
        raise ValueError("Expected 27 geometry and 1,000 formal two-asset cases")
    accuracy = []
    for name, group in (("prescribed", geometry), ("test", formal)):
        if not group.status.eq("ok").all():
            raise ValueError(f"{name}: failed two-asset solves")
        accuracy.append(dict(panel="two_asset", group=name, n=len(group),
                             mean_error=group.global_objective_gap.mean(),
                             max_error=group.global_objective_gap.max(),
                             max_decision_error=group.weight_error.max()))
    global_frame = pd.read_csv(args.global_qp / "per_instance.csv")
    if len(global_frame) != 1000 or not global_frame.status.eq("ok").all():
        raise ValueError("Expected all 1,000 global-QP certification rows")
    for name, field in (("heuristic", "heuristic_error_upper"),
                        ("reference", "reference_gap")):
        gap = global_frame[field].to_numpy(float)
        accuracy.append(dict(panel="global_qp", group=name, n=len(gap),
                             certified_at_1e_6=int(np.count_nonzero(gap <= 1e-6)),
                             mean_error=gap.mean(), max_error=gap.max()))
    save(pd.DataFrame(accuracy), args.output, "solver_accuracy")

    config = json.loads((args.two_asset / "resolved_config.json").read_text(encoding="utf-8"))
    qp = TwoAssetQP(config["H"], config["cap"])
    # Compare PTO and the exact robust decision on the same FY interval.
    formal["robustification_gain"] = [
        max(qp.regret(lo, p), qp.regret(hi, p)) - exact for lo, hi, p, exact in
        zip(formal.lower, formal.upper, formal.p_pto, formal.exact_value, strict=True)]
    formal["displacement"] = abs(formal.p_exact - formal.p_pto)
    regions = []
    for crosses, group in formal.groupby("crosses_true_cell_boundary"):
        regions.append(dict(crosses_regions=bool(crosses), n=len(group),
                            positive_gain=int((group.robustification_gain > 1e-7).sum()),
                            mean_gain=group.robustification_gain.mean(),
                            mean_displacement=group.displacement.mean()))
    save(pd.DataFrame(regions), args.output, "two_asset_regions")

    pricing = []
    for alpha, directory in ((.1, args.controlled),
                             (.3, args.controlled_alpha / "alpha_0p3"),
                             (.4, args.controlled_alpha / "alpha_0p4"),
                             (.5, args.controlled_alpha / "alpha_0p5")):
        with gzip.open(directory / "pricing_audit.json.gz", "rt", encoding="utf-8") as stream:
            records = json.load(stream)
        # Independent pricing audits measure adversaries missed by the solver pool.
        missed = np.array([row["missed_value"] for row in records], dtype=float)
        if len(missed) != 40 or any(row["uses_evaluation_labels"] for row in records):
            raise ValueError(f"alpha={alpha}: expected 40 independent pricing audits")
        pricing.append(dict(alpha=alpha, n=40, count_above_1e_6=int((missed > 1e-6).sum()),
                            mean_delta_price=missed.mean(), max_delta_price=missed.max()))
    save(pd.DataFrame(pricing), args.output, "pricing_sensitivity")


def solar(args):
    summary = pd.read_csv(args.solar / "summary.csv")
    selected = summary[summary.variant.eq("paper_no_context") & summary.domain.eq("continuous")]
    if len(selected) != 6 or not selected.n.eq(96).all():
        raise ValueError("Expected six methods over 96 Solar test months")
    save(selected[["method", "mean_regret", "q95_regret", "cvar95_regret", "coverage"]],
         args.output, "solar_main")
    paired = pd.read_csv(args.solar / "paired_year_block_bootstrap.csv")
    paired = paired[paired.variant.eq("paper_no_context") & paired.domain.eq("continuous")]
    if len(paired) != 5:
        raise ValueError("Expected FY comparisons with five Solar methods")
    save(paired, args.output, "solar_paired")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / "experiments"
    parser.add_argument("--section", choices=["all", "simplex", "controlled", "solver", "solar"], default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "analysis/results")
    parser.add_argument("--simplex", type=Path, default=base / "simplex/results/main")
    parser.add_argument("--simplex-sensitivity", type=Path, default=base / "simplex/results/sensitivity.csv")
    parser.add_argument("--controlled", type=Path, default=base / "controlled_qp/results/main")
    parser.add_argument("--controlled-baselines", type=Path, default=base / "controlled_qp/results/baselines")
    parser.add_argument("--controlled-alpha", type=Path, default=base / "controlled_qp/results/alpha")
    parser.add_argument("--geometry", type=Path, default=base / "qp_solver/results/geometry")
    parser.add_argument("--two-asset", type=Path, default=base / "qp_solver/results/two_asset")
    parser.add_argument("--global-qp", type=Path, default=base / "qp_solver/results/global")
    parser.add_argument("--solar", type=Path, default=base / "solar/results/main")
    args = parser.parse_args()
    for name, function in (("simplex", simplex), ("controlled", controlled),
                           ("solver", solver), ("solar", solar)):
        if args.section in ("all", name):
            function(args)


if __name__ == "__main__":
    main()
