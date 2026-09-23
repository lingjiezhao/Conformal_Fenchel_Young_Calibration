"""Reproduce the paper's 5,000-context two-asset simplex comparison."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import core
from fy_confro.calibration import exact_split_conformal
from fy_confro.contextual_baselines import fit_contextual_baselines
from fy_confro.evaluation import tail_mean
from fy_confro.optimization.simplex_lp import (
    SimplexBackend, ellipsoid_interval, ellipsoid_objective_reference,
    interval_certificate, reflected_score,
)
from fy_confro.polynomial_prediction import fit_polynomial_ridge
from fy_confro.reproducibility import SeedRegistry


def load_inputs():
    with np.load(HERE / "data/base.npz") as file:
        base = dict(file)
    with np.load(HERE / "data/test_5000.npz") as file:
        test = dict(file)
    assert len(base["train_features"]) == 4000
    assert len(base["tune_features"]) == 1000
    assert len(base["calibration_features"]) == 2000
    assert len(test["features"]) == 5000
    return base, test


def select_predictor(base, config):
    x, y = base["train_features"], base["train_returns"]
    tune_x, tune_y = base["tune_features"], base["tune_returns"]
    registry = SeedRegistry.with_streams(config["master_seed"], ["simplex_crc_v1.predictor_cv"])
    seed = registry.uint64_seed("simplex_crc_v1.predictor_cv") % (2**32)
    folds = list(KFold(n_splits=5, shuffle=True, random_state=seed).split(x))
    candidates = []
    for degree in (1, 2, 3):
        for ridge in config["ridge_grid"]:
            errors = []
            for train, validation in folds:
                fitted = fit_polynomial_ridge(x[train], y[train], x[validation],
                                              y[validation], [ridge], degree)
                errors.append(float(np.mean((fitted.predict(x[validation])-y[validation])**2)))
            candidates.append(dict(degree=degree, ridge=ridge, cv_mse=float(np.mean(errors)),
                                   cv_se=float(np.std(errors, ddof=1)/np.sqrt(len(errors)))))
    table = pd.DataFrame(candidates)
    best = table.loc[table.cv_mse.idxmin()]
    eligible = table[table.cv_mse <= best.cv_mse+best.cv_se]
    selected = eligible.sort_values(["degree", "ridge"], ascending=[True, False]).iloc[0]
    if (int(selected.degree), float(selected.ridge)) != (2, 10.):
        raise RuntimeError("frozen one-SE model selection did not recover the paper's Ridge-10 predictor")
    predictor = fit_polynomial_ridge(x, y, tune_x, tune_y, [10.], 2)
    return predictor, table, selected.to_dict()


def prepare(base, test, config, predictor):
    train = base["train_returns"]
    residual = train-predictor.predict(base["train_features"])
    covariance = LedoitWolf(assume_centered=False, store_precision=False).fit(residual).covariance_
    parameters = {"contextual_box_ro": config["contextual_box_ro"],
                  "knn_ellipsoid_ro": config["knn_ellipsoid_ro"]}
    baselines = fit_contextual_baselines(predictor, base["train_features"], train,
                                        parameters, config["master_seed"],
                                        "simplex_crc_v1.learned_box_v1")
    calibration = {name: base[f"calibration_{name}"] for name in
                   ("features", "returns", "conditional_mean")}
    calibration_geo = core.make_geometry(calibration, predictor, baselines)
    scores = [{"row_id": i, "score": reflected_score(y, p, config["lambda"])}
              for i, (y, p) in enumerate(zip(calibration["returns"],
                                             calibration_geo["prediction"], strict=True))]
    score_table, radii = core.calibrate(calibration, calibration_geo, covariance,
                                        scores, config["alpha"])
    test_geo = core.make_geometry(test, predictor, baselines)
    tune_pred = predictor.predict(base["tune_features"])
    tune_choice = np.argmax(tune_pred, axis=1)
    tune_regret = base["tune_returns"].max(axis=1)-base["tune_returns"][np.arange(len(tune_choice)), tune_choice]
    threshold = float(np.quantile(tune_regret, .9))
    return covariance, score_table, radii, test_geo, threshold


def global_ellipsoid(base, test, config, pto):
    fit = LedoitWolf(assume_centered=False, store_precision=False).fit(base["train_returns"])
    center, covariance = fit.location_, fit.covariance_
    factor = np.linalg.cholesky(covariance)
    calibration_returns = base["calibration_returns"]
    scores = np.linalg.norm(np.linalg.solve(factor, (calibration_returns-center).T), axis=0)
    radius = asdict(exact_split_conformal(scores, config["alpha"]))["threshold"]
    backend = SimplexBackend()
    try:
        policy = backend.ellipsoid_objective(center, covariance, radius)
    finally:
        backend.close()
    reference_p, reference_value = ellipsoid_objective_reference(center, covariance, radius)
    np.testing.assert_allclose([policy.p, policy.objective], [reference_p, reference_value], atol=1e-6)
    n = len(test["returns"])
    weights = np.tile([policy.p, 1-policy.p], (n, 1))
    returns = test["returns"]
    utility = np.sum(weights*returns, axis=1)
    regret = returns.max(axis=1)-utility
    low, high = ellipsoid_interval(center, covariance, radius)
    certificate = interval_certificate(policy.p, low, high)
    pto_certificate = np.array([interval_certificate(p, low, high) for p in pto.w1])
    test_scores = np.linalg.norm(np.linalg.solve(factor, (returns-center).T), axis=0)
    rows = pd.DataFrame(dict(row_id=np.arange(n), method="global_ellipsoid_objective_ro",
                             w1=policy.p, w2=1-policy.p, utility=utility, regret=regret,
                             theta_1=returns[:, 0], theta_2=returns[:, 1],
                             parameter_score=test_scores, parameter_covered=test_scores <= radius,
                             certificate=certificate, certificate_covered=regret <= certificate+1e-7,
                             pto_certificate=pto_certificate,
                             moved=np.abs(pto.w1.to_numpy()-policy.p) > config["movement_tolerance"],
                             diversified=config["movement_tolerance"] < policy.p < 1-config["movement_tolerance"],
                             solver_status=policy.status))
    return rows, dict(center=center.tolist(), covariance=covariance.tolist(), radius=radius,
                      shrinkage=float(fit.shrinkage_))


def plot_mechanism(rows, radii, config, output):
    pto = rows[rows.method == "pto"].sort_values("row_id")
    fy = rows[rows.method == "fy_rr"].sort_values("row_id")
    h = fy.predicted_gap.to_numpy()
    eta = radii["fy_rr"]["threshold"]
    cutoff = eta/config["lambda"]
    span = max(1.5*cutoff, 1.)
    grid = np.linspace(-span, span, 500)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(grid, np.clip(.5+config["lambda"]*grid/(2*eta), 0, 1), label="FY-RR")
    ax.scatter(h, fy.w1, s=4, alpha=.25)
    ax.step([-span, 0, span], [0, 1, 1], where="post", label="PTO")
    ax.axvline(-cutoff, color="gray", ls=":")
    ax.axvline(cutoff, color="gray", ls=":")
    ax.set(xlim=(-span, span), ylim=(-.04, 1.04), xlabel="Predicted return difference",
           ylabel="Weight of asset 1")
    ax.legend()
    fig.savefig(output / "mechanism.pdf")
    plt.close(fig)
    assert len(pto) == len(fy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results/main")
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    base, test = load_inputs()
    if args.check_inputs:
        print("Simplex inputs and relative paths are valid")
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with threadpool_limits(limits=1):
        predictor, candidates, selected = select_predictor(base, config)
        covariance, scores, radii, geometry, threshold = prepare(base, test, config, predictor)
        joblib.dump(predictor, output / "predictor.joblib", compress=3)
        candidates.to_csv(output / "predictor_selection.csv", index=False)
        core.save_json(output / "selected_predictor.json", selected)
        scores.to_csv(output / "calibration_scores.csv", index=False)
        core.save_json(output / "calibration.json", radii)
        with ProcessPoolExecutor(max_workers=config["workers"], initializer=core.init_worker) as pool:
            completed = list(pool.map(core.decision_task,
                                      core.context_args(test, geometry, covariance, radii, config, threshold),
                                      chunksize=16))
        failures = [r for r in completed if r["error"]]
        if failures:
            core.save_json(output / "failures.json", failures)
            raise RuntimeError(f"{len(failures)} simplex prescriptions failed")
        checks = core.aggregate_checks([r["checks"] for r in completed])
        core.enforce_checks(checks, config)
        rows = pd.DataFrame([item for r in completed for item in r["rows"]])
        pto = rows[rows.method == "pto"].sort_values("row_id")
        global_rows, global_fit = global_ellipsoid(base, test, config, pto)
        all_rows = pd.concat([rows, global_rows], ignore_index=True)
        all_rows.to_csv(output / "per_instance.csv.gz", index=False, compression="gzip")
        registry = SeedRegistry.with_streams(config["master_seed"], ["simplex_crc_v1.bootstrap"])
        main_table, protection, _, paired = core.summarize(
            rows, config, registry.generator("simplex_crc_v1.bootstrap"))
        main_table = pd.concat([main_table, pd.DataFrame([dict(
            method="global_ellipsoid_objective_ro", expected=len(test["returns"]),
            successful=len(test["returns"]), failures_or_missing=0,
            mean_regret=float(global_rows.regret.mean()),
            cvar95_regret=tail_mean(global_rows.regret.to_numpy()),
            mean_utility=float(global_rows.utility.mean()),
            lower_tail95_utility=tail_mean(global_rows.utility.to_numpy(), upper=False),
            movement_rate=float(global_rows.moved.mean()),
            diversification_rate=float(global_rows.diversified.mean()))])], ignore_index=True)
        protection = pd.concat([protection, pd.DataFrame([dict(
            method="global_ellipsoid_objective_ro", n=len(global_rows),
            parameter_coverage=float(global_rows.parameter_covered.mean()),
            certificate_coverage=float(global_rows.certificate_covered.mean()))])], ignore_index=True)
        main_table.to_csv(output / "main_comparison.csv", index=False)
        protection.to_csv(output / "protection.csv", index=False)
        core.save_json(output / "paired_comparisons.json", paired)
        core.save_json(output / "validation.json", dict(checks=checks, methods=8,
                                                        rows=len(all_rows), failures=0,
                                                        global_ellipsoid=global_fit))
        plot_mechanism(rows, radii, config, output)
        print(main_table[["method", "mean_regret", "cvar95_regret"]].to_string(index=False))


if __name__ == "__main__":
    main()
