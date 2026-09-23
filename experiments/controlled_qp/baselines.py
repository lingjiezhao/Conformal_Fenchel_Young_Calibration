"""Complete two QP baselines on the original frozen samples."""
from __future__ import annotations

import os
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import importlib.util
import json
import multiprocessing
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

EXPERIMENT = Path(__file__).resolve().parent
OUT = EXPERIMENT / 'results/baselines'
CODES = EXPERIMENT.parents[1]
sys.path.insert(0, str(CODES / "src"))
spec = importlib.util.spec_from_file_location(
    "controlled_core", CODES / "experiments/controlled_qp/run.py")
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)

from fy_confro.calibration import exact_split_conformal
from fy_confro.evaluation import tail_mean
from fy_confro.optimization import solve_ellipsoidal_robust_simplex_qp
from fy_confro.portfolio_comparison import fit_portfolio_geometries, feasibility_error

ELL = "residual_ellipsoid_objective_ro"
KNN = "knn_ellipsoid_objective_ro"
QP = CODES / "experiments/controlled_qp/results/main"
CASE = "learned_k2p0"
ALPHA = .1
STATE = None


class PredictorAdapter:
    """Expose the original model's already fitted feature scaler."""
    def __init__(self, model):
        self.model = model

    def predict(self, features):
        return self.model.predict(features)

    def transform(self, features):
        return self.model.regressor_.named_steps["scale"].transform(features)


def mahalanobis(theta, centers, covariance):
    residual = theta - centers
    factor = np.linalg.cholesky(covariance)
    whitened = (np.linalg.solve(factor, residual.T).T if factor.ndim == 2 else
                np.linalg.solve(factor, residual[..., None])[..., 0])
    return np.linalg.norm(whitened, axis=1)


def calibrate(values):
    result = asdict(exact_split_conformal(values, ALPHA))
    assert len(values) == 2000 and result["threshold"] == np.sort(values)[1800]
    return result


def old_arrays(path):
    frame = pd.read_csv(path / "per_instance_metrics.csv")
    frame = frame[frame.case_id == CASE]
    records = [r for r in core.read(path / "decisions.json.gz") if r["case_id"] == CASE]
    pto = np.asarray([r["decision"] for r in sorted(
        (r for r in records if r["method"] == "pto"), key=lambda r: r["index"])])
    return frame, pto


def prepare():
    config = core.read(QP / "resolved_config.json")
    cfg = config["config"]
    base = dict(np.load(QP / "data.npz"))
    train = np.load((QP / config["training_data_source"]).resolve())
    for key in ("train_Z", "train_Xi"):
        base[key] = train[key][:cfg["splits"]["train"]["size"]]
    regime = cfg["regimes"][CASE]
    train_z, _, train_theta = core.observations(base, "train", regime, cfg)
    historical = train_theta + regime["kappa"] * regime["sigma"] * core.direction(20, "sensitive")
    model = joblib.load(QP / "predictors.joblib")[CASE]
    original = joblib.load(QP / "prescription_inputs.joblib")[CASE]
    calibration_prediction = np.load(QP / "calibration_inputs.npz")[CASE + "_calibration_prediction"]
    evaluation = np.load(QP / "evaluation.npz")
    checks = {}
    for split, saved in (("calibration", calibration_prediction), ("test", original["centers"])):
        error = float(np.max(np.abs(model.predict(base[split + "_Z"]) - saved)))
        assert error < 1e-12
        checks["qp_" + split + "_prediction_error"] = error
    fitted = fit_portfolio_geometries(PredictorAdapter(model), train_z, historical)
    geometries = {split: fitted.for_contexts(base[split + "_Z"], centers) for split, centers in
                  (("calibration", calibration_prediction), ("test", original["centers"]))}
    cal_theta = core.observations(base, "calibration", regime, cfg)[2]
    test_theta = core.observations(base, "test", regime, cfg)[2]
    assert np.array_equal(test_theta, evaluation[CASE + "_theta"])
    states, arrays, calibration = {}, {}, {}
    for method in (ELL, KNN):
        cal_g, test_g = geometries["calibration"][method], geometries["test"][method]
        values = mahalanobis(cal_theta, cal_g["centers"], cal_g["covariances"])
        record = calibrate(values)
        key = "controlled_k2.0/" + method
        calibration[key] = record
        states[key] = dict(kind="qp", centers=test_g["centers"], covariance=test_g["covariances"],
                           radius=record["threshold"], cap=cfg["cap"],
                           parameters=cfg["solver"]["gurobi_parameters"])
        arrays[key + "/calibration_scores"] = values
        arrays[key + "/test_scores"] = mahalanobis(test_theta, test_g["centers"], test_g["covariances"])
        if method == KNN:
            arrays[key + "/calibration_neighbors"] = cal_g["neighbor_indices"]
            arrays[key + "/test_neighbors"] = test_g["neighbor_indices"]

    protocol = dict(alpha=ALPHA, lambda_=2, master_seed=20260903, n_train=4000, n_calibration=2000,
                    n_test=1000, geometry_fit_split="historical training for QP",
                    covariance="LedoitWolf; existing portfolio baseline definition; no test tuning",
                    knn_neighbors=100, knn_center="mean of raw outcomes of standardized-context training neighbors",
                    nominal_predictors="frozen models reused; no refitting",
                    qp_source=str(QP), missing_methods=list(states),
                    workers=8, threads_per_worker=1, qp_parameters=cfg["solver"]["gurobi_parameters"],
                    original_policies="all previously evaluated policies are reused",
                    qp_geometry_manifest={k:v for k,v in fitted.manifest.items() if k != "box"},
                    note="Only the requested main comparison point is supplemented.")
    # Prescribe definitions before robust solves or result evaluation.
    core.save(OUT / "protocol.json", protocol)
    core.save(OUT / "calibration.json", calibration)
    core.save(OUT / "input_validation.json", checks)
    joblib.dump(states, OUT / "prescription_inputs.joblib", compress=1)
    np.savez_compressed(OUT / "scores_and_geometry.npz", **arrays)
    print("Prepared train-only geometries and two independent rank-1801 thresholds.", flush=True)
    return states


def initialize():
    global STATE
    STATE = joblib.load(OUT / "prescription_inputs.joblib")


def solve(task):
    key, index = task
    state = STATE[key]
    row = dict(setting=key.split("/")[0], method=key.split("/")[1], index=index)
    start = perf_counter()
    try:
        center = state["centers"][index]
        cov = state["covariance"]
        cov = cov if cov.ndim == 2 else cov[index]
        result = solve_ellipsoidal_robust_simplex_qp(center, np.eye(20), cov, state["radius"],
                    upper_bounds=state["cap"], parameters=state["parameters"])
        decision = np.asarray(result.weights)
        error = abs(.5 * decision @ decision - center @ decision
                    + state["radius"] * np.sqrt(decision @ cov @ decision) - result.objective_value)
        feasible = feasibility_error(decision, state["cap"])
        assert error < 1e-7 and feasible < 1e-7
        row.update(solver=asdict(result), objective_replay_error=float(error))
        row.update(status="ok", decision=decision, feasibility_error=feasible,
                   solution_quality="globally_certified_convex")
    except Exception as error:
        row.update(status="failed", error_type=type(error).__name__, error=str(error))
    row["seconds"] = perf_counter() - start
    return row


def evaluate(records):
    scores = np.load(OUT / "scores_and_geometry.npz")
    calibration = core.read(OUT / "calibration.json")
    rows, summary, pairs, checks = [], [], [], {}
    setting, path = "controlled_k2.0", QP
    frame, pto = old_arrays(path)
    original_pto = frame[frame.method == "pto"].sort_values("index")
    hindsight = original_pto.oracle_utility.to_numpy()
    data = np.load(path / "evaluation.npz")
    theta = data[CASE + "_theta"]
    check_hindsight = core.utility(theta, core.project(theta))
    checks[setting + "_hindsight_error"] = float(np.max(np.abs(check_hindsight - hindsight)))
    assert checks[setting + "_hindsight_error"] < 1e-7
    pto_value = np.einsum("ij,ij->i", theta, pto)
    pto_value -= .5*np.einsum("ij,ij->i", pto, pto)
    pto_regret = hindsight - pto_value
    assert np.max(np.abs(pto_regret - original_pto.regret.to_numpy())) < 1e-7
    fy = frame[frame.method == "fy_rr"].sort_values("index").regret.to_numpy()
    refs = {}
    for method in dict.fromkeys(r["method"] for r in records if r["setting"] == setting):
        selected = sorted((r for r in records if r["setting"] == setting and r["method"] == method),
                          key=lambda r: r["index"])
        assert len(selected) == 1000 and all(r["status"] == "ok" for r in selected)
        decisions = np.array([r["decision"] for r in selected])
        utility = np.einsum("ij,ij->i", theta, decisions)
        utility -= .5*np.einsum("ij,ij->i", decisions, decisions)
        regret = hindsight - utility
        assert regret.min() > -1e-7
        delta = decisions - pto
        l1, l2, linf = [np.linalg.norm(delta, ord=p, axis=1) for p in (1, 2, np.inf)]
        key = setting + "/" + method
        parameter_scores = scores[key + "/test_scores"]
        covered = parameter_scores <= calibration[key]["threshold"]
        for i, r in enumerate(selected):
            rows.append(dict(setting=setting, method=method, index=i, status=r["status"],
                             seconds=r["seconds"], regret=regret[i], utility=utility[i],
                             oracle_utility=hindsight[i], parameter_score=parameter_scores[i],
                             parameter_covered=covered[i], movement_l1=l1[i], movement_l2=l2[i],
                             movement_linf=linf[i], feasibility_error=r["feasibility_error"]))
        summary.append(dict(setting=setting, method=method, alpha=ALPHA, lambda_=2, train_seeds=1,
                            n_test=1000, n_calibration=2000, failures=0, mean_regret=regret.mean(),
                            q90_regret=np.quantile(regret,.9), q95_regret=np.quantile(regret,.95),
                            q99_regret=np.quantile(regret,.99), cvar95_regret=tail_mean(regret),
                            max_regret=regret.max(), coverage=covered.mean(),
                            movement_rate_1e6=(linf>1e-6).mean(), material_movement_rate_1e3=(linf>1e-3).mean(),
                            mean_movement_l1=l1.mean(), mean_movement_l2=l2.mean(),
                            mean_delta_vs_pto=np.mean(regret-pto_regret),
                            win_rate_vs_pto=np.mean(regret<pto_regret-1e-7)))
        refs[method] = regret
    # Match the original setting-specific paired bootstrap stream.
    indices = np.random.default_rng(20260925).integers(0, 1000, size=(2000, 1000))
    def batch(values):
        samples = values[indices]
        return samples.mean(axis=1), np.partition(samples, 950, axis=1)[:, 950:].mean(axis=1)
    fm, ft = batch(fy)
    for method, values in refs.items():
        bm, bt = batch(values)
        for metric, point, samples in (("mean", np.mean(fy-values), fm-bm),
                                      ("cvar95", tail_mean(fy)-tail_mean(values), ft-bt)):
            low, high = np.quantile(samples, [.025, .975])
            pairs.append(dict(setting=setting, reference=method, metric=metric, FY_minus_reference=point,
                              conditional_SE=np.std(samples, ddof=1), CI_low=low, CI_high=high, n=1000,
                              replicates=2000, unit="paired test rows",
                              scope="fixed trained predictor and calibration; pointwise, not multiple seeds"))
    pd.DataFrame(rows).to_csv(OUT / "per_instance.csv.gz", index=False)
    pd.DataFrame(summary).to_csv(OUT / "supplemental_main_metrics.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "supplemental_paired_comparisons.csv", index=False)
    checks.update(decisions=len(records), failures=sum(r["status"]!="ok" for r in records),
                  max_feasibility_error=max(r["feasibility_error"] for r in records),
                  qp_max_objective_replay_error=max(r.get("objective_replay_error", 0) for r in records))
    core.save(OUT / "validation.json", checks)
    print(pd.DataFrame(summary)[["setting", "method", "mean_regret", "q95_regret", "cvar95_regret", "coverage"]]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    if "--reanalyze" in sys.argv:
        evaluate(core.read(OUT / "decisions.json.gz"))
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        states = prepare()
        tasks = [(key, i) for key in states for i in range(1000)]
        records = []
        with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize) as pool:
            with (OUT / "solver_records.jsonl").open("w", encoding="utf-8") as checkpoint:
                for record in pool.map(solve, tasks, chunksize=8):
                    records.append(record)
                    checkpoint.write(json.dumps(record, default=core.json_default, allow_nan=False)+"\n")
                    if len(records) % 250 == 0:
                        checkpoint.flush()
                        print(f"Completed {len(records)}/2000 baseline decisions.", flush=True)
        core.save(OUT / "decisions.json.gz", records)
        assert len(records) == 2000 and all(r["status"] == "ok" for r in records), "Inspect saved solver failures."
        evaluate(records)
