"""Fit actual predictors on historical labels, calibrate current errors, and compare four methods."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import subprocess
from time import perf_counter
import warnings

import run as core
import formal
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fy_confro.calibration import exact_split_conformal


def configuration():
    specification = core.read(core.EXPERIMENT/"learned_config.json")
    config = core.read(core.EXPERIMENT/specification["shared_config"])
    config.update(experiment=specification["experiment"], prediction_source="learned", methods=specification["methods"])
    config["splits"] = {"train": config["splits"]["train"], **specification["new_splits"]}
    config["stage_b"] = ["learned_k"+str(k).replace(".", "p") for k in specification["kappas"]]
    config["regimes"] = {name: {**specification["regime"], "kappa": k} for name, k in zip(config["stage_b"], specification["kappas"], strict=True)}
    return specification, config


def historical_labels(base, split, regime, config):
    z, _, theta = core.observations(base, split, regime, config)
    shift = regime["kappa"]*regime["sigma"]*core.direction(regime["dimension"], regime["direction"])
    return z, theta+shift


def estimator(model):
    return TransformedTargetRegressor(
        regressor=Pipeline([("scale", StandardScaler()), ("model", model)]), transformer=StandardScaler())


def fit_predictors(specification, config, base, output):
    candidates, selected, models = [], {}, {}
    for case_id in config["stage_b"]:
        regime = config["regimes"][case_id]
        x, y = historical_labels(base, "train", regime, config)
        vx, vy = historical_labels(base, "tune", regime, config)
        family = regime.get("predictor_family", "both")
        choices = ([(f"Ridge {a:g}", Ridge(alpha=a, solver="svd")) for a in specification["ridge_alphas"]]
                   if family in ("ridge", "both") else [])
        if family in ("nn", "both"):
            choices.append(("NN (32,16)", MLPRegressor(**{**specification["mlp"], "hidden_layer_sizes": tuple(specification["mlp"]["hidden_layer_sizes"])})))
        fitted, records = {}, []
        for name, model in choices:
            begun = perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = estimator(model).fit(x, y)
            actual_model = result.regressor_.named_steps["model"]
            row = {"case_id": case_id, "kappa": regime["kappa"], "predictor": name,
                   "train_mse": float(np.mean((result.predict(x)-y)**2)),
                   "tune_mse": float(np.mean((result.predict(vx)-vy)**2)),
                   "fit_seconds": perf_counter()-begun, "fit_rows": len(x), "tune_rows": len(vx),
                   "iterations": int(getattr(actual_model, "n_iter_", 0) or 0),
                   "warnings": " | ".join(str(w.message) for w in caught)}
            fitted[name], records = result, [*records, row]
        best = min(records, key=lambda row: row["tune_mse"])
        for row in records:
            row["selected"] = row["predictor"] == best["predictor"]
        candidates.extend(records)
        models[case_id] = fitted[best["predictor"]]
        selected[case_id] = {**best, "selection_criterion": specification["selection"],
            "model_class": type(models[case_id].regressor_.named_steps["model"]).__name__,
            "fit_split": "historical train", "box_fit_split": "same historical train", "postfit_prediction_shift": False}
        print(f"Selected kappa={regime['kappa']:g}: {best['predictor']}; historical tune MSE={best['tune_mse']:.9f}", flush=True)
    pd.DataFrame(candidates).to_csv(output/"predictor_selection.csv", index=False)
    core.save(output/"selected_predictors.json", selected)
    joblib.dump(models, output/"predictors.joblib", compress=1)
    return models, selected


def prepare(specification, config, base, models, output):
    inputs, calibration, box_models, checks, fitting, arrays = {}, {}, {}, {}, {}, {}
    for case_id in config["stage_b"]:
        regime, model = config["regimes"][case_id], models[case_id]
        train_z, historical_theta = historical_labels(base, "train", regime, config)
        historical_prediction = model.predict(train_z)
        residual = historical_theta-historical_prediction
        fitted = core.fit_box(train_z, residual, config)
        box_models[case_id] = fitted
        cal_z, _, cal_theta = core.observations(base, "calibration", regime, config)
        test_z = base["test_Z"]
        cal_prediction, test_prediction = model.predict(cal_z), model.predict(test_z)
        cal_scale, test_scale = core.box_scales(fitted, cal_z), core.box_scales(fitted, test_z)
        scores = core.scores(cal_theta, cal_prediction, config["cap"])
        all_scores = {key: scores[key] for key in ("fy_rr", "l2_ro")}
        all_scores["box_ro"] = np.max(np.abs(cal_theta-cal_prediction)/cal_scale, axis=1)
        calibrated = {m: {**asdict(exact_split_conformal(values, config["alpha"])), "scores": values} for m, values in all_scores.items()}
        calibration[case_id] = {"split": "current calibration", "methods": calibrated}
        state = {"case_id": case_id, "centers": test_prediction, "box_scales": test_scale,
                 "cap": config["cap"], "thresholds": {m: v["threshold"] for m, v in calibrated.items()},
                 "directions": residual[:config["solver"]["train_direction_rows"]],
                 "methods": config["methods"], "lambda": config["lambda"], "solver": config["solver"],
                 "seeds": [int(core.rng(config, 70, i).integers(0, 2**31)) for i in range(len(test_z))],
                 "audit_seeds": [int(core.rng(config, 71, i).integers(0, 2**31)) for i in range(len(test_z))],
                 "compact_fy_records": True, "full_trace_indices": list(range(config["solver"]["audit_rows"]))}
        inputs[case_id] = state
        n = config["solver"]["audit_rows"]
        checks[case_id] = core.check_oracles(case_id, regime, cal_theta[:n], cal_prediction[:n],
            core.scores(cal_theta[:n], cal_prediction[:n], config["cap"]),
            {**state, "centers": test_prediction[:n], "box_scales": test_scale[:n]}, config)
        fitting[case_id] = {"predictor_file": "predictors.joblib", "box_file": "box_models.joblib", "key": case_id,
            "box_fit_rows": len(train_z), "box_fit_labels": "historical observed labels", "box_target": "abs(historical theta - fitted predictor(z))",
            "historical_residual_mean": residual.mean(axis=0), "historical_residual_mse": float(np.mean(residual**2)),
            "calibration_residual_mean": (cal_theta-cal_prediction).mean(axis=0), "train_direction_rows": config["solver"]["train_direction_rows"],
            "feature_scaler_mean": fitted["scaler"].mean_, "box_parameters": fitted["models"][0].get_params()}
        arrays.update({case_id+"_calibration_prediction": cal_prediction, case_id+"_calibration_box_scales": cal_scale})
        print(f"Calibrated kappa={regime['kappa']:g}: etaFY={state['thresholds']['fy_rr']:.7g}, "
              f"etaL2={state['thresholds']['l2_ro']:.7g}, etaBox={state['thresholds']['box_ro']:.7g}; checks={checks[case_id]['passed']}", flush=True)
    core.save(output/"calibration.json", calibration)
    core.save(output/"numeric_checks.json", checks)
    core.save(output/"fitting.json", fitting)
    joblib.dump(box_models, output/"box_models.joblib", compress=1)
    joblib.dump(inputs, output/"prescription_inputs.joblib", compress=1)
    np.savez_compressed(output/"calibration_inputs.npz", **arrays)
    if not all(item["passed"] for item in checks.values()):
        raise RuntimeError("Pre-run numerical checks failed")
    return inputs


def prediction_metrics(config, base, models, selected, output):
    rows = []
    for case_id in config["stage_b"]:
        regime, model = config["regimes"][case_id], models[case_id]
        z, mean, theta = core.observations(base, "test", regime, config)
        h = model.predict(z)
        v = core.direction(regime["dimension"], regime["direction"])
        rows.append({"case_id": case_id, "kappa": regime["kappa"], "predictor": selected[case_id]["predictor"],
            "historical_train_mse": selected[case_id]["train_mse"], "historical_tune_mse": selected[case_id]["tune_mse"],
            "current_test_mse": float(np.mean((theta-h)**2)), "current_test_rmse": float(np.sqrt(np.mean((theta-h)**2))),
            "current_mean_mse": float(np.mean((mean-h)**2)), "historical_mean_test_mse": float(np.mean((h-mean-regime["kappa"]*regime["sigma"]*v)**2)),
            "mean_bias_along_v": float(np.mean((h-mean)@v)), "nominal_historical_shift": regime["kappa"]*regime["sigma"],
            "noise_mse_floor": regime["sigma"]**2})
    pd.DataFrame(rows).to_csv(output/"prediction_metrics.csv", index=False)


def execute(output, specification=None, config=None):
    if output.exists():
        raise ValueError("Use a new output directory; existing results are preserved")
    if specification is None:
        specification, config = configuration()
    output.mkdir(parents=True)
    started = perf_counter()
    training_source = core.EXPERIMENT/specification["training_data_source"]
    resolved = {"stage": "trained_shift", "config": config, "specification": specification,
        "started_utc": datetime.now(timezone.utc).isoformat(), "sklearn_version": sklearn.__version__,
        "training_data_source": formal.relative(training_source, output), "generated_splits": list(specification["new_splits"]),
        "source_commit_before_implementation": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=core.CODE_ROOT, text=True).strip(),
        "implementation_provenance": "Exact source is included in the stage completion commit."}
    if "evaluation_data_source" in specification:
        shared = core.EXPERIMENT/specification["evaluation_data_source"]
        resolved.update(evaluation_data_source=formal.relative(shared, output), generated_splits=[],
                        referenced_splits=list(specification["new_splits"]))
        with np.load(shared) as source:
            fresh = dict(source)
        np.savez_compressed(output/"data.npz", **fresh)
    else:
        fresh = core.generate_base(config, tuple(specification["new_splits"]))
        np.savez_compressed(output/"data.npz", **fresh)
    core.save(output/"resolved_config.json", resolved)
    train_rows = config["splits"]["train"]["size"]
    with np.load(training_source) as source:
        base = {**fresh, "train_Z": source["train_Z"][:train_rows], "train_Xi": source["train_Xi"][:train_rows]}
    models, selected = fit_predictors(specification, config, base, output)
    inputs = prepare(specification, config, base, models, output)
    prescribe_and_evaluate(specification, config, base, inputs, models, selected, output, started)


def prescribe_and_evaluate(specification, config, base, inputs, models, selected, output, started,
                           *, previous_records=None, prefix=0):
    records, audits = list(previous_records or []), []
    reused_decisions = len(records)
    n = config["splits"]["test"]["size"]
    jobs = [(case_id, i) for case_id in config["stage_b"] for i in range(prefix, n)]
    preparation_seconds = perf_counter()-started
    print(f"Models and calibration frozen; prescribing {len(jobs)} contexts x four methods with 8 workers", flush=True)
    solve_started = perf_counter()
    with ProcessPoolExecutor(max_workers=config["solver"]["workers"], mp_context=multiprocessing.get_context("spawn"), initializer=core.initialize, initargs=(inputs,)) as pool:
        futures = [pool.submit(core.prescribe, task) for task in jobs]
        for completed, future in enumerate(as_completed(futures), 1):
            records.extend(future.result())
            if completed % 500 == 0:
                print(f"Prescribed {completed}/{len(jobs)} new contexts; elapsed {(perf_counter()-solve_started)/60:.2f} min", flush=True)
        records.sort(key=lambda r: (config["stage_b"].index(r["case_id"]), r["index"], config["methods"].index(r["method"])))
        core.save(output/"decisions.json.gz", records)
        audit_rows = [r for r in records if r["method"] == "fy_rr" and
                      r["index"] in inputs[r["case_id"]]["full_trace_indices"] and r["status"] == "ok"]
        futures = [pool.submit(core.audit, (r["case_id"], r["index"], r["decision"], r["solver"]["scenarios"])) for r in audit_rows]
        for future in as_completed(futures):
            audits.append(future.result())
    audits.sort(key=lambda r: (config["stage_b"].index(r["case_id"]), r["index"]))
    core.save(output/"pricing_audit.json.gz", audits)
    fy = [r for r in records if r["method"] == "fy_rr" and r["status"] == "ok"]
    checks = {"expected_decisions": len(config["stage_b"])*n*len(config["methods"]),
        "reused_decisions": reused_decisions, "new_decisions": len(jobs)*len(config["methods"]),
        "successful_decisions": sum(r["status"] == "ok" for r in records),
        "status_counts": dict(Counter(r["status"] for r in records)), "fallbacks": sum(r["status"] == "pto_fallback" for r in records),
        "max_feasibility_error": max(r.get("feasibility_error", 0.) for r in records),
        "max_objective_replay_error": max(r.get("objective_replay_error", 0.) for r in records),
        "max_scenario_score_excess": max(r.get("max_scenario_score_excess", 0.) for r in records),
        "mean_fy_decision_seconds": float(np.mean([r["decision_seconds"] for r in fy])) if fy else 0.,
        "fy_quality_counts": dict(Counter(r.get("solution_quality", "unavailable") for r in records if r["method"] == "fy_rr")),
        "audit_count": len(audits), "audit_stronger_count": sum(r["missed_value"] > 1e-6 for r in audits),
        "audit_max_missed_value": max((r["missed_value"] for r in audits), default=0.),
        "audit_max_score_excess": max((max(r["max_scenario_score_excess"], r["independent_score_excess"]) for r in audits), default=0.),
        "audit_max_regret_error": max((r["independent_regret_error"] for r in audits), default=0.),
        "preparation_seconds": preparation_seconds, "elapsed_before_evaluation_seconds": perf_counter()-started,
        "next_stage": specification["next_stage"]}
    error_keys = ("max_feasibility_error", "max_objective_replay_error", "max_scenario_score_excess", "audit_max_score_excess", "audit_max_regret_error")
    checks["passed"] = (checks["successful_decisions"] == checks["expected_decisions"] and len(audits) == len(config["stage_b"])*config["solver"]["audit_rows"]
        and all(checks[k] <= config["solver"]["acceptance_tolerance"] for k in error_keys))
    core.save(output/"formal_checks.json", checks)
    core.evaluate(config, base, inputs, records, output, case_ids=config["stage_b"], split="test")
    prediction_metrics(config, base, models, selected, output)
    if not checks["passed"]:
        raise RuntimeError("Formal completeness/numerical checks failed; all rows and diagnostics were saved")
    formal.bootstrap(config, output)
    print(f"Trained-predictor comparison complete in {(perf_counter()-started)/60:.2f} min; STOP for review", flush=True)
    print(pd.read_csv(output/"summary.csv").to_string(index=False), flush=True)
    core.save(output/"timing.json", {"total_through_metrics_seconds": perf_counter()-started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    execute(args.output.resolve())


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
