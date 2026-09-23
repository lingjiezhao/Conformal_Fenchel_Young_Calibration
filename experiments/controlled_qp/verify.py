"""Verify trained-predictor controlled QP results with independent full Gurobi QPs."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parents[1]/"src"))
from fy_confro.optimization.portfolio import PortfolioOracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    resolved = json.loads((output/"resolved_config.json").read_text(encoding="utf-8"))
    config = resolved["config"]
    fitted_source = output/resolved.get("fitted_state_source", ".")
    if resolved["stage"] != "trained_shift":
        raise ValueError("Only trained-predictor results are active here")
    case_ids = config["stage_b"]
    n = config["splits"]["test"]["size"]
    inputs = joblib.load(output/"prescription_inputs.joblib")
    base = np.load(output/resolved.get("evaluation_data_source", "data.npz"))
    evaluation = np.load(output/"evaluation.npz")
    with gzip.open(output/"decisions.json.gz", "rt", encoding="utf-8") as f:
        decisions = json.load(f)
    metrics = pd.read_csv(output/"per_instance_metrics.csv")
    summary = pd.read_csv(output/"summary.csv")
    calibration = json.loads((fitted_source/"calibration.json").read_text(encoding="utf-8"))
    if "recalibration_file" in resolved:
        updated = json.loads((output/resolved["recalibration_file"]).read_text(encoding="utf-8"))
        for case_id, methods in updated.items():
            for method, values in methods.items():
                calibration[case_id]["methods"][method].update(values)
    errors = Counter()
    expected_count = len(case_ids)*n*len(config["methods"])
    unique = {(r["case_id"], r["method"], r["index"]) for r in decisions}
    metric_lookup = {(r["case_id"], r["method"], r["index"]): r for r in metrics.to_dict("records")}
    allowed = {"case_id", "centers", "box_scales", "cap", "thresholds", "directions", "methods", "lambda", "solver", "seeds", "audit_seeds"}
    allowed.update({"compact_fy_records", "full_trace_indices"})
    splits = tuple(resolved.get("referenced_splits", resolved["generated_splits"]))
    checks = {"record_count_ok": len(unique) == len(decisions) == len(metrics) == len(metric_lookup) == expected_count,
              "all_successful": all(r["status"] == "ok" for r in decisions),
              "expected_data_splits": set(base.files) == {s+f for s in splits for f in ("_Z", "_Xi")},
              "prescription_state_keys_ok": all(set(state) == allowed for state in inputs.values()),
              "method_set_ok": {r["method"] for r in decisions} == set(config["methods"])}
    if resolved["stage"] == "trained_shift":
        # Independently replay the trained estimators and their data/scaler provenance.
        import run as core
        from learned import historical_labels
        models = joblib.load(fitted_source/"predictors.joblib")
        box_models = joblib.load(fitted_source/"box_models.joblib")
        calibration_inputs = np.load(fitted_source/"calibration_inputs.npz")
        fitted_data = dict(np.load(fitted_source/"data.npz")) if fitted_source != output else {}
        with np.load(output/resolved["training_data_source"]) as source:
            train_rows = config["splits"]["train"]["size"]
            all_data = {**fitted_data, **dict(base), "train_Z": source["train_Z"][:train_rows], "train_Xi": source["train_Xi"][:train_rows]}
        selected = json.loads((fitted_source/"selected_predictors.json").read_text(encoding="utf-8"))
        fitting = json.loads((fitted_source/"fitting.json").read_text(encoding="utf-8"))
        selection = pd.read_csv(fitted_source/"predictor_selection.csv")
        checks["train_only_model_selection"] = True
        checks["box_uses_same_historical_train"] = True
        checks["actual_fitted_estimators"] = True
        for case_id in case_ids:
            model, box = models[case_id], box_models[case_id]
            actual = model.regressor_.named_steps["model"]
            x, y = historical_labels(all_data, "train", config["regimes"][case_id], config)
            vx, vy = historical_labels(all_data, "tune", config["regimes"][case_id], config)
            historical_prediction = model.predict(x)
            errors["feature_scaler_fit_error"] = max(errors["feature_scaler_fit_error"], float(np.max(np.abs(model.regressor_.named_steps["scale"].mean_-x.mean(axis=0)))))
            errors["target_scaler_fit_error"] = max(errors["target_scaler_fit_error"], float(np.max(np.abs(model.transformer_.mean_-y.mean(axis=0)))))
            errors["box_scaler_fit_error"] = max(errors["box_scaler_fit_error"], float(np.max(np.abs(box["scaler"].mean_-x.mean(axis=0)))))
            errors["historical_residual_mean_error"] = max(errors["historical_residual_mean_error"], float(np.max(np.abs((y-historical_prediction).mean(axis=0)-fitting[case_id]["historical_residual_mean"]))))
            errors["train_mse_replay_error"] = max(errors["train_mse_replay_error"], abs(float(np.mean((y-historical_prediction)**2))-selected[case_id]["train_mse"]))
            errors["tune_mse_replay_error"] = max(errors["tune_mse_replay_error"], abs(float(np.mean((vy-model.predict(vx))**2))-selected[case_id]["tune_mse"]))
            options = selection[selection.case_id == case_id]
            checks["train_only_model_selection"] &= selected[case_id]["predictor"] == options.loc[options.tune_mse.idxmin(), "predictor"] and not selected[case_id]["postfit_prediction_shift"]
            checks["box_uses_same_historical_train"] &= selected[case_id]["box_fit_split"] == "same historical train" and fitting[case_id]["box_fit_rows"] == len(x)
            checks["actual_fitted_estimators"] &= type(actual).__name__ in ("Ridge", "MLPRegressor") and actual.n_features_in_ == 5
            for split in ("calibration", "test"):
                expected_h = model.predict(all_data[split+"_Z"])
                expected_s = core.box_scales(box, all_data[split+"_Z"])
                saved_h = calibration_inputs[case_id+"_calibration_prediction"] if split == "calibration" else inputs[case_id]["centers"]
                saved_s = calibration_inputs[case_id+"_calibration_box_scales"] if split == "calibration" else inputs[case_id]["box_scales"]
                errors["fitted_prediction_replay_error"] = max(errors["fitted_prediction_replay_error"], float(np.max(np.abs(expected_h-saved_h))))
                errors["box_scale_replay_error"] = max(errors["box_scale_replay_error"], float(np.max(np.abs(expected_s-saved_s))))
            _, _, cal_theta = core.observations(all_data, "calibration", config["regimes"][case_id], config)
            ch = calibration_inputs[case_id+"_calibration_prediction"]
            cs = calibration_inputs[case_id+"_calibration_box_scales"]
            replayed = core.scores(cal_theta, ch, config["cap"])
            replayed["box_ro"] = np.max(np.abs(cal_theta-ch)/cs, axis=1)
            for method in ("fy_rr", "l2_ro", "box_ro"):
                errors["calibration_score_replay_error"] = max(errors["calibration_score_replay_error"], float(np.max(np.abs(replayed[method]-calibration[case_id]["methods"][method]["scores"]))))
            _, _, current_theta = core.observations(all_data, "test", config["regimes"][case_id], config)
            errors["current_label_generation_error"] = max(errors["current_label_generation_error"], float(np.max(np.abs(current_theta-evaluation[case_id+"_theta"]))))
    cached_theta = cached_values = cached_decisions = None
    reference_theta = None
    full_hindsight_rows = witness_rows = 0
    for case_id in case_ids:
        case = config["regimes"][case_id]
        d = case["dimension"]
        theta = evaluation[case_id+"_theta"]
        if reference_theta is None:
            reference_theta = theta.copy()
        errors["realization_reuse_error"] = max(errors["realization_reuse_error"],
            float(np.max(np.abs(theta-reference_theta))))
        for method, calibrated in calibration[case_id]["methods"].items():
            rank = int(np.ceil((len(calibrated["scores"])+1)*(1-config["alpha"])))
            assert len(calibrated["scores"]) == config["splits"]["calibration"]["size"]
            assert calibrated["rank"] == rank and calibrated["alpha"] == config["alpha"]
            errors["order_statistic_error"] = max(errors["order_statistic_error"], abs(sorted(calibrated["scores"])[rank-1]-inputs[case_id]["thresholds"][method]))
        with PortfolioOracle(np.eye(d), config["cap"], parameters=config["solver"]["gurobi_parameters"]) as oracle:
            # Identical test realizations across regimes share the hindsight QP replay.
            if cached_theta is None or not np.array_equal(cached_theta, theta):
                exact = [oracle.solve(parameter) for parameter in theta]
                cached_theta = theta.copy()
                cached_values = np.array([s.value for s in exact])
                cached_decisions = np.array([s.decision for s in exact])
                full_hindsight_rows += len(theta)
            errors["hindsight_value_error"] = max(errors["hindsight_value_error"], float(np.max(np.abs(cached_values-evaluation[case_id+"_hindsight_value"]))))
            errors["hindsight_decision_error"] = max(errors["hindsight_decision_error"], float(np.max(np.abs(cached_decisions-evaluation[case_id+"_hindsight_decision"]))))
            for record in (r for r in decisions if r["case_id"] == case_id):
                i, method = record["index"], record["method"]
                w = np.asarray(record["decision"])
                row = metric_lookup[(case_id, method, i)]
                regret = cached_values[i]-theta[i]@w+.5*w@w
                errors["realized_regret_error"] = max(errors["realized_regret_error"], abs(regret-row["regret"]))
                errors["feasibility_error"] = max(errors["feasibility_error"], float(max(abs(w.sum()-1), max(0, -w.min()), max(0, w.max()-config["cap"]))))
                if method == "fy_rr":
                    point = np.asarray(record["solver"]["best_adversary"])
                    r = 2*inputs[case_id]["centers"][i]-point
                    target, reflected = oracle.solve(point), oracle.solve(r)
                    independent_score = reflected.value+.5*np.dot(target.decision, target.decision)-r@target.decision
                    independent_regret = target.value-point@w+.5*w@w
                    errors["witness_score_excess"] = max(errors["witness_score_excess"], independent_score-inputs[case_id]["thresholds"]["fy_rr"])
                    errors["witness_regret_error"] = max(errors["witness_regret_error"], abs(independent_regret-record["solver"]["own_pool_value"]))
                    witness_rows += 1
        for method in config["methods"]:
            regrets = metrics[(metrics.case_id == case_id) & (metrics.method == method)].regret.to_numpy()
            row = summary[(summary.case_id == case_id) & (summary.method == method)].iloc[0]
            assert len(regrets) == n
            errors["summary_mean_error"] = max(errors["summary_mean_error"], abs(regrets.mean()-row.mean_regret))
            ordered, mass = np.sort(regrets)[::-1], .05*n
            whole = int(np.floor(mass))
            tail = (ordered[:whole].sum()+(mass-whole)*ordered[whole])/mass
            errors["summary_cvar_error"] = max(errors["summary_cvar_error"], abs(tail-row.cvar95_regret))
    result = {"checks": checks, "max_errors": {k: float(v) for k, v in errors.items()},
              "full_gurobi_hindsight_rows": full_hindsight_rows, "full_gurobi_witness_rows": witness_rows,
              "expected_decisions": expected_count,
              "passed": all(checks.values()) and max(errors.values()) <= config["solver"]["acceptance_tolerance"]}
    (output/"artifact_checks.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise RuntimeError("Saved artifact validation failed")


if __name__ == "__main__":
    main()
