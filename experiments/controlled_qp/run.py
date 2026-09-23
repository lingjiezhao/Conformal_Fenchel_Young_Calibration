"""Shared capped-simplex QP helpers for trained-predictor experiments."""
from __future__ import annotations

import os
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "1"

from collections import Counter
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

EXPERIMENT = Path(__file__).resolve().parent
CODE_ROOT = EXPERIMENT.parents[1]
sys.path.insert(0, str(CODE_ROOT / "src"))
from fy_confro.evaluation import decision_metrics, tail_mean
from fy_confro.optimization import solve_box_robust_simplex_qp, solve_ellipsoidal_robust_simplex_qp
from fy_confro.optimization.portfolio import FYSet, PortfolioOracle, reflected_score
from fy_confro.optimization.pricing import cell_search, radial_price
from fy_confro.optimization.robust import solve_fy
from fy_confro.portfolio_comparison import feasibility_error

LABELS = {"pto": "PTO", "fy_rr": "FY-RR", "l2_ro": "ConfRO-l2", "box_ro": "ConfRO-Box"}
_INPUTS = None


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save(path, value):
    content = json.dumps(value, indent=2, allow_nan=False, default=json_default) + "\n"
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as stream:
            stream.write(content)
    else:
        path.write_text(content, encoding="utf-8")


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def rng(config, *suffix):
    return np.random.default_rng(np.random.SeedSequence([config["master_seed"], config["namespace"], *suffix]))


def model_geometry(d, context_scale):
    e = np.eye(d)
    B = context_scale * np.column_stack(((e[2]-e[3])/np.sqrt(2), (e[3]-e[4])/np.sqrt(2),
        (e[4]-e[5])/np.sqrt(2), (e[2]+e[3]+e[4]+e[5]-4*e[6])/np.sqrt(20), (e[0]-e[1])/np.sqrt(2)))
    center = np.r_[.35, .35, .18, .16, .14, .12, -.02, np.full(d-7, -.30)]
    return center, B


def direction(d, name):
    v = np.zeros(d)
    if name == "sensitive":
        v[6], v[2] = 1/np.sqrt(2), -1/np.sqrt(2)
    else:
        raise ValueError(name)
    return v


def generate_base(config, names):
    base = {}
    for name in names:
        spec = config["splits"][name]
        base[name + "_Z"] = rng(config, spec["id"], 1).normal(size=(spec["size"], config["context_dimension"]))
        # Preserve the frozen RNG row stride; evaluated decisions use 20 coordinates.
        width = config.get("noise_draw_width", config.get("maximum_dimension"))
        base[name + "_Xi"] = rng(config, spec["id"], 2).normal(size=(spec["size"], width))
    return base


def observations(base, split, regime, config):
    center, B = model_geometry(regime["dimension"], config["context_scale"])
    z = base[split + "_Z"]
    if "conditional_mean" in config:
        spec = config["conditional_mean"]
        degree = regime["degree"]
        coefficients = np.asarray(spec["coefficients"])
        polynomial = (spec["loading_scale"]/np.sqrt(z.shape[1])*(z @ coefficients.T)
                      + spec["reference_level"]**(1/degree))**degree
        moments = spec["moments"][str(degree)]
        centered = polynomial-np.asarray(moments["mean"])
        sd = np.asarray(moments["sd"])
        standardized = np.divide(centered, sd, out=np.zeros_like(centered), where=sd > 0)
        mean = center+spec["signal_sd"]*standardized
    else:
        mean = center + z @ B.T
    theta = mean + regime["sigma"] * base[split + "_Xi"][:, :regime["dimension"]]
    return z, mean, theta


def project(theta, cap=.2, tolerance=1e-10):
    """Exact scalar-multiplier characterization, solved to budget tolerance."""
    raw = np.asarray(theta, dtype=float)
    a = np.atleast_2d(raw)
    if not np.isfinite(a).all() or cap*a.shape[1] <= 1:
        raise ValueError("nonfinite parameter or singleton/empty allocation domain")
    low, high = np.min(a-cap, axis=1), np.max(a, axis=1)
    for _ in range(64):
        multiplier = (low+high)/2
        x = np.clip(a-multiplier[:, None], 0., cap)
        error = x.sum(axis=1)-1
        if np.max(np.abs(error)) <= tolerance:
            break
        low = np.where(error > 0, multiplier, low)
        high = np.where(error > 0, high, multiplier)
    else:
        raise RuntimeError("projection did not meet budget tolerance")
    return x[0] if raw.ndim == 1 else x


def utility(theta, x):
    return np.sum(np.asarray(theta)*x, axis=-1) - .5*np.sum(np.asarray(x)**2, axis=-1)


def scores(theta, prediction, cap):
    actual, nominal, reflected = project(theta, cap), project(prediction, cap), project(2*prediction-theta, cap)
    r = 2*prediction-theta
    direct = utility(r, reflected)-utility(r, actual)
    first = utility(theta, actual)-utility(theta, nominal)
    reverse = utility(prediction, nominal)-utility(prediction, actual)
    third = utility(r, reflected)-utility(r, nominal)
    if min(direct.min(), first.min(), reverse.min(), third.min()) < -1e-7:
        raise ValueError("negative gap exceeds numerical tolerance")
    return {"fy_rr": np.maximum(direct, 0.), "l2_ro": np.linalg.norm(theta-prediction, axis=1),
            "nominal": nominal, "actual": actual, "reflected": reflected, "reverse_gap": reverse,
            "three_gap_error": float(np.max(np.abs(direct-first-2*reverse-third))),
            "minimum_unrounded_gap": float(min(direct.min(), first.min(), reverse.min(), third.min()))}


def fit_box(train_z, train_residuals, config):
    specification = config["box"]
    parameters = {k: specification[k] for k in ("loss", "alpha", "n_estimators", "max_depth", "learning_rate", "subsample")}
    scaler = StandardScaler().fit(train_z)
    standardized = scaler.transform(train_z)
    fitted = [GradientBoostingRegressor(**parameters, random_state=config["master_seed"]+j).fit(standardized, np.abs(train_residuals[:, j]))
              for j in range(train_residuals.shape[1])]
    return {"scaler": scaler, "models": fitted, "scale_floor": specification["scale_floor"]}


def box_scales(fitted, features):
    values = np.column_stack([m.predict(fitted["scaler"].transform(features)) for m in fitted["models"]])
    return np.maximum(fitted["scale_floor"], values)


def check_oracles(case_id, case, theta, prediction, calculated, state, config):
    """Full Gurobi QPs independently check fast projection and all cal scores."""
    d, cap = case["dimension"], config["cap"]
    maxima = Counter()
    with PortfolioOracle(np.eye(d), cap, parameters=config["solver"]["gurobi_parameters"]) as oracle:
        for i, (t, h) in enumerate(zip(theta, prediction, strict=True)):
            yt, yh, yr = oracle.solve(t), oracle.solve(h), oracle.solve(2*h-t)
            direct = yr.value + .5*np.dot(yt.decision, yt.decision)-np.dot(2*h-t, yt.decision)
            maxima["projection_decision_error"] = max(maxima["projection_decision_error"],
                np.max(np.abs(np.asarray(yt.decision)-calculated["actual"][i])),
                np.max(np.abs(np.asarray(yh.decision)-calculated["nominal"][i])),
                np.max(np.abs(np.asarray(yr.decision)-calculated["reflected"][i])))
            maxima["score_full_qp_error"] = max(maxima["score_full_qp_error"], abs(direct-calculated["fy_rr"][i]))
            maxima["score_gauge_error"] = max(maxima["score_gauge_error"], abs(reflected_score(oracle, t, h, 2)-direct))
            if i < 8:
                maxima["common_shift_score_error"] = max(maxima["common_shift_score_error"],
                    abs(reflected_score(oracle, t, h+.12/np.sqrt(d), 2)-direct))
                maxima["common_shift_decision_error"] = max(maxima["common_shift_decision_error"],
                    np.max(np.abs(np.asarray(oracle.solve(h+.12/np.sqrt(d)).decision)-np.asarray(yh.decision))))
        for i, center in enumerate(state["centers"]):
            widths = state["thresholds"]["box_ro"]*state["box_scales"][i]
            result = solve_box_robust_simplex_qp(center, np.eye(d), widths, upper_bounds=cap,
                                               parameters={**config["solver"]["gurobi_parameters"], "Method": 1})
            fast = project(center-widths, cap)
            maxima["learned_box_decision_error"] = max(maxima["learned_box_decision_error"], np.max(np.abs(fast-result.weights)))
            maxima["learned_box_objective_error"] = max(maxima["learned_box_objective_error"], abs(-utility(center-widths, fast)-result.objective_value))
            uniform = solve_box_robust_simplex_qp(center, np.eye(d), np.full(d, .1), upper_bounds=cap,
                                                parameters={**config["solver"]["gurobi_parameters"], "Method": 1})
            maxima["equal_width_box_pto_error"] = max(maxima["equal_width_box_pto_error"], np.max(np.abs(project(center, cap)-uniform.weights)))
        base, _ = model_geometry(d, config["context_scale"])
        expected = np.r_[.2, .2, .18, .16, .14, .12, np.zeros(d-6)]
        maxima["base_solution_error"] = float(np.max(np.abs(project(base, cap)-expected)))
        # The all-bound cell is a reachable special case distinct from a free-coordinate KKT cell.
        corner_parameter = np.r_[np.ones(5), -np.ones(d-5)]
        maxima["all_bound_cell_error"] = float(np.max(np.abs(project(corner_parameter, cap)-oracle.solve(corner_parameter).decision)))
    maxima["three_gap_identity_error"] = calculated["three_gap_error"]
    result = {key: float(value) for key, value in maxima.items()}
    result.update(case_id=case_id, full_calibration_rows=len(theta), box_dev_rows=len(state["centers"]),
                  tolerance=config["solver"]["acceptance_tolerance"], passed=max(maxima.values()) <= config["solver"]["acceptance_tolerance"])
    return result


def initialize(inputs):
    global _INPUTS
    _INPUTS = inputs


def prescribe(task):
    case_id, index = task
    s = _INPUTS[case_id]
    center, cap, settings = s["centers"][index], s["cap"], s["solver"]
    d, pto = len(center), project(center, cap)
    records = []
    with PortfolioOracle(np.eye(d), cap, parameters=settings["gurobi_parameters"]) as oracle:
        for method in s["methods"]:
            begun = perf_counter()
            record = {"case_id": case_id, "index": index, "method": method, "status": "ok"}
            try:
                if method == "fy_rr":
                    U = FYSet(oracle, center, s["lambda"], s["thresholds"][method])
                    result = solve_fy(U, method=settings["fy_mode"], seconds=settings["fy_seconds"], seed=s["seeds"][index],
                        direction_bank=s["directions"], tolerance=settings["fy_tolerance"], stable_rounds=settings["stable_rounds"], cell_lift=settings["cell_lift"])
                    w = np.asarray(result.decision)
                    solver = result.manifest()
                    excess = max(U.score(point)-U.eta for point in result.scenarios)
                    record["max_scenario_score_excess"] = float(excess)
                    if excess > settings["acceptance_tolerance"]:
                        raise ValueError("FY scenario lies outside calibrated set")
                    if s.get("compact_fy_records", False):
                        # Keep a feasible worst-pool witness for every row, and full pools for the preset audit rows.
                        values = [U.regret(point, w) for point in result.scenarios]
                        best = int(np.argmax(values))
                        if index not in s.get("full_trace_indices", []):
                            solver.pop("decision")
                            solver.pop("nominal")
                            solver.pop("scenarios")
                            solver.pop("trajectory")
                        solver.update(scenario_count=len(result.scenarios), iteration_count=len(result.trajectory),
                                      best_adversary=result.scenarios[best], own_pool_value=float(values[best]),
                                      best_adversary_score=float(U.score(result.scenarios[best])))
                    quality = str(result.solution_quality)
                elif method == "l2_ro":
                    radius = s["thresholds"][method]
                    result = solve_ellipsoidal_robust_simplex_qp(center, np.eye(d), np.eye(d), radius,
                                                              upper_bounds=cap, parameters=settings["gurobi_parameters"])
                    w, solver, quality = np.asarray(result.weights), asdict(result), str(result.solution_quality)
                    record["objective_replay_error"] = float(abs(-utility(center, w)+radius*np.linalg.norm(w)-result.objective_value))
                    if record["objective_replay_error"] > settings["acceptance_tolerance"]:
                        raise ValueError("L2 full objective replay failed")
                else:
                    effective = center if method == "pto" else center-s["thresholds"]["box_ro"]*s["box_scales"][index]
                    w = project(effective, cap)
                    solver = {"algorithm": "capped_simplex_scalar_projection", "projection_tolerance": 1e-10}
                    quality = "exact_special_case"
                feasible = feasibility_error(w, cap)
                if feasible > settings["acceptance_tolerance"]:
                    raise ValueError("decision violates capped simplex")
                record.update(decision=w, solver=solver, solution_quality=quality, feasibility_error=feasible)
            except Exception as error:
                record.update(status="failed", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
                if method == "fy_rr":
                    record.update(status="pto_fallback", decision=pto, solution_quality="fallback", feasibility_error=feasibility_error(pto, cap))
            record["decision_seconds"] = perf_counter()-begun
            records.append(record)
    return records


def audit(task):
    case_id, i, decision, saved_scenarios = task
    s = _INPUTS[case_id]
    settings, center, cap = s["solver"], s["centers"][i], s["cap"]
    with PortfolioOracle(np.eye(len(center)), cap, parameters=settings["gurobi_parameters"]) as oracle:
        U = FYSet(oracle, center, s["lambda"], s["thresholds"]["fy_rr"])
        begun = perf_counter()
        directions = np.random.default_rng(s["audit_seeds"][i]).normal(size=(64, len(center)))
        radial = radial_price(U, np.asarray(decision), directions, min(.2, settings["audit_seconds"]/5))
        starts = sorted(radial.candidates, key=lambda p: U.regret(p, decision), reverse=True)[:8]
        remaining = settings["audit_seconds"]-(perf_counter()-begun)
        local = cell_search(U, np.asarray(decision), starts, remaining, neighbor_limit=16, max_steps=16,
                            tolerance=1e-6) if remaining > .01 else None
        fresh = [*radial.candidates, *(local.candidates if local is not None else [])]
        search_seconds = perf_counter()-begun
        fresh = fresh or [U.center.copy()]
        all_points = np.unique(np.vstack((saved_scenarios, fresh)), axis=0)
        score_excess = max(U.score(p)-U.eta for p in all_points)
        own = max(U.regret(np.asarray(p), decision) for p in saved_scenarios)
        fresh_value = max(U.regret(p, decision) for p in fresh)
        # Full-parameter scalar projection independently replays feasibility and regret at every candidate.
        repeated = scores(all_points, np.tile(center, (len(all_points), 1)), cap)
        fast_regret = utility(all_points, repeated["actual"])-utility(all_points, np.asarray(decision))
        source_regret = np.array([U.regret(p, decision) for p in all_points])
        return {"case_id": case_id, "index": i, "seed": s["audit_seeds"][i], "seconds": search_seconds,
                "budget_seconds": settings["audit_seconds"], "uses_evaluation_labels": False,
                "starts_from_saved_scenarios": False, "own_pool_value": own, "fresh_feasible_value": fresh_value,
                "missed_value": max(0., fresh_value-own), "max_scenario_score_excess": float(score_excess),
                "independent_score_excess": float(repeated["fy_rr"].max()-U.eta),
                "independent_regret_error": float(np.max(np.abs(fast_regret-source_regret))),
                "fresh_points": fresh, "global_upper_bound": None,
                "radial": radial.manifest(), "local": None if local is None else local.manifest()}


def evaluate(config, base, inputs, records, output, *, case_ids, split="test"):
    rows, geometry, hindsight_arrays, summary = [], [], {}, []
    for case_id in case_ids:
        case, s = config["regimes"][case_id], inputs[case_id]
        _, mean, theta = observations(base, split, case, config)
        # Evaluate the same saved predictions that were passed to every prescription worker.
        prediction = s["centers"]
        computed = scores(theta, prediction, config["cap"])
        nominal, actual, reflected = computed["nominal"], computed["actual"], computed["reflected"]
        state_of = lambda w: np.where(w <= config["solver"]["state_tolerance"], -1,
                                     np.where(w >= config["cap"]-config["solver"]["state_tolerance"], 1, 0))
        st, sn, sr = map(state_of, (actual, nominal, reflected))
        true_switch, reflected_switch = np.any(st != sn, axis=1), np.any(sr != sn, axis=1)
        border = (np.minimum(actual, config["cap"]-actual) < 1e-6) & (st == 0)
        prediction_details = {"noise_mse_floor": case["sigma"]**2,
            "conditional_mean_mse": float(np.mean((mean-prediction)**2)),
            "conditional_expected_mse": case["sigma"]**2+float(np.mean((mean-prediction)**2))}
        geometry.append({"case_id": case_id, **case, **prediction_details, f"{split}_n": len(theta),
            "mse": float(np.mean((theta-prediction)**2)),
            "rmse": float(np.sqrt(np.mean((theta-prediction)**2))), "mean_error_norm": float(np.linalg.norm(theta-prediction, axis=1).mean()),
            "bias_norm": float(np.linalg.norm(prediction-mean, axis=1).mean()),
            "true_switch_rate": float(true_switch.mean()), "reflected_switch_rate": float(reflected_switch.mean()),
            "pair_switch_rate": float(np.logical_or(true_switch, reflected_switch).mean()),
            "near_boundary_free_coordinate_fraction": float(border.mean()), "mean_reverse_gap": float(computed["reverse_gap"].mean()),
            "box_scale_context_cv_mean": float(np.mean(s["box_scales"].std(axis=0)/s["box_scales"].mean(axis=0))),
            "three_gap_error": computed["three_gap_error"]})
        hindsight_values = utility(theta, actual)
        box_score = np.max(np.abs(theta-prediction)/s["box_scales"], axis=1)
        hindsight_arrays.update({case_id+"_theta": theta, case_id+"_mean": mean, case_id+"_hindsight_decision": actual,
                                case_id+"_hindsight_value": hindsight_values, case_id+"_reverse_gap": computed["reverse_gap"],
                                case_id+"_true_switch": true_switch, case_id+"_reflected_switch": reflected_switch})
        for record in (r for r in records if r["case_id"] == case_id):
            i, method = record["index"], record["method"]
            row = {key: record[key] for key in ("case_id", "index", "method", "status", "decision_seconds")}
            row["solution_quality"] = record.get("solution_quality", "unavailable")
            if "decision" in record:
                row.update(decision_metrics(theta[i], record["decision"], np.eye(case["dimension"]), hindsight_values[i], nominal[i]))
                score = None if method == "pto" else (box_score[i] if method == "box_ro" else computed[method][i])
                row.update(parameter_score=score, parameter_covered=None if score is None else bool(score <= s["thresholds"][method]))
            rows.append(row)
        for method in config["methods"]:
            group = [r for r in rows if r["case_id"] == case_id and r["method"] == method]
            valid = [r for r in group if "regret" in r]
            result = {"case_id": case_id, **({"kappa": case["kappa"]} if "kappa" in case else {}), "method": method, "label": LABELS[method],
                      "expected": len(theta), "evaluated": len(valid), "failures": sum(r["status"] == "failed" for r in group),
                      "fallbacks": sum(r["status"] == "pto_fallback" for r in group), "summary_complete": len(valid) == len(theta)}
            if len(valid) == len(theta):
                result.update(mean_regret=float(np.mean([r["regret"] for r in valid])), cvar95_regret=tail_mean([r["regret"] for r in valid]),
                    movement_rate=float(np.mean([r["movement_l2"] > config["solver"]["movement_tolerance"] for r in valid])),
                    mean_movement_l2=float(np.mean([r["movement_l2"] for r in valid])),
                    mean_seconds=float(np.mean([r["decision_seconds"] for r in valid])),
                    coverage=None if method == "pto" else float(np.mean([r["parameter_covered"] for r in valid])))
            summary.append(result)
    pd.DataFrame(rows).to_csv(output/"per_instance_metrics.csv", index=False)
    pd.DataFrame(summary).to_csv(output/"summary.csv", index=False)
    pd.DataFrame(geometry).to_csv(output/"geometry.csv", index=False)
    np.savez_compressed(output/"evaluation.npz", **hindsight_arrays)
    return summary, geometry
