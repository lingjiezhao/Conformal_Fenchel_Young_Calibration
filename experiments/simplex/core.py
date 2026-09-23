"""Shared calibration, decision, and summary computations for the paper simplex experiment."""
from __future__ import annotations

import atexit
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from fy_confro.calibration.split_conformal import exact_split_conformal
from fy_confro.contextual_baselines import box_scores
from fy_confro.evaluation import paired_comparison, summarize_decisions, tail_mean, wilson_interval
from fy_confro.optimization.simplex_lp import (
    SimplexBackend, ellipsoid_interval, ellipsoid_objective_reference,
    fy_closed_form, fy_difference_interval, gaussian_regret, interval_certificate,
    interval_optimum,
)

METHODS = ("pto", "fy_rr", "l2_objective_ro", "box_objective_ro",
           "knn_local_labels_objective_ro", "residual_ellipsoid_objective_ro",
           "residual_ellipsoid_regret_ro")
SCORE_NAMES = ("fy_rr", "l2", "box", "knn", "ellipsoid")
_BACKEND = None
_THREAD_LIMIT = None


def method_ids(config):
    return list(METHODS)


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def init_worker():
    global _BACKEND, _THREAD_LIMIT
    _THREAD_LIMIT = threadpool_limits(limits=1)
    _BACKEND = SimplexBackend()
    atexit.register(_BACKEND.close)


def make_geometry(data, predictor, contextual):
    prediction = predictor.predict(data["features"])
    local = contextual.ellipsoids(data["features"])
    return {"prediction": prediction, "box_scales": contextual.box_scales(data["features"]),
            "knn_centers": np.array([e.center for e in local]),
            "knn_covariances": np.array([e.covariance for e in local]),
            "knn_neighbors": np.array([e.neighbor_indices for e in local], dtype=np.int32),
            "knn_shrinkage": np.array([e.shrinkage for e in local])}


def calibrate(data, geometry, covariance, score_rows, alpha):
    residual = data["returns"]-geometry["prediction"]
    factor = np.linalg.cholesky(covariance)
    knn_scores = [np.linalg.norm(np.linalg.solve(np.linalg.cholesky(c), y-m))
                  for y, m, c in zip(data["returns"], geometry["knn_centers"], geometry["knn_covariances"], strict=True)]
    scores = pd.DataFrame(score_rows).sort_values("row_id").reset_index(drop=True)
    scores = scores.rename(columns={"score": "fy_rr"})
    scores["l2"] = np.linalg.norm(residual, axis=1)
    scores["box"] = box_scores(data["returns"], geometry["prediction"], geometry["box_scales"])
    scores["knn"] = knn_scores
    scores["ellipsoid"] = np.linalg.norm(np.linalg.solve(factor, residual.T), axis=0)
    calibration = {name: asdict(exact_split_conformal(scores[name].values, alpha)) for name in SCORE_NAMES}
    if not all(np.isfinite(value["threshold"]) for value in calibration.values()):
        raise RuntimeError("vacuous calibration requires a separately specified run; no finite radius substituted")
    return scores, calibration


def context_args(data, geometry, covariance, calibration, config, threshold):
    radius = {key: value["threshold"] for key, value in calibration.items()}
    for i in range(len(data["returns"])):
        yield (i, data["returns"][i], data["conditional_mean"][i], geometry["prediction"][i],
               geometry["box_scales"][i], geometry["knn_centers"][i], geometry["knn_covariances"][i],
               covariance, radius, config["lambda"], threshold, config["movement_tolerance"],
               config["certificate_evaluation_tolerance"], method_ids(config)[4])


def solve_context(args, backend):
    (i, theta, mu, hat, scales, knn_center, knn_cov, covariance,
     radius, lambda_, threshold, movement_tol, coverage_tol, knn_method) = args
    h = float(hat[0]-hat[1])
    intervals = {"fy_rr": fy_difference_interval(h, radius["fy_rr"], lambda_),
                 "l2_objective_ro": ellipsoid_interval(hat, np.eye(2), radius["l2"]),
                 "box_objective_ro": (h-radius["box"]*sum(scales), h+radius["box"]*sum(scales)),
                 knn_method: ellipsoid_interval(knn_center, knn_cov, radius["knn"]),
                 "residual_ellipsoid_objective_ro": ellipsoid_interval(hat, covariance, radius["ellipsoid"])}
    intervals["residual_ellipsoid_regret_ro"] = intervals["residual_ellipsoid_objective_ro"]
    solutions = {"pto": backend.nominal(hat), "fy_rr": backend.fy(hat, radius["fy_rr"], lambda_),
                 "l2_objective_ro": backend.ellipsoid_objective(hat, np.eye(2), radius["l2"]),
                 "box_objective_ro": backend.nominal(hat-radius["box"]*scales, hat),
                 knn_method: backend.ellipsoid_objective(knn_center, knn_cov, radius["knn"]),
                 "residual_ellipsoid_objective_ro": backend.ellipsoid_objective(hat, covariance, radius["ellipsoid"]),
                 "residual_ellipsoid_regret_ro": backend.interval_regret(*intervals["residual_ellipsoid_regret_ro"])}
    # All prescriptions above are complete before true labels enter evaluation.
    hindsight = backend.nominal(theta, hat)
    audit = backend.score_audit(theta, hat, lambda_)
    residual = theta-hat
    scores = {"fy_rr": audit["score"], "l2_objective_ro": float(np.linalg.norm(residual)),
              "box_objective_ro": float(max(abs(residual)/scales)),
              knn_method: float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(knn_cov), theta-knn_center))),
              "residual_ellipsoid_objective_ro": float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(covariance), residual)))}
    scores["residual_ellipsoid_regret_ro"] = scores["residual_ellipsoid_objective_ro"]
    radius_keys = dict(zip(list(solutions)[1:], ("fy_rr", "l2", "box", "knn", "ellipsoid", "ellipsoid"), strict=True))
    reference_p, reference_value = fy_closed_form(h, radius["fy_rr"], lambda_)
    checks = {"fy_weight_error": abs(solutions["fy_rr"].p-reference_p),
              "fy_value_error": abs(solutions["fy_rr"].objective-reference_value),
              "identity_error": abs(audit["identity_residual"]),
              "score_formula_error": abs(audit["formula_residual"]),
              "ellipsoid_rr_weight_error": abs(solutions["residual_ellipsoid_regret_ro"].p-interval_optimum(*intervals["residual_ellipsoid_regret_ro"])),
              "objective_max_relative_error": 0., "objective_max_weight_error": 0.,
              "membership_implies_certificate_max_violation": 0.,
              "max_constraint_violation": max(s.constraint_violation for s in solutions.values()),
              "hindsight_error": abs(hindsight.objective-float(max(theta)))}
    for method, center, shape, r in (("l2_objective_ro", hat, np.eye(2), radius["l2"]),
                                    (knn_method, knn_center, knn_cov, radius["knn"]),
                                    ("residual_ellipsoid_objective_ro", hat, covariance, radius["ellipsoid"])):
        p, value = ellipsoid_objective_reference(center, shape, r)
        checks["objective_max_relative_error"] = max(checks["objective_max_relative_error"], abs(solutions[method].objective-value)/max(1., abs(value)))
        checks["objective_max_weight_error"] = max(checks["objective_max_weight_error"], abs(solutions[method].p-p))
    rows = []
    for method, sol in solutions.items():
        w = np.array([sol.p, 1-sol.p])
        utility = float(theta@w)
        regret = max(0., hindsight.objective-utility)
        certificate = interval_certificate(sol.p, *intervals[method]) if method != "pto" else None
        pto_certificate = interval_certificate(solutions["pto"].p, *intervals[method]) if method != "pto" else None
        score = scores.get(method)
        covered = score <= radius[radius_keys[method]] if method != "pto" else None
        if covered:
            checks["membership_implies_certificate_max_violation"] = max(checks["membership_implies_certificate_max_violation"], regret-certificate)
        expected_regret, conditional_risk = gaussian_regret(sol.p, float(mu[0]-mu[1]), threshold)
        low, high = intervals.get(method, (None, None))
        conditional_set_coverage = None
        if method == "fy_rr":
            conditional_set_coverage = float(ndtr((high-(mu[0]-mu[1]))/np.sqrt(2))
                                             - ndtr((low-(mu[0]-mu[1]))/np.sqrt(2)))
        rows.append({"row_id": i, "method": method, "w1": sol.p, "w2": 1-sol.p,
                     "prediction_1": float(hat[0]), "prediction_2": float(hat[1]), "predicted_gap": h,
                     "center_1": float(knn_center[0] if method == knn_method else hat[0]),
                     "center_2": float(knn_center[1] if method == knn_method else hat[1]),
                     "theta_1": float(theta[0]), "theta_2": float(theta[1]),
                     "utility": utility, "loss": -utility, "regret": regret,
                     "oracle_utility": hindsight.objective, "solver_objective": sol.objective,
                     "parameter_score": score, "parameter_covered": covered,
                     "certificate": certificate, "certificate_covered": regret <= certificate+coverage_tol if certificate is not None else None,
                     "pto_certificate": pto_certificate, "difference_lower": low, "difference_upper": high,
                     "movement_l1": 2*abs(sol.p-solutions["pto"].p), "movement_l2": np.sqrt(2)*abs(sol.p-solutions["pto"].p),
                     "moved": abs(sol.p-solutions["pto"].p) > movement_tol,
                     "diversified": movement_tol < sol.p < 1-movement_tol,
                     "regret_exceeds_common_t": regret > threshold,
                     "conditional_expected_regret": expected_regret, "conditional_exceedance_probability": conditional_risk,
                     "conditional_fy_parameter_coverage": conditional_set_coverage,
                     "status": "ok", "solver_status": sol.status,
                     "solution_quality": "globally_certified", "termination_reason": "converged" if sol.status == "OPTIMAL" else "numerical_limit_independently_verified",
                     "fallback_used": False, "solve_only_seconds": sol.seconds,
                     "constraint_violation": sol.constraint_violation})
    return rows, checks


def decision_task(args):
    try:
        rows, checks = solve_context(args, _BACKEND)
        return {"row_id": args[0], "rows": rows, "checks": checks, "error": None}
    except Exception as exc:
        # Preserve the failing context rather than dropping it or choosing from test.
        return {"row_id": args[0], "rows": [], "checks": {}, "error": f"{type(exc).__name__}: {exc}"}


def aggregate_checks(checks):
    return {key: float(max(row[key] for row in checks)) for key in checks[0]}


def enforce_checks(checks, config):
    tolerance = config["validation_tolerances"]
    for key in ("fy_weight_error", "ellipsoid_rr_weight_error"):
        if checks[key] > tolerance["lp_weight"]:
            raise RuntimeError(f"{key}={checks[key]} fails LP/closed-form agreement")
    for key in ("identity_error", "score_formula_error", "hindsight_error", "fy_value_error", "membership_implies_certificate_max_violation"):
        if checks[key] > tolerance["identity"]:
            raise RuntimeError(f"{key}={checks[key]} fails mathematical validation")
    if checks["objective_max_relative_error"] > tolerance["objective_relative"]:
        raise RuntimeError("objective QCP differs from its independent derivative solution")


def summarize(rows, config, rng):
    n = config["splits"]["test"]
    methods = method_ids(config)
    indices = rng.integers(0, n, size=(config["bootstrap_replicates"], n), dtype=np.int32)
    groups = {}
    for method in methods:
        selected = rows[rows.method == method].sort_values("row_id")
        groups[method] = [{"context_index": int(row.row_id), "status": "ok",
                           "metrics": {"regret": row.regret, "utility": row.utility, "movement_l2": row.movement_l2},
                           "decision_seconds": row.solve_only_seconds, "solution_quality": "globally_certified",
                           "parameter_covered": None if method == "pto" else bool(row.parameter_covered)}
                          for row in selected.itertuples()]
    main, protection, detailed = [], [], {}
    for method in methods:
        stats = summarize_decisions(groups[method], n, groups["pto"], bootstrap_indices=indices)
        selected = rows[rows.method == method]
        stats.update(movement_rate=float(selected.moved.mean()), diversification_rate=float(selected.diversified.mean()),
                     common_exceedance_rate=float(selected.regret_exceeds_common_t.mean()),
                     conditional_expected_regret=float(selected.conditional_expected_regret.mean()),
                     conditional_exceedance_probability=float(selected.conditional_exceedance_probability.mean()))
        main.append({"method": method, **{key: stats[key] for key in (
            "expected", "successful", "failures_or_missing", "mean_regret", "cvar95_regret", "q95_regret",
            "mean_utility", "lower_tail95_utility", "movement_rate", "diversification_rate", "common_exceedance_rate",
            "conditional_expected_regret", "conditional_exceedance_probability", "p50_seconds", "p90_seconds")}})
        if method != "pto":
            cert = selected.certificate.to_numpy(float)
            cover = selected.certificate_covered.astype(bool)
            param = selected.parameter_covered.astype(bool)
            protection.append({"method": method, "n": n, "parameter_coverage": float(param.mean()),
                               "certificate_coverage": float(cover.mean()), "certificate_mean": float(cert.mean()),
                               "certificate_median": float(np.median(cert)), "certificate_q95": float(np.quantile(cert, .95)),
                               "certificate_zero_rate": float(np.mean(cert <= 1e-8)),
                               "pto_certificate_median": float(selected.pto_certificate.median()),
                               "pto_certificate_q95": float(selected.pto_certificate.quantile(.95)),
                               "regret_exceeds_certificate_count": int((~cover).sum())})
            stats["exact_protection"] = {**protection[-1],
                "parameter_coverage_interval": wilson_interval(int(param.sum()), n),
                "certificate_coverage_interval": wilson_interval(int(cover.sum()), n)}
        detailed[method] = stats
    contrasts = {"fy_vs_shared_ellipsoid_regret": ("fy_rr", "residual_ellipsoid_regret_ro"),
                 "shared_ellipsoid_regret_vs_objective": ("residual_ellipsoid_regret_ro", "residual_ellipsoid_objective_ro"),
                 "fy_vs_knn_objective": ("fy_rr", methods[4])}
    paired = {name: {"candidate": a, "reference": b,
                    **paired_comparison(groups[a], groups[b], n, bootstrap_indices=indices)}
              for name, (a, b) in contrasts.items()}
    return pd.DataFrame(main), pd.DataFrame(protection), detailed, paired


