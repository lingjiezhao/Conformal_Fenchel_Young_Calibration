"""Seven-method portfolio preparation and prescriptions, without evaluation labels."""
from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors

from .calibration import exact_split_conformal
from .optimization import solve_box_robust_simplex_qp, solve_ellipsoidal_robust_simplex_qp
from .optimization.portfolio import FYSet, PortfolioOracle, reflected_score
from .optimization.robust import solve_fy


METHODS = ("pto", "fy_rr", "l2_objective_ro", "box_objective_ro",
           "residual_ellipsoid_objective_ro", "knn_ellipsoid_objective_ro",
           "global_ellipsoid_objective_ro")
LABELS = dict(zip(METHODS, ("PTO", "FY-RR", "ConfRO-l2", "ConfRO-Box", "ConfRO-Ellipsoid",
                            "KNN RO", "Ellipsoid RO")))
CONVEX_PARAMETERS = {"Threads": 1, "FeasibilityTol": 1e-8, "OptimalityTol": 1e-9,
                     "BarConvTol": 1e-9, "BarQCPConvTol": 1e-9}


@dataclass
class PortfolioGeometries:
    predictor: object
    neighbors: NearestNeighbors
    train_returns: np.ndarray
    residual_covariance: np.ndarray
    global_center: np.ndarray
    global_covariance: np.ndarray
    manifest: dict

    def for_contexts(self, features, centers):
        neighbors = self.neighbors.kneighbors(self.predictor.transform(features), return_distance=False)
        local = [LedoitWolf().fit(self.train_returns[idx]) for idx in neighbors]
        result = {
            "residual_ellipsoid_objective_ro": {"centers": centers, "covariances": self.residual_covariance},
            "knn_ellipsoid_objective_ro": {"centers": np.array([m.location_ for m in local]),
                                           "covariances": np.array([m.covariance_ for m in local]),
                                           "neighbor_indices": neighbors},
            "global_ellipsoid_objective_ro": {"centers": np.tile(self.global_center, (len(features), 1)),
                                              "covariances": self.global_covariance}}
        for g in result.values():
            np.linalg.cholesky(g["covariances"])
        return result


def fit_portfolio_geometries(predictor, train_features, train_returns):
    residual = LedoitWolf().fit(train_returns - predictor.predict(train_features))
    global_fit = LedoitWolf().fit(train_returns)
    neighbors = NearestNeighbors(n_neighbors=100, algorithm="brute", n_jobs=1).fit(predictor.transform(train_features))
    return PortfolioGeometries(predictor, neighbors, train_returns, residual.covariance_,
                               global_fit.location_, global_fit.covariance_,
                               {"fit_split": "train", "rows": len(train_features), "neighbors": 100,
                                "residual_shrinkage": float(residual.shrinkage_),
                                "global_shrinkage": float(global_fit.shrinkage_),
                                "knn_center": "local raw training-return mean; predictor not used as center",
                                "box": "constant width; global residual Linf threshold; no residual model"})


def shape_at(geometries, method, index):
    g = geometries[method]
    covariance = g["covariances"] if g["covariances"].ndim == 2 else g["covariances"][index]
    return g["centers"][index], covariance


def parameter_score(method, theta, center, geometries, index, oracle, lam=2):
    if method == "pto":
        return None
    if method == "fy_rr":
        return reflected_score(oracle, theta, center, lam)
    if method == "l2_objective_ro":
        return float(np.linalg.norm(theta - center))
    if method == "box_objective_ro":
        scales = geometries.get(method, {}).get("scales")
        residual = np.abs(theta - center)
        return float(np.max(residual if scales is None else residual / scales[index]))
    actual_center, covariance = shape_at(geometries, method, index)
    return float(np.linalg.norm(np.linalg.solve(np.linalg.cholesky(covariance), theta - actual_center)))


def calibrate_portfolio(returns, centers, geometries, H, cap, *, alpha=.1, lam=2, independent_check=False):
    scores = {m: [] for m in METHODS if m != "pto"}
    replay_errors = []
    with PortfolioOracle(H, cap, parameters=CONVEX_PARAMETERS) as oracle:
        for i, (theta, center) in enumerate(zip(returns, centers, strict=True)):
            for method in scores:
                scores[method].append(parameter_score(method, theta, center, geometries, i, oracle, lam))
            if independent_check:
                # Fresh full-parameter Gurobi QPs verify both reflection and gauge removal.
                y = np.asarray(oracle.solve(theta).decision)
                reflected = (lam * center - theta) / (lam - 1)
                value = (lam - 1) * (oracle.solve(reflected).value + .5 * y @ H @ y - reflected @ y)
                replay_errors.append(abs(value - scores["fy_rr"][-1]))
    records = {method: {**asdict(exact_split_conformal(values, alpha)), "scores": values}
               for method, values in scores.items()}
    error = max(replay_errors, default=0.)
    if error > 1e-7:
        raise ValueError(f"FY score replay error {error} exceeds 1e-7")
    return {"methods": records, "independent_full_QP_score_check": independent_check,
            "max_score_replay_error": error}


def feasibility_error(w, cap):
    if not np.isfinite(w).all():
        return float("inf")
    return float(max(abs(w.sum() - 1), max(0., -w.min()), max(0., w.max() - cap)))


def prescribe_portfolio(index, state):
    """State contains fitted geometry, centers and train directions; no realized labels."""
    center, H, cap = state["centers"][index], state["H"], state["cap"]
    tolerance = state["feasibility_tolerance"]
    records = []
    with PortfolioOracle(H, cap, parameters=CONVEX_PARAMETERS) as oracle:
        nominal = oracle.solve(center)
        pto = np.asarray(nominal.decision)
        for method in state.get("methods", METHODS):
            started = perf_counter()
            record = {"method": method, "index": index, "observation_id": int(state["indices"][index]),
                      "status": "ok", "center": center}
            try:
                if method == "pto":
                    w, solver = pto.copy(), asdict(nominal.solve_result)
                    quality, termination = "globally_certified", "converged"
                elif method == "fy_rr":
                    uncertainty = FYSet(oracle, center, state["lam"], state["thresholds"][method])
                    result = solve_fy(uncertainty, method=state.get("fy_mode", "adaptive_warm_boundary"), seconds=state["fy_seconds"],
                                      seed=state["seeds"][index], direction_bank=state["directions"],
                                      tolerance=1e-6, stable_rounds=4, cell_lift="dual")
                    w, solver = np.asarray(result.decision), result.manifest()
                    solver["max_scenario_score_excess"] = max(uncertainty.score(t) - uncertainty.eta for t in result.scenarios)
                    if solver["max_scenario_score_excess"] > tolerance:
                        raise ValueError("FY saved scenario is outside its calibrated set")
                    quality, termination = str(result.solution_quality), str(result.termination_reason)
                else:
                    radius = state["thresholds"][method]
                    if method == "box_objective_ro":
                        scales = state["geometries"].get(method, {}).get("scales")
                        half_widths = radius * (np.ones(len(center)) if scales is None else scales[index])
                        result = solve_box_robust_simplex_qp(center, H, half_widths,
                                                            upper_bounds=cap, parameters=state.get("box_parameters", CONVEX_PARAMETERS))
                        actual_center, covariance = center, None
                    else:
                        actual_center, covariance = ((center, np.eye(len(center))) if method == "l2_objective_ro"
                                                     else shape_at(state["geometries"], method, index))
                        result = solve_ellipsoidal_robust_simplex_qp(actual_center, H, covariance, radius,
                                                                   upper_bounds=cap, parameters=CONVEX_PARAMETERS)
                    w, solver = np.asarray(result.weights), asdict(result)
                    record["center"] = actual_center
                    penalty = half_widths @ w if covariance is None else radius * np.sqrt(w @ covariance @ w)
                    direct = .5 * w @ H @ w - actual_center @ w + penalty
                    record["full_objective_replay_error"] = float(abs(direct - result.objective_value))
                    if record["full_objective_replay_error"] > tolerance:
                        raise ValueError("Objective-RO full QP replay failed")
                    quality, termination = str(result.solution_quality), str(result.termination_reason)
                if feasibility_error(w, cap) > tolerance:
                    raise ValueError("Capped-simplex feasibility exceeds tolerance")
                record.update(decision=w, solver=solver, solution_quality=quality, termination_reason=termination,
                              feasibility_error=feasibility_error(w, cap))
            except Exception as error:
                record.update(status="failed", error_type=type(error).__name__, error=str(error))
                if method == "fy_rr" and feasibility_error(pto, cap) <= tolerance:
                    record.update(status="pto_fallback", decision=pto.copy(), solution_quality="fallback",
                                  termination_reason="failure", feasibility_error=feasibility_error(pto, cap))
            record["decision_seconds"] = perf_counter() - started
            records.append(record)
    return records
