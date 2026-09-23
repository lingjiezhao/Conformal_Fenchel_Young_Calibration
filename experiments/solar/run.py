"""Reproduce the paper's four-station, no-context continuous Solar experiment."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1] / "src"))
from fy_confro.calibration import exact_split_conformal
from fy_confro.evaluation import tail_mean
from optimization import VERTICES, TOL, nominal, score, price_all, fy_decision, objective_ro, feasible_error

CONFIG = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
OUT = ROOT / "results" / CONFIG["run_id"]
METHODS = CONFIG["methods"]


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def load_data():
    frame = pd.read_csv(ROOT / CONFIG["data_file"], index_col=0, parse_dates=True)
    assert list(frame.columns) == CONFIG["stations"]
    assert frame.shape == (168, 4) and np.isfinite(frame.values).all()
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert frame.index.to_period("M").equals(pd.period_range("2011-01", "2024-12", freq="M"))
    assert (frame.values >= 0).all() and np.equal(frame.values, np.floor(frame.values)).all()
    return frame


def fit_mean(x, y):
    scaler = StandardScaler().fit(x)
    center, scale = y.mean(axis=0), y.std(axis=0)
    scale = np.where(scale < 1e-12, 1., scale)
    return dict(name="historical_mean", scaler=scaler, estimator=None, center=center, scale=scale)


def covariance(y):
    fitted = LedoitWolf().fit(y)
    cov = (fitted.covariance_+fitted.covariance_.T)/2
    eig = np.linalg.eigvalsh(cov)
    floor = max(1e-12, 1e-8*np.trace(cov)/4)
    added = max(0., floor-eig.min())
    cov = cov+added*np.eye(4)
    return cov, dict(shrinkage=float(fitted.shrinkage_), diagonal_added=float(added),
                     original_min_eigenvalue=float(eig.min()))


def mahalanobis(y, centers, covs):
    return np.array([np.linalg.norm(np.linalg.solve(np.linalg.cholesky(c), r))
                     for c, r in zip(covs, y-centers)])


def prepare():
    frame = load_data()
    OUT.mkdir(parents=True, exist_ok=False)
    save(OUT / "resolved_config.json", CONFIG)
    # Constant features enforce the paper's no-context prediction setting.
    x = np.zeros((len(frame), 1))
    states, fitting, arrays = [], [], {}
    for year in CONFIG["paper_test_years"]:
        # Each chronological window has eight months per train, calibration, and test split.
        window = np.flatnonzero((frame.index.year >= year-1) & (frame.index.year <= year))
        train_idx, cal_idx, test_idx = window[:8], window[8:16], window[16:]
        assert len(train_idx) == len(cal_idx) == len(test_idx) == 8
        tau = frame.iloc[train_idx].mean().to_numpy()
        y = -expit(CONFIG["beta"]*(frame.to_numpy()-tau))
        fitted = fit_mean(x[train_idx], y[train_idx])
        train_prediction = np.tile(fitted["center"], (len(train_idx), 1))
        use_idx = np.r_[cal_idx, test_idx]
        center = np.tile(fitted["center"], (len(use_idx), 1))
        standardized_train = fitted["scaler"].transform(x[train_idx])
        standardized = fitted["scaler"].transform(x[use_idx])
        scale_models, scales = [], []
        for j in range(4):
            gb = GradientBoostingRegressor(loss="quantile", alpha=.8, n_estimators=40,
                                           max_depth=2, random_state=CONFIG["master_seed"]+j)
            gb.fit(standardized_train, np.abs(y[train_idx, j]-train_prediction[:, j]))
            scale_models.append(gb)
            scales.append(np.maximum(1e-6, gb.predict(standardized)))
        scales = np.array(scales).T
        residual_cov, residual_info = covariance(y[train_idx]-train_prediction)
        neighbors = np.tile(np.arange(len(train_idx)), (len(use_idx), 1))
        local = y[train_idx]
        local_cov, knn_info = covariance(local)
        knn_center = np.tile(local.mean(axis=0), (len(use_idx), 1))
        knn_cov = np.tile(local_cov, (len(use_idx), 1, 1))
        repeated_cov = np.tile(residual_cov, (len(use_idx), 1, 1))
        scores = {
            "FY": np.array([score(a, b) for a, b in zip(y[use_idx], center)]),
            "Residual L2": np.linalg.norm(y[use_idx]-center, axis=1),
            "Residual Box": np.max(np.abs(y[use_idx]-center)/scales, axis=1),
            "Residual Ellipsoid": mahalanobis(y[use_idx], center, repeated_cov),
            "KNN RO": mahalanobis(y[use_idx], knn_center, knn_cov),
        }
        calibration = {name: asdict(exact_split_conformal(value[:8], CONFIG["alpha"]))
                       for name, value in scores.items()}
        for name, record in calibration.items():
            assert record["rank"] == 8 and record["threshold"] == np.sort(scores[name][:8])[7]
            assert np.isfinite(record["threshold"])
        key = f"paper_no_context_{year}"
        state = dict(key=key, variant="paper_no_context", year=year, tau=tau,
                     predictor="historical_mean", dates=[str(d.date()) for d in frame.index[test_idx]],
                     test_theta=y[test_idx], test_raw=frame.iloc[test_idx].to_numpy(),
                     center=center[8:], scales=scales[8:], residual_cov=residual_cov,
                     knn_center=knn_center[8:], knn_cov=knn_cov[8:],
                     calibration=calibration, test_scores={m: s[8:] for m, s in scores.items()})
        states.append(state)
        fitting.append(dict(key=key, variant="paper_no_context", year=year,
                            selected_predictor="historical_mean", validation=[],
                            n_train=8, n_calibration=8, n_test=8,
                            train_dates=[str(frame.index[train_idx[i]].date()) for i in (0, -1)],
                            calibration_dates=[str(frame.index[cal_idx[i]].date()) for i in (0, -1)],
                            test_dates=[str(frame.index[test_idx[i]].date()) for i in (0, -1)],
                            tau=tau, residual_covariance=residual_info,
                            knn_covariance=[knn_info]*len(use_idx), knn_neighbors=8,
                            calibration=calibration,
                            test_mse=float(np.mean((center[8:]-y[test_idx])**2))))
        arrays[key+"_train_indices"] = train_idx
        arrays[key+"_calibration_indices"] = cal_idx
        arrays[key+"_test_indices"] = test_idx
        arrays[key+"_train_predictions"] = train_prediction
        arrays[key+"_calibration_predictions"] = center[:8]
        arrays[key+"_test_predictions"] = center[8:]
        arrays[key+"_neighbors_source_indices"] = train_idx[neighbors]
        for name, values in scores.items():
            arrays[key+"_"+name.replace(" ", "_")+"_scores"] = values
        joblib.dump(dict(predictor=fitted, scale_models=scale_models), OUT / (key+"_models.joblib"))
        print(f"Prepared {key}: train=8, cal=8, test=8", flush=True)
    joblib.dump(states, OUT / "inputs.joblib")
    np.savez_compressed(OUT / "predictions_scores_splits.npz", **arrays)
    save(OUT / "fitting_and_calibration.json", fitting)
    return states


def solve_state(state):
    records = []
    for i, date in enumerate(state["dates"]):
        center = state["center"][i]
        eta = {m: r["threshold"] for m, r in state["calibration"].items()}
        pto, _ = nominal(center)
        pto_worst = price_all(pto, center, eta["FY"])["value"]
        for method in METHODS:
            started = perf_counter()
            record = dict(variant=state["variant"], year=state["year"], date=date,
                          domain="continuous", method=method, status="ok", predictor=state["predictor"])
            try:
                if method == "FY":
                    z, solver = fy_decision(center, eta[method])
                    record["pto_worst_regret"] = pto_worst
                    record["robust_improvement"] = pto_worst-solver["global_upper_bound"]
                    if record["robust_improvement"] < -TOL:
                        raise ValueError("FY worse than feasible PTO on the same uncertainty set")
                elif method == "PTO":
                    z, solver = objective_ro(center)
                    assert abs(center @ (z-pto)) < TOL
                    z = pto.copy()
                    solver["tie_rule"] = "same canonical nominal vertex as FY score and movement reference"
                elif method == "Residual Box":
                    z, solver = objective_ro(center, widths=eta[method]*state["scales"][i])
                elif method == "Residual L2":
                    z, solver = objective_ro(center, eta[method])
                elif method == "Residual Ellipsoid":
                    z, solver = objective_ro(center, eta[method], covariance=state["residual_cov"])
                else:
                    z, solver = objective_ro(state["knn_center"][i], eta[method], covariance=state["knn_cov"][i])
                record.update(z=z, upgrade=1-z, solver=solver, movement_l2=float(np.linalg.norm(z-pto)),
                              feasibility_error=feasible_error(z),
                              fractional=bool(np.any(np.abs(z-np.round(z)) > TOL)))
            except Exception as error:
                record.update(status="failed", error=repr(error))
            record["total_seconds"] = perf_counter()-started
            records.append(record)
    return records


def run_all(states):
    import gurobipy, scipy, sklearn
    save(OUT / "runtime.json", dict(python=sys.executable, python_version=sys.version,
                                   gurobi=gurobipy.gurobi.version(), numpy=np.__version__,
                                   scipy=scipy.__version__, sklearn=sklearn.__version__))
    for state in states:
        path = OUT / "decisions" / (state["key"]+".json")
        if path.exists():
            continue
        records = solve_state(state)
        save(path, records)  # Decisions are saved before realized evaluation.
        failures = sum(r["status"] != "ok" for r in records)
        print(f"Solved {state['key']}: {len(records)} prescriptions, {failures} failed", flush=True)
    analyze(states)


def analyze(states):
    rows, audit = [], dict(expected=576, successes=0, failures=0, max_feasibility_error=0.,
                          max_global_gap=0., max_solver_residual=0., max_objective_replay_error=0.,
                          failed_records=[], per_year_source_files=12)
    for state in states:
        records = json.loads((OUT / "decisions" / (state["key"]+".json")).read_text(encoding="utf-8"))
        for r in records:
            i = state["dates"].index(r["date"])
            if r["status"] != "ok":
                audit["failures"] += 1
                audit["failed_records"].append(r)
                continue
            theta, z = state["test_theta"][i], np.asarray(r["z"])
            hindsight = float(max(VERTICES @ theta))
            penalty = float(-theta @ z)
            regret = hindsight+penalty
            assert regret >= -TOL
            hard = (state["test_raw"][i] >= state["tau"]).astype(float)
            hard_regret = float(hard @ z-min(VERTICES @ hard))
            solver = r["solver"]
            row = {k: r[k] for k in ("variant", "year", "date", "domain", "method", "predictor", "fractional", "movement_l2")}
            row.update(regret=regret, penalty=penalty, hindsight_penalty=-hindsight,
                       hard_regret=hard_regret, hard_penalty=float(hard @ z),
                       seconds=r["total_seconds"], solver_seconds=solver["seconds"],
                       global_gap=solver.get("global_gap"), robust_improvement=r.get("robust_improvement"),
                       worst_regret=solver.get("global_upper_bound"), pto_worst_regret=r.get("pto_worst_regret"),
                       quality=solver["solution_quality"], feasible_error=r["feasibility_error"])
            row.update({f"z_{j}": float(z[j]) for j in range(4)})
            row.update({f"theta_{j}": float(theta[j]) for j in range(4)})
            row.update({f"tau_{j}": float(state["tau"][j]) for j in range(4)})
            if r["method"] != "PTO":
                eta = state["calibration"][r["method"]]["threshold"]
                row.update(score=float(state["test_scores"][r["method"]][i]), threshold=eta)
                row["covered"] = row["score"] <= eta+TOL
                if r["method"] == "FY" and row["covered"]:
                    assert regret <= solver["global_upper_bound"]+TOL
            rows.append(row)
            audit["successes"] += 1
            audit["max_feasibility_error"] = max(audit["max_feasibility_error"], r["feasibility_error"])
            audit["max_global_gap"] = max(audit["max_global_gap"], solver.get("global_gap", 0.))
            audit["max_solver_residual"] = max(audit["max_solver_residual"], solver["max_residual"])
            audit["max_objective_replay_error"] = max(audit["max_objective_replay_error"], solver.get("replay_error", 0.))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_instance.csv", index=False)
    summary = []
    for (variant, domain, method), g in df.groupby(["variant", "domain", "method"], sort=False):
        summary.append(dict(variant=variant, domain=domain, method=method, n=len(g),
                            mean_regret=g.regret.mean(), q95_regret=g.regret.quantile(.95),
                            cvar95_regret=tail_mean(g.regret), mean_penalty=g.penalty.mean(),
                            mean_hard_regret=g.hard_regret.mean(), cvar95_hard_regret=tail_mean(g.hard_regret),
                            coverage=g.covered.mean() if method != "PTO" else None,
                            fractional_count=int(g.fractional.sum()), mean_movement=g.movement_l2.mean(),
                            mean_seconds=g.seconds.mean(), mean_robust_improvement=g.robust_improvement.mean()))
    summary = pd.DataFrame(summary)
    summary.to_csv(OUT / "summary.csv", index=False)
    annual = []
    for keys, g in df.groupby(["variant", "domain", "year", "method"], sort=False):
        annual.append(dict(zip(("variant", "domain", "year", "method"), keys)) |
                      dict(mean_regret=g.regret.mean(), cvar95_regret=tail_mean(g.regret),
                           coverage=g.covered.mean() if keys[-1] != "PTO" else None, n=len(g)))
    pd.DataFrame(annual).to_csv(OUT / "annual_summary.csv", index=False)
    paired = []
    rng = np.random.default_rng(CONFIG["master_seed"])
    for (variant, domain), g in df.groupby(["variant", "domain"]):
        table = g.pivot(index=["year", "date"], columns="method", values="regret").sort_index()
        if table.shape != (96, 6) or table.isna().any().any():
            continue
        nblocks = len(table.index.get_level_values("year").unique())
        # Resample years jointly across methods, preserving the eight-month blocks.
        samples = rng.integers(0, nblocks, size=(2000, nblocks))
        a = table["FY"].to_numpy().reshape(nblocks, -1)
        for method in METHODS:
            if method == "FY":
                continue
            b = table[method].to_numpy().reshape(nblocks, -1)
            ma, mb = a[samples].reshape(2000, 96), b[samples].reshape(2000, 96)
            mean_ci = np.quantile((ma-mb).mean(axis=1), [.025, .975])
            tail_ci = np.quantile([tail_mean(x)-tail_mean(y) for x, y in zip(ma, mb)], [.025, .975])
            paired.append(dict(variant=variant, domain=domain, reference=method,
                               mean_delta=float((a-b).mean()), mean_ci_low=mean_ci[0], mean_ci_high=mean_ci[1],
                               cvar95_delta=tail_mean(a.ravel())-tail_mean(b.ravel()),
                               cvar95_ci_low=tail_ci[0], cvar95_ci_high=tail_ci[1]))
    pd.DataFrame(paired).to_csv(OUT / "paired_year_block_bootstrap.csv", index=False)
    audit["complete"] = audit["successes"] == audit["expected"] and audit["failures"] == 0
    save(OUT / "validation.json", audit)
    print(summary[["variant", "domain", "method", "mean_regret", "cvar95_regret", "coverage"]].to_string(index=False), flush=True)
    print("Validation:", json.dumps(audit), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--reanalyze", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.reanalyze:
        analyze(joblib.load(OUT / "inputs.joblib"))
    else:
        states = joblib.load(OUT / "inputs.joblib") if (OUT / "inputs.joblib").exists() else prepare()
        run_all(states)
