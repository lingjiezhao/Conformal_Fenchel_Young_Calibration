"""Certify twenty-asset FY decisions with full-domain global pricing.

Test indices are consecutive, and outcome labels never enter optimization.
Completed instance records are reused when a run resumes.
"""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter
import traceback

import joblib
import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT/"src"))
from fy_confro.optimization.global_pricing import global_price
from fy_confro.optimization.master import ScenarioMaster
from fy_confro.optimization.portfolio import FYSet, PortfolioOracle

SOURCE = CODE_ROOT/"experiments/controlled_qp/results/main"
CASE = "learned_k2p0"
PROTOCOL = dict(model_version="normalized_qcqp_v2", case_id=CASE, alpha=0.1, kappa=2.0, indices="consecutive from zero",
                paper_count=1000,
                instance_seconds=180.0, pricing_seconds=60.0, certificate_tolerance=1e-6,
                pricing_absolute_tolerance=1e-7, numerical_acceptance=1e-7,
                threads_per_worker=1, uses_realized_labels=False,
                initialization="frozen master bound; saved scenarios when available, otherwise center and saved worst witness",
                source=str(SOURCE))


def save(path, value):
    def default(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=default)+"\n", encoding="utf-8")


def benchmark_one(task):
    index, center, cap, lam, eta, old, output = task
    output = Path(output)
    begun = perf_counter()
    row = dict(index=index, case_id=CASE, status="running", heuristic_seconds=old["decision_seconds"],
               heuristic_decision=old["decision"], old_master_lower_bound=old["solver"]["master_lower_bound"],
               trajectory=[], uses_realized_labels=False)
    try:
        H, x0 = np.eye(len(center)), np.asarray(old["decision"])
        with PortfolioOracle(H, cap) as oracle:
            U = FYSet(oracle, center, lam, eta)
            saved = old["solver"].get("scenarios", [old["solver"]["best_adversary"]])
            pool = [U.center, *[np.asarray(p)-np.mean(p) for p in saved]]
            max_excess = max(U.score(p)-eta for p in pool)
            if max_excess > 1e-7:
                raise ValueError("saved pool violates full reflected score")
            row.update(eta=eta, max_saved_score_excess=max_excess, initial_scenarios=len(pool))
            lower = max(0.0, float(row["old_master_lower_bound"]))
            upper, best_x, candidate = float("inf"), x0.copy(), x0.copy()
            start = np.asarray(old["solver"]["best_adversary"])
            with ScenarioMaster(oracle) as master:
                for point in pool:
                    master.add_scenario(point)
                solution = master.solve()
                lower = max(lower, float(solution.jensen_value))
                row["initial_replayed_master_lower_bound"] = float(solution.jensen_value)
                row["full_original_pool_available"] = "scenarios" in old["solver"]
                for iteration in range(80):
                    remaining = PROTOCOL["instance_seconds"]-(perf_counter()-begun)
                    if remaining <= 0.05:
                        break
                    result = global_price(U, candidate,
                        seconds=min(PROTOCOL["pricing_seconds"], remaining),
                        tolerance=PROTOCOL["pricing_absolute_tolerance"], start=start,
                        log_path=output/f"instance_{index:03d}_pricing_{iteration:02d}.log")
                    if iteration == 0:
                        row.update(heuristic_pricing_lower_bound=result.lower_bound,
                                   heuristic_pricing_upper_bound=result.upper_bound,
                                   initial_pricing_seconds=result.runtime_seconds)
                    if result.upper_bound < upper:
                        # Pricing bounds certify a feasible policy's worst-case regret.
                        upper, best_x = result.upper_bound, candidate.copy()
                    point = np.asarray(result.scenario)
                    master.add_scenario(point)
                    solution = master.solve()
                    # The scenario master bounds the optimum from below.
                    lower = max(lower, float(solution.jensen_value))
                    trace = dict(iteration=iteration, decision=candidate.tolist(),
                                 master_lower_bound=lower, best_policy_upper_bound=upper,
                                 reference_gap=max(0.0, upper-lower), **result.manifest())
                    row["trajectory"].append(trace)
                    row.update(reference_lower_bound=lower, reference_upper_bound=upper,
                               reference_decision=best_x.tolist(),
                               reference_gap=max(0.0, upper-lower),
                               heuristic_error_lower=max(0.0, row["heuristic_pricing_lower_bound"]-upper),
                               heuristic_error_upper=max(0.0, row["heuristic_pricing_upper_bound"]-lower))
                    save(output/f"instance_{index:03d}.json", row)
                    if upper-lower <= PROTOCOL["certificate_tolerance"]:
                        break
                    candidate = np.asarray(solution.solve_result.weights)
                    points = np.asarray(list(master._scenarios))
                    start = max(points, key=lambda p: U.regret(p, candidate))
                if not row["trajectory"]:
                    raise RuntimeError("time budget expired before global pricing")
            row.update(status="ok", reference_certified=row["reference_gap"] <= PROTOCOL["certificate_tolerance"],
                       heuristic_certified=row["heuristic_error_upper"] <= PROTOCOL["certificate_tolerance"],
                       decision_l2_difference=float(np.linalg.norm(best_x-x0)),
                       calls=len(row["trajectory"]),
                       max_objective_replay_error=max(t["objective_replay_error"] for t in row["trajectory"]),
                       max_true_oracle_error=max(t["true_oracle_error"] for t in row["trajectory"]),
                       max_raw_score_excess=max(t["raw_score_excess"] for t in row["trajectory"]))
    except Exception as error:
        row.update(status="failed", error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
    row["total_seconds"] = perf_counter()-begun
    save(output/f"instance_{index:03d}.json", row)
    return row


def summarize(output, count):
    rows = [json.loads((output/f"instance_{i:03d}.json").read_text(encoding="utf-8"))
            for i in range(count) if (output/f"instance_{i:03d}.json").exists()]
    flat = [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in rows]
    frame = pd.DataFrame(flat)
    frame.to_csv(output/"per_instance.csv", index=False)
    successful = frame[frame.status == "ok"]
    summary = dict(requested=count, completed=len(rows), failed=int((frame.status == "failed").sum()),
                   mean_seconds=float(frame.total_seconds.mean()), max_seconds=float(frame.total_seconds.max()),
                   median_seconds=float(frame.total_seconds.median()))
    if len(successful):
        summary.update(reference_certified=int(successful.reference_certified.sum()),
                       heuristic_certified=int(successful.heuristic_certified.sum()),
                       mean_heuristic_error_upper=float(successful.heuristic_error_upper.mean()),
                       max_heuristic_error_upper=float(successful.heuristic_error_upper.max()),
                       max_reference_gap=float(successful.reference_gap.max()),
                       max_replay_error=float(successful.max_objective_replay_error.max()),
                       max_raw_score_excess=float(successful.max_raw_score_excess.max()),
                       mean_heuristic_seconds=float(successful.heuristic_seconds.mean()))
    save(output/"summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.count <= 1000 or not 1 <= args.workers <= 8:
        parser.error("count must be 1..1000 and workers 1..8")
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output/"protocol.json"
    if manifest.exists():
        old_protocol = json.loads(manifest.read_text(encoding="utf-8"))
        assert all(old_protocol[k] == v for k, v in PROTOCOL.items()), "protocol changed"
    else:
        import gurobipy as gp
        save(manifest, {**PROTOCOL, "started_utc": datetime.now(timezone.utc).isoformat(),
                        "gurobi_version": gp.gurobi.version(), "python": sys.executable})
    inputs = joblib.load(SOURCE/"prescription_inputs.joblib")[CASE]
    with gzip.open(SOURCE/"decisions.json.gz", "rt", encoding="utf-8") as stream:
        records = json.load(stream)
    selected = {r["index"]: r for r in records if r["case_id"] == CASE and r["method"] == "fy_rr"}
    tasks = [(i, inputs["centers"][i], inputs["cap"], inputs["lambda"], inputs["thresholds"]["fy_rr"],
              selected[i], str(args.output.resolve())) for i in range(args.count)
             if not (args.output/f"instance_{i:03d}.json").exists()]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(benchmark_one, task): task[0] for task in tasks}
        for future in as_completed(futures):
            row = future.result()
            print(json.dumps({k: row.get(k) for k in (
                "index", "status", "total_seconds", "calls", "reference_certified",
                "heuristic_certified", "reference_gap", "heuristic_error_upper", "error")}), flush=True)
    print(json.dumps(summarize(args.output, args.count), indent=2), flush=True)


if __name__ == "__main__":
    main()
