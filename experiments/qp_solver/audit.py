"""Replay global-QP witnesses using independent scalar simplex projection.

Realized outcomes are loaded only after the optimization records are complete.
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def project(theta, cap):
    lo, hi = float(np.min(theta)-cap), float(np.max(theta))
    for _ in range(80):
        middle = (lo+hi)/2
        if np.clip(theta-middle, 0, cap).sum() > 1:
            lo = middle
        else:
            hi = middle
    return np.clip(theta-(lo+hi)/2, 0, cap)


def oracle_value(theta, cap):
    y = project(theta, cap)
    return float(theta@y-0.5*y@y), y


def audit(output):
    protocol = json.loads((output/"protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((output/"summary.json").read_text(encoding="utf-8"))
    source, case = Path(protocol["source"]), protocol["case_id"]
    inputs = joblib.load(source/"prescription_inputs.joblib")[case]
    with gzip.open(source/"decisions.json.gz", "rt", encoding="utf-8") as f:
        frozen = {r["index"]: r for r in json.load(f) if r["case_id"] == case and r["method"] == "fy_rr"}
    records = [json.loads((output/f"instance_{i:03d}.json").read_text(encoding="utf-8"))
               for i in range(summary["requested"])]
    assert all(r["status"] in ("ok", "failed") for r in records)
    checks, old_x, ref_x, indices = [], [], [], []
    for row in records:
        i = row["index"]
        if row["status"] != "ok":
            continue
        assert np.array_equal(row["heuristic_decision"], frozen[i]["decision"])
        assert row["old_master_lower_bound"] == frozen[i]["solver"]["master_lower_bound"]
        assert frozen[i]["max_scenario_score_excess"] <= 1e-7
        assert row["reference_lower_bound"] <= row["reference_upper_bound"]+1e-7
        assert row["heuristic_pricing_lower_bound"] <= row["heuristic_pricing_upper_bound"]+1e-7
        best_trace = min(row["trajectory"], key=lambda t: t["upper_bound"])
        assert abs(best_trace["upper_bound"]-row["reference_upper_bound"]) <= 1e-12
        assert np.array_equal(best_trace["decision"], row["reference_decision"])
        if row["full_original_pool_available"]:
            assert abs(row["initial_replayed_master_lower_bound"]-row["old_master_lower_bound"]) <= 1e-7
        center = inputs["centers"][i]
        center = center-center.mean()
        cap, lam, eta = inputs["cap"], inputs["lambda"], inputs["thresholds"]["fy_rr"]
        for trace in row["trajectory"]:
            theta, x = np.asarray(trace["scenario"]), np.asarray(trace["decision"])
            assert abs(x.sum()-1) <= 1e-7 and x.min() >= -1e-7 and x.max() <= cap+1e-7
            assert trace["master_lower_bound"] <= trace["best_policy_upper_bound"]+1e-7
            value, y = oracle_value(theta, cap)
            r = (lam*center-theta)/(lam-1)
            reflected_value, _ = oracle_value(r, cap)
            score = (lam-1)*(reflected_value+0.5*y@y-r@y)
            regret = value+0.5*x@x-theta@x
            error = abs(regret-trace["lower_bound"])
            assert error <= 1e-7 and score-eta <= 1e-7
            assert trace["upper_bound"] >= regret-1e-7
            assert abs(trace["reference_gap"]-max(0, trace["best_policy_upper_bound"]-trace["master_lower_bound"])) <= 1e-12
            checks.append(dict(index=i, iteration=trace["iteration"], score_excess=float(score-eta), regret_replay_error=float(error)))
        assert abs(row["heuristic_error_upper"]-max(0, row["heuristic_pricing_upper_bound"]-row["reference_lower_bound"])) <= 1e-12
        indices.append(i)
        old_x.append(row["heuristic_decision"])
        ref_x.append(row["reference_decision"])
    frame = pd.DataFrame(checks)
    frame.to_csv(output/"independent_witness_checks.csv", index=False)
    old_x, ref_x = np.asarray(old_x), np.asarray(ref_x)
    # No evaluation labels were available to global pricing or sample selection.
    with np.load(source/"evaluation.npz") as f:
        theta = f[case+"_theta"][indices]
        hindsight = f[case+"_hindsight_value"][indices]
    new_hindsight = np.array([oracle_value(t, inputs["cap"])[0] for t in theta])
    hindsight_error = float(np.max(np.abs(hindsight-new_hindsight)))
    assert hindsight_error <= 1e-7
    regrets = [hindsight-np.sum(theta*x, axis=1)+0.5*np.sum(x*x, axis=1) for x in (old_x, ref_x)]
    performance = []
    for name, values in zip(("Frozen heuristic", "Global reference"), regrets):
        performance.append(dict(method=name, n=len(values), mean=float(values.mean()),
                                cvar95=float(np.sort(values)[-int(np.ceil(0.05*len(values))):].mean())))
    pd.DataFrame(performance).to_csv(output/"subset_performance.csv", index=False)
    full_test_replay = len(indices) == len(inputs["centers"])
    main_table_error = None
    if full_test_replay:
        main_table = pd.read_csv(source/"summary.csv")
        main_fy = main_table[(main_table.case_id == case) & (main_table.method == "fy_rr")].iloc[0]
        main_table_error = max(abs(performance[0]["mean"]-main_fy.mean_regret),
                              abs(performance[0]["cvar95"]-main_fy.cvar95_regret))
        assert main_table_error <= 1e-12
    validation = dict(passed=True, successful_rows=len(indices), failed_rows=len(records)-len(indices),
                      witnesses=len(checks), full_original_master_replays=sum(r.get("full_original_pool_available", False) for r in records),
                      max_independent_score_excess=float(frame.score_excess.max()),
                      max_independent_regret_error=float(frame.regret_replay_error.max()),
                      max_hindsight_error=hindsight_error,
                      full_test_replay=full_test_replay, main_table_replay_error=main_table_error,
                      absolute_mean_regret_change=abs(performance[1]["mean"]-performance[0]["mean"]),
                      absolute_cvar95_change=abs(performance[1]["cvar95"]-performance[0]["cvar95"]),
                      max_decision_l2_change=float(np.linalg.norm(ref_x-old_x, axis=1).max()))
    (output/"validation.json").write_text(json.dumps(validation, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(validation, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    audit(parser.parse_args().output)
