"""Compare coverage levels using the frozen trained linear setting from FINDINGS."""
import argparse
from copy import deepcopy
from dataclasses import asdict
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import learned
import formal
import run as core
import joblib
import numpy as np
import pandas as pd
from fy_confro.calibration import exact_split_conformal


ALPHAS = (.3, .4)


def execute(output, source, alphas=ALPHAS, append=False):
    if output.exists() and not append:
        raise ValueError("Use a new output directory or --append; preserve earlier results")
    for alpha in alphas:
        if (output/("alpha_"+str(alpha).replace(".", "p"))).exists():
            raise ValueError(f"alpha={alpha:g} already exists; earlier decisions must be preserved")
    for filename in ("formal_checks.json", "artifact_checks.json"):
        if not core.read(source/filename)["passed"]:
            raise ValueError(f"Source comparison did not pass {filename}")
    original = core.read(source/"resolved_config.json")
    if original["config"].get("conditional_mean") or original["config"]["alpha"] != .1:
        raise ValueError("Expected the original linear alpha=.1 trained-predictor setting")
    models = joblib.load(source/"predictors.joblib")
    selected = core.read(source/"selected_predictors.json")
    frozen = joblib.load(source/"prescription_inputs.joblib")
    calibration = core.read(source/"calibration.json")
    with np.load(source/"data.npz") as archive:
        base = dict(archive)
    with np.load(source/"evaluation.npz") as archive:
        source_evaluation = dict(archive)
    source_metrics = pd.read_csv(source/"per_instance_metrics.csv")
    source_pto = source_metrics[source_metrics.method == "pto"].sort_values(["case_id", "index"])
    if append:
        summaries = [pd.read_csv(output/"summary.csv")]
        paired = [pd.read_csv(output/"paired_comparisons.csv")]
        comparison_checks = core.read(output/"comparison_checks.json")
        for previous_alpha, check in comparison_checks.items():
            previous = output/("alpha_"+previous_alpha.replace(".", "p"))
            saved = core.read(previous/"resolved_config.json")
            if (not check["passed"] or (previous/saved["fitted_state_source"]).resolve() != source
                    or {**saved["config"], "alpha": .1} != original["config"]):
                raise ValueError("Existing comparison does not use the same verified frozen setting")
    else:
        summaries = [pd.read_csv(source/"summary.csv").assign(alpha=.1)]
        paired = [pd.read_csv(source/"paired_comparisons.csv").assign(alpha=.1)]
        comparison_checks = {}
    comparison_alphas = sorted(set(summaries[0].alpha) | set(alphas))
    output.mkdir(parents=True, exist_ok=append)
    for alpha in alphas:
        started = perf_counter()
        target = output/("alpha_"+str(alpha).replace(".", "p"))
        target.mkdir()
        config, specification = deepcopy(original["config"]), deepcopy(original["specification"])
        config["alpha"] = alpha
        specification["next_stage"] = "Stop after the requested alpha comparison for user review"
        resolved = {"stage": "trained_shift", "phase": "linear_alpha_sensitivity", "config": config,
            "specification": specification, "generated_splits": [],
            "referenced_splits": original["generated_splits"],
            "fitted_state_source": formal.relative(source, target),
            "evaluation_data_source": formal.relative(source/"data.npz", target),
            "training_data_source": formal.relative((source/original["training_data_source"]).resolve(), target),
            "recalibration_file": "recalibration.json",
            "comparison_alphas": comparison_alphas,
            "design": "Only alpha changes. Reuse trained predictors, historical Box scales, calibration scores, test observations, solver parameters and seeds. Alpha .1 decisions are reused.",
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "source_commit_before_implementation": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=core.CODE_ROOT, text=True).strip(),
            "implementation_provenance": "Exact source is included in the stage completion commit."}
        core.save(target/"resolved_config.json", resolved)
        inputs, recalibrated = deepcopy(frozen), {}
        for case_id, state in inputs.items():
            recalibrated[case_id] = {method: asdict(exact_split_conformal(np.asarray(values["scores"]), alpha))
                for method, values in calibration[case_id]["methods"].items()}
            state["thresholds"] = {method: values["threshold"] for method, values in recalibrated[case_id].items()}
            print(f"alpha={alpha:g}, kappa={config['regimes'][case_id]['kappa']:g}: "
                  f"rank={recalibrated[case_id]['fy_rr']['rank']}/2000; thresholds={state['thresholds']}", flush=True)
        # The unchanged score arrays and fitted objects remain at the referenced source.
        core.save(target/"recalibration.json", recalibrated)
        joblib.dump(inputs, target/"prescription_inputs.joblib", compress=1)
        learned.prescribe_and_evaluate(specification, config, base, inputs, models, selected, target, started)
        subprocess.run([sys.executable, "-X", "utf8", "-B", str(core.EXPERIMENT/"verify.py"), "--output", str(target)], check=True)
        metrics = pd.read_csv(target/"per_instance_metrics.csv")
        pto = metrics[metrics.method == "pto"].sort_values(["case_id", "index"])
        with np.load(target/"evaluation.npz") as evaluation:
            theta_error = max(float(np.max(np.abs(evaluation[c+"_theta"]-source_evaluation[c+"_theta"]))) for c in config["stage_b"])
        check = {"only_config_alpha_changed": {**config, "alpha": .1} == original["config"],
            "same_predictions": all(np.array_equal(inputs[c]["centers"], frozen[c]["centers"]) for c in inputs),
            "same_box_scales": all(np.array_equal(inputs[c]["box_scales"], frozen[c]["box_scales"]) for c in inputs),
            "max_pto_regret_difference": float(np.max(np.abs(pto.regret.to_numpy()-source_pto.regret.to_numpy()))),
            "max_final_theta_difference": theta_error}
        check["passed"] = all(check[k] for k in ("only_config_alpha_changed", "same_predictions", "same_box_scales")) and max(check["max_pto_regret_difference"], theta_error) <= 1e-7
        comparison_checks[str(alpha)] = check
        core.save(output/"comparison_checks.json", comparison_checks)
        if not check["passed"]:
            raise RuntimeError("Frozen comparison consistency failed")
        summaries.append(pd.read_csv(target/"summary.csv").assign(alpha=alpha))
        paired.append(pd.read_csv(target/"paired_comparisons.csv").assign(alpha=alpha))
        pd.concat(summaries, ignore_index=True).to_csv(output/"summary.csv", index=False)
        pd.concat(paired, ignore_index=True).to_csv(output/"paired_comparisons.csv", index=False)
        print(f"alpha={alpha:g} complete and verified; elapsed {(perf_counter()-started)/60:.2f} min", flush=True)
    combined = pd.concat(summaries, ignore_index=True)
    print("All values below are mean regret / CVaR95 regret, multiplied by 1000.", flush=True)
    for (kappa, alpha), group in combined.groupby(["kappa", "alpha"]):
        table = group.set_index("method")
        values = " | ".join(f"{m}: {1000*table.loc[m, 'mean_regret']:.5f} / {1000*table.loc[m, 'cvar95_regret']:.5f}" for m in original["config"]["methods"])
        print(f"kappa={kappa:g}, alpha={alpha:g} | {values}", flush=True)
    print("Alpha comparison complete. FINDINGS unchanged; STOP for user review.", flush=True)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=core.EXPERIMENT/"results/main")
    parser.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
    parser.add_argument("--append", action="store_true", help="Add new alpha levels to an existing verified comparison")
    args = parser.parse_args()
    execute(args.output.resolve(), args.source.resolve(), args.alphas, args.append)
