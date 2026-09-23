"""Recompute the paper's fixed-data alpha and lambda sensitivity table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fy_confro.calibration import exact_split_conformal
from fy_confro.contextual_baselines import fit_contextual_baselines, box_scores
from fy_confro.evaluation import tail_mean
from fy_confro.optimization.simplex_lp import ellipsoid_objective_reference, reflected_score
from fy_confro.polynomial_prediction import fit_polynomial_ridge


def metrics(name, p, theta, nominal, score=None, radius=None, robust_gap=None):
    utility = theta[:, 1]+p*(theta[:, 0]-theta[:, 1])
    regret = theta.max(axis=1)-utility
    return dict(method=name, n_test=len(theta), mean_regret=float(regret.mean()),
                q95_regret=float(np.quantile(regret, .95)), cvar95_regret=tail_mean(regret),
                movement_rate=float(np.mean(abs(p-nominal) > 1e-6)),
                mean_movement_l2=float(np.mean(np.sqrt(2)*abs(p-nominal))),
                coverage=None if score is None else float(np.mean(score <= radius)),
                mean_G_rob=None if robust_gap is None else float(np.mean(robust_gap)),
                threshold=radius)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results/sensitivity.csv")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new output path")
    config = json.loads((HERE / "config.json").read_text(encoding="utf-8"))
    with np.load(HERE / "data/base.npz") as file:
        data = dict(file)
    with np.load(HERE / "data/test_5000.npz") as file:
        test = dict(file)
    with threadpool_limits(limits=1):
        predictor = fit_polynomial_ridge(data["train_features"], data["train_returns"],
                                         data["tune_features"], data["tune_returns"], [10.], 2)
        method_config = {key: config[key] for key in ("contextual_box_ro", "knn_ellipsoid_ro")}
        baselines = fit_contextual_baselines(predictor, data["train_features"], data["train_returns"],
                                            method_config, config["master_seed"],
                                            "simplex_crc_v1.learned_box_v1")
        cal_y, test_y = data["calibration_returns"], test["returns"]
        cal_hat = predictor.predict(data["calibration_features"])
        test_hat = predictor.predict(test["features"])
        cal_scales = baselines.box_scales(data["calibration_features"])
        test_scales = baselines.box_scales(test["features"])
        nominal = (test_hat[:, 0] >= test_hat[:, 1]).astype(float)
        l2_cal = np.linalg.norm(cal_y-cal_hat, axis=1)
        l2_test = np.linalg.norm(test_y-test_hat, axis=1)
        box_cal = box_scores(cal_y, cal_hat, cal_scales)
        box_test = box_scores(test_y, test_hat, test_scales)
        h = test_hat[:, 0]-test_hat[:, 1]
        rows = []
        # Hold data, predictor, and baseline geometries fixed across settings.
        settings = [("alpha", alpha, 2.) for alpha in (.05, .1, .2, .3, .4)]
        settings += [("lambda", .1, lam) for lam in (1.25, 1.5, 2., 3., 5.)]
        for axis, alpha, lam in settings:
            fy_cal = np.array([reflected_score(y, p, lam) for y, p in zip(cal_y, cal_hat)])
            fy_test = np.array([reflected_score(y, p, lam) for y, p in zip(test_y, test_hat)])
            radii = {"fy": exact_split_conformal(fy_cal, alpha).threshold,
                     "l2": exact_split_conformal(l2_cal, alpha).threshold,
                     "box": exact_split_conformal(box_cal, alpha).threshold}
            fy_p = (np.clip(.5+lam*h/(2*radii["fy"]), 0, 1)
                    if radii["fy"] > 0 else nominal.copy())
            l2_p = np.array([ellipsoid_objective_reference(p, np.eye(2), radii["l2"])[0]
                             for p in test_hat])
            box_p = (test_hat[:, 0]-radii["box"]*test_scales[:, 0] >=
                     test_hat[:, 1]-radii["box"]*test_scales[:, 1]).astype(float)
            gap = (np.maximum(0., (radii["fy"]**2-(lam*h)**2)/(2*radii["fy"]))
                   if radii["fy"] > 0 else np.zeros_like(h))
            for name, p, score, radius, robust_gap in (
                ("pto", nominal, None, None, None),
                ("fy_rr", fy_p, fy_test, radii["fy"], gap),
                ("l2_objective_ro", l2_p, l2_test, radii["l2"], None),
                ("box_objective_ro", box_p, box_test, radii["box"], None)):
                rows.append(dict(axis=axis, alpha=alpha, lambda_=lam,
                                 **metrics(name, p, test_y, nominal, score, radius, robust_gap)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.output, index=False)
        print(f"Saved {len(rows)} sensitivity rows to {args.output}")


if __name__ == "__main__":
    main()
