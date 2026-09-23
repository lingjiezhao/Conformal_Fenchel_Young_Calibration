"""Paths and paired bootstrap for trained-predictor controlled QP."""
from __future__ import annotations

import os
from pathlib import Path

import run as core  # also configures single-thread numerical libraries before their import
import numpy as np
import pandas as pd


def relative(source, target):
    return Path(os.path.relpath(source, target)).as_posix()


def bootstrap(config, output):
    metrics = pd.read_csv(output/"per_instance_metrics.csv")
    n = config["splits"]["test"]["size"]
    indices = core.rng(config, 60, 1).integers(0, n, size=(1000, n), dtype=np.int32)
    rows = []
    for case_id in config["stage_b"]:
        means, tails, point_means, point_tails = {}, {}, {}, {}
        for method in config["methods"]:
            group = metrics[(metrics.case_id == case_id) & (metrics.method == method)].sort_values("index")
            if len(group) != n or not (group.status == "ok").all():
                raise ValueError("Paired bootstrap requires the complete frozen population")
            regret = group.regret.to_numpy()
            sampled = regret[indices]
            means[method] = sampled.mean(axis=1)
            ordered = np.sort(sampled, axis=1)[:, ::-1]
            mass = .05*n
            whole = int(np.floor(mass))
            tails[method] = (ordered[:, :whole].sum(axis=1)+(mass-whole)*ordered[:, whole])/mass
            point_means[method], point_tails[method] = regret.mean(), core.tail_mean(regret)
        for reference in ("pto", "l2_ro", "box_ro"):
            dm, dt = means["fy_rr"]-means[reference], tails["fy_rr"]-tails[reference]
            rows.append({"case_id": case_id, **({"kappa": config["regimes"][case_id]["kappa"]} if "kappa" in config["regimes"][case_id] else {}), "reference": reference,
                "mean_delta": point_means["fy_rr"]-point_means[reference], "mean_low": np.quantile(dm, .025), "mean_high": np.quantile(dm, .975),
                "cvar95_delta": point_tails["fy_rr"]-point_tails[reference], "cvar95_low": np.quantile(dt, .025), "cvar95_high": np.quantile(dt, .975),
                "mean_reduction_percent": 100*(1-point_means["fy_rr"]/point_means[reference]),
                "cvar95_reduction_percent": 100*(1-point_tails["fy_rr"]/point_tails[reference]),
                "paired_n": n, "bootstrap_replicates": len(indices)})
    pd.DataFrame(rows).to_csv(output/"paired_comparisons.csv", index=False)
