"""Independent replay of paper data, calibration and all metrics.

No decision optimization or predictor selection is performed here.
"""
from itertools import product
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/main"
V = np.array([v for v in product((0., 1.), repeat=4) if sum(v) >= 2])
raw = pd.read_csv(ROOT / "data/real_records.csv", index_col=0, parse_dates=True)
states = joblib.load(OUT / "inputs.joblib")
saved = np.load(OUT / "predictions_scores_splits.npz")
table = pd.read_csv(OUT / "per_instance.csv")
summaries = pd.read_csv(OUT / "summary.csv")
fitting = json.loads((OUT / "fitting_and_calibration.json").read_text(encoding="utf-8"))
check = dict(rows=0, calibration_thresholds=0, max_prediction_error=0.,
             max_metric_error=0., max_summary_error=0., max_saved_adversary_violation=0.,
             forecast_future_dependence="historical mean and scales fitted on the eight training months",
             nominal_selector="continuous PTO uses the FY score nominal selector",
             source_months=len(raw), unique_source_test_months=int(table.date.nunique()),
             paper_no_context_only=True)


def tail(x):
    x = np.sort(np.asarray(x))[::-1]
    mass = len(x)*.05
    whole = int(np.floor(mass))
    return float((x[:whole].sum()+(mass-whole)*x[whole])/mass)


def fy_score(theta, center):
    objective = V @ theta
    eligible = np.flatnonzero(objective >= objective.max()-1e-12)
    anchor = V[eligible] @ center
    eligible = eligible[anchor >= anchor.max()-1e-12]
    v = V[eligible[0]]
    r = 2*center-theta
    return float(np.max(V @ r)-r @ v)


for state, fit in zip(states, fitting):
    key = state["key"]
    train = saved[key+"_train_indices"]
    cal = saved[key+"_calibration_indices"]
    test = saved[key+"_test_indices"]
    assert train.max() < cal.min() and cal.max() < test.min()
    assert not set(train).intersection(cal) and not set(cal).intersection(test)
    assert np.max(np.abs(raw.iloc[train].mean().to_numpy()-state["tau"])) < 1e-12
    # Rebuild labels using a threshold estimated only from training months.
    theta = -expit(.5*(raw.to_numpy()-state["tau"]))
    assert np.max(np.abs(theta[test]-state["test_theta"])) < 1e-12
    assert raw.index[test].strftime("%Y-%m-%d").tolist() == state["dates"]
    model = joblib.load(OUT / (key+"_models.joblib"))["predictor"]
    use = np.r_[cal, test]
    x = np.zeros((len(use), 1))
    pred = np.tile(model["center"], (len(use), 1))
    if model["estimator"] is not None:
        pred += model["estimator"].predict(model["scaler"].transform(x))*model["scale"]
    expected = np.vstack([saved[key+"_calibration_predictions"], state["center"]])
    check["max_prediction_error"] = max(check["max_prediction_error"], float(np.max(np.abs(pred-expected))))
    for method, record in state["calibration"].items():
        scores = saved[key+"_"+method.replace(" ", "_")+"_scores"]
        rank = int(np.ceil((len(cal)+1)*(1-record["alpha"])))
        assert rank == record["rank"] and np.sort(scores[:len(cal)])[rank-1] == record["threshold"]
        if method == "FY":
            replay = np.array([fy_score(t, h) for t, h in zip(theta[use], pred)])
            assert np.max(np.abs(replay-scores)) < 1e-10
        check["calibration_thresholds"] += 1
    neighbor_ids = saved[key+"_neighbors_source_indices"]
    assert set(neighbor_ids.ravel()).issubset(set(train))
    records = json.loads((OUT / "decisions" / (key+".json")).read_text(encoding="utf-8"))
    assert len(records) == len(test)*6
    for r in records:
        assert r["status"] == "ok"
        i = state["dates"].index(r["date"])
        z, t = np.array(r["z"]), theta[test[i]]
        row = table[(table.variant == r["variant"]) & (table.domain == r["domain"]) &
                    (table.method == r["method"]) & (table.date == r["date"])]
        assert len(row) == 1
        row = row.iloc[0]
        hard = (raw.iloc[test[i]].to_numpy() >= state["tau"]).astype(float)
        metrics = dict(regret=np.max(V @ t)-t @ z, penalty=-t @ z,
                       hindsight_penalty=-np.max(V @ t), hard_regret=hard @ z-np.min(V @ hard))
        for name, expected in metrics.items():
            check["max_metric_error"] = max(check["max_metric_error"], abs(float(row[name])-expected))
        assert -1e-7 <= z.min() and z.max() <= 1+1e-7 and z.sum() >= 2-1e-7
        if r["method"] == "PTO":
            objectives = V @ state["center"][i]
            canonical = V[np.flatnonzero(objectives >= objectives.max()-1e-12)[0]]
            assert np.max(np.abs(canonical-z)) < 1e-12
        if r["method"] == "FY":
            certificate = r["solver"]
            assert certificate["solution_quality"] == "global_certified"
            assert abs(certificate["global_upper_bound"]-certificate["global_lower_bound"]) < 1e-7
            for adversary in certificate["pricing"]["adversaries"]:
                point = np.array(adversary["theta"])
                residual = max(0., fy_score(point, state["center"][i])-state["calibration"]["FY"]["threshold"])
                residual = max(residual, abs(np.max(V @ point)-point @ z-adversary["value"]))
                check["max_saved_adversary_violation"] = max(check["max_saved_adversary_violation"], residual)
        check["rows"] += 1

assert check["rows"] == len(table) == 576
assert not table.duplicated(["variant", "domain", "method", "date"]).any()
for _, row in summaries.iterrows():
    g = table[(table.variant == row.variant) & (table.domain == row.domain) & (table.method == row.method)]
    assert len(g) == row.n == 96
    metrics = dict(mean_regret=g.regret.mean(), q95_regret=np.quantile(g.regret, .95),
                   cvar95_regret=tail(g.regret), mean_penalty=g.penalty.mean(),
                   mean_hard_regret=g.hard_regret.mean(), cvar95_hard_regret=tail(g.hard_regret))
    for name, value in metrics.items():
        check["max_summary_error"] = max(check["max_summary_error"], abs(float(row[name])-value))
for key, value in check.items():
    if key.startswith("max_"):
        assert value < 1e-7, (key, value)
check["passed"] = True
(OUT / "independent_replay.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
print(json.dumps(check, indent=2))
