"""Realized regret, exact empirical tail mass and paired uncertainty."""

from statistics import NormalDist

import numpy as np


def tail_mean(values, level=.95, *, upper=True):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("tail values must be a nonempty finite vector")
    if not 0 < level < 1:
        raise ValueError("tail level must be strictly between zero and one")
    ordered = np.sort(values)
    if upper:
        ordered = ordered[::-1]
    mass = len(values)*(1-level)
    whole = int(np.floor(mass))
    fraction = mass-whole
    return float((ordered[:whole].sum()+fraction*ordered[whole])/mass)


def decision_metrics(theta, decision, H, oracle_value, nominal):
    theta, w, H = map(np.asarray, (theta, decision, H))
    gross_return, penalty = float(theta@w), .5*float(w@H@w)
    utility = gross_return-penalty
    regret = float(oracle_value-utility)
    if regret < -1e-8:
        raise ValueError("decision utility exceeds the hindsight optimum")
    movement = {} if nominal is None else {"l1": float(np.linalg.norm(w-nominal, 1)),
                                           "l2": float(np.linalg.norm(w-nominal)),
                                           "linf": float(np.linalg.norm(w-nominal, np.inf))}
    return {"utility": utility, "regret": regret, "gross_return": gross_return,
            "risk_penalty": penalty, "oracle_utility": float(oracle_value),
            **{f"movement_{norm}": movement.get(norm) for norm in ("l1", "l2", "linf")}}


def summarize_decisions(rows, expected, nominal_rows, *, bootstrap_indices, confidence=.95):
    valid = [row for row in rows if row["status"] == "ok"]
    failures = expected-len(valid)
    result = {"expected": expected, "successful": len(valid), "failures_or_missing": failures,
              "failure_rate": failures/expected, "metrics_scope": "successful rows",
              "paired_count": 0}
    if not valid:
        return result
    regret = np.array([r["metrics"]["regret"] for r in valid])
    utility = np.array([r["metrics"]["utility"] for r in valid])
    seconds = np.array([r["decision_seconds"] for r in valid])
    movement = [r["metrics"]["movement_l2"] for r in valid if r["metrics"]["movement_l2"] is not None]
    result.update(mean_regret=float(regret.mean()), q95_regret=float(np.quantile(regret, .95)),
                  cvar95_regret=tail_mean(regret), q90_regret=float(np.quantile(regret, .9)),
                  cvar90_regret=tail_mean(regret, .9), mean_utility=float(utility.mean()),
                  lower_tail95_utility=tail_mean(utility, upper=False),
                  mean_seconds=float(seconds.mean()), p50_seconds=float(np.median(seconds)),
                  p90_seconds=float(np.quantile(seconds, .9)),
                  mean_movement_l2=float(np.mean(movement)) if movement else None,
                  heuristic_count=sum(r["solution_quality"] == "heuristic_uncertified" for r in valid))
    covered = [r["parameter_covered"] for r in valid if r.get("parameter_covered") is not None]
    if covered:
        result["parameter_coverage"] = float(np.mean(covered))
        result["coverage_interval"] = wilson_interval(sum(covered), len(covered), confidence)
    else:
        result["parameter_coverage"] = result["coverage_interval"] = None
    nominal = {r["context_index"]: r for r in nominal_rows if r["status"] == "ok"}
    paired = sorted([r for r in valid if r["context_index"] in nominal], key=lambda r: r["context_index"])
    result["paired_count"] = len(paired)
    # A failed/missing row remains in the denominator. Avoid silently changing
    # the resampling population or presenting a partial-pair CI as full-sample.
    if failures or len(paired) != expected:
        result["paired_interval_status"] = "unavailable_incomplete_pairs"
        return result
    a = np.array([r["metrics"]["regret"] for r in paired])
    b = np.array([nominal[r["context_index"]]["metrics"]["regret"] for r in paired])
    indices = np.asarray(bootstrap_indices)
    differences = (a[indices]-b[indices]).mean(axis=1)
    tails = np.array([tail_mean(x)-tail_mean(y) for x, y in zip(a[indices], b[indices], strict=True)])
    probability = (1-confidence)/2
    result.update(mean_delta_regret_vs_pto=float((a-b).mean()),
                  cvar95_delta_regret_vs_pto=tail_mean(a)-tail_mean(b),
                  mean_delta_interval=np.quantile(differences, [probability, 1-probability]).tolist(),
                  cvar95_delta_interval=np.quantile(tails, [probability, 1-probability]).tolist(),
                  relative_mean_regret_reduction=None if abs(b.mean()) <= 1e-12 else float(1-a.mean()/b.mean()),
                  paired_interval_status="conditional_on_frozen_training_and_calibration")
    return result


def wilson_interval(successes, count, confidence=.95):
    if count == 0:
        return None
    z = NormalDist().inv_cdf((1+confidence)/2)
    p, divisor = successes/count, 1+z*z/count
    center = (p+z*z/(2*count))/divisor
    radius = z*np.sqrt(p*(1-p)/count+z*z/(4*count*count))/divisor
    return [max(0., float(center-radius)), min(1., float(center+radius))]


def paired_comparison(rows, reference_rows, expected, *, bootstrap_indices, confidence=.95):
    """Candidate minus reference, using identical test-row resamples for both."""
    candidate = {r["context_index"]: r for r in rows if r["status"] == "ok"}
    reference = {r["context_index"]: r for r in reference_rows if r["status"] == "ok"}
    if len(candidate) != sum(r["status"] == "ok" for r in rows) or len(reference) != sum(r["status"] == "ok" for r in reference_rows):
        raise ValueError("comparison contains duplicate successful context indices")
    common = sorted(candidate.keys() & reference.keys())
    result = {"expected": expected, "paired_count": len(common),
              "candidate_successful": len(candidate), "reference_successful": len(reference),
              "difference_convention": "candidate minus reference; negative regret difference favors candidate"}
    if len(candidate) != expected or len(reference) != expected or len(common) != expected:
        result["status"] = "unavailable_incomplete_pairs"
        return result
    a, b = (np.array([group[i]["metrics"]["regret"] for i in common]) for group in (candidate, reference))
    ja, jb = (np.array([group[i]["metrics"]["utility"] for i in common]) for group in (candidate, reference))
    indices = np.asarray(bootstrap_indices)
    if indices.ndim != 2 or indices.shape[1] != expected or not np.issubdtype(indices.dtype, np.integer) or indices.min() < 0 or indices.max() >= expected:
        raise ValueError("bootstrap indices must select the full paired population")
    boot_mean, boot_tail, boot_utility, boot_downside, boot_relative = [], [], [], [], []
    # Bound intermediate memory for a 5,000 by 1,000 bootstrap while retaining
    # exact fractional tail mass in every replicate.
    for block in np.array_split(indices, max(1, int(np.ceil(len(indices)/250)))):
        boot_mean.extend((a[block]-b[block]).mean(axis=1))
        denominator = b[block].mean(axis=1)
        boot_relative.extend(np.divide(a[block].mean(axis=1), denominator,
                                        out=np.full(len(block), np.nan), where=np.abs(denominator) > 1e-12))
        boot_utility.extend((ja[block]-jb[block]).mean(axis=1))
        boot_tail.extend(tail_mean(x)-tail_mean(y) for x, y in zip(a[block], b[block], strict=True))
        boot_downside.extend(tail_mean(x, upper=False)-tail_mean(y, upper=False) for x, y in zip(ja[block], jb[block], strict=True))
    probability = (1-confidence)/2
    interval = lambda values: np.quantile(values, [probability, 1-probability]).tolist()
    result.update(status="ok", mean_delta_regret=float((a-b).mean()),
                  mean_delta_regret_interval=interval(boot_mean),
                  cvar95_delta_regret=tail_mean(a)-tail_mean(b), cvar95_delta_regret_interval=interval(boot_tail),
                  mean_delta_utility=float((ja-jb).mean()),
                  mean_delta_utility_interval=interval(boot_utility),
                  lower_tail95_delta_utility=tail_mean(ja, upper=False)-tail_mean(jb, upper=False),
                  lower_tail95_delta_utility_interval=interval(boot_downside),
                  relative_mean_regret_reduction=None if abs(b.mean()) <= 1e-12 else float(1-a.mean()/b.mean()),
                  relative_mean_regret_reduction_interval=interval(1-np.array(boot_relative)) if np.isfinite(boot_relative).all() else None,
                  interval_scope="conditional_on_frozen_training_and_calibration")
    return result
