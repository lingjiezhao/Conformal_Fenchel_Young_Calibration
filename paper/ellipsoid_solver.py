"""Globally certify the frozen E1 residual policies without test outcomes."""
from __future__ import annotations

import itertools
from time import perf_counter

import gurobipy as gp
from gurobipy import GRB
import numpy as np

CAP = .2
TOL = 1e-6
STATE = {}
ENV = None


def project(theta, cap=CAP):
    a = np.atleast_2d(np.asarray(theta, dtype=float))
    lo, hi = np.min(a-cap, axis=1), np.max(a, axis=1)
    for _ in range(60):
        mid = (lo+hi)/2
        mass = np.clip(a-mid[:, None], 0., cap).sum(axis=1)
        lo, hi = np.where(mass > 1, mid, lo), np.where(mass > 1, hi, mid)
    x = np.clip(a-((lo+hi)/2)[:, None], 0., cap)
    return x[0] if np.ndim(theta) == 1 else x


def utility(theta, x):
    return np.sum(np.asarray(theta)*x, axis=-1)-.5*np.sum(np.asarray(x)**2, axis=-1)


def inactive_bounds(center, covariance, radius, cap=CAP, subset_size=7):
    """Certified lower fill at theta_j; >=1 implies hindsight weight j is zero."""
    n = len(center)
    k = min(subset_size, n-1)
    subsets = np.array(list(itertools.product((0., 1.), repeat=k)))
    count = subsets.sum(axis=1)
    bounds = np.empty(n)
    order = np.argsort(-center, kind="stable")
    for j in range(n):
        other = order[order != j][:k]
        vectors = np.zeros((len(subsets), n))
        vectors[:, other] = subsets
        vectors[:, j] = -count
        variance = np.einsum("ij,jk,ik->i", vectors, covariance, vectors)
        bounds[j] = np.min(cap*(k-count)+vectors@center-radius*np.sqrt(np.maximum(variance, 0.)))
    return bounds


def contrast_lift(covariance, radius):
    n = len(covariance)
    chol = radius*np.linalg.cholesky(covariance)
    _, _, vt = np.linalg.svd((np.eye(n)-np.ones((n, n))/n)@chol)
    return chol@vt[:n-1].T


def new_model(name, env):
    model = gp.Model(name, env=env)
    for key, value in dict(OutputFlag=0, Threads=1, Seed=20261109,
                           FeasibilityTol=1e-9, OptimalityTol=1e-9,
                           BarConvTol=1e-11, BarQCPConvTol=1e-10).items():
        model.setParam(key, value)
    return model


def local_points(center, lift, decision, cap=CAP):
    dim = lift.shape[1]
    rng = np.random.default_rng(20261109)
    directions = np.r_[np.eye(dim), -np.eye(dim), rng.normal(size=(24, dim))]
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    for _ in range(80):
        theta = center+directions@lift.T
        gradient = (project(theta, cap)-decision)@lift
        norm = np.linalg.norm(gradient, axis=1)
        updated = gradient/np.maximum(norm[:, None], 1e-30)
        updated[norm < 1e-14] = directions[norm < 1e-14]
        change = np.max(np.linalg.norm(updated-directions, axis=1))
        directions = updated
        if change < 1e-10:
            break
    theta = center+directions@lift.T
    values = utility(theta, project(theta, cap))-utility(theta, decision)
    return theta, directions, values


def pricing(center, covariance, radius, decision, env, *, cap=CAP,
            seconds=60., target=None):
    """Equivalent norm QCQP: one nonconvex quadratic constraint, no bilinear z."""
    started = perf_counter()
    lift = contrast_lift(covariance, radius)
    points, _, values = local_points(center, lift, decision, cap)
    best = int(np.argmax(values))
    scale = max(float(radius**2*np.linalg.eigvalsh(covariance)[-1]), 1e-6)
    sigma = radius**2*covariance/scale
    with new_model("e1_support_norm_pricing", env) as model:
        y = model.addMVar(len(center), lb=0., ub=cap, name="hindsight")
        # ||y-x||^2 <= ||y||^2+||x||^2 <= 2 cap for two nonnegative budgets.
        t = model.addVar(lb=0., ub=float(np.sqrt(2*cap)), name="norm")
        difference = y-decision
        model.addConstr(y.sum() == 1.)
        model.addConstr(t*t <= difference@sigma@difference)
        objective = (center@difference-.5*(y@y)+.5*float(decision@decision)
                     +np.sqrt(scale)*t)
        model.setObjective(objective/scale, GRB.MAXIMIZE)
        model.setParam("NonConvex", 2)
        model.setParam("TimeLimit", seconds)
        model.setParam("MIPGap", 1e-8)
        model.setParam("MIPGapAbs", 1e-7/scale)
        model.setParam("MIPFocus", 3)
        if target is not None:
            model.setParam("BestBdStop", target/scale)
        warm_y = project(points[best], cap)
        y.Start = warm_y
        t.Start = float(np.sqrt((warm_y-decision)@sigma@(warm_y-decision)))
        model.optimize()
        witness, feasible = points[best], float(values[best])
        if model.SolCount:
            d = y.X-decision
            norm = float(np.sqrt(max(0., d@covariance@d)))
            candidate = center if norm < 1e-15 else center+radius*(covariance@d)/norm
            value = float(utility(candidate, project(candidate, cap))-utility(candidate, decision))
            if value > feasible:
                witness, feasible = candidate, value
        bound = float(model.ObjBound)*scale
        if not np.isfinite(bound) or bound < feasible-1e-7:
            raise ArithmeticError(f"Invalid global bound {bound} versus feasible {feasible}")
        return dict(witness=witness.tolist(), lower=feasible, upper=max(bound, feasible),
                    status=int(model.Status), nodes=float(model.NodeCount),
                    seconds=perf_counter()-started, variables=model.NumVars,
                    formulation="support_norm_qcqp", warm_points=points.tolist())


def solve_master(center, points, env, cap=CAP):
    theta = np.asarray(points)
    values = utility(theta, project(theta, cap))
    with new_model("e1_scenario_master", env) as model:
        model.setParam("Method", 1)
        x = model.addMVar(len(center), lb=0., ub=cap)
        b = model.addVar(lb=-GRB.INFINITY)
        model.addConstr(x.sum() == 1.)
        model.addConstr(b+theta@x >= values)
        model.setObjective(.5*(x@x)+b, GRB.MINIMIZE)
        model.optimize()
        if model.Status != GRB.OPTIMAL:
            raise RuntimeError(f"Master status {model.Status}")
        return x.X.copy(), float(model.ObjBound)


def solve(task):
    method, index, seconds = task
    start = perf_counter()
    result = dict(method=method, index=index, uses_realized_outcomes=False)
    try:
        s = STATE[method]
        center = s["centers"][index]
        covariance, radius = s["covariance"], float(s["radius"])
        if covariance.ndim == 3:
            covariance = covariance[index]
        bounds = inactive_bounds(center, covariance, radius)
        keep = bounds < 1+1e-9
        if keep.sum()*CAP < 1-1e-10:
            raise ArithmeticError("Invalid inactive-coordinate reduction")
        original = s["decisions"][index]
        if np.max(np.abs(original[~keep]), initial=0.) > 1e-9:
            raise ArithmeticError("Old decision does not belong to certified face")
        h, cov, x = center[keep], covariance[np.ix_(keep, keep)], original[keep].copy()
        lower = float(s["lower_bounds"][index])
        initial_lower = lower
        trajectory, points = [], [h.tolist()]
        for iteration in range(20):
            price = pricing(h, cov, radius, x, ENV, seconds=seconds,
                            target=lower+TOL-1e-8)
            warm = price.pop("warm_points")
            trajectory.append(dict(iteration=iteration, master_lower=lower,
                                   decision=x.tolist(), **price))
            upper = price["upper"]
            if upper-lower <= TOL:
                break
            points.extend(warm if iteration == 0 else [price["witness"]])
            points.append(price["witness"])
            # If only the bound is loose, spend the next pricing call on the same
            # policy with a larger budget; changing policy would not fix a bound.
            if price["lower"]-lower <= TOL and price["status"] == GRB.TIME_LIMIT:
                break
            x, new_lower = solve_master(h, points, ENV)
            lower = max(lower, new_lower)
        else:
            raise RuntimeError("Master-pricing iteration budget exhausted")
        full = np.zeros(len(center)); full[keep] = x
        delta = np.asarray(price["witness"])-h
        full_witness = center+covariance[:, keep]@np.linalg.solve(cov, delta)
        residual = full_witness-center
        membership = float(residual@np.linalg.solve(covariance, residual)/radius**2)
        replay = float(utility(full_witness, project(full_witness))-utility(full_witness, full))
        error = max(0., -float(full.min()), float(full.max()-CAP), abs(float(full.sum()-1)))
        replay_error = abs(replay-price["lower"])
        if membership > 1+1e-7 or replay_error > 1e-7 or error > 1e-8:
            raise ArithmeticError(f"Full-domain replay failed: {membership}, {replay_error}, {error}")
        result.update(status="ok", certified=bool(upper-lower <= TOL),
                      decision=full.tolist(), old_decision=original.tolist(),
                      decision_change_linf=float(np.max(np.abs(full-original))),
                      lower_bound=lower, upper_bound=upper, global_gap=max(0., upper-lower),
                      old_master_lower=initial_lower, kept=int(keep.sum()),
                      omitted_indices=np.flatnonzero(~keep).tolist(),
                      inactive_fill_bounds=bounds.tolist(), witness=full_witness.tolist(),
                      witness_membership=membership, witness_regret=replay,
                      witness_replay_error=replay_error, feasibility_error=error,
                      trajectory=trajectory)
    except Exception as error:
        result.update(status="failed", error=repr(error))
    result["seconds"] = perf_counter()-start
    return result
