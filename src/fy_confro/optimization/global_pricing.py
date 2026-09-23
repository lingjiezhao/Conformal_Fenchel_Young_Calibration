"""Global reflected-FY pricing via the manuscript's primal/dual QCQP.

True-oracle complementarity is represented by SOS1 constraints, without
user-chosen big-M constants. Parameter bounds are the FYSet coercivity
bounds; no candidate pool or truncated return support defines the domain.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .portfolio import FYSet
from .gurobi_backend import _load_gurobi, _quiet_environment


@dataclass
class GlobalPriceResult:
    status: str
    lower_bound: float
    upper_bound: float
    solver_incumbent: float | None
    solver_upper_bound: float | None
    scenario: list[float]
    raw_score_excess: float
    score_excess: float
    objective_replay_error: float
    true_oracle_error: float
    runtime_seconds: float
    solver_seconds: float
    nodes: float
    variables: int

    def manifest(self):
        return asdict(self)


def _replay_oracle_decision(oracle, parameter):
    """Independently project for diagonal curvature, including boundary cases.

    A convex QP objective tolerance does not ensure the same tolerance in
    its decision coordinates. Scalar budget bisection avoids using that
    numerical QP decision as ground truth when an exact projection exists.
    """
    diagonal = np.diag(oracle.H)
    if np.array_equal(oracle.H, np.diag(diagonal)) and np.all(diagonal > 0):
        parameter = np.asarray(parameter)
        lo = float(np.min(parameter-diagonal*oracle.cap))
        hi = float(np.max(parameter))
        for _ in range(80):
            middle = (lo+hi)/2
            if np.clip((parameter-middle)/diagonal, 0, oracle.cap).sum() > 1:
                lo = middle
            else:
                hi = middle
        return np.clip((parameter-(lo+hi)/2)/diagonal, 0, oracle.cap)
    return oracle.evaluate(parameter, force_gurobi=True).decision


def global_price(U: FYSet, decision, *, seconds=60.0, tolerance=1e-7,
                 start=None, log_path: Path | None = None) -> GlobalPriceResult:
    """Bound sup Reg(x;theta) on the complete FY set by spatial B&B.

    Restricting the reflected dual vector v to X is valid: every feasible
    theta has an optimal dual representation with v equal to its reflected
    oracle decision. The finite multiplier bounds likewise retain such a
    representation; they follow from bounded theta, Hy and the budget dual.
    """
    begun = perf_counter()
    x = np.asarray(decision, dtype=float)
    n, H, cap = U.oracle.dimension, U.oracle.H, U.oracle.cap
    if x.shape != (n,) or min(x) < -1e-8 or max(x) > cap+1e-8 or abs(sum(x)-1) > 1e-8:
        raise ValueError("pricing requires a feasible decision")
    if seconds <= 0 or tolerance <= 0:
        raise ValueError("positive time budget and tolerance required")
    gp = _load_gurobi()
    env = _quiet_environment(gp)
    model = gp.Model("full_fy_global_pricing", env=env)
    try:
        # Normalize the small calibration/regret units. Certification and
        # replay below remain in the original units.
        scale = 1.0/max(U.eta, 1e-3)
        parameters = dict(OutputFlag=0, Threads=1, Seed=0, NonConvex=2,
                          MIPGap=0.0, MIPGapAbs=scale*tolerance, FeasibilityTol=1e-9,
                          IntFeasTol=1e-9, OptimalityTol=1e-9, NumericFocus=3,
                          BarQCPConvTol=1e-9, BarConvTol=1e-9,
                          TimeLimit=float(seconds))
        for key, value in parameters.items():
            model.setParam(key, value)
        if log_path is not None:
            model.setParam("LogToConsole", 0)
            model.setParam("OutputFlag", 1)
            model.setParam("LogFile", str(log_path))
        bound = U.parameter_bound
        # Hy is a convex combination of columns of H.
        hy_bound = float(np.max(np.abs(H)))
        reflected_bound = (U.lam*np.max(np.abs(U.center))+bound)/(U.lam-1)
        dual_bound, reflected_dual_bound = bound+hy_bound, reflected_bound+hy_bound
        theta = model.addMVar(n, lb=U.parameter_lower, ub=U.parameter_upper, name="theta")
        y = model.addMVar(n, lb=0, ub=cap, name="true_decision")
        slack = model.addMVar(n, lb=0, ub=cap, name="upper_slack")
        a = model.addMVar(n, lb=0, ub=2*dual_bound, name="true_lower_dual")
        b = model.addMVar(n, lb=0, ub=2*dual_bound, name="true_upper_dual")
        gamma = model.addVar(lb=-dual_bound, ub=dual_bound, name="true_budget_dual")
        v = model.addMVar(n, lb=0, ub=cap, name="reflected_dual_vector")
        ar = model.addMVar(n, lb=0, ub=2*reflected_dual_bound, name="reflected_lower_dual")
        br = model.addMVar(n, lb=0, ub=2*reflected_dual_bound, name="reflected_upper_dual")
        gr = model.addVar(lb=-reflected_dual_bound, ub=reflected_dual_bound, name="reflected_budget_dual")
        model.addConstr(theta.sum() == 0, name="parameter_gauge")
        model.addConstr(y.sum() == 1, name="true_budget")
        model.addConstr(v.sum() == 1, name="reflected_dual_tightening")
        model.addConstr(slack == cap-y)
        model.addConstr(theta == H@y-a+b+gamma, name="true_stationarity")
        for j in range(n):
            model.addSOS(gp.GRB.SOS_TYPE1, [a[j].item(), y[j].item()])
            model.addSOS(gp.GRB.SOS_TYPE1, [b[j].item(), slack[j].item()])
        reflected = (U.lam*U.center-theta)/(U.lam-1)
        model.addConstr(H@v == reflected+ar-br-gr, name="reflected_dual_stationarity")
        dual_reflected = 0.5*v@H@v+cap*br.sum()+gr
        score = ((U.lam-1)*dual_reflected+(U.lam+1)*0.5*y@H@y
                 -U.lam*U.center@y+cap*b.sum()+gamma)
        model.addConstr(scale*score <= scale*U.eta, name="complete_reflected_score")
        # The three-gap identity gives this redundant convex restriction.
        model.addConstr(scale*(U.nominal.value+0.5*y@H@y-U.center@y) <= scale*U.eta/U.lam,
                        name="reverse_gap_tightening")
        objective = 0.5*y@H@y+cap*b.sum()+gamma+0.5*float(x@H@x)-x@theta
        model.setObjective(scale*objective, gp.GRB.MAXIMIZE)
        initial = np.asarray(U.center if start is None else start, dtype=float)
        initial = initial-initial.mean()
        if U.score(initial) > U.eta+1e-8:
            raise ValueError("warm-start scenario is outside the FY set")
        true_point = U.oracle.evaluate(initial, force_gurobi=True)
        r0 = (U.lam*U.center-initial)/(U.lam-1)
        ref_point = U.oracle.evaluate(r0, force_gurobi=True)
        y0, v0 = np.asarray(true_point.decision), np.asarray(ref_point.decision)
        theta.Start, y.Start, slack.Start, gamma.Start = initial, y0, cap-y0, true_point.gamma
        a.Start = np.maximum(H@y0+true_point.gamma-initial, 0)
        b.Start = np.maximum(initial-H@y0-true_point.gamma, 0)
        v.Start, gr.Start = v0, ref_point.gamma
        ar.Start = np.maximum(H@v0+ref_point.gamma-r0, 0)
        br.Start = np.maximum(r0-H@v0-ref_point.gamma, 0)
        model.optimize()
        statuses = {getattr(gp.GRB, s): s for s in (
            "OPTIMAL", "TIME_LIMIT", "INFEASIBLE", "INF_OR_UNBD", "UNBOUNDED", "NUMERIC", "SUBOPTIMAL", "INTERRUPTED")}
        status = statuses.get(model.Status, str(model.Status))
        if model.Status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD, gp.GRB.UNBOUNDED, gp.GRB.NUMERIC):
            raise RuntimeError(f"global pricing returned {status}")
        analytic_upper = U.eta+U.lam*(U.nominal.value+0.5*float(x@H@x)-U.center@x)
        solver_upper = float(model.ObjBound)/scale
        upper = min(analytic_upper, solver_upper)
        incumbent = raw_excess = replay_error = oracle_error = None
        point = initial.copy()
        if model.SolCount:
            point = np.asarray(theta.X)
            incumbent = float(model.ObjVal)/scale
            raw_excess = float(U.score(point)-U.eta)
            replay_error = abs(float(U.regret(point, x))-incumbent)
            replay_decision = _replay_oracle_decision(U.oracle, point)
            oracle_error = float(np.max(np.abs(replay_decision-y.X)))
            if max(raw_excess, replay_error, oracle_error) > 1e-7:
                if log_path is not None:
                    log_path.with_suffix(".replay_failure.json").write_text(json.dumps(dict(
                        scenario=point.tolist(), model_decision=y.X.tolist(),
                        replay_decision=np.asarray(replay_decision).tolist(),
                        raw_score_excess=raw_excess, objective_replay_error=replay_error,
                        true_oracle_error=oracle_error), indent=2)+"\n", encoding="utf-8")
                raise RuntimeError(f"global incumbent failed replay: {raw_excess}, {replay_error}, {oracle_error}")
            # Keep master cuts feasible even when a QCP boundary has tiny
            # floating-point excess. This does not alter the global bound.
            if raw_excess > 0:
                lo, hi = 0.0, 1.0
                delta = point-U.center
                for _ in range(45):
                    middle = (lo+hi)/2
                    if U.score(U.center+middle*delta) <= U.eta:
                        lo = middle
                    else:
                        hi = middle
                point = U.center+lo*delta
        lower = float(U.regret(point, x))
        if lower > upper+1e-7:
            raise RuntimeError("pricing incumbent exceeds its global upper bound")
        return GlobalPriceResult(status, lower, float(upper), incumbent,
                                 solver_upper if np.isfinite(solver_upper) else None,
                                 point.tolist(), float(raw_excess or 0),
                                 float(U.score(point)-U.eta), float(replay_error or 0),
                                 float(oracle_error or 0), perf_counter()-begun,
                                 float(model.Runtime), float(model.NodeCount), model.NumVars)
    finally:
        model.dispose()
        env.dispose()
