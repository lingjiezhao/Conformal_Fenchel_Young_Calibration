"""Full-domain FY on all 11 vertices of {0<=z<=1, sum(z)>=2}.

z denotes unupgraded fraction; theta is negative smoothed loss. No parameter
bounds, reflection clipping, or sampled adversaries enter the optimization.
"""
from itertools import product
from time import perf_counter
import gurobipy as gp
from gurobipy import GRB
import numpy as np

VERTICES = np.array([v for v in product((0., 1.), repeat=4) if sum(v) >= 2])
TOL = 1e-7


def model(name):
    m = gp.Model(name)
    for key, value in dict(OutputFlag=0, Threads=1, Seed=20260903,
                           FeasibilityTol=1e-9, OptimalityTol=1e-9,
                           BarConvTol=1e-10, BarQCPConvTol=1e-10,
                           MIPGap=1e-8, MIPGapAbs=1e-9).items():
        m.setParam(key, value)
    return m


def feasible_error(z):
    return float(max(0., -min(z), max(z)-1., 2.-sum(z)))


def nominal(theta, anchor=None):
    values = VERTICES @ theta
    eligible = np.flatnonzero(values >= values.max()-1e-12)
    if anchor is not None:
        av = VERTICES[eligible] @ anchor
        eligible = eligible[av >= av.max()-1e-12]
    return VERTICES[eligible[0]].copy(), float(values.max())


def score(theta, center, lam=2.):
    v, _ = nominal(theta, center)
    r = (lam*center-theta)/(lam-1.)
    return float(max(0., (lam-1.)*(max(VERTICES @ r)-r @ v)))


def pieces(center, eta, lam=2.):
    result = []
    best = max(VERTICES @ center)
    for i, v in enumerate(VERTICES):
        if lam*(best-center @ v) > eta+1e-10:
            continue
        d = VERTICES-v
        d = d[np.linalg.norm(d, axis=1) > 0]
        result.append((i, v, np.vstack([d, -d]),
                       np.r_[np.zeros(len(d)), eta-lam*(d @ center)]))
    return result


def price_all(z, center, eta, lam=2.):
    """Solve every cell's primal LP: an independent full-domain upper bound."""
    values, adversaries, residual = [], [], 0.
    for i, v, B, b in pieces(center, eta, lam):
        with model("solar_FY_cell_primal") as m:
            m.Params.DualReductions = 0
            theta = m.addMVar(4, lb=-GRB.INFINITY)
            m.addConstr(B @ theta <= b)
            m.setObjective((v-z) @ theta, GRB.MAXIMIZE)
            m.optimize()
            if m.Status == GRB.INFEASIBLE:
                continue
            if m.Status == GRB.UNBOUNDED:
                return dict(value=float("inf"), cells=len(pieces(center, eta, lam)),
                            residual=0., adversaries=[])
            if m.Status != GRB.OPTIMAL:
                raise RuntimeError(f"cell {i} status {m.Status}")
            point = theta.X.copy()
            replay = max(VERTICES @ point)-point @ z
            residual = max(residual, float(np.max(B @ point-b)),
                           abs(replay-m.ObjVal), max(0., score(point, center, lam)-eta))
            values.append(float(m.ObjVal))
            adversaries.append(dict(cell=i, theta=point.tolist(), value=float(m.ObjVal)))
    if not values or residual > TOL:
        raise RuntimeError(f"pricing validation failed: {residual}")
    return dict(value=max(values), cells=len(values), residual=residual, adversaries=adversaries)


def fy_decision(center, eta, *, lam=2.):
    started = perf_counter()
    cell_list = pieces(center, eta, lam)
    with model("solar_FY_all_cells_dual") as m:
        z = m.addMVar(4, lb=0., ub=1.)
        m.addConstr(z.sum() >= 2.)
        t = m.addVar(lb=0.)
        for i, v, B, b in cell_list:
            dual = m.addMVar(len(b), lb=0., name=f"dual_{i}")
            m.addConstr(B.T @ dual == v-z)
            m.addConstr(b @ dual <= t)
        m.setObjective(t, GRB.MINIMIZE)
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            raise RuntimeError(f"FY master status {m.Status}")
        decision, objective = z.X.copy(), float(m.ObjVal)
        bound = objective
        residual = max(float(m.ConstrVio), float(m.BoundVio), feasible_error(decision))
    audit = price_all(decision, center, eta, lam)
    gap = audit["value"]-bound
    if residual > TOL or abs(gap) > TOL:
        raise RuntimeError(f"FY global certificate residual={residual} gap={gap}")
    return decision, dict(status="optimal", solution_quality="global_certified",
                         objective=objective, global_lower_bound=bound,
                         global_upper_bound=audit["value"], global_gap=max(0., gap),
                         max_residual=max(residual, audit["residual"]),
                         active_cells=len(cell_list), pricing=audit,
                         seconds=perf_counter()-started)


def objective_ro(center, radius=0., *, covariance=None, widths=None):
    """min_z -center*z + support(z), preserving the original full penalty."""
    started = perf_counter()
    covariance = np.eye(4) if covariance is None else np.asarray(covariance)

    def evaluate(z):
        penalty = widths @ z if widths is not None else radius*np.sqrt(max(0., z @ covariance @ z))
        return float(-center @ z+penalty)

    with model("solar_objective_RO") as m:
        z = m.addMVar(4, lb=0., ub=1.)
        m.addConstr(z.sum() >= 2.)
        if widths is not None:
            objective = (-center+widths) @ z
        elif radius == 0.:
            objective = -center @ z
        else:
            factor = np.linalg.cholesky(covariance).T
            u = m.addMVar(4, lb=-GRB.INFINITY)
            s = m.addVar(lb=0.)
            m.addConstr(u == factor @ z)
            m.addConstr(u @ u <= s*s)
            objective = -center @ z+radius*s
        m.setObjective(objective, GRB.MINIMIZE)
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            raise RuntimeError(f"baseline status {m.Status}")
        decision = z.X.copy()
        replay_error = abs(evaluate(decision)-m.ObjVal)
        residual = max(feasible_error(decision), float(m.ConstrVio), float(m.BoundVio))
        if replay_error > TOL or residual > TOL:
            raise RuntimeError(f"baseline validation: {replay_error}, {residual}")
        record = dict(status="optimal", solution_quality="global_certified",
                      objective=float(m.ObjVal), replay_error=replay_error,
                      max_residual=residual, seconds=perf_counter()-started)
    return decision, record
