"""Exact box minimax regret after the original monotonicity reduction."""
import itertools
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from numerics import project,utility

def model(name):
    m=gp.Model(name)
    m.Params.OutputFlag=0
    m.Params.Threads=1
    m.Params.FeasibilityTol=1e-9
    m.Params.OptimalityTol=1e-9
    return m

def reduce_geometry(center, covariance=None, radius=None, widths=None):
    half = widths if widths is not None else radius*np.sqrt(np.diag(covariance))
    low, high = center-half, center+half
    # Coordinate monotonicity of capped-simplex projection: put coordinate j
    # at its largest possible return, every competitor at its smallest.
    probes = np.tile(low, (len(center), 1))
    np.fill_diagonal(probes, high)
    maximal_weights = np.diag(project(probes))
    keep = maximal_weights > 1e-12
    assert np.sum(keep)*.2 > 1.
    # Every nominal optimizer on U has zero omitted coordinates. At a minimax
    # regret solution x=P_X(E theta) for a least-favorable mixture; E theta is
    # in the same convex U. Hence the reduced decision domain is exact.
    return keep, maximal_weights


def master(center):
    m = model('regret_scenario_master')
    m.setParam('Method', 1)
    x = m.addMVar(len(center), lb=0., ub=.2)
    b = m.addVar(lb=-GRB.INFINITY)
    m.addConstr(x.sum() == 1.)
    m.setObjective(.5*(x@x)+b, GRB.MINIMIZE)
    return m, x, b


def add_points(m, x, b, theta):
    y = project(theta)
    values = utility(theta, y)
    m.addConstr(b+theta@x >= values)


def box_solve(center, widths):
    vertices = center+np.array(list(itertools.product((-1., 1.), repeat=len(center))))*widths
    m, x, b = master(center)
    add_points(m, x, b, vertices)
    m.optimize()
    assert m.Status == GRB.OPTIMAL
    decision = x.X.copy()
    value = float(np.max(utility(vertices, project(vertices))-utility(vertices, decision)))
    lower = float(m.ObjBound)
    assert value-lower < 1e-7
    m.dispose()
    return decision, dict(lower_bound=lower, feasible_worst=value, upper_bound=value,
                         global_gap=value-lower, heuristic_gap=value-lower,
                         quality='global_complete_box_corners', iterations=1)
