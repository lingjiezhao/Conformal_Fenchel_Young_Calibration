"""Independent small-geometry checks before the real test period is solved."""
import numpy as np
import pytest
from gurobipy import GRB
from optimization import VERTICES, model, nominal, score, pieces, price_all, fy_decision, objective_ro


def test_vertices_and_nominal_against_lp():
    assert len(VERTICES) == 11
    for theta in np.random.default_rng(5).normal(size=(20, 4)):
        with model("independent_nominal") as m:
            z = m.addMVar(4, lb=0, ub=1)
            m.addConstr(z.sum() >= 2)
            m.setObjective(theta @ z, GRB.MAXIMIZE)
            m.optimize()
            assert abs(m.ObjVal-nominal(theta)[1]) < 1e-7


def test_score_three_gaps_and_union():
    rng = np.random.default_rng(17)
    for center, theta in zip(rng.normal(size=(30, 4)), rng.normal(size=(30, 4))):
        v, a = nominal(theta, center)
        pto, ah = nominal(center)
        r = 2*center-theta
        value = score(theta, center)
        identity = a-theta @ pto+2*(ah-center @ v)+max(VERTICES @ r)-r @ pto
        assert abs(value-identity) < 1e-9
        for eta in (value-.01, value+.01):
            member = any(np.max(B @ theta-b) <= 1e-9 for _, _, B, b in pieces(center, eta))
            assert member == (value <= eta)


@pytest.mark.parametrize("center,eta", [([-1.,-.8,-.3,-.1], 0.), ([-.4]*4, .5),
                                       ([-.5,-.4,-.3,-.2], .7), ([.2,-.4,.5,-.1], 1.2)])
def test_dual_master_with_independent_exchange(center, eta):
    center = np.array(center)
    exact, report = fy_decision(center, eta)
    with model("independent_scenario_master") as m:
        z = m.addMVar(4, lb=0, ub=1)
        t = m.addVar(lb=0)
        m.addConstr(z.sum() >= 2)
        m.addConstr(t >= max(VERTICES @ center)-center @ z)
        m.setObjective(t, GRB.MINIMIZE)
        for _ in range(100):
            m.optimize()
            priced = price_all(z.X, center, eta)
            if not np.isfinite(priced["value"]):
                # A finite scenario master can propose a decision with an
                # unbounded full-domain price; use vertex pricing below as a bound.
                break
            if priced["value"]-m.ObjVal < 1e-7:
                assert abs(m.ObjVal-report["global_upper_bound"]) < 1e-7
                return
            for a in priced["adversaries"]:
                theta = np.array(a["theta"])
                m.addConstr(t >= max(VERTICES @ theta)-theta @ z)
    # Vertex pricing gives an independent feasible upper bound.
    values = [price_all(v, center, eta)["value"] for v in VERTICES]
    assert report["global_upper_bound"] <= min(values)+1e-7


def test_isotropic_ro_has_analytic_diversified_solution():
    z, report = objective_ro(-np.ones(4), radius=1.)
    assert np.max(np.abs(z-.5)) < 1e-6
    assert abs(report["objective"]-3.) < 1e-7
