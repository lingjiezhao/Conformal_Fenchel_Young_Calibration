"""Exact two-asset LPs and full-set support functions for the simplex study.

The FY set is unbounded along common returns. Only its difference coordinate
is gauged in branch pricing; residual ellipsoids retain their full geometry.
"""

from dataclasses import dataclass
from time import perf_counter

import gurobipy as gp
import numpy as np
from scipy.special import ndtr


LP_PARAMETERS = {"Threads": 1, "Seed": 0, "OutputFlag": 0, "Method": 1,
                 "FeasibilityTol": 1e-8, "OptimalityTol": 1e-8, "NumericFocus": 2}
QCP_PARAMETERS = {**LP_PARAMETERS, "Method": 2, "BarQCPConvTol": 1e-8,
                  "BarConvTol": 1e-10, "NonConvex": 0}


def compatible_vertex(theta, prediction=None):
    """True optimum, then predicted optimum on an exact tie, then asset 1."""
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (2,) or not np.isfinite(theta).all():
        raise ValueError("the simplex oracle needs two finite returns")
    if theta[0] == theta[1] and prediction is not None:
        theta = np.asarray(prediction, dtype=float)
    return np.array([1., 0.]) if theta[0] >= theta[1] else np.array([0., 1.])


def reflected_score(theta, prediction, lambda_=2.):
    if not np.isfinite(lambda_) or lambda_ <= 1:
        raise ValueError("lambda must exceed one")
    v = lambda_*np.asarray(prediction)-np.asarray(theta)
    return float(np.max(v)-v@compatible_vertex(theta, prediction))


def fy_difference_interval(h, eta, lambda_=2.):
    if eta < 0 or not np.isfinite(eta) or lambda_ <= 1:
        raise ValueError("finite nonnegative eta and lambda > 1 required")
    if eta <= lambda_*abs(h):
        return (0., lambda_*h+eta) if h >= 0 else (lambda_*h-eta, 0.)
    return lambda_*h-eta, lambda_*h+eta


def interval_certificate(p, lower, upper):
    return float(max(0., (1-p)*upper, -p*lower))


def interval_optimum(lower, upper, nominal_p=1.):
    if lower == upper == 0:
        return float(nominal_p)
    if lower >= 0:
        return 1.
    if upper <= 0:
        return 0.
    return float(upper/(upper-lower))


def fy_closed_form(h, eta, lambda_=2.):
    if eta == 0:
        return float(h >= 0), 0.
    p = float(np.clip(.5+lambda_*h/(2*eta), 0., 1.))
    value = 0. if eta <= lambda_*abs(h) else (eta**2-(lambda_*h)**2)/(2*eta)
    return p, float(value)


def ellipsoid_interval(center, covariance, radius):
    d = np.array([1., -1.])
    half_width = radius*np.sqrt(d@covariance@d)
    gap = float(d@center)
    return gap-half_width, gap+half_width


def ellipsoid_objective(p, center, covariance, radius):
    w = np.array([p, 1-p])
    return float(-np.asarray(center)@w+radius*np.sqrt(w@covariance@w))


def ellipsoid_objective_reference(center, covariance, radius):
    """Independent one-dimensional derivative root; no optimization library."""
    h = float(center[0]-center[1])
    d = np.array([1., -1.])

    def derivative(p):
        w = np.array([p, 1-p])
        return -h+radius*(d@covariance@w)/np.sqrt(w@covariance@w)

    if derivative(0.) >= 0:
        p = 0.
    elif derivative(1.) <= 0:
        p = 1.
    else:
        low, high = 0., 1.
        for _ in range(65):
            mid = (low+high)/2
            if derivative(mid) > 0:
                high = mid
            else:
                low = mid
        p = (low+high)/2
    return p, ellipsoid_objective(p, center, covariance, radius)


def gaussian_regret(p, mu, threshold):
    """Conditional expectation and exceedance probability, for evaluation only."""
    sigma = np.sqrt(2.)
    a = mu/sigma
    expected = sigma*np.exp(-a*a/2)/np.sqrt(2*np.pi)+mu*(ndtr(a)-p)
    if p == 0:
        probability = ndtr((mu-threshold)/sigma)
    elif p == 1:
        probability = ndtr((-threshold-mu)/sigma)
    else:
        probability = (ndtr((mu-threshold/(1-p))/sigma)
                       + ndtr((-threshold/p-mu)/sigma))
    return float(expected), float(probability)


@dataclass
class SimplexSolution:
    p: float
    objective: float
    status: str
    seconds: float
    solver_objective: float
    constraint_violation: float


class SimplexBackend:
    """One quiet licensed environment per process; each model is disposed."""

    def __init__(self):
        self.env = gp.Env(empty=True)
        self.env.setParam("OutputFlag", 0)
        self.env.start()

    def close(self):
        self.env.dispose()

    def model(self, name, qcp=False):
        model = gp.Model(name, env=self.env)
        for key, value in (QCP_PARAMETERS if qcp else LP_PARAMETERS).items():
            model.setParam(key, value)
        return model

    @staticmethod
    def finish(model, p, objective, started, *, retain_suboptimal=False):
        retained = retain_suboptimal and model.Status == gp.GRB.SUBOPTIMAL and model.SolCount > 0
        if model.Status != gp.GRB.OPTIMAL and not retained:
            raise RuntimeError(f"{model.ModelName}: Gurobi status {model.Status}")
        value = float(p.X)
        if not -1e-7 <= value <= 1+1e-7:
            raise RuntimeError(f"{model.ModelName}: infeasible simplex allocation p={value:.17g}")
        value = float(np.clip(value, 0., 1.))
        return SimplexSolution(value, float(objective(value)), "SUBOPTIMAL" if retained else "OPTIMAL",
                               perf_counter()-started, float(model.ObjVal),
                               float(max(model.ConstrVio, model.BoundVio)))

    def nominal(self, theta, prediction=None):
        started = perf_counter()
        theta = np.asarray(theta, dtype=float)
        # Subtract the constant second return and positively normalize the LP.
        # On a true tie its entire domain is optimal, so apply the next priority.
        selected = compatible_vertex(theta, prediction)
        h = theta[0]-theta[1]
        coefficient = float(np.sign(h)) if h != 0 else (1. if selected[0] else -1.)
        with self.model("simplex_nominal") as model:
            p = model.addVar(lb=0., ub=1., name="asset_1")
            model.setObjective(coefficient*p, gp.GRB.MAXIMIZE)
            model.optimize()
            return self.finish(model, p, lambda a: theta@[a, 1-a], started)

    def score_audit(self, theta, prediction, lambda_=2.):
        theta, prediction = map(np.asarray, (theta, prediction))
        reflected = (lambda_*prediction-theta)/(lambda_-1)
        true_sol = self.nominal(theta, prediction)
        pred_sol = self.nominal(prediction)
        reflected_sol = self.nominal(reflected)
        true_w = np.array([true_sol.p, 1-true_sol.p])
        pred_w = np.array([pred_sol.p, 1-pred_sol.p])
        direct = (lambda_-1)*(reflected_sol.objective-reflected@true_w)
        regret = true_sol.objective-theta@pred_w
        reverse = pred_sol.objective-prediction@true_w
        reflected_gap = reflected_sol.objective-reflected@pred_w
        rhs = regret+lambda_*reverse+(lambda_-1)*reflected_gap
        return {"score": float(max(0., direct)), "regret_gap": float(regret),
                "reverse_gap": float(reverse), "reflected_gap": float(reflected_gap),
                "identity_residual": float(direct-rhs),
                "formula_residual": float(direct-reflected_score(theta, prediction, lambda_)),
                "oracle_status": "OPTIMAL"}

    def fy(self, prediction, eta, lambda_=2.):
        started = perf_counter()
        h = float(prediction[0]-prediction[1])
        lower, upper = fy_difference_interval(h, eta, lambda_)
        if eta == 0:
            result = self.nominal(prediction)
            return SimplexSolution(result.p, 0., result.status, result.seconds, 0.,
                                   result.constraint_violation)
        with self.model("simplex_fy_direct") as model:
            p = model.addVar(lb=0., ub=1., name="asset_1")
            t = model.addVar(lb=0., name="worst_regret")
            if lambda_*max(-h, 0.) <= eta:
                model.addConstr(t >= (eta+lambda_*h)*(1-p), name="true_asset_1")
            if lambda_*max(h, 0.) <= eta:
                model.addConstr(t >= (eta-lambda_*h)*p, name="true_asset_2")
            model.setObjective(t, gp.GRB.MINIMIZE)
            model.optimize()
            return self.finish(model, p, lambda a: interval_certificate(a, lower, upper), started)

    def interval_regret(self, lower, upper, nominal_p=1.):
        started = perf_counter()
        if lower == upper == 0:
            result = self.nominal([nominal_p, 1-nominal_p])
            return SimplexSolution(result.p, 0., result.status, result.seconds, 0.,
                                   result.constraint_violation)
        with self.model("simplex_residual_regret") as model:
            p = model.addVar(lb=0., ub=1., name="asset_1")
            t = model.addVar(lb=0., name="worst_regret")
            model.addConstr(t >= (1-p)*upper)
            model.addConstr(t >= -p*lower)
            model.setObjective(t, gp.GRB.MINIMIZE)
            model.optimize()
            return self.finish(model, p, lambda a: interval_certificate(a, lower, upper), started)

    def ellipsoid_objective(self, center, covariance, radius):
        started = perf_counter()
        center, covariance = map(np.asarray, (center, covariance))
        factor = np.linalg.cholesky(covariance)
        norm_scale = float(np.linalg.norm(factor, 2))
        factor = factor/norm_scale
        objective_scale = max(1., abs(float(center[0]-center[1])), radius*norm_scale)
        with self.model("simplex_ellipsoid_objective", qcp=True) as model:
            p = model.addVar(lb=0., ub=1., name="asset_1")
            z = model.addVars(2, lb=-gp.GRB.INFINITY, name="factor_weight")
            t = model.addVar(lb=0., name="norm")
            for j in range(2):
                model.addConstr(z[j] == factor[0, j]*p+factor[1, j]*(1-p))
            model.addQConstr(gp.quicksum(z[j]*z[j] for j in range(2)) <= t*t)
            model.setObjective((-(center[0]-center[1])*p+radius*norm_scale*t)/objective_scale)
            model.optimize()
            result = self.finish(model, p, lambda a: ellipsoid_objective(a, center, covariance, radius), started,
                                 retain_suboptimal=True)
            if result.status == "SUBOPTIMAL":
                # A feasible numerical termination is usable only if the independent
                # one-dimensional convex solution certifies its objective accuracy.
                _, reference = ellipsoid_objective_reference(center, covariance, radius)
                if abs(result.objective-reference) > 1e-6*max(1., abs(reference)):
                    raise RuntimeError("suboptimal QCP incumbent fails independent objective validation")
            return result

    def branch_price(self, h, eta, p, branch, lambda_=2.):
        # Gauge y2=0 is valid for FY score and regret, including unbounded shifts.
        with self.model("simplex_fy_branch_price") as model:
            model.setParam("DualReductions", 0)
            d = model.addVar(lb=-gp.GRB.INFINITY, name="return_difference")
            if branch == 0:
                model.addConstr(d >= 0)
                model.addConstr(d-lambda_*h <= eta)
                model.setObjective((1-p)*d, gp.GRB.MAXIMIZE)
            else:
                model.addConstr(d <= 0)
                model.addConstr(lambda_*h-d <= eta)
                model.setObjective(-p*d, gp.GRB.MAXIMIZE)
            model.optimize()
            if model.Status == gp.GRB.INFEASIBLE:
                return None
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError(f"branch pricing status {model.Status}")
            return float(model.ObjVal)


def generate_simplex_data(rng, size):
    z = rng.normal(loc=1., scale=1.5, size=(size, 2))
    noise = rng.normal(size=(size, 2))
    mu = np.column_stack((-5*z[:, 0]-2*z[:, 1]**2,
                          -3*z[:, 0]**2-z[:, 1]))
    return {"features": z, "noise": noise, "conditional_mean": mu, "returns": mu-noise}
