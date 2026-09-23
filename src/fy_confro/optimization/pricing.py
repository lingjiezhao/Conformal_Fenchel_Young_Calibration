"""Full one-sided KKT pricing, true-cell search and radial candidates.

Only full-domain Gurobi ObjBound values are exported as global upper bounds.
Every returned adversary is checked with the original reflected score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import product
from time import perf_counter

import numpy as np

from fy_confro.protocol import load_protocol
from fy_confro.status import SolutionQuality, TerminationReason
from .gurobi_backend import DEFAULT_DETERMINISTIC_PARAMETERS, _status_name
from .portfolio import ActiveCell, FYSet


@dataclass
class PricingResult:
    theta: np.ndarray
    lower_bound: float
    upper_bound: float | None
    score: float
    solution_quality: str
    termination_reason: str
    runtime_seconds: float
    candidates: list[np.ndarray] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    def manifest(self) -> dict:
        return {"theta": self.theta.tolist(), "lower_bound": self.lower_bound, "upper_bound": self.upper_bound,
                "score": self.score, "solution_quality": str(self.solution_quality), "termination_reason": str(self.termination_reason),
                "runtime_seconds": self.runtime_seconds, "candidate_count": len(self.candidates), "diagnostics": self.diagnostics}


def _configure(model, *, global_solve: bool, tolerance: float, seconds: float):
    settings = {**DEFAULT_DETERMINISTIC_PARAMETERS}
    for key in ("FeasibilityTol", "OptimalityTol", "BarConvTol", "BarQCPConvTol"):
        settings[key] = tolerance
    if global_solve:
        settings.update(load_protocol().raw["solver"]["global_pricing_parameters"])
        settings.update(MIPGap=tolerance, MIPGapAbs=tolerance, IntFeasTol=tolerance)
    settings["TimeLimit"] = max(seconds, .001)
    for key, value in settings.items():
        model.setParam(key, value)
    return settings


def _budget_coordinates(model, n, cap, name):
    """Eliminate the last coordinate using the unit-budget equality."""
    coordinates = model.addMVar(n - 1, lb=0., ub=cap, name=name)
    embedding = np.vstack((np.eye(n - 1), -np.ones((1, n - 1))))
    offset = np.zeros(n)
    offset[-1] = 1.
    point = embedding @ coordinates + offset
    model.addConstr(point[-1] >= 0.)
    model.addConstr(point[-1] <= cap)
    return point, coordinates


def _reflected_dual(model, uncertainty: FYSet, theta, *, compact=False):
    oracle, gp = uncertainty.oracle, uncertainty.oracle.gp
    n, H, u = oracle.dimension, oracle.H, oracle.cap
    if compact:
        v, coordinates = _budget_coordinates(model, n, u, "reflected_primal")
        embedding = np.vstack((np.eye(n - 1), -np.ones((1, n - 1))))
        offset = np.zeros(n)
        offset[-1] = 1.
        Hv = (H @ embedding) @ coordinates + H @ offset
        energy = coordinates @ (embedding.T @ H @ embedding) @ coordinates + (2 * offset @ H @ embedding) @ coordinates + float(offset @ H @ offset)
    else:
        v = coordinates = model.addMVar(n, lb=0., ub=u, name="reflected_primal")
        model.addConstr(v.sum() == 1.)
        Hv, energy = H @ v, v @ H @ v
    # At an optimal reflected dual, gamma can be chosen between the min/max
    # of r-Hv; this gives finite bounds without truncating the existential lift.
    parameter_bound = max(np.max(np.abs(uncertainty.parameter_lower)), np.max(np.abs(uncertainty.parameter_upper)))
    multiplier_bound = (uncertainty.lam * np.max(np.abs(uncertainty.center)) + parameter_bound) / (uncertainty.lam - 1) + np.max(np.abs(H))
    b = model.addMVar(n, lb=0., ub=2 * multiplier_bound, name="reflected_upper")
    gamma = model.addVar(lb=-multiplier_bound, ub=multiplier_bound, name="reflected_budget")
    r = (uncertainty.lam * uncertainty.center - theta) / (uncertainty.lam - 1)
    # Eliminate a=Hv-r+b+gamma >=0, preserving the same dual feasible set.
    model.addConstr(Hv - r + b + gamma >= 0.)
    dual = .5 * energy + u * b.sum() + gamma
    return dual, (coordinates, b, gamma)


class OneSidedKKT:
    """Full-set KKT pricing with indicator or bilinear complementarity."""

    def __init__(self, uncertainty: FYSet, *, encoding: str = "indicator"):
        if encoding not in {"indicator", "bilinear", "compact_bilinear"}:
            raise ValueError("unknown complementarity encoding")
        self.U, self.encoding = uncertainty, encoding
        self.compact = encoding == "compact_bilinear"
        oracle, gp = uncertainty.oracle, uncertainty.oracle.gp
        n, H, u = oracle.dimension, oracle.H, oracle.cap
        self.model = gp.Model("one_sided_kkt_pricing", env=oracle.env)
        self.model.setParam("OutputFlag", 0)
        multiplier_bound = uncertainty.parameter_bound + np.max(np.abs(H))
        self.gamma = self.model.addVar(lb=-multiplier_bound, ub=multiplier_bound, name="true_budget")
        if self.compact:
            embedding = self.embedding = np.vstack((np.eye(n - 1), -np.ones((1, n - 1))))
            offset = np.zeros(n)
            offset[-1] = 1.
            self.theta_coordinates = self.model.addMVar(n - 1, lb=uncertainty.parameter_lower[:-1], ub=uncertainty.parameter_upper[:-1], name="parameter")
            self.theta = embedding @ self.theta_coordinates
            self.model.addConstr(self.theta[-1] <= uncertainty.parameter_upper[-1])
            self.model.addConstr(self.theta[-1] >= uncertainty.parameter_lower[-1])
            self.y, self.y_coordinates = _budget_coordinates(self.model, n, u, "true_primal")
            self.a = self.b = None
            gradient = (H @ embedding) @ self.y_coordinates + H @ offset - self.theta + self.gamma
            nominal = uncertainty.nominal.decision
            for j in range(n):
                if nominal[j] > 1e-10:
                    self.model.addConstr(gradient[j] <= uncertainty.eta / nominal[j])
                if u - nominal[j] > 1e-10:
                    self.model.addConstr(gradient[j] >= -uncertainty.eta / (u - nominal[j]))
            energy = self.y_coordinates @ (embedding.T @ H @ embedding) @ self.y_coordinates + (2 * offset @ H @ embedding) @ self.y_coordinates + float(offset @ H @ offset)
            theta_y = self.theta_coordinates @ (embedding.T @ embedding) @ self.y_coordinates + (embedding.T @ offset) @ self.theta_coordinates
            center_y = (uncertainty.center @ embedding) @ self.y_coordinates + float(uncertainty.center @ offset)
            for j in range(n):
                # Together these are exactly the box KKT normal-cone conditions.
                self.model.addConstr(gradient[j] * self.y[j] <= 0.)
                self.model.addConstr(gradient[j] * (u - self.y[j]) >= 0.)
        else:
            self.theta = self.theta_coordinates = self.model.addMVar(n, lb=uncertainty.parameter_lower, ub=uncertainty.parameter_upper, name="parameter")
            self.y = self.y_coordinates = self.model.addMVar(n, lb=0., ub=u, name="true_primal")
            a_bound, b_bound = np.full(n, 2 * multiplier_bound), np.full(n, 2 * multiplier_bound)
            nominal = uncertainty.nominal.decision
            positive = nominal > 1e-10
            a_bound[positive] = np.minimum(a_bound[positive], uncertainty.eta / nominal[positive])
            positive = u - nominal > 1e-10
            b_bound[positive] = np.minimum(b_bound[positive], uncertainty.eta / (u - nominal[positive]))
            self.a = self.model.addMVar(n, lb=0., ub=a_bound, name="true_lower")
            self.b = self.model.addMVar(n, lb=0., ub=b_bound, name="true_upper")
            self.model.addConstr(self.theta.sum() == 0., name="common_return_gauge")
            self.model.addConstr(self.y.sum() == 1.)
            self.model.addConstr(self.theta == H @ self.y - self.a + self.b + self.gamma)
            energy = self.y @ H @ self.y
            center_y = uncertainty.center @ self.y
        self.zl = self.zu = None
        if encoding == "indicator":
            self.zl = self.model.addMVar(n, vtype=gp.GRB.BINARY, name="lower_active")
            self.zu = self.model.addMVar(n, vtype=gp.GRB.BINARY, name="upper_active")
            self.model.addConstr(self.zl + self.zu <= 1)
            self.model.addGenConstrIndicator(self.zl, True, self.y == 0.)
            self.model.addGenConstrIndicator(self.zl, False, self.a == 0.)
            self.model.addGenConstrIndicator(self.zu, True, self.y == u)
            self.model.addGenConstrIndicator(self.zu, False, self.b == 0.)
        elif encoding == "bilinear":
            for j in range(n):
                self.model.addConstr(self.a[j] * self.y[j] == 0.)
                self.model.addConstr(self.b[j] * (u - self.y[j]) == 0.)
        dual, self.reflected_variables = _reflected_dual(self.model, uncertainty, self.theta, compact=self.compact)
        lam = uncertainty.lam
        self.value_expression = theta_y - .5 * energy if self.compact else .5 * energy + u * self.b.sum() + self.gamma
        self.model.addConstr((lam - 1) * dual + lam / 2 * energy
                             - lam * center_y + self.value_expression <= uncertainty.eta, name="full_reflected_score")
        # The reverse FY gap gives a valid strengthening inequality.
        self.model.addConstr(uncertainty.nominal.value + .5 * energy - center_y <= uncertainty.eta / lam, name="reverse_gap")
        self.model.update()

    def close(self):
        self.model.dispose()

    def _start(self, theta):
        point = self.U.oracle.evaluate(theta)
        reflected = self.U.oracle.evaluate((self.U.lam * self.U.center - theta) / (self.U.lam - 1))
        H = self.U.oracle.H
        self.theta_coordinates.Start = theta[:-1] if self.compact else theta
        self.y_coordinates.Start = point.decision[:-1] if self.compact else point.decision
        self.gamma.Start = point.gamma
        residual = H @ point.decision + point.gamma - theta
        if not self.compact:
            self.a.Start, self.b.Start = np.maximum(residual, 0.), np.maximum(-residual, 0.)
        if self.zl is not None:
            self.zl.Start = np.array(point.cell.states) == -1
            self.zu.Start = np.array(point.cell.states) == 1
        v, b, gamma = self.reflected_variables
        v.Start, gamma.Start = reflected.decision[:-1] if self.compact else reflected.decision, reflected.gamma
        residual = H @ reflected.decision + reflected.gamma - reflected.parameter
        b.Start = np.maximum(-residual, 0.)

    def solve(self, decision, seconds: float, *, tolerance: float = 1e-6, start: np.ndarray | None = None) -> PricingResult:
        started = perf_counter()
        oracle, gp = self.U.oracle, self.U.oracle.gp
        w = np.asarray(decision, dtype=float)
        theta_w = (w @ self.embedding) @ self.theta_coordinates if self.compact else self.theta @ w
        self.model.setObjective(self.value_expression + oracle.psi(w) - theta_w, gp.GRB.MAXIMIZE)
        initial, _, _ = self.U.validate_candidate(self.U.center if start is None else start)
        self._start(initial)
        settings = _configure(self.model, global_solve=True, tolerance=tolerance, seconds=seconds - (perf_counter() - started))
        self.model.optimize()
        status = _status_name(gp, int(self.model.Status))
        candidates = [initial, self.U.center.copy()]
        repaired, raw_value = False, None
        if self.model.SolCount:
            candidate, score, repaired = self.U.validate_candidate(np.asarray(self.theta.getValue() if self.compact else self.theta.X))
            candidates.append(candidate)
            raw_value = float(self.model.ObjVal)
        values = [self.U.regret(theta, w) for theta in candidates]
        best = int(np.argmax(values))
        bound = None
        try:
            value = float(self.model.ObjBound)
            if np.isfinite(value) and abs(value) < gp.GRB.INFINITY:
                bound = value
        except (AttributeError, gp.GurobiError):
            pass
        lower = values[best]
        bound_inconsistent = bound is not None and bound < lower - 5 * tolerance
        if bound_inconsistent:
            bound = None
        quality = SolutionQuality.GLOBALLY_CERTIFIED if bound is not None and bound - lower <= tolerance * max(1., abs(lower)) else SolutionQuality.HEURISTIC_UNCERTIFIED
        return PricingResult(candidates[best], lower, bound, self.U.score(candidates[best]), quality,
                             TerminationReason.from_gurobi(status), perf_counter() - started, candidates,
                             {"method": "one_sided_kkt", "encoding": self.encoding, "solver_status": status,
                              "raw_objective": raw_value, "candidate_retracted": repaired, "bound_inconsistent": bound_inconsistent,
                              "node_count": float(self.model.NodeCount), "parameters": settings,
                              "model_variables": int(self.model.NumVars), "quadratic_constraints": int(self.model.NumQConstrs),
                              "parameter_bound": self.U.parameter_bound})


class CellModel:
    """Exact convex lift of the FY set within one true optimizer cell."""

    def __init__(self, uncertainty: FYSet, cell: ActiveCell, *, lift: str = "dual"):
        if lift not in {"dual", "cuts"}:
            raise ValueError("unknown reflected-value lift")
        self.lift, self.supports = lift, set()
        self.separation_iterations = 0
        self.U, self.cell = uncertainty, cell
        oracle, gp = uncertainty.oracle, uncertainty.oracle.gp
        n, u, H, lam = oracle.dimension, oracle.cap, oracle.H, uncertainty.lam
        self.model = gp.Model("true_cell_lift", env=oracle.env)
        self.model.setParam("OutputFlag", 0)
        theta = self.theta = self.model.addMVar(n, lb=uncertainty.parameter_lower, ub=uncertainty.parameter_upper)
        self.model.addConstr(theta.sum() == 0.)
        y = cell.F @ theta + cell.f
        self.model.addConstr(y >= 0.)
        self.model.addConstr(y <= u)
        gamma = self.model.addVar(lb=-gp.GRB.INFINITY) if cell.gamma_linear is None else cell.gamma_linear @ theta + cell.gamma_constant
        reduced = (H @ cell.F) @ theta + H @ cell.f + gamma - theta
        lower, upper = np.flatnonzero(np.array(cell.states) == -1), np.flatnonzero(np.array(cell.states) == 1)
        if len(lower):
            self.model.addConstr(reduced[lower] >= 0.)
        if len(upper):
            self.model.addConstr(reduced[upper] <= 0.)
        if lift == "dual":
            dual, _ = _reflected_dual(self.model, uncertainty, theta)
        else:
            dual = self.reflected_value = self.model.addVar(lb=-gp.GRB.INFINITY, name="reflected_value")
            self.add_reflected_support(uncertainty.nominal.decision)
        score = ((lam - 1) * dual + (lam + 1) / 2 * (theta @ cell.F @ theta)
                 + (cell.f - lam * cell.F @ uncertainty.center) @ theta
                 - lam * uncertainty.center @ cell.f - (lam - 1) * cell.kappa)
        self.model.addConstr(score <= uncertainty.eta, name="cell_score")
        self.model.update()

    def add_reflected_support(self, decision):
        key = tuple(float(x) for x in decision)
        if key in self.supports:
            return False
        self.supports.add(key)
        lam = self.U.lam
        constant = lam / (lam - 1) * self.U.center @ decision - self.U.oracle.psi(decision)
        self.model.addConstr(self.reflected_value >= constant - (decision / (lam - 1)) @ self.theta)
        return True

    def close(self):
        self.model.dispose()

    def optimize(self, decision, seconds, *, theta=None, global_solve=False, tolerance=1e-6, objective="regret"):
        started = perf_counter()
        gp, cell = self.U.oracle.gp, self.cell
        if objective == "negative_utility":
            expression = -decision @ self.theta + self.U.oracle.psi(decision)
        elif objective != "regret":
            raise ValueError("unknown cell pricing objective")
        elif global_solve:
            expression = .5 * (self.theta @ cell.F @ self.theta) + (cell.f - decision) @ self.theta + cell.kappa + self.U.oracle.psi(decision)
        else:
            gradient = cell.F @ theta + cell.f - decision
            expression = gradient @ self.theta
        self.model.setObjective(expression, gp.GRB.MAXIMIZE)
        candidate, upper, status = None, None, "TIME_LIMIT"
        for _ in range(100 if self.lift == "cuts" else 1):
            remaining = seconds - (perf_counter() - started)
            if remaining <= 0:
                break
            _configure(self.model, global_solve=global_solve, tolerance=tolerance, seconds=remaining)
            self.model.optimize()
            status = _status_name(gp, int(self.model.Status))
            candidate = np.asarray(self.theta.X) if self.model.SolCount else None
            if global_solve:
                try:
                    value = float(self.model.ObjBound)
                    if np.isfinite(value) and abs(value) < gp.GRB.INFINITY:
                        upper = min(upper if upper is not None else np.inf, value)
                except (AttributeError, gp.GurobiError):
                    pass
            if candidate is None or self.lift == "dual" or self.U.score(candidate) <= self.U.eta + tolerance:
                break
            reflected = self.U.oracle.evaluate((self.U.lam * self.U.center - candidate) / (self.U.lam - 1))
            self.separation_iterations += 1
            if not self.add_reflected_support(reflected.decision):
                break
        return candidate, upper, status


def _pricing_value(uncertainty, theta, decision, objective):
    if objective == "regret":
        return uncertainty.regret(theta, decision)
    if objective == "negative_utility":
        return float(uncertainty.oracle.psi(decision)-np.asarray(theta) @ decision)
    raise ValueError("unknown pricing objective")


def radial_price(uncertainty: FYSet, decision: np.ndarray, directions: np.ndarray, seconds: float, *, starts=(), objective="regret") -> PricingResult:
    started = perf_counter()
    candidates = [uncertainty.center.copy(), *starts]
    consumed = 0
    for direction in directions:
        if perf_counter() - started >= seconds:
            break
        candidates.append(uncertainty.radial_boundary(direction))
        consumed += 1
    values = [_pricing_value(uncertainty, point, decision, objective) for point in candidates]
    best = int(np.argmax(values))
    return PricingResult(candidates[best], values[best], None, uncertainty.score(candidates[best]),
                         SolutionQuality.HEURISTIC_UNCERTIFIED,
                         TerminationReason.TIME_LIMIT if consumed < len(directions) else TerminationReason.ITERATION_LIMIT,
                         perf_counter() - started, candidates,
                         {"method": "radial_boundary_pool", "directions": consumed})


def _neighbors(point, cap: float, limit: int = 8):
    states, H = point.cell.states, point.cell.H
    reduced = H @ point.decision + point.gamma - point.parameter
    changes = []
    for j, state in enumerate(states):
        if state:
            changes.append((abs(reduced[j]), j, 0))
        else:
            changes.extend(((point.decision[j], j, -1), (cap - point.decision[j], j, 1)))
    for _, j, replacement in sorted(changes)[:limit]:
        neighbor = list(states)
        neighbor[j] = replacement
        upper, free = neighbor.count(1), neighbor.count(0)
        if upper * cap > 1 + 1e-10 or (upper + free) * cap < 1 - 1e-10:
            continue
        yield tuple(neighbor)


def cell_search(uncertainty: FYSet, decision: np.ndarray, starts: list[np.ndarray], seconds: float, *, tolerance=1e-6, neighbor_limit=8, max_steps=8, model_cache: dict | None = None, lift: str = "dual", objective="regret") -> PricingResult:
    started = perf_counter()
    candidates = [uncertainty.center.copy(), *starts]
    values = [_pricing_value(uncertainty, theta, decision, objective) for theta in candidates]
    order = np.argsort(values)[::-1]
    queue, visited, statuses = [], set(), {}
    for index in order:
        point = uncertainty.oracle.evaluate(candidates[index])
        queue.append((point.cell.states, point.parameter))
    while queue and perf_counter() - started < seconds:
        states, theta = queue.pop(0)
        if states in visited:
            continue
        visited.add(states)
        model = model_cache.get(states) if model_cache is not None else None
        if model is None:
            cell = uncertainty.oracle.cells.get(states) or ActiveCell.build(uncertainty.oracle.H, uncertainty.oracle.cap, states)
            model = CellModel(uncertainty, cell, lift=lift)
            if model_cache is not None:
                model_cache[states] = model
        latest = None
        try:
            previous = -np.inf
            for _ in range(max_steps):
                remaining = seconds - (perf_counter() - started)
                if remaining <= 0:
                    break
                proposed, _, status = model.optimize(decision, remaining, theta=theta, tolerance=tolerance, objective=objective)
                statuses[status] = statuses.get(status, 0) + 1
                if proposed is None:
                    break
                theta, _, _ = uncertainty.validate_candidate(proposed)
                value = _pricing_value(uncertainty, theta, decision, objective)
                candidates.append(theta)
                values.append(value)
                latest = uncertainty.oracle.evaluate(theta)
                if value <= previous + tolerance:
                    break
                previous = value
        finally:
            if model_cache is None:
                model.close()
        if latest is not None:
            for neighbor in _neighbors(latest, uncertainty.oracle.cap, neighbor_limit):
                if neighbor not in visited:
                    queue.append((neighbor, latest.parameter))
    best = int(np.argmax(values))
    return PricingResult(candidates[best], values[best], None, uncertainty.score(candidates[best]), SolutionQuality.HEURISTIC_UNCERTIFIED,
                         TerminationReason.TIME_LIMIT if queue else TerminationReason.ITERATION_LIMIT,
                         perf_counter() - started, candidates,
                         {"method": "true_cell_local_search", "cell_lift": lift, "cells": len(visited), "solver_statuses": statuses})


def enumerate_cell_reference(uncertainty: FYSet, decision: np.ndarray, seconds: float, *, tolerance=1e-8) -> PricingResult:
    """Enumerate all feasible true cells for dimensions up to five."""
    started = perf_counter()
    n, cap = uncertainty.oracle.dimension, uncertainty.oracle.cap
    if n > 5:
        raise ValueError("complete cell enumeration is restricted to d<=5")
    patterns = [s for s in product((-1, 0, 1), repeat=n)
                if s.count(1) * cap <= 1 + 1e-10 and (s.count(1) + s.count(0)) * cap >= 1 - 1e-10]
    candidates, values, bounds, statuses = [uncertainty.center.copy()], [uncertainty.regret(uncertainty.center, decision)], [], {}
    completed = 0
    missing_bound = False
    for states in patterns:
        remaining = seconds - (perf_counter() - started)
        if remaining <= 0:
            break
        model = CellModel(uncertainty, ActiveCell.build(uncertainty.oracle.H, cap, states))
        try:
            proposed, bound, status = model.optimize(decision, remaining, global_solve=True, tolerance=tolerance)
        finally:
            model.close()
        completed += 1
        statuses[status] = statuses.get(status, 0) + 1
        if proposed is not None:
            theta, _, _ = uncertainty.validate_candidate(proposed)
            candidates.append(theta)
            values.append(uncertainty.regret(theta, decision))
        if status != "INFEASIBLE":
            if bound is None:
                missing_bound = True
            else:
                bounds.append(bound)
    best = int(np.argmax(values))
    upper = max(bounds) if bounds and completed == len(patterns) and not missing_bound else None
    quality = SolutionQuality.GLOBALLY_CERTIFIED if upper is not None and upper - values[best] <= 5 * tolerance else SolutionQuality.HEURISTIC_UNCERTIFIED
    return PricingResult(candidates[best], values[best], upper, uncertainty.score(candidates[best]), quality,
                         TerminationReason.CONVERGED if quality == SolutionQuality.GLOBALLY_CERTIFIED else TerminationReason.TIME_LIMIT,
                         perf_counter() - started, candidates,
                         {"method": "complete_true_cell_enumeration", "patterns": len(patterns), "completed": completed, "solver_statuses": statuses})
