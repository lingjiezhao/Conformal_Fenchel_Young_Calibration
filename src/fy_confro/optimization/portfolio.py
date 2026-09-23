"""Reusable portfolio QP and KKT-verified cell formulas for repeated scores."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import islice
from time import perf_counter

import numpy as np

from .gurobi_backend import DEFAULT_DETERMINISTIC_PARAMETERS, _load_gurobi, _quiet_environment, _result_from_model
from .oracles import CappedSimplexQuadraticOracle, OracleNonExactError, QuadraticOracleSolution


@dataclass(frozen=True)
class ActiveCell:
    states: tuple[int, ...]  # -1 lower, 0 free, +1 upper
    H: np.ndarray
    cap: float
    F: np.ndarray
    f: np.ndarray
    gamma_linear: np.ndarray | None
    gamma_constant: float | None
    kappa: float
    kkt_matrix: np.ndarray | None
    kkt_rhs: np.ndarray | None

    @classmethod
    def build(cls, H: np.ndarray, cap: float, states: tuple[int, ...]) -> "ActiveCell":
        n = len(H)
        if len(states) != n or any(s not in (-1, 0, 1) for s in states):
            raise ValueError("invalid active-cell states")
        free, upper = np.flatnonzero(np.array(states) == 0), np.flatnonzero(np.array(states) == 1)
        F, f = np.zeros((n, n)), np.zeros(n)
        f[upper] = cap
        gamma_linear, gamma_constant = None, None
        if len(free):
            system = np.block([[H[np.ix_(free, free)], np.ones((len(free), 1))], [np.ones((1, len(free))), np.zeros((1, 1))]])
            rhs = np.r_[-H[np.ix_(free, upper)] @ np.full(len(upper), cap), 1. - cap * len(upper)]
            constant = np.linalg.solve(system, rhs)
            linear = np.linalg.solve(system, np.r_[np.eye(len(free)), np.zeros((1, len(free)))])
            f[free], F[np.ix_(free, free)] = constant[:-1], linear[:-1]
            F = (F + F.T) / 2
            gamma_linear = np.zeros(n)
            gamma_linear[free], gamma_constant = linear[-1], float(constant[-1])
        elif abs(cap * len(upper) - 1) > 1e-10:
            raise ValueError("all-bound cell violates the budget")
        kkt_matrix = kkt_rhs = None
        if len(free):
            lower = np.flatnonzero(np.array(states) == -1)
            residual_matrix = np.eye(n) - H @ F - gamma_linear[None, :]
            residual_rhs = H @ f + gamma_constant
            kkt_matrix = np.r_[F[free], -F[free], residual_matrix[lower], -residual_matrix[upper]]
            kkt_rhs = np.r_[cap - f[free], f[free], residual_rhs[lower], -residual_rhs[upper]]
        return cls(states, H, cap, F, f, gamma_linear, gamma_constant, -.5 * float(f @ H @ f), kkt_matrix, kkt_rhs)

    def point(self, theta: np.ndarray, tolerance: float = 1e-9) -> tuple[np.ndarray, float] | None:
        if self.kkt_matrix is not None:
            if np.max(self.kkt_matrix @ theta - self.kkt_rhs) > tolerance:
                return None
            return self.F @ theta + self.f, float(self.gamma_linear @ theta + self.gamma_constant)
        y = self.F @ theta + self.f
        if y.min() < -tolerance or y.max() > self.cap + tolerance:
            return None
        reduced = theta - self.H @ y
        lower, upper = np.array(self.states) == -1, np.array(self.states) == 1
        if self.gamma_linear is None:
            low = float(reduced[lower].max()) if lower.any() else -np.inf
            high = float(reduced[upper].min()) if upper.any() else np.inf
            if low > high + tolerance:
                return None
            gamma = float(np.clip(0., low, high))
        else:
            gamma = float(self.gamma_linear @ theta + self.gamma_constant)
            if np.any(reduced[lower] > gamma + tolerance) or np.any(reduced[upper] < gamma - tolerance):
                return None
        return y, gamma


@dataclass(frozen=True)
class OraclePoint:
    parameter: np.ndarray
    decision: np.ndarray
    value: float
    phi: float
    cell: ActiveCell
    gamma: float
    source: str


class PortfolioOracle(CappedSimplexQuadraticOracle):
    """One licensed QP reused across parameters, with verified algebraic caching.

    `solve` always uses Gurobi (or an identical previously solved parameter).
    `evaluate` may use a cell only after that cell was verified against a
    Gurobi solve and its KKT inequalities hold at the new parameter.
    """

    def __init__(self, H: np.ndarray, cap: float, *, parameters: dict | None = None, cache_cells: bool = True):
        super().__init__(H, upper_bounds=cap, parameters={"Method": 1, **(parameters or {})})
        if not 1 / self.dimension < cap <= 1:
            raise ValueError("pricing requires a nonsingleton capped simplex")
        self.H, self.cap = self.covariance, float(cap)
        self.chosen_parameters = {**DEFAULT_DETERMINISTIC_PARAMETERS, **self.parameters}
        if self.chosen_parameters["NonConvex"] != 0:
            raise ValueError("portfolio oracle must be convex")
        self.gp = _load_gurobi()
        self.env = _quiet_environment(self.gp)
        self.model = self.gp.Model("reusable_portfolio_oracle", env=self.env)
        for name, value in self.chosen_parameters.items():
            self.model.setParam(name, value)
        self.w = self.model.addMVar(self.dimension, lb=0., ub=cap, name="decision")
        self.budget = self.model.addConstr(self.w.sum() == 1., name="budget")
        self.model.setObjective(.5 * self.w @ self.H @ self.w, self.gp.GRB.MINIMIZE)
        self.model.update()
        self.cells: dict[tuple[int, ...], ActiveCell] = {}
        self.solutions: dict[tuple[float, ...], QuadraticOracleSolution] = {}
        self.points: dict[bytes, OraclePoint] = {}
        self.cache_cells = cache_cells
        self.oracle_calls, self.cell_hits, self.oracle_seconds = 0, 0, 0.
        self.max_cell_value_error = 0.

    def __enter__(self) -> "PortfolioOracle":
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        self.model.dispose()
        self.env.dispose()

    def solve(self, parameter) -> QuadraticOracleSolution:
        theta = np.asarray(parameter, dtype=float)
        if theta.shape != (self.dimension,) or not np.isfinite(theta).all():
            raise ValueError("invalid oracle parameter")
        key = tuple(float(x) for x in theta)
        if key in self.solutions:
            return self.solutions[key]
        started = perf_counter()
        self.w.Obj = -theta
        self.model.optimize()
        result = _result_from_model(gp=self.gp, model=self.model, weights=self.w, chosen_parameters=self.chosen_parameters)
        self.oracle_calls += 1
        self.oracle_seconds += perf_counter() - started
        if not result.is_optimal:
            raise OracleNonExactError(result)
        y = np.asarray(result.weights)
        rc, gamma = np.asarray(self.w.RC), -float(self.budget.Pi)
        lower, upper = np.maximum(rc, 0.), np.maximum(-rc, 0.)
        result = replace(result, budget_multiplier=gamma, lower_multipliers=tuple(lower), upper_multipliers=tuple(upper),
                         stationarity_residual=float(np.max(np.abs(self.H @ y - theta - lower + upper + gamma))),
                         complementarity_residual=float(max(np.max(np.abs(lower * y)), np.max(np.abs(upper * (self.cap - y))))))
        phi = .5 * float(y @ self.H @ y)
        value = -float(result.objective_value)
        solution = QuadraticOracleSolution(key, tuple(y), value, phi, value + phi - float(theta @ y), result)
        self.solutions[key] = solution
        return solution

    def evaluate(self, parameter, *, force_gurobi: bool = False) -> OraclePoint:
        theta = np.asarray(parameter, dtype=float)
        if theta.shape != (self.dimension,) or not np.isfinite(theta).all():
            raise ValueError("invalid oracle parameter")
        key = theta.tobytes()
        if not force_gurobi and key in self.points:
            self.cell_hits += 1
            return self.points[key]
        if self.cache_cells and not force_gurobi:
            # A cache miss should not become a scan of every historical cell.
            for states in islice(reversed(self.cells), 128):
                cell = self.cells[states]
                evaluated = cell.point(theta)
                if evaluated is not None:
                    y, gamma = evaluated
                    phi = .5 * float(y @ self.H @ y)
                    self.cell_hits += 1
                    # Move the successful cell to the front of the next search.
                    self.cells.pop(cell.states)
                    self.cells[cell.states] = cell
                    point = OraclePoint(theta.copy(), y, float(theta @ y) - phi, phi, cell, gamma, "verified_kkt_formula")
                    self.points[key] = point
                    return point
        solved = self.solve(theta)
        weights = np.asarray(solved.decision)
        states = tuple(np.where(weights <= 1e-8, -1, np.where(weights >= self.cap - 1e-8, 1, 0)).tolist())
        cell = self.cells.get(states) or ActiveCell.build(self.H, self.cap, states)
        evaluated = cell.point(theta, tolerance=2e-6)
        if evaluated is None:
            raise RuntimeError("Gurobi active cell failed its independent KKT check")
        y, gamma = evaluated
        phi, value = .5 * float(y @ self.H @ y), float(theta @ y) - .5 * float(y @ self.H @ y)
        error = abs(value - solved.value)
        if np.max(np.abs(y - weights)) > 2e-5 or error > 2e-6:
            raise RuntimeError("active-cell formula disagrees with the Gurobi oracle")
        self.max_cell_value_error = max(self.max_cell_value_error, error)
        self.cells.pop(states, None)
        self.cells[states] = cell
        point = OraclePoint(theta.copy(), y, value, phi, cell, gamma, "gurobi_with_kkt_check")
        self.points[key] = point
        return point


def reflected_score(oracle: PortfolioOracle, theta: np.ndarray, center: np.ndarray, lam: float) -> float:
    if lam <= 1 or not np.isfinite(lam):
        raise ValueError("lambda must exceed one")
    theta = np.asarray(theta) - np.mean(theta)
    center = np.asarray(center) - np.mean(center)
    y = oracle.evaluate(theta)
    r = (lam * center - theta) / (lam - 1)
    reflected = oracle.evaluate(r)
    score = (lam - 1) * (reflected.value + y.phi - r @ y.decision)
    if score < -2e-6:
        raise RuntimeError("negative reflected score beyond numerical tolerance")
    return max(0., float(score))


class FYSet:
    def __init__(self, oracle: PortfolioOracle, center: np.ndarray, lam: float, eta: float):
        if not np.isfinite(eta) or eta < 0 or not np.isfinite(lam) or lam <= 1:
            raise ValueError("pricing requires finite eta>=0 and lambda>1")
        self.oracle, self.lam, self.eta = oracle, float(lam), float(eta)
        self.center = np.asarray(center, dtype=float) - np.mean(center)
        self.nominal = oracle.evaluate(self.center)
        radius = min(1 / oracle.dimension, oracle.cap - 1 / oracle.dimension)
        delta = .5 * np.linalg.eigvalsh(oracle.H).max() * oracle.cap
        self.parameter_bound = float((eta + lam * (np.ptp(self.center) + delta)) / (2 * radius))
        self.parameter_lower = np.full(oracle.dimension, -self.parameter_bound)
        self.parameter_upper = np.full(oracle.dimension, self.parameter_bound)
        # Reg(theta; w_nom) <= S(theta) gives a weighted multiplier budget.
        # In the zero-sum gauge theta = Pi H y - Pi a + Pi b. Optimize each
        # coordinate over that budget (an outer relaxation, never a truncation).
        nominal = self.nominal.decision
        costs = np.r_[nominal, oracle.cap - nominal]
        if np.min(costs) > 1e-10:
            projection = np.eye(oracle.dimension) - np.ones((oracle.dimension, oracle.dimension)) / oracle.dimension
            coefficients = np.c_[-projection, projection] / costs
            projected_H = projection @ oracle.H
            self.parameter_lower = np.maximum(self.parameter_lower, projected_H.min(axis=1) + eta * np.minimum(0., coefficients.min(axis=1)))
            self.parameter_upper = np.minimum(self.parameter_upper, projected_H.max(axis=1) + eta * np.maximum(0., coefficients.max(axis=1)))

    def score(self, theta) -> float:
        return reflected_score(self.oracle, theta, self.center, self.lam)

    def score_geometry(self, theta):
        """Full score and its exact derivatives inside the current cell pair."""
        theta = np.asarray(theta, dtype=float) - np.mean(theta)
        y = self.oracle.evaluate(theta)
        r = (self.lam * self.center - theta) / (self.lam - 1)
        reflected = self.oracle.evaluate(r)
        score = (self.lam - 1) * (reflected.value + y.phi - r @ y.decision)
        gradient = y.decision - reflected.decision + self.lam * (y.cell.F @ (theta - self.center))
        hessian = (self.lam + 1) * y.cell.F + reflected.cell.F / (self.lam - 1)
        return max(0., float(score)), gradient, hessian

    def regret(self, theta, decision) -> float:
        point = self.oracle.evaluate(np.asarray(theta) - np.mean(theta))
        return float(point.value + self.oracle.psi(decision) - point.parameter @ decision)

    def radial_boundary(self, direction: np.ndarray, *, relative_tolerance: float = 1e-6,
                        maximum: float | None = None, initial_radius: float | None = None,
                        use_bracket_geometry: bool = False) -> np.ndarray:
        """Safeguarded cell-quadratic root search on a monotone center ray.

        A quadratic extrapolation is only a proposal. Every evaluated radius
        uses the full score; the returned radius is on the feasible side.
        A supplied radius is only a starting guess. Warm searches use the
        already evaluated upper bracket's cell before trying a midpoint.
        """
        direction = np.asarray(direction, dtype=float) - np.mean(direction)
        norm = np.linalg.norm(direction)
        if norm <= 1e-14:
            return self.center.copy()
        direction /= norm
        low = 0.
        outer = float(maximum if maximum is not None else self.parameter_bound + np.linalg.norm(self.center) + 1e-9)
        if self.eta == 0:
            # S=0 iff both parameters share the nominal optimizer. Avoid
            # cancellation noise when following a flat normal-cone segment.
            cell = self.nominal.cell
            if np.linalg.norm(cell.F @ direction) > 1e-12:
                return self.center.copy()
            matrix, rhs = cell.kkt_matrix, cell.kkt_rhs
            if matrix is None:
                lower = np.flatnonzero(np.array(cell.states) == -1)
                upper = np.flatnonzero(np.array(cell.states) == 1)
                eye = np.eye(self.oracle.dimension)
                matrix = np.array([eye[i] - eye[j] for i in lower for j in upper])
                rhs = matrix @ (self.oracle.H @ cell.f)
            slack = np.maximum(0., rhs - matrix @ self.center)
            slopes = matrix @ direction
            limits = []
            for outgoing in (slopes, -slopes / (self.lam - 1)):
                positive = outgoing > 1e-12
                limits.extend((slack[positive] / outgoing[positive]).tolist())
            radius = min(outer, min(limits, default=outer))
            return self.center + radius * (1 - relative_tolerance) * direction
        curvature = float(direction @ self.nominal.cell.F @ direction)
        guess = np.sqrt(2 * self.eta * (self.lam - 1) / (self.lam**2 * curvature)) if curvature > 1e-12 and self.eta else .01
        if initial_radius is not None and np.isfinite(initial_radius) and initial_radius > 0:
            guess = initial_radius
        high = min(outer, max(guess, 1e-6))
        while True:
            score = self.score(self.center + high * direction)
            if self.eta > 0 and abs(score - self.eta) <= max(1e-14, self.eta * relative_tolerance * .1):
                inward = high if score <= self.eta else high * (1 - relative_tolerance * .1)
                if inward == high or self.score(self.center + inward * direction) <= self.eta:
                    return self.center + inward * direction
            if score > self.eta:
                break
            if high >= outer:
                return self.center + high * direction
            low, high = high, min(outer, 2 * high)
        trial = high if use_bracket_geometry else (low + high) / 2
        for _ in range(70):
            if high - low <= relative_tolerance * max(high, 1e-6):
                break
            score, gradient, hessian = self.score_geometry(self.center + trial * direction)
            residual = score - self.eta
            if self.eta > 0 and 0 < residual <= max(1e-14, self.eta * relative_tolerance * .1):
                inward = trial * (1 - relative_tolerance * .1)
                if self.score(self.center + inward * direction) <= self.eta:
                    low = inward
                    break
            if residual <= 0:
                low = trial
                if self.eta > 0 and -residual <= max(1e-14, self.eta * relative_tolerance * .1):
                    break
            else:
                high = trial
            a = .5 * float(direction @ hessian @ direction)
            derivative = float(gradient @ direction)
            discriminant = derivative**2 - 4 * a * residual
            denominator = derivative + np.sqrt(max(0., discriminant))
            proposal = trial - 2 * residual / denominator if discriminant >= 0 and denominator > 1e-15 else np.nan
            # Preserve a shrinking bracket even when crossing cell boundaries.
            margin = 1e-8 * max(high, 1e-6)
            trial = proposal if np.isfinite(proposal) and low + margin < proposal < high - margin else (low + high) / 2
        return self.center + low * direction

    def validate_candidate(self, theta) -> tuple[np.ndarray, float, bool]:
        theta = np.asarray(theta, dtype=float) - np.mean(theta)
        score = self.score(theta)
        repaired = score > self.eta
        if repaired:
            displacement = theta - self.center
            theta = self.radial_boundary(displacement, maximum=float(np.linalg.norm(displacement)))
            score = self.score(theta)
        if score > self.eta + 1e-10:
            raise RuntimeError("candidate failed the original score feasibility check")
        return theta, score, repaired
