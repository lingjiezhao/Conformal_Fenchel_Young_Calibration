"""Incremental convex scenario master, equations T1 and T2 of the solver note."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from fy_confro.optimization.gurobi_backend import (
    DEFAULT_DETERMINISTIC_PARAMETERS, GurobiBackendError, GurobiNonOptimalError,
    GurobiSolveResult, _load_gurobi, _quiet_environment, _result_from_model,
)
from fy_confro.optimization.oracles import CappedSimplexQuadraticOracle, CAPPED_SIMPLEX_FEASIBILITY_TOLERANCE
from fy_confro.optimization.portfolio import PortfolioOracle


@dataclass(frozen=True)
class MasterSolution:
    solve_result: GurobiSolveResult
    scenario_count: int
    scenario_weights: tuple[float, ...] | None
    barycenter: tuple[float, ...] | None
    jensen_value: float | None
    epigraph_offset: float | None

    @property
    def lower_bound(self) -> float | None:
        """Solver bound at recorded tolerances, never an incumbent substitute."""
        return self.solve_result.objective_bound


class ScenarioMaster:
    """Minimize phi(w)+b subject to b+theta_j'w >= A(theta_j).

    The right side is the hindsight value for regret, or zero for negative
    utility. In both modes the full quadratic portfolio penalty is retained.

    The caller must supply scenarios already validated against its uncertainty
    set. This class neither changes that set nor claims a full pricing bound.
    It retains one Gurobi QP and evaluates each distinct scenario once.
    Use as a context manager so the model and licensed environment are closed.
    """

    def __init__(self, oracle: CappedSimplexQuadraticOracle, *, parameters: Mapping[str, int | float] | None = None, objective: str = "regret") -> None:
        if objective not in {"regret", "negative_utility"}:
            raise ValueError("unknown scenario objective")
        self.objective = objective
        self.oracle = oracle
        self.parameters = {**DEFAULT_DETERMINISTIC_PARAMETERS, **oracle.parameters, **(parameters or {})}
        # A master incumbent is passed to psi without changing its decision.
        # Its numerical feasibility contract must be tighter than that domain
        # check; the general 1e-6 protocol tolerance permits negative weights
        # that psi correctly rejects at 1e-7.
        self.parameters["FeasibilityTol"] = min(self.parameters["FeasibilityTol"], CAPPED_SIMPLEX_FEASIBILITY_TOLERANCE/10)
        if self.parameters["NonConvex"] != 0:
            raise ValueError("the convex master requires NonConvex=0")
        self.gp = _load_gurobi()
        self.env = _quiet_environment(self.gp)
        self.model = None
        try:
            self.model = self.gp.Model("scenario_regret_master", env=self.env)
            for name, value in self.parameters.items():
                self.model.setParam(name, value)
            self.w = self.model.addMVar(oracle.dimension, lb=0.0, ub=oracle.upper_bounds, name="decision")
            self.b = self.model.addVar(lb=-self.gp.GRB.INFINITY, name="offset")
            self.model.addConstr(self.w.sum() == 1.0, name="budget")
            self.model.setObjective(
                0.5 * oracle.risk_aversion * (self.w @ oracle.covariance @ self.w) + self.b,
                self.gp.GRB.MINIMIZE,
            )
        except Exception:
            self.close()
            raise
        self._scenarios: dict[tuple[float, ...], float] = {}
        self._cuts = []
        self.oracle_calls = 0

    def __enter__(self) -> "ScenarioMaster":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self.model is not None:
            self.model.dispose()
            self.model = None
        if self.env is not None:
            self.env.dispose()
            self.env = None

    def add_scenario(self, theta: Sequence[float] | np.ndarray) -> bool:
        point = np.asarray(theta, dtype=float)
        if point.shape != (self.oracle.dimension,) or not np.isfinite(point).all():
            raise ValueError("scenario must be a finite vector of the oracle dimension")
        key = tuple(float(item) for item in point)
        if key in self._scenarios:
            return False
        value = 0.
        if self.objective == "regret":
            solution = self.oracle.evaluate(point) if isinstance(self.oracle, PortfolioOracle) else self.oracle.solve(point)
            self.oracle_calls += 1
            value = solution.value
        self._cuts.append(self.model.addConstr(
            self.b + point @ self.w >= value,
            name=f"scenario_{len(self._scenarios)}",
        ))
        self._scenarios[key] = value
        return True

    def solve(self, *, raise_on_nonoptimal: bool = True) -> MasterSolution:
        if not self._scenarios:
            raise ValueError("the master requires at least one validated scenario")
        self.model.optimize()
        result = _result_from_model(
            gp=self.gp, model=self.model, weights=self.w, chosen_parameters=self.parameters,
        )
        if not result.is_optimal and raise_on_nonoptimal:
            raise GurobiNonOptimalError(result)
        probabilities = barycenter = jensen = None
        if result.is_optimal:
            raw = np.array([float(cut.Pi) for cut in self._cuts])
            if raw.min() < -1e-6 or abs(raw.sum() - 1.0) > 1e-6:
                raise GurobiBackendError("master dual weights violate the simplex/sign contract")
            probabilities = np.maximum(raw, 0.0)
            probabilities /= probabilities.sum()
            barycenter = probabilities @ np.array(list(self._scenarios))
            # The legacy jensen_value field is the normalized dual objective:
            # sum(p_j*A_j)-A(sum(p_j*theta_j)); scenario A_j is zero for utility.
            # Full certificates need the solver bound and full-domain pricing.
            center_value = self.oracle.evaluate(barycenter).value if isinstance(self.oracle, PortfolioOracle) else self.oracle.solve(barycenter).value
            jensen = float(probabilities @ np.array(list(self._scenarios.values())) - center_value)
            self.oracle_calls += 1
        return MasterSolution(
            solve_result=result,
            scenario_count=len(self._scenarios),
            scenario_weights=tuple(probabilities) if probabilities is not None else None,
            barycenter=tuple(barycenter) if barycenter is not None else None,
            jensen_value=jensen,
            epigraph_offset=float(self.b.X) if result.has_incumbent else None,
        )
