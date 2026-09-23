"""Convex Gurobi oracles and objective-RO portfolio backends.

The module deliberately imports :mod:`gurobipy` lazily.  Protocol and data
utilities can therefore be imported on machines without Gurobi, while every
optimization performed here still goes through Gurobi.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from importlib import import_module
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np


from fy_confro.protocol import load_protocol
from fy_confro.status import SolutionQuality, TerminationReason


DEFAULT_DETERMINISTIC_PARAMETERS: Mapping[str, int | float] = MappingProxyType(
    load_protocol().raw["solver"]["convex_parameters"]
)


class GurobiBackendError(RuntimeError):
    """Base exception for failures in the Gurobi backend."""


class GurobiUnavailableError(GurobiBackendError):
    """Raised when gurobipy, a working license, or the native runtime is absent."""


@dataclass(frozen=True)
class GurobiProbe:
    """Result of importing Gurobi and starting a licensed environment."""

    available: bool
    version: tuple[int, ...] | None
    version_string: str | None
    message: str
    exception_type: str | None = None


@dataclass(frozen=True)
class GurobiSolveResult:
    """Auditable result of one Gurobi solve.

    Incumbents are retained whenever SolCount > 0. Optimality, termination,
    and feasibility diagnostics remain separate. ``is_exact`` means an
    OPTIMAL numerical solve at the recorded tolerances, not exact arithmetic.
    Objective bounds are read independently; missing bounds stay missing.
    """

    status_code: int
    status_name: str
    is_optimal: bool
    is_exact: bool
    objective_value: float | None
    weights: tuple[float, ...] | None
    runtime_seconds: float
    iteration_count: float | None
    max_constraint_violation: float | None
    solver_version: str
    parameters: tuple[tuple[str, int | float], ...]
    objective_bound: float | None = None
    max_bound_violation: float | None = None
    model_is_mip: bool = False
    quadratic_constraint_count: int = 0
    budget_multiplier: float | None = None
    lower_multipliers: tuple[float, ...] | None = None
    upper_multipliers: tuple[float, ...] | None = None
    stationarity_residual: float | None = None
    complementarity_residual: float | None = None

    def __post_init__(self) -> None:
        if self.is_exact != self.is_optimal:
            raise ValueError("a solve is exact if and only if Gurobi reports OPTIMAL")
        if self.is_optimal != (self.status_name == "OPTIMAL"):
            raise ValueError("is_optimal must agree with the solver status")
        if (self.objective_value is None) != (self.weights is None):
            raise ValueError("objective and weights must both be present or both absent")
        if self.is_optimal and (
            self.objective_value is None or self.weights is None
        ):
            raise ValueError("an optimal result must contain its objective and weights")

    @property
    def has_incumbent(self) -> bool:
        return self.weights is not None

    @property
    def solution_quality(self) -> SolutionQuality:
        if self.is_optimal:
            return SolutionQuality.GLOBALLY_CERTIFIED
        if self.has_incumbent:
            return SolutionQuality.HEURISTIC_UNCERTIFIED
        return SolutionQuality.UNAVAILABLE

    @property
    def termination_reason(self) -> TerminationReason:
        return TerminationReason.from_gurobi(self.status_name)


class GurobiNonOptimalError(GurobiBackendError):
    """Raised when Gurobi terminates without proving optimality."""

    def __init__(self, result: GurobiSolveResult) -> None:
        self.result = result
        super().__init__(
            "Gurobi did not prove optimality: "
            f"status={result.status_name} ({result.status_code}). "
            "No primal values are being returned as an exact solution."
        )


def _load_gurobi() -> Any:
    try:
        return import_module("gurobipy")
    except Exception as exc:  # import can fail on a missing native library too
        raise GurobiUnavailableError(
            f"Unable to import gurobipy ({type(exc).__name__}: {exc})."
        ) from exc


def _version(gp: Any) -> tuple[int, ...]:
    return tuple(int(part) for part in gp.gurobi.version())


def _version_string(version: tuple[int, ...]) -> str:
    return ".".join(str(part) for part in version)


def _quiet_environment(gp: Any) -> Any:
    """Start a licensed environment without writing a solver banner."""

    env = gp.Env(empty=True)
    try:
        env.setParam("OutputFlag", 0)
        env.start()
    except Exception:
        env.dispose()
        raise
    return env


def probe_gurobi() -> GurobiProbe:
    """Check gurobipy version and whether a licensed environment can start.

    The probe never raises for an unavailable installation.  This makes it
    suitable for a pytest skip decision while retaining the exact failure in
    ``message`` and ``exception_type``.
    """

    try:
        gp = _load_gurobi()
    except GurobiUnavailableError as exc:
        return GurobiProbe(
            available=False,
            version=None,
            version_string=None,
            message=str(exc),
            exception_type=type(exc.__cause__ or exc).__name__,
        )

    version = _version(gp)
    env = None
    try:
        env = _quiet_environment(gp)
    except Exception as exc:
        return GurobiProbe(
            available=False,
            version=version,
            version_string=_version_string(version),
            message=(
                "gurobipy imported, but a licensed Gurobi environment could not "
                f"start ({type(exc).__name__}: {exc})."
            ),
            exception_type=type(exc).__name__,
        )
    finally:
        if env is not None:
            env.dispose()

    return GurobiProbe(
        available=True,
        version=version,
        version_string=_version_string(version),
        message="gurobipy imported and a licensed Gurobi environment started.",
    )


def _status_name(gp: Any, status_code: int) -> str:
    names = (
        "LOADED",
        "OPTIMAL",
        "INFEASIBLE",
        "INF_OR_UNBD",
        "UNBOUNDED",
        "CUTOFF",
        "ITERATION_LIMIT",
        "NODE_LIMIT",
        "TIME_LIMIT",
        "SOLUTION_LIMIT",
        "INTERRUPTED",
        "NUMERIC",
        "SUBOPTIMAL",
        "INPROGRESS",
        "USER_OBJ_LIMIT",
        "WORK_LIMIT",
        "MEM_LIMIT",
    )
    for name in names:
        if getattr(gp.GRB, name, None) == status_code:
            return name
    return f"UNKNOWN_STATUS_{status_code}"


def _validated_problem(
    expected_returns: np.ndarray | list[float] | tuple[float, ...],
    covariance: np.ndarray | list[list[float]],
    risk_aversion: float,
    upper_bounds: float | np.ndarray | list[float] | tuple[float, ...] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.asarray(expected_returns, dtype=float)
    sigma = np.asarray(covariance, dtype=float)
    if mu.ndim != 1 or mu.size == 0:
        raise ValueError("expected_returns must be a non-empty one-dimensional array")
    if sigma.shape != (mu.size, mu.size):
        raise ValueError(
            f"covariance must have shape {(mu.size, mu.size)}, got {sigma.shape}"
        )
    if not np.all(np.isfinite(mu)) or not np.all(np.isfinite(sigma)):
        raise ValueError("expected_returns and covariance must contain finite values")
    if not np.allclose(sigma, sigma.T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    minimum_eigenvalue = float(np.linalg.eigvalsh(sigma).min())
    if minimum_eigenvalue <= 0.0:
        raise ValueError(
            "covariance must be positive definite; "
            f"minimum eigenvalue is {minimum_eigenvalue:.3e}"
        )
    if not np.isfinite(risk_aversion) or risk_aversion <= 0:
        raise ValueError("risk_aversion must be finite and strictly positive")

    if upper_bounds is None:
        ub = np.ones(mu.size, dtype=float)
    elif np.isscalar(upper_bounds):
        ub = np.full(mu.size, float(upper_bounds), dtype=float)
    else:
        ub = np.asarray(upper_bounds, dtype=float)
        if ub.shape != mu.shape:
            raise ValueError(f"upper_bounds must have shape {mu.shape}, got {ub.shape}")
    if not np.all(np.isfinite(ub)) or np.any(ub <= 0):
        raise ValueError("upper_bounds must be finite and strictly positive")
    if float(ub.sum()) < 1.0 - 1e-12:
        raise ValueError("upper_bounds make the unit simplex infeasible")
    return mu, sigma, ub


def solve_long_only_simplex_qp(
    expected_returns: np.ndarray | list[float] | tuple[float, ...],
    covariance: np.ndarray | list[list[float]],
    *,
    risk_aversion: float = 1.0,
    upper_bounds: float | np.ndarray | list[float] | tuple[float, ...] | None = None,
    parameters: Mapping[str, int | float] | None = None,
    raise_on_nonoptimal: bool = True,
) -> GurobiSolveResult:
    r"""Solve a long-only mean--variance problem using Gurobi.

    The minimized objective is

    .. math:: (\rho/2) x^\top Qx - \mu^\top x

    subject to ``x >= 0``, ``sum(x) == 1``, and optional coordinate caps.
    ``is_exact`` is true only for Gurobi status ``OPTIMAL``. By default every
    other termination raises :class:`GurobiNonOptimalError`. With
    ``raise_on_nonoptimal=False``, an available incumbent is returned with
    its non-optimal status; exact-score oracles still reject it.
    """

    mu, sigma, ub = _validated_problem(
        expected_returns, covariance, risk_aversion, upper_bounds
    )
    gp = _load_gurobi()
    chosen_parameters = dict(DEFAULT_DETERMINISTIC_PARAMETERS)
    if parameters is not None:
        chosen_parameters.update(parameters)
    if chosen_parameters["NonConvex"] != 0:
        raise ValueError("convex portfolio backends require NonConvex=0")

    env = None
    model = None
    try:
        env = _quiet_environment(gp)
        model = gp.Model("long_only_simplex_qp", env=env)
        for name, value in chosen_parameters.items():
            model.setParam(name, value)

        weights = model.addMVar(mu.size, lb=0.0, ub=ub, name="weight")
        model.addConstr(weights.sum() == 1.0, name="budget")
        objective = (
            0.5 * float(risk_aversion) * (weights @ sigma @ weights)
            - mu @ weights
        )
        model.setObjective(objective, gp.GRB.MINIMIZE)
        model.optimize()

        result = _result_from_model(gp=gp, model=model, weights=weights, chosen_parameters=chosen_parameters)
        if result.is_optimal:
            rc = np.asarray(weights.RC, dtype=float)
            gamma = -float(model.getConstrByName("budget").Pi)
            point = np.asarray(result.weights)
            hessian = float(risk_aversion) * sigma
            lower, upper = np.maximum(rc, 0.0), np.maximum(-rc, 0.0)
            result = replace(
                result,
                budget_multiplier=gamma,
                lower_multipliers=tuple(lower), upper_multipliers=tuple(upper),
                stationarity_residual=float(np.max(np.abs(hessian @ point - mu - lower + upper + gamma))),
                complementarity_residual=float(max(np.max(np.abs(lower * point)), np.max(np.abs(upper * (ub - point))))),
            )
        if not result.is_optimal and raise_on_nonoptimal:
            raise GurobiNonOptimalError(result)
        return result
    except GurobiNonOptimalError:
        raise
    except GurobiUnavailableError:
        raise
    except Exception as exc:
        error_name = type(exc).__name__
        raise GurobiBackendError(
            f"Gurobi QP setup or optimization failed ({error_name}: {exc})."
        ) from exc
    finally:
        if model is not None:
            model.dispose()
        if env is not None:
            env.dispose()


def solve_unconstrained_spd_qp(
    parameter: np.ndarray | list[float] | tuple[float, ...],
    covariance: np.ndarray | list[list[float]],
    *,
    risk_aversion: float = 1.0,
    parameters: Mapping[str, int | float] | None = None,
    raise_on_nonoptimal: bool = True,
) -> GurobiSolveResult:
    r"""Solve an unconstrained, strictly convex quadratic with Gurobi.

    The minimized objective is

    .. math:: (\rho/2)x^\top Qx-\theta^\top x,

    where ``Q`` must be positive definite and ``rho`` must be strictly
    positive.  Although this problem has a closed form, the experiment uses
    that expression only as an audit: the returned decision always comes from
    a Gurobi solve. As in :func:`solve_long_only_simplex_qp`, an available
    non-optimal incumbent retains its explicit termination status.
    """

    theta = np.asarray(parameter, dtype=float)
    matrix = np.asarray(covariance, dtype=float)
    if theta.ndim != 1 or theta.size == 0:
        raise ValueError("parameter must be a non-empty one-dimensional array")
    if matrix.shape != (theta.size, theta.size):
        raise ValueError(
            f"covariance must have shape {(theta.size, theta.size)}, "
            f"got {matrix.shape}"
        )
    if not np.all(np.isfinite(theta)) or not np.all(np.isfinite(matrix)):
        raise ValueError("parameter and covariance must contain finite values")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("covariance must be symmetric")
    minimum_eigenvalue = float(np.linalg.eigvalsh(matrix).min())
    if minimum_eigenvalue <= 1e-12:
        raise ValueError(
            "covariance must be positive definite; "
            f"minimum eigenvalue is {minimum_eigenvalue:.3e}"
        )
    if not np.isfinite(risk_aversion) or risk_aversion <= 0:
        raise ValueError("risk_aversion must be finite and strictly positive")

    gp = _load_gurobi()
    chosen_parameters = dict(DEFAULT_DETERMINISTIC_PARAMETERS)
    if parameters is not None:
        chosen_parameters.update(parameters)
    if chosen_parameters["NonConvex"] != 0:
        raise ValueError("convex portfolio backends require NonConvex=0")

    env = None
    model = None
    try:
        env = _quiet_environment(gp)
        model = gp.Model("unconstrained_spd_qp", env=env)
        for name, value in chosen_parameters.items():
            model.setParam(name, value)

        decision = model.addMVar(
            theta.size,
            lb=-gp.GRB.INFINITY,
            ub=gp.GRB.INFINITY,
            name="decision",
        )
        objective = (
            0.5 * float(risk_aversion) * (decision @ matrix @ decision)
            - theta @ decision
        )
        model.setObjective(objective, gp.GRB.MINIMIZE)
        model.optimize()

        result = _result_from_model(gp=gp, model=model, weights=decision, chosen_parameters=chosen_parameters)
        if not result.is_optimal and raise_on_nonoptimal:
            raise GurobiNonOptimalError(result)
        return result
    except GurobiNonOptimalError:
        raise
    except GurobiUnavailableError:
        raise
    except Exception as exc:
        error_name = type(exc).__name__
        raise GurobiBackendError(
            "Gurobi unconstrained QP setup or optimization failed "
            f"({error_name}: {exc})."
        ) from exc
    finally:
        if model is not None:
            model.dispose()
        if env is not None:
            env.dispose()


def _validated_support_matrix(
    support_matrix: np.ndarray | list[list[float]],
    *,
    dimension: int,
) -> np.ndarray:
    """Validate the PSD matrix defining an ellipsoidal support function."""

    matrix = np.asarray(support_matrix, dtype=float)
    if matrix.shape != (dimension, dimension):
        raise ValueError(
            "support_matrix must have shape "
            f"{(dimension, dimension)}, got {matrix.shape}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("support_matrix must contain finite values")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("support_matrix must be symmetric")
    minimum_eigenvalue = float(np.linalg.eigvalsh(matrix).min())
    if minimum_eigenvalue < -1e-12:
        raise ValueError(
            "support_matrix must be positive semidefinite; "
            f"minimum eigenvalue is {minimum_eigenvalue:.3e}"
        )
    return matrix


def _result_from_model(
    *,
    gp: Any,
    model: Any,
    weights: Any,
    chosen_parameters: Mapping[str, int | float],
) -> GurobiSolveResult:
    """Translate one completed model into the backend's strict result type."""

    status_code = int(model.Status)
    is_optimal = status_code == int(gp.GRB.OPTIMAL)
    has_incumbent = int(model.SolCount) > 0

    def finite_attribute(name: str) -> float | None:
        try:
            value = float(getattr(model, name))
        except (AttributeError, gp.GurobiError):
            return None
        return value if np.isfinite(value) else None

    return GurobiSolveResult(
        status_code=status_code,
        status_name=_status_name(gp, status_code),
        is_optimal=is_optimal,
        is_exact=is_optimal,
        objective_value=float(model.ObjVal) if has_incumbent else None,
        weights=(
            tuple(float(value) for value in np.asarray(weights.X).tolist())
            if has_incumbent
            else None
        ),
        runtime_seconds=float(model.Runtime),
        iteration_count=finite_attribute("IterCount"),
        max_constraint_violation=finite_attribute("ConstrVio") if has_incumbent else None,
        max_bound_violation=finite_attribute("BoundVio") if has_incumbent else None,
        objective_bound=finite_attribute("ObjBound"),
        model_is_mip=bool(model.IsMIP),
        quadratic_constraint_count=int(model.NumQConstrs),
        solver_version=_version_string(_version(gp)),
        parameters=tuple(sorted(chosen_parameters.items())),
    )


def solve_ellipsoidal_robust_simplex_qp(
    expected_returns: np.ndarray | list[float] | tuple[float, ...],
    covariance: np.ndarray | list[list[float]],
    support_matrix: np.ndarray | list[list[float]],
    radius: float,
    *,
    risk_aversion: float = 1.0,
    upper_bounds: float | np.ndarray | list[float] | tuple[float, ...] | None = None,
    parameters: Mapping[str, int | float] | None = None,
    raise_on_nonoptimal: bool = True,
) -> GurobiSolveResult:
    r"""Solve a long-only ellipsoidal robust mean--variance problem.

    For the residual set

    .. math::
       \{G^{1/2}z:\|z\|_2\le r\},

    its support penalty at a long-only decision is
    :math:`r\sqrt{x^\top Gx}`.  The minimized objective is therefore

    .. math::
       (\rho/2)x^\top Qx-\widehat\theta^\top x
       +r\sqrt{x^\top Gx}.

    ``G=I`` gives the Euclidean residual-ball baseline.  A shrinkage residual
    covariance gives the Mahalanobis ellipsoid baseline.  The norm epigraph
    and the portfolio optimization are both built and solved in Gurobi.
    """

    mu, sigma, ub = _validated_problem(
        expected_returns, covariance, risk_aversion, upper_bounds
    )
    geometry = _validated_support_matrix(
        support_matrix,
        dimension=mu.size,
    )
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius must be finite and non-negative")
    radius_value = float(radius)
    if radius_value == 0.0 or not np.any(geometry):
        return solve_long_only_simplex_qp(
            mu,
            sigma,
            risk_aversion=risk_aversion,
            upper_bounds=ub,
            parameters=parameters,
            raise_on_nonoptimal=raise_on_nonoptimal,
        )

    eigenvalues, eigenvectors = np.linalg.eigh(geometry)
    eigenvalues = np.maximum(eigenvalues, 0.0)
    factor = np.sqrt(eigenvalues)[:, None] * eigenvectors.T

    gp = _load_gurobi()
    chosen_parameters = dict(DEFAULT_DETERMINISTIC_PARAMETERS)
    if parameters is not None:
        chosen_parameters.update(parameters)
    if chosen_parameters["NonConvex"] != 0:
        raise ValueError("convex portfolio backends require NonConvex=0")

    env = None
    model = None
    try:
        env = _quiet_environment(gp)
        model = gp.Model("ellipsoidal_robust_simplex_qp", env=env)
        for name, value in chosen_parameters.items():
            model.setParam(name, value)

        weights = model.addMVar(mu.size, lb=0.0, ub=ub, name="weight")
        transformed = model.addMVar(
            mu.size,
            lb=-gp.GRB.INFINITY,
            ub=gp.GRB.INFINITY,
            name="support_coordinate",
        )
        support_norm = model.addVar(lb=0.0, name="support_norm")
        model.addConstr(weights.sum() == 1.0, name="budget")
        model.addConstr(transformed == factor @ weights, name="support_map")
        model.addConstr(
            transformed @ transformed <= support_norm * support_norm,
            name="support_epigraph",
        )
        objective = (
            0.5 * float(risk_aversion) * (weights @ sigma @ weights)
            - mu @ weights
            + radius_value * support_norm
        )
        model.setObjective(objective, gp.GRB.MINIMIZE)
        model.optimize()

        result = _result_from_model(
            gp=gp,
            model=model,
            weights=weights,
            chosen_parameters=chosen_parameters,
        )
        if not result.is_optimal and raise_on_nonoptimal:
            raise GurobiNonOptimalError(result)
        return result
    except GurobiNonOptimalError:
        raise
    except GurobiUnavailableError:
        raise
    except Exception as exc:
        error_name = type(exc).__name__
        raise GurobiBackendError(
            "Gurobi ellipsoidal robust QP setup or optimization failed "
            f"({error_name}: {exc})."
        ) from exc
    finally:
        if model is not None:
            model.dispose()
        if env is not None:
            env.dispose()


def solve_box_robust_simplex_qp(
    expected_returns: np.ndarray | list[float] | tuple[float, ...],
    covariance: np.ndarray | list[list[float]],
    half_widths: np.ndarray | list[float] | tuple[float, ...],
    *,
    risk_aversion: float = 1.0,
    upper_bounds: float | np.ndarray | list[float] | tuple[float, ...] | None = None,
    parameters: Mapping[str, int | float] | None = None,
    raise_on_nonoptimal: bool = True,
) -> GurobiSolveResult:
    r"""Solve the coordinatewise-box robust long-only portfolio in Gurobi.

    With ``|delta_j| <= half_widths_j`` and ``x >= 0``, the support penalty is
    exactly ``half_widths @ x``.  Passing half-widths, rather than a threshold
    and standard deviations separately, makes the calibrated geometry written
    to each artifact unambiguous.
    """

    mu, sigma, ub = _validated_problem(
        expected_returns, covariance, risk_aversion, upper_bounds
    )
    widths = np.asarray(half_widths, dtype=float)
    if widths.shape != mu.shape:
        raise ValueError(f"half_widths must have shape {mu.shape}, got {widths.shape}")
    if not np.all(np.isfinite(widths)) or np.any(widths < 0):
        raise ValueError("half_widths must be finite and non-negative")
    return solve_long_only_simplex_qp(
        mu - widths,
        sigma,
        risk_aversion=risk_aversion,
        upper_bounds=ub,
        parameters=parameters,
        raise_on_nonoptimal=raise_on_nonoptimal,
    )


def run_minimal_qp_smoke() -> GurobiSolveResult:
    """Run a three-asset convex QP with an analytic interior solution."""

    return solve_long_only_simplex_qp(
        expected_returns=np.array([0.1, 0.2, 0.3]),
        covariance=np.eye(3),
        risk_aversion=1.0,
        upper_bounds=0.6,
    )
