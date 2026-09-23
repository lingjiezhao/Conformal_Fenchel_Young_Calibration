"""Decision oracles used by the reflected Fenchel--Young experiments.

The experiment-facing oracle in this module is intentionally a thin layer
over :func:`solve_long_only_simplex_qp`.  Keeping all decision solves behind
that backend gives every call the same deterministic Gurobi parameters and,
critically, the same rule that only ``OPTIMAL`` is an exact result.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Protocol, Sequence

import numpy as np

from fy_confro.optimization.gurobi_backend import (
    GurobiSolveResult,
    solve_long_only_simplex_qp,
    solve_unconstrained_spd_qp,
)


CAPPED_SIMPLEX_FEASIBILITY_TOLERANCE = 1e-7


class OracleNonExactError(RuntimeError):
    """Raised when a decision solve has not been proved globally optimal."""

    def __init__(self, result: GurobiSolveResult) -> None:
        self.result = result
        super().__init__(
            "The decision oracle requires an exact OPTIMAL Gurobi "
            f"result, but received {result.status_name} "
            f"({result.status_code})."
        )


@dataclass(frozen=True)
class QuadraticOracleSolution:
    r"""One certified value-oracle evaluation.

    ``value`` is

    .. math:: A(\theta)=\max_{x\in\mathcal X}
       \langle\theta,x\rangle-\Psi(x),

    while ``psi_value`` is :math:`\Psi(x_\theta)`.  The selected decision is
    exposed only after the backend has returned ``OPTIMAL``.
    """

    parameter: tuple[float, ...]
    decision: tuple[float, ...]
    value: float
    psi_value: float
    fenchel_equality_residual: float
    solve_result: GurobiSolveResult

    @property
    def is_exact(self) -> bool:
        """Whether Gurobi proved this oracle evaluation optimal."""

        return self.solve_result.is_exact


class ExactDecisionOracle(Protocol):
    """Structural interface required by exact score evaluation."""

    @property
    def dimension(self) -> int: ...

    def solve(
        self,
        parameter: Sequence[float] | np.ndarray,
    ) -> QuadraticOracleSolution: ...


def _finite_vector(
    values: Sequence[float] | np.ndarray,
    *,
    name: str,
    dimension: int | None = None,
) -> np.ndarray:
    vector = np.asarray(values, dtype=float)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional array")
    if dimension is not None and vector.size != dimension:
        raise ValueError(
            f"{name} must have length {dimension}, got length {vector.size}"
        )
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    return vector


class CappedSimplexQuadraticOracle:
    r"""Gurobi oracle for a quadratically regularized capped simplex.

    The feasible set and regularizer are

    .. math::
       \mathcal X=\{x\ge0:\mathbf 1^\top x=1,\ x\le u\},\qquad
       \Psi(x)=\frac{\rho}{2}x^\top Qx+I_{\mathcal X}(x).

    All calls to :meth:`solve` go through the shared Gurobi backend.  A
    non-``OPTIMAL`` termination is raised as :class:`OracleNonExactError` and
    never becomes an oracle point.
    """

    def __init__(
        self,
        covariance: Sequence[Sequence[float]] | np.ndarray,
        *,
        risk_aversion: float = 1.0,
        upper_bounds: float | Sequence[float] | np.ndarray | None = None,
        parameters: Mapping[str, int | float] | None = None,
    ) -> None:
        matrix = np.asarray(covariance, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("covariance must be a non-empty square matrix")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("covariance must contain only finite values")
        if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
            raise ValueError("covariance must be symmetric")
        minimum_eigenvalue = float(np.linalg.eigvalsh(matrix).min())
        if minimum_eigenvalue <= 0.0:
            raise ValueError(
                "covariance must be positive definite; "
                f"minimum eigenvalue is {minimum_eigenvalue:.3e}"
            )
        if not np.isfinite(risk_aversion) or risk_aversion <= 0:
            raise ValueError("risk_aversion must be finite and strictly positive")

        dimension = int(matrix.shape[0])
        if upper_bounds is None:
            caps = np.ones(dimension, dtype=float)
        elif np.isscalar(upper_bounds):
            caps = np.full(dimension, float(upper_bounds), dtype=float)
        else:
            caps = _finite_vector(
                upper_bounds,
                name="upper_bounds",
                dimension=dimension,
            )
        if not np.all(np.isfinite(caps)) or np.any(caps <= 0):
            raise ValueError("upper_bounds must be finite and strictly positive")
        if float(caps.sum()) < 1.0 - 1e-12:
            raise ValueError("upper_bounds make the unit simplex infeasible")

        matrix = np.array(matrix, dtype=float, copy=True)
        caps = np.array(caps, dtype=float, copy=True)
        matrix.setflags(write=False)
        caps.setflags(write=False)
        self._covariance = matrix
        self._upper_bounds = caps
        self._risk_aversion = float(risk_aversion)
        self._parameters = MappingProxyType(dict(parameters or {}))

    @property
    def dimension(self) -> int:
        return int(self._covariance.shape[0])

    @property
    def covariance(self) -> np.ndarray:
        """Read-only quadratic matrix ``Q``."""

        return self._covariance

    @property
    def upper_bounds(self) -> np.ndarray:
        """Read-only vector of coordinate caps."""

        return self._upper_bounds

    @property
    def risk_aversion(self) -> float:
        return self._risk_aversion

    @property
    def parameters(self) -> Mapping[str, int | float]:
        return self._parameters

    def psi(self, decision: Sequence[float] | np.ndarray) -> float:
        r"""Evaluate :math:`\Psi` at a feasible capped-simplex decision.

        This method is used on decisions already returned by the oracle.  It
        nevertheless checks feasibility so an arbitrary off-domain vector is
        not silently assigned a finite regularizer value.
        """

        weights = _finite_vector(
            decision,
            name="decision",
            dimension=self.dimension,
        )
        feasibility_tolerance = CAPPED_SIMPLEX_FEASIBILITY_TOLERANCE
        if np.any(weights < -feasibility_tolerance):
            raise ValueError("decision violates non-negativity")
        if np.any(weights > self._upper_bounds + feasibility_tolerance):
            raise ValueError("decision violates coordinate caps")
        if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=feasibility_tolerance):
            raise ValueError("decision violates the unit-budget constraint")
        return float(
            0.5
            * self._risk_aversion
            * (weights @ self._covariance @ weights)
        )

    def solve(
        self,
        parameter: Sequence[float] | np.ndarray,
    ) -> QuadraticOracleSolution:
        """Return ``x_theta`` and ``A(theta)`` after an exact Gurobi solve."""

        theta = _finite_vector(
            parameter,
            name="parameter",
            dimension=self.dimension,
        )
        result = solve_long_only_simplex_qp(
            expected_returns=theta,
            covariance=self._covariance,
            risk_aversion=self._risk_aversion,
            upper_bounds=self._upper_bounds,
            parameters=self._parameters,
            raise_on_nonoptimal=False,
        )
        if not result.is_optimal or not result.is_exact:
            raise OracleNonExactError(result)
        if result.weights is None or result.objective_value is None:
            raise RuntimeError("an exact backend result omitted primal values")

        decision = np.asarray(result.weights, dtype=float)
        psi_value = self.psi(decision)
        value = -float(result.objective_value)
        equality_residual = value + psi_value - float(theta @ decision)
        return QuadraticOracleSolution(
            parameter=tuple(float(item) for item in theta),
            decision=tuple(float(item) for item in decision),
            value=value,
            psi_value=psi_value,
            fenchel_equality_residual=equality_residual,
            solve_result=result,
        )


class UnconstrainedQuadraticOracle:
    r"""Gurobi oracle for a globally quadratic Fenchel--Young geometry.

    The decision domain is all of :math:`\mathbb R^d` and

    .. math:: \Psi(x)=(\rho/2)x^\top Qx,

    with ``Q`` positive definite and ``rho > 0``.  Consequently ``A`` is
    globally quadratic.  Closed-form decisions are deliberately not used by
    :meth:`solve`; every returned ``x_theta`` is obtained from Gurobi, so the
    analytic formula can serve as an independent audit in S1.
    """

    def __init__(
        self,
        covariance: Sequence[Sequence[float]] | np.ndarray,
        *,
        risk_aversion: float = 1.0,
        parameters: Mapping[str, int | float] | None = None,
    ) -> None:
        matrix = np.asarray(covariance, dtype=float)
        if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("covariance must be a non-empty square matrix")
        if not np.all(np.isfinite(matrix)):
            raise ValueError("covariance must contain only finite values")
        if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
            raise ValueError("covariance must be symmetric")
        minimum_eigenvalue = float(np.linalg.eigvalsh(matrix).min())
        if minimum_eigenvalue <= 1e-12:
            raise ValueError(
                "covariance must be positive definite; "
                f"minimum eigenvalue is {minimum_eigenvalue:.3e}"
            )
        if not np.isfinite(risk_aversion) or risk_aversion <= 0:
            raise ValueError(
                "risk_aversion must be finite and strictly positive"
            )

        matrix = np.array(matrix, dtype=float, copy=True)
        matrix.setflags(write=False)
        self._covariance = matrix
        self._risk_aversion = float(risk_aversion)
        self._parameters = MappingProxyType(dict(parameters or {}))

    @property
    def dimension(self) -> int:
        return int(self._covariance.shape[0])

    @property
    def covariance(self) -> np.ndarray:
        """Read-only positive-definite matrix ``Q``."""

        return self._covariance

    @property
    def risk_aversion(self) -> float:
        return self._risk_aversion

    @property
    def parameters(self) -> Mapping[str, int | float]:
        return self._parameters

    def psi(self, decision: Sequence[float] | np.ndarray) -> float:
        """Evaluate the everywhere-finite quadratic regularizer."""

        vector = _finite_vector(
            decision,
            name="decision",
            dimension=self.dimension,
        )
        return float(
            0.5
            * self._risk_aversion
            * (vector @ self._covariance @ vector)
        )

    def solve(
        self,
        parameter: Sequence[float] | np.ndarray,
    ) -> QuadraticOracleSolution:
        """Return ``x_theta`` and ``A(theta)`` after an exact Gurobi solve."""

        theta = _finite_vector(
            parameter,
            name="parameter",
            dimension=self.dimension,
        )
        result = solve_unconstrained_spd_qp(
            theta,
            self._covariance,
            risk_aversion=self._risk_aversion,
            parameters=self._parameters,
            raise_on_nonoptimal=False,
        )
        if not result.is_optimal or not result.is_exact:
            raise OracleNonExactError(result)
        if result.weights is None or result.objective_value is None:
            raise RuntimeError("an exact backend result omitted primal values")

        decision = np.asarray(result.weights, dtype=float)
        psi_value = self.psi(decision)
        value = -float(result.objective_value)
        equality_residual = value + psi_value - float(theta @ decision)
        return QuadraticOracleSolution(
            parameter=tuple(float(item) for item in theta),
            decision=tuple(float(item) for item in decision),
            value=value,
            psi_value=psi_value,
            fenchel_equality_residual=equality_residual,
            solve_result=result,
        )


__all__ = [
    "CappedSimplexQuadraticOracle",
    "ExactDecisionOracle",
    "OracleNonExactError",
    "QuadraticOracleSolution",
    "UnconstrainedQuadraticOracle",
]
