"""Gurobi-only optimization utilities used by the experiment pipeline."""

from fy_confro.optimization.master import MasterSolution, ScenarioMaster

from fy_confro.optimization.gurobi_backend import (
    DEFAULT_DETERMINISTIC_PARAMETERS,
    GurobiBackendError,
    GurobiNonOptimalError,
    GurobiProbe,
    GurobiSolveResult,
    GurobiUnavailableError,
    probe_gurobi,
    run_minimal_qp_smoke,
    solve_box_robust_simplex_qp,
    solve_ellipsoidal_robust_simplex_qp,
    solve_long_only_simplex_qp,
    solve_unconstrained_spd_qp,
)
from fy_confro.optimization.oracles import (
    CappedSimplexQuadraticOracle,
    ExactDecisionOracle,
    OracleNonExactError,
    QuadraticOracleSolution,
    UnconstrainedQuadraticOracle,
)

__all__ = [
    "MasterSolution",
    "ScenarioMaster",
    "DEFAULT_DETERMINISTIC_PARAMETERS",
    "CappedSimplexQuadraticOracle",
    "ExactDecisionOracle",
    "GurobiBackendError",
    "GurobiNonOptimalError",
    "GurobiProbe",
    "GurobiSolveResult",
    "GurobiUnavailableError",
    "OracleNonExactError",
    "QuadraticOracleSolution",
    "UnconstrainedQuadraticOracle",
    "probe_gurobi",
    "run_minimal_qp_smoke",
    "solve_box_robust_simplex_qp",
    "solve_ellipsoidal_robust_simplex_qp",
    "solve_long_only_simplex_qp",
    "solve_unconstrained_spd_qp",
]
