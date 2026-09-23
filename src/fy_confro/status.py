"""Separate solution quality from why a solver or search stopped."""

from __future__ import annotations

from enum import StrEnum


class SolutionQuality(StrEnum):
    EXACT_SPECIAL_CASE = "exact_special_case"
    GLOBALLY_CERTIFIED = "globally_certified"
    HEURISTIC_UNCERTIFIED = "heuristic_uncertified"
    UNAVAILABLE = "unavailable"

    @property
    def supports_global_optimality_claim(self) -> bool:
        return self in {self.EXACT_SPECIAL_CASE, self.GLOBALLY_CERTIFIED}

class TerminationReason(StrEnum):
    CONVERGED = "converged"
    TIME_LIMIT = "time_limit"
    ITERATION_LIMIT = "iteration_limit"
    NODE_LIMIT = "node_limit"
    WORK_LIMIT = "work_limit"
    SOLUTION_LIMIT = "solution_limit"
    INTERRUPTED = "interrupted"
    INFEASIBLE = "infeasible"
    UNBOUNDED = "unbounded"
    NUMERICAL_FAILURE = "numerical_failure"
    OTHER = "other"

    @classmethod
    def from_gurobi(cls, status_name: str) -> "TerminationReason":
        if status_name == "OPTIMAL":
            return cls.CONVERGED
        if status_name in {"NUMERIC", "SUBOPTIMAL"}:
            return cls.NUMERICAL_FAILURE
        try:
            return cls(status_name.lower())
        except ValueError:
            return cls.OTHER
