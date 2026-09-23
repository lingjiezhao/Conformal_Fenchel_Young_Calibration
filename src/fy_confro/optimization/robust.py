"""Budgeted FY master/pricing with feasible scenarios and explicit bound scope."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter

import numpy as np

from fy_confro.status import SolutionQuality, TerminationReason
from .master import ScenarioMaster
from .portfolio import FYSet
from .pricing import OneSidedKKT, cell_search, radial_price
from .adaptive import adaptive_price, facet_directions


@dataclass
class RobustResult:
    decision: np.ndarray
    nominal: np.ndarray
    master_lower_bound: float | None
    pricing_lower_bound: float
    pricing_upper_bound: float | None
    solution_quality: str
    termination_reason: str
    runtime_seconds: float
    trajectory: list[dict]
    scenarios: list[np.ndarray]
    diagnostics: dict = field(default_factory=dict)

    def manifest(self) -> dict:
        return {"decision": self.decision.tolist(), "nominal": self.nominal.tolist(),
                "master_lower_bound": self.master_lower_bound, "pricing_lower_bound": self.pricing_lower_bound,
                "pricing_upper_bound": self.pricing_upper_bound,
                "certified_gap": None if self.pricing_upper_bound is None or self.master_lower_bound is None else self.pricing_upper_bound - self.master_lower_bound,
                "solution_quality": str(self.solution_quality), "termination_reason": str(self.termination_reason),
                "runtime_seconds": self.runtime_seconds, "trajectory": self.trajectory,
                "scenarios": [point.tolist() for point in self.scenarios], "diagnostics": self.diagnostics}


def _screen_nominal(U, method, seconds, seed, tolerance, started):
    """Certify the nominal decision over the full FY set when the cell is interior."""
    y, cell, lam = U.nominal.decision, U.nominal.cell, U.lam
    limit = None
    if U.eta > 0:
        margin = np.minimum(y, U.oracle.cap-y)
        if any(cell.states) or margin.min() <= 1e-10:
            return None
        diagonal = np.diag(cell.F)
        if diagonal.min() <= 0:
            return None
        limit = float(lam**2/(2*(lam-1)*max(1.,1/(lam-1))**2) * np.min(margin**2/diagonal))
        if U.eta >= limit*(1.-1e-8):
            return None
    before = U.oracle.oracle_calls
    points = [U.center.copy()]
    if U.eta > 0:
        direction = np.eye(len(y))[0]-1./len(y)
        radius = np.sqrt(2*(lam-1)*U.eta/(lam**2*cell.F[0,0]))
        for sign in (-1.,1.):
            point, _, _ = U.validate_candidate(U.center+sign*radius*direction)
            points.append(point)
    value = (lam-1)*U.eta/lam**2
    return RobustResult(y.copy(), y.copy(), value, value, value, SolutionQuality.EXACT_SPECIAL_CASE,
                        TerminationReason.CONVERGED, perf_counter()-started, [], points,
                        {"method":method,"budget_seconds":seconds,"seed":seed,"tolerance":tolerance,
                         "stopping_rule":"analytic_nominal_certificate","nominal_screen":True,
                         "interior_threshold":limit,"certificate":"zero_score" if U.eta==0 else "interior_quadratic",
                         "directions":0,"cells":0,"master_scenarios":len(points),"stable_rounds":0,
                         "kkt_encoding":None,"cell_lift":None,"oracle_calls":U.oracle.oracle_calls-before,
                         "verified_cell_hits":0,"oracle_seconds":0.,"master_seconds":0.,"pricing_seconds":0.,
                         "pricing_terminations":{}})


def _challenge_stability(U, decision, seconds, rng, model_cache, lift, tolerance):
    """Fresh directions and true-cell search; never a global pricing certificate."""
    started = perf_counter()
    radial = radial_price(U, decision, rng.normal(size=(64, U.oracle.dimension)), min(.25, seconds / 5))
    starts = sorted(radial.candidates, key=lambda p: U.regret(p, decision), reverse=True)[:8]
    remaining = seconds - (perf_counter() - started)
    if remaining <= .01:
        return radial.candidates, {"directions": radial.diagnostics["directions"], "cells": 0,
                                   "cell_search_completed": False, "seconds": perf_counter()-started}
    local = cell_search(U, decision, starts, remaining, neighbor_limit=16, max_steps=16,
                        tolerance=tolerance, model_cache=model_cache, lift=lift)
    return radial.candidates + local.candidates, {"directions": radial.diagnostics["directions"],
        "cells": local.diagnostics["cells"], "cell_search_completed": True,
        "seconds": perf_counter()-started, "solver_statuses": local.diagnostics["solver_statuses"]}


def solve_fy(
    uncertainty: FYSet, *, method: str = "true_cell_local_search", seconds: float = 5.,
    seed: int = 0, direction_bank: np.ndarray | None = None,
    tolerance: float = 1e-6, stable_rounds: int = 4, kkt_encoding: str = "indicator", cell_lift: str = "dual",
    nominal_screen: bool = True,
    objective: str = "regret",
) -> RobustResult:
    """Optimize regret or negative utility over the zero-sum FY section.

    Negative utility requires the caller to fix the omitted common return.
    A fixed common return shifts all objective values by the same constant;
    this is not worst utility over the unbounded full-parameter FY set.
    """
    if objective not in {"regret", "negative_utility"}:
        raise ValueError("unknown FY objective")
    if objective == "negative_utility" and method != "adaptive_spectral_boundary":
        raise ValueError("negative utility currently uses adaptive_spectral_boundary on the zero-sum parameter section")
    if method not in {"true_cell_local_search", "radial_boundary_pool", "one_sided_kkt", "adaptive_boundary", "adaptive_warm_boundary", "adaptive_warm_boundary_guarded", "adaptive_spectral_boundary"}:
        raise ValueError("unknown FY pricing method")
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("budget must be positive and finite")
    started = perf_counter()
    guarded = method == "adaptive_warm_boundary_guarded"
    spectral = method == "adaptive_spectral_boundary"
    finish_pool = guarded or spectral
    adaptive = method in {"adaptive_boundary", "adaptive_warm_boundary", "adaptive_warm_boundary_guarded", "adaptive_spectral_boundary"}
    oracle = uncertainty.oracle
    before_calls, before_hits, before_oracle_time = oracle.oracle_calls, oracle.cell_hits, oracle.oracle_seconds
    rng = np.random.default_rng(seed)
    challenge_rng = np.random.default_rng(np.random.SeedSequence([seed, 42002])) if guarded else None
    n = oracle.dimension
    bank = np.empty((0, n)) if direction_bank is None else np.asarray(direction_bank, dtype=float)
    if bank.ndim != 2 or bank.shape[1] != n or not np.isfinite(bank).all():
        raise ValueError("direction bank must be a finite matrix of portfolio directions")
    if nominal_screen and objective == "regret":
        screened = _screen_nominal(uncertainty, method, seconds, seed, tolerance, started)
        if screened is not None:
            return screened
    shuffled = bank[rng.permutation(len(bank))] if len(bank) else bank
    coordinates = np.eye(n)[rng.permutation(n)]
    directions = []
    for j in range(max(len(shuffled), n)):
        if j < len(shuffled):
            directions.extend((shuffled[j], -shuffled[j]))
        if j < n:
            directions.extend((coordinates[j], -coordinates[j]))
        directions.append(rng.normal(size=n))
    if adaptive:
        directions = [*facet_directions(uncertainty), *directions]
    direction_position = 0
    pools: dict[tuple[float, ...], tuple[np.ndarray, float]] = {}
    cut_keys = set()
    trajectory, pricing_statuses = [], {}
    cell_models = {}
    geometry_cache = {}
    global_model = None
    w = uncertainty.nominal.decision.copy()
    lower, upper = None, None
    termination, quality = TerminationReason.TIME_LIMIT, SolutionQuality.HEURISTIC_UNCERTIFIED
    master_seconds, pricing_seconds = 0., 0.
    iteration, stable, total_directions = 0, 0, 0
    challenges, challenge_successes, challenge_passes = [], 0, 0
    final_pool_gap, final_master_solves = None, 0

    def add_pool(theta):
        key = tuple(float(x) for x in theta)
        if key in pools:
            return key
        theta, score, _ = uncertainty.validate_candidate(theta)
        key = tuple(float(x) for x in theta)
        if key not in pools:
            pools[key] = theta, oracle.evaluate(theta).value if objective == "regret" else 0.
        return key

    def pool_values(decision):
        points = np.array([entry[0] for entry in pools.values()])
        values = np.array([entry[1] for entry in pools.values()]) + oracle.psi(decision) - points @ decision
        return points, values

    add_pool(uncertainty.center)
    try:
        with ScenarioMaster(oracle, parameters={"Method": 1}, objective=objective) as master:
            master.add_scenario(uncertainty.center)
            cut_keys.add(tuple(uncertainty.center))
            if method == "one_sided_kkt":
                global_model = OneSidedKKT(uncertainty, encoding=kkt_encoding)
                # An uncertainty-feasible warm start prevents a short global
                # run from spending its entire budget at the zero-regret center.
                initial = radial_price(uncertainty, w, np.asarray(directions[:8]), min(.25, seconds / 4))
                for point in initial.candidates:
                    add_pool(point)
                direction_position = initial.diagnostics["directions"]
                total_directions += direction_position
                for theta, _ in pools.values():
                    master.add_scenario(theta)
                    cut_keys.add(tuple(theta))
            while perf_counter() - started < seconds:
                iteration += 1
                t = perf_counter()
                solution = master.solve()
                master_seconds += perf_counter() - t
                w = np.asarray(solution.solve_result.weights)
                if solution.lower_bound is not None:
                    lower = max(lower if lower is not None else -np.inf, solution.lower_bound)
                upper = None  # A pricing bound is tied to exactly this decision.
                points, values = pool_values(w)
                best_order = np.argsort(values)[::-1]
                warm = [points[i] for i in best_order[:4]]
                if adaptive:
                    warm, unit_directions = [], []
                    for index in best_order:
                        displacement = points[index] - uncertainty.center
                        norm = np.linalg.norm(displacement)
                        unit = displacement / norm if norm > 1e-14 else displacement
                        if any(unit @ previous > .95 for previous in unit_directions):
                            continue
                        warm.append(points[index])
                        unit_directions.append(unit)
                        if len(warm) == 4:
                            break
                remaining = seconds - (perf_counter() - started) - (.15 if finish_pool else 0.)
                if remaining <= 0:
                    break
                t = perf_counter()
                if method == "one_sided_kkt":
                    result = global_model.solve(w, min(5., max(.05, remaining / 3)), tolerance=tolerance, start=warm[0])
                    upper = result.upper_bound
                elif adaptive:
                    batch = directions[direction_position:direction_position + 8]
                    if not len(batch):
                        batch = rng.normal(size=(8, n))
                    result = adaptive_price(uncertainty, w, batch, min(.15, remaining),
                                            starts=warm, tolerance=tolerance, geometry_cache=geometry_cache,
                                            warm_rays=method in {"adaptive_warm_boundary", "adaptive_warm_boundary_guarded", "adaptive_spectral_boundary"},
                                            quadratic_support=spectral, objective=objective)
                    consumed = result.diagnostics["directions"]
                    direction_position += consumed
                    total_directions += consumed
                else:
                    batch_size = 8 if iteration == 1 or method == "radial_boundary_pool" else 4
                    batch = directions[direction_position:direction_position + batch_size]
                    direction_position += len(batch)
                    if not len(batch):
                        batch = rng.normal(size=(batch_size, n))
                    radial = radial_price(uncertainty, w, np.array(batch), min(remaining, .5), starts=warm)
                    total_directions += radial.diagnostics["directions"]
                    for point in radial.candidates:
                        add_pool(point)
                    remaining = seconds - (perf_counter() - started)
                    if method == "true_cell_local_search" and remaining > .015:
                        ranked, scores = pool_values(w)
                        starts = [ranked[i] for i in np.argsort(scores)[-3:][::-1]]
                        result = cell_search(uncertainty, w, starts, min(.5, remaining), tolerance=tolerance, neighbor_limit=4, model_cache=cell_models, lift=cell_lift)
                    else:
                        result = radial
                pricing_seconds += perf_counter() - t
                for point in result.candidates:
                    add_pool(point)
                reason = str(result.termination_reason)
                pricing_statuses[reason] = pricing_statuses.get(reason, 0) + 1
                points, values = pool_values(w)
                pool_max = float(values.max())
                search_violation = pool_max - float(solution.solve_result.objective_value)
                full_gap = None if upper is None or lower is None else upper - lower
                if guarded and search_violation > tolerance:
                    challenge_passes = 0
                proposed_stable = stable + 1 if search_violation <= tolerance else 0
                minimum_directions = 2 * n if adaptive else 24
                stable_ready = proposed_stable >= stable_rounds and total_directions >= minimum_directions
                if guarded and stable_ready:
                    remaining = seconds - (perf_counter() - started) - .15
                    if remaining > .05:
                        previous_max = pool_max
                        candidates, challenge = _challenge_stability(uncertainty, w, min(1.25, remaining),
                            challenge_rng, cell_models, cell_lift, tolerance)
                        pricing_seconds += challenge["seconds"]
                        for point in candidates:
                            add_pool(point)
                        points, values = pool_values(w)
                        pool_max = float(values.max())
                        search_violation = pool_max - float(solution.solve_result.objective_value)
                        found = search_violation > tolerance
                        challenge.update(iteration=iteration, improvement=max(0., pool_max-previous_max),
                                         search_violation=search_violation, found_violated_cut=found)
                        challenges.append(challenge)
                        challenge_successes += int(found)
                        challenge_passes = challenge_passes + 1 if not found and challenge["cell_search_completed"] else 0
                        proposed_stable = 0 if found else proposed_stable
                    else:
                        challenge_passes = 0
                record = {"iteration": iteration, "elapsed_seconds": perf_counter() - started,
                          "decision": w.tolist(), "master_lower_bound": lower, "master_value": solution.solve_result.objective_value,
                          "pool_pricing_lower_bound": pool_max, "full_pricing_upper_bound": upper, "certified_gap": full_gap,
                          "search_violation": search_violation, "master_scenarios": len(cut_keys), "pool_scenarios": len(pools),
                          "positive_weights": sum(p > 1e-6 for p in solution.scenario_weights),
                          ("jensen_residual" if objective == "regret" else "duality_residual"): abs(solution.jensen_value - solution.solve_result.objective_value),
                          "pricing": result.diagnostics}
                trajectory.append(record)
                if full_gap is not None and full_gap <= tolerance:
                    quality, termination = SolutionQuality.GLOBALLY_CERTIFIED, TerminationReason.CONVERGED
                    break
                stable = proposed_stable
                if stable >= stable_rounds and (method == "one_sided_kkt" or total_directions >= minimum_directions):
                    if not guarded or challenge_passes >= 2:
                        termination = TerminationReason.CONVERGED
                        break
                # Multiple validated, violated cuts per iteration. No scenario cap is a certificate.
                added = 0
                for index in np.argsort(values)[::-1]:
                    if values[index] <= solution.solve_result.objective_value + tolerance:
                        break
                    key = tuple(points[index])
                    if key not in cut_keys:
                        master.add_scenario(points[index])
                        cut_keys.add(key)
                        added += 1
                    if added >= 6:
                        break
            if finish_pool:
                # Consume known violated scenarios before returning. This closes
                # a finite-pool gap only; it does not certify full-domain pricing.
                while True:
                    t = perf_counter()
                    solution = master.solve()
                    master_seconds += perf_counter()-t
                    final_master_solves += 1
                    w = np.asarray(solution.solve_result.weights)
                    if solution.lower_bound is not None:
                        lower = max(lower if lower is not None else -np.inf, solution.lower_bound)
                    upper = None
                    points, values = pool_values(w)
                    final_pool_gap = float(values.max()-solution.solve_result.objective_value)
                    if final_pool_gap <= min(tolerance, 1e-7):
                        break
                    if perf_counter()-started >= seconds+.1:
                        termination = TerminationReason.TIME_LIMIT
                        break
                    added = 0
                    for index in np.argsort(values)[::-1]:
                        if values[index] <= solution.solve_result.objective_value + min(tolerance, 1e-7):
                            break
                        key = tuple(points[index])
                        if key not in cut_keys:
                            master.add_scenario(points[index])
                            cut_keys.add(key)
                            added += 1
                        if added >= 8:
                            break
                    if not added:
                        termination = TerminationReason.TIME_LIMIT
                        break
    finally:
        if global_model is not None:
            global_model.close()
        for model in cell_models.values():
            model.close()
    points, values = pool_values(w)
    return RobustResult(w, uncertainty.nominal.decision, lower, float(values.max()), upper, quality, termination,
                        perf_counter() - started, trajectory, list(points),
                        {"method": method, "objective": objective, "budget_seconds": seconds, "seed": seed, "tolerance": tolerance,
                         "stopping_rule": "two_fresh_cross_cell_checks_or_budget" if guarded else "full_global_gap_or_stable_search_rounds_or_budget", "stable_rounds": stable,
                         "directions": total_directions, "cells": len(cell_models), "master_scenarios": len(cut_keys),
                         "master_parameters": dict(master.parameters),
                         "kkt_encoding": kkt_encoding if method == "one_sided_kkt" else None,
                         "cell_lift": cell_lift if method == "true_cell_local_search" or guarded else None,
                         "oracle_calls": oracle.oracle_calls - before_calls, "verified_cell_hits": oracle.cell_hits - before_hits,
                         "oracle_seconds": oracle.oracle_seconds - before_oracle_time, "master_seconds": master_seconds,
                         "pricing_seconds": pricing_seconds, "pricing_terminations": pricing_statuses,
                         **({"stability_challenges": challenges, "challenges_with_violated_cuts": challenge_successes,
                             "consecutive_challenge_passes": challenge_passes, "final_pool_gap": final_pool_gap,
                             "final_master_solves": final_master_solves} if finish_pool else {})})
