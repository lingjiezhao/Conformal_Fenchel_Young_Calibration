"""Boundary ascent with exact score retraction and a breadth/depth frontier.

No QCP is solved here. Cell derivatives choose proposals, while actual full
score and regret evaluations decide feasibility and improvement.
"""
from __future__ import annotations

import heapq
from time import perf_counter

import numpy as np

from fy_confro.status import SolutionQuality, TerminationReason
from .portfolio import FYSet
from .pricing import PricingResult


def facet_directions(uncertainty: FYSet) -> np.ndarray:
    """Order signed coordinate rays by the first nominal decision facet.

    In the nominal cell, reaching facet j needs score proportional to
    margin_j**2 / F_jj. Both true and reflected sides are included.
    """
    y, F = uncertainty.nominal.decision, uncertainty.nominal.cell.F
    scales = np.sqrt(np.maximum(np.diag(F), 1e-30))
    entries = []
    for j in range(len(y)):
        for sign in (-1., 1.):
            margin = uncertainty.oracle.cap - y[j] if sign > 0 else y[j]
            reflected_margin = y[j] if sign > 0 else uncertainty.oracle.cap - y[j]
            distance = min(margin, (uncertainty.lam - 1) * reflected_margin) / scales[j]
            direction = np.zeros(len(y))
            direction[j] = sign
            entries.append((distance, j, sign, direction))
    return np.array([entry[3] for entry in sorted(entries, key=lambda entry: entry[:3])])


def _quadratic_sphere_directions(eigenvalues, linear):
    """Stationary maximizers of a diagonal quadratic on the unit sphere.

    This small algebraic relaxation only proposes directions; full FY score
    retraction and objective evaluation remain authoritative.
    """
    top = float(eigenvalues[-1])
    gap = top - eigenvalues
    top_space = gap <= max(1e-14, abs(top)*1e-10)
    lower = ~top_space
    z = np.zeros_like(linear)
    z[lower] = linear[lower] / gap[lower]
    if np.linalg.norm(linear[top_space]) <= 1e-12 and z @ z <= 1.:
        extra = np.sqrt(max(0., 1.-z @ z))
        index = int(np.flatnonzero(top_space)[-1])
        a, b = z.copy(), z.copy()
        a[index], b[index] = extra, -extra
        return (a, b)
    low = top
    high = top + max(float(np.linalg.norm(linear)), 1e-12)
    multiplier = high
    for _ in range(40):
        denominator = np.maximum(multiplier-eigenvalues, 1e-30)
        z = linear/denominator
        norm = np.linalg.norm(z)
        if abs(norm-1.) <= 1e-11:
            break
        if norm > 1.:
            low = multiplier
        else:
            high = multiplier
        # The secular equation is monotone. Safeguarded Newton normally needs
        # only a few evaluations; a bracket retains the difficult near-hard case.
        candidate = multiplier+(norm-1.)*norm/np.sum(z*z/denominator)
        multiplier = candidate if low < candidate < high else (low+high)/2
    z = linear/np.maximum(multiplier-eigenvalues, 1e-30)
    z /= np.linalg.norm(z)
    return (z,)


def adaptive_price(uncertainty: FYSet, decision, directions, seconds, *, starts=(),
                   tolerance=1e-6, max_nodes=32, max_depth=8, geometry_cache=None,
                   warm_rays=False, quadratic_support=False, objective="regret") -> PricingResult:
    """Best-first ascent, with one guaranteed breadth insertion per three nodes.

    Polar retraction maps a proposed direction to the full-score boundary.
    On a smooth cell pair, g - (g'delta)/(s'delta) s is its pulled-back
    loss gradient. H preconditions this gradient. Backtracking accepts only
    actual objective gains, including when the step crosses a cell boundary.
    """
    if objective not in {"regret", "negative_utility"}:
        raise ValueError("unknown pricing objective")
    # A linear loss has zero objective curvature: the existing ellipsoid
    # support step below is its exact local quadratic-region proposal.
    quadratic_support = quadratic_support and objective == "regret"
    started = perf_counter()
    w = np.asarray(decision)
    phi = uncertainty.oracle.psi(w)
    candidates, values, frontier = [], [], []
    seen, serial = set(), 0
    consumed, expanded, accepted, backtracks = 0, 0, 0, 0
    gains = []
    support_steps = 0
    quadratic_steps = 0
    quadratic_candidates = {}
    geometry_cache = {} if geometry_cache is None else geometry_cache

    def insert(theta, depth=0):
        nonlocal serial
        theta = np.asarray(theta)
        key = tuple(np.round(theta, 12))
        if key in seen:
            return
        seen.add(key)
        point = uncertainty.oracle.evaluate(theta)
        value = float((point.value if objective == "regret" else 0.) + phi - theta @ w)
        candidates.append(theta)
        values.append(value)
        serial += 1
        heapq.heappush(frontier, (-value, serial, depth, theta))

    insert(uncertainty.center)
    # Keep separate basin seeds even when their present objective is smaller.
    for theta in starts:
        insert(theta)
    directions = list(directions)
    while perf_counter() - started < seconds and expanded < max_nodes:
        if consumed < len(directions) and (expanded % 3 == 0 or not frontier):
            insert(uncertainty.radial_boundary(directions[consumed], use_bracket_geometry=warm_rays))
            consumed += 1
        if not frontier:
            break
        negative_value, _, depth, theta = heapq.heappop(frontier)
        expanded += 1
        if depth >= max_depth:
            continue
        delta = theta - uncertainty.center
        radius = np.linalg.norm(delta)
        if radius <= 1e-12:
            continue
        score, normal, hessian = uncertainty.score_geometry(theta)
        true = uncertainty.oracle.evaluate(theta)
        reflected = uncertainty.oracle.evaluate((uncertainty.lam * uncertainty.center - theta) / (uncertainty.lam - 1))
        g = true.decision - w if objective == "regret" else -w
        old_value = -negative_value
        pair = (true.cell.states, reflected.cell.states)
        if pair not in geometry_cache:
            eigenvalues, eigenvectors = np.linalg.eigh(hessian)
            positive = eigenvalues > max(1e-12, eigenvalues[-1] * 1e-10)
            # A bounded ellipsoid on the zero-sum gauge needs rank d-1.
            geometry_cache[pair] = ((eigenvectors[:, positive] / eigenvalues[positive]) @ eigenvectors[:, positive].T
                                    if positive.sum() == len(theta) - 1 else None)
            if quadratic_support and geometry_cache[pair] is not None:
                E = eigenvectors[:,positive]/np.sqrt(eigenvalues[positive])
                curvature, rotation = np.linalg.eigh(E.T @ true.cell.F @ E)
                geometry_cache[(pair,"quadratic_support")] = (E @ rotation,np.maximum(curvature,0.))
        inverse = geometry_cache[pair]
        if inverse is not None:
            shifted_center = theta - inverse @ normal
            allowance = uncertainty.eta - score + .5 * float(normal @ inverse @ normal)
            if quadratic_support and allowance > 0:
                if pair not in quadratic_candidates:
                    spectral_key = (pair, "quadratic_support")
                    if spectral_key not in geometry_cache:
                        ev, vectors = np.linalg.eigh(hessian)
                        positive = ev > max(1e-12, ev[-1]*1e-10)
                        E = vectors[:,positive]/np.sqrt(ev[positive])
                        curvature, rotation = np.linalg.eigh(E.T @ true.cell.F @ E)
                        geometry_cache[spectral_key] = (E @ rotation, np.maximum(curvature, 0.))
                    E, curvature = geometry_cache[spectral_key]
                    scale = np.sqrt(2*allowance)
                    linear = scale * E.T @ (true.cell.F @ shifted_center + true.cell.f - w)
                    proposals = []
                    for z in _quadratic_sphere_directions(2*allowance*curvature, linear):
                        target = shifted_center + scale * (E @ z)
                        proposal = uncertainty.radial_boundary(target-uncertainty.center,
                            initial_radius=float(np.linalg.norm(target-uncertainty.center)), use_bracket_geometry=True)
                        point = uncertainty.oracle.evaluate(proposal)
                        proposals.append((proposal,float(point.value+phi-proposal@w)))
                    # For a fixed w, the same cell pair defines the same complete
                    # quadratic proposal. Reset this cache at each pricing call.
                    quadratic_candidates[pair] = proposals
                accepted_quadratic = False
                for proposal,value in quadratic_candidates[pair]:
                    gain = value-old_value
                    if gain > tolerance*.05:
                        insert(proposal,depth+1)
                        accepted += 1
                        quadratic_steps += 1
                        gains.append(gain)
                        accepted_quadratic = True
                if accepted_quadratic:
                    continue
            support_direction = inverse @ g
            support_norm = float(g @ support_direction)
            if allowance > 0 and support_norm > 1e-20:
                target = shifted_center + np.sqrt(2 * allowance / support_norm) * support_direction
                proposal = uncertainty.radial_boundary(
                    target - uncertainty.center,
                    initial_radius=float(np.linalg.norm(target - uncertainty.center)) if warm_rays else None,
                    use_bracket_geometry=warm_rays)
                point = uncertainty.oracle.evaluate(proposal)
                gain = float((point.value if objective == "regret" else 0.) + phi - proposal @ w) - old_value
                if gain > tolerance * .05:
                    insert(proposal, depth + 1)
                    accepted += 1
                    support_steps += 1
                    gains.append(gain)
                    continue
        denominator = float(normal @ delta)
        if denominator <= 1e-14:
            continue
        pulled = g - (float(g @ delta) / denominator) * normal
        tangent = uncertainty.oracle.H @ pulled
        tangent -= tangent.mean()
        norm = np.linalg.norm(tangent)
        slope = float(pulled @ tangent)
        if norm <= 1e-14 or slope <= 1e-18:
            continue
        # Unit initial angular displacement; Armijo tests the full objective.
        step = radius / norm
        if step * slope <= tolerance * .05:
            continue
        for _ in range(6):
            if perf_counter() - started >= seconds:
                break
            proposal = uncertainty.radial_boundary(
                delta + step * tangent, initial_radius=radius if warm_rays else None,
                use_bracket_geometry=warm_rays)
            point = uncertainty.oracle.evaluate(proposal)
            value = float((point.value if objective == "regret" else 0.) + phi - proposal @ w)
            gain = value - old_value
            if gain >= max(tolerance * .05, 1e-4 * step * slope):
                insert(proposal, depth + 1)
                accepted += 1
                gains.append(gain)
                break
            backtracks += 1
            step *= .5
    best = int(np.argmax(values))
    return PricingResult(candidates[best], values[best], None, uncertainty.score(candidates[best]),
                         SolutionQuality.HEURISTIC_UNCERTIFIED,
                         TerminationReason.TIME_LIMIT if perf_counter() - started >= seconds else TerminationReason.ITERATION_LIMIT,
                         perf_counter() - started, candidates,
                         {"method": "adaptive_boundary", "directions": consumed, "nodes": expanded,
                          "accepted_steps": accepted, "backtracks": backtracks,
                          "ellipsoid_support_steps": support_steps,
                          "quadratic_support_steps": quadratic_steps,
                          "warm_rays": warm_rays,
                          "minimum_accepted_gain": min(gains) if gains else None, "qcp_calls": 0})
