"""Global FY minimax-regret reference for a two-asset quadratic portfolio.

This independent reference does not call the portfolio pricing heuristics.
The score boundary is found from every scalar quadratic piece, and convexity
of regret in the return difference reduces pricing to the two endpoints.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExactTwoAssetFY:
    lower: float
    upper: float
    p: float
    value: float
    boundary_score_error: float
    pieces: int

    @property
    def decision(self):
        return np.array([self.p, 1.0 - self.p])


class TwoAssetQP:
    """J(w; theta) = theta @ w - w @ H @ w / 2, 0 <= w <= cap."""

    def __init__(self, H, cap=1.0):
        self.H = np.asarray(H, dtype=float)
        if (self.H.shape != (2, 2) or not np.isfinite(self.H).all()
                or not np.allclose(self.H, self.H.T)
                or np.linalg.eigvalsh(self.H).min() <= 0):
            raise ValueError("H must be a symmetric positive definite 2-by-2 matrix")
        if not 0.5 < cap <= 1:
            raise ValueError("a nonsingleton two-asset capped simplex requires 0.5 < cap <= 1")
        self.cap, self.lo, self.hi = float(cap), 1.0 - cap, float(cap)
        self.kappa = float(self.H[0, 0] - 2 * self.H[0, 1] + self.H[1, 1])
        self.b = float(self.H[0, 1] - self.H[1, 1])
        self.c = float(self.H[1, 1] / 2)

    def q(self, difference):
        return (np.asarray(difference) - self.b) / self.kappa

    def optimizer(self, difference):
        return np.clip(self.q(difference), self.lo, self.hi)

    def value(self, difference):
        """A((difference, 0)); the omitted common return cancels in regret."""
        q = self.q(difference)
        p = np.clip(q, self.lo, self.hi)
        return self.kappa * (q * p - 0.5 * p * p) - self.c

    def regret(self, difference, p):
        q = self.q(difference)
        optimum = np.clip(q, self.lo, self.hi)
        # Algebraically identical to A + psi - theta @ w, without cancellation
        # of the common return and the constant part of the quadratic penalty.
        return self.kappa * (optimum - p) * (q - 0.5 * (optimum + p))

    def _score_q(self, q, anchor, lam):
        reflected = (lam * anchor - q) / (lam - 1)
        true_p = np.clip(q, self.lo, self.hi)
        reflected_p = np.clip(reflected, self.lo, self.hi)
        return (lam - 1) * (reflected_p - true_p) * (reflected - 0.5 * (reflected_p + true_p))

    def score(self, difference, anchor, lam=2.0):
        if not np.isfinite(lam) or lam <= 1:
            raise ValueError("lambda must be finite and greater than one")
        return self.kappa * self._score_q(self.q(difference), self.q(anchor), lam)

    def worst_regret(self, result, p):
        return np.maximum(self.regret(result.lower, p), self.regret(result.upper, p))

    def _mean_clipped(self, lower, upper):
        """Integral of clip(q, lo, hi) / interval length (a stable A secant)."""
        if upper == lower:
            return float(np.clip(lower, self.lo, self.hi))
        value = 0.0
        end = min(upper, self.lo)
        if end > lower:
            value += (end - lower) * self.lo
        left, right = max(lower, self.lo), min(upper, self.hi)
        if right > left:
            value += (right - left) * (right + left) / 2
        start = max(lower, self.hi)
        if upper > start:
            value += (upper - start) * self.hi
        return float(np.clip(value / (upper - lower), self.lo, self.hi))

    def solve(self, anchor, eta, lam=2.0):
        if not np.isfinite([anchor, eta, lam]).all() or eta < 0 or lam <= 1:
            raise ValueError("finite anchor, eta >= 0 and lambda > 1 are required")
        a, level = float(self.q(anchor)), float(eta / self.kappa)
        knots = np.unique([self.lo, self.hi,
                           lam * a - (lam - 1) * self.lo,
                           lam * a - (lam - 1) * self.hi])
        if eta == 0:
            if a <= self.lo:
                lower, upper = a + (lam - 1) * (a - self.lo), self.lo
            elif a >= self.hi:
                lower, upper = self.hi, a + (lam - 1) * (a - self.hi)
            else:
                lower = upper = a
        else:
            roots = []
            bounds = np.r_[-np.inf, knots, np.inf]
            for left, right in zip(bounds[:-1], bounds[1:]):
                if np.isneginf(left):
                    x = right - max(1.0, abs(right))
                elif np.isposinf(right):
                    x = left + max(1.0, abs(left))
                else:
                    x = (left + right) / 2
                r = (lam * a - x) / (lam - 1)
                p, pr = np.clip(x, self.lo, self.hi), np.clip(r, self.lo, self.hi)
                free, reflected_free = self.lo < x < self.hi, self.lo < r < self.hi
                qa = 0.5 * ((lam + 1) * free + reflected_free / (lam - 1))
                qb = p - pr + lam * (x - a) * free
                qc = float(self._score_q(x, a, lam)) - level
                if qa == 0:
                    candidates = [] if qb == 0 else [x - qc / qb]
                else:
                    discriminant = qb * qb - 4 * qa * qc
                    rounding = 1e-13 * max(1.0, qb * qb, abs(4 * qa * qc))
                    if discriminant < -rounding:
                        continue
                    square_root = np.sqrt(max(0.0, discriminant))
                    t = -0.5 * (qb + np.copysign(square_root, qb))
                    candidates = [x - qb / (2 * qa)] if t == 0 else [x + t / qa, x + qc / t]
                for root in candidates:
                    tolerance = 1e-10 * max(1.0, abs(root))
                    if left - tolerance <= root <= right + tolerance:
                        root = float(np.clip(root, left, right))
                        if abs(self._score_q(root, a, lam) - level) <= 1e-8 * max(1.0, level):
                            roots.append(root)
            if len(roots) < 2:
                raise ArithmeticError("the complete scalar piece enumeration did not find both boundaries")
            lower, upper = min(roots), max(roots)
            if not lower < a < upper:
                raise ArithmeticError("positive-level interval does not contain its anchor")
        p = float(np.clip(a, self.lo, self.hi)) if eta == 0 else self._mean_clipped(lower, upper)
        d_lower, d_upper = self.b + self.kappa * lower, self.b + self.kappa * upper
        value = float(max(self.regret(d_lower, p), self.regret(d_upper, p)))
        boundary_error = max(abs(float(self.score(d_lower, anchor, lam)) - eta),
                             abs(float(self.score(d_upper, anchor, lam)) - eta))
        return ExactTwoAssetFY(float(d_lower), float(d_upper), p, value,
                               float(boundary_error), len(knots) + 1)
