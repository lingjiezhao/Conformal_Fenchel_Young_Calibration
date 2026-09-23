"""Exact split-conformal calibration by an empirical order statistic.

The implementation deliberately does not call a sample-quantile routine: those
routines commonly interpolate between adjacent scores, whereas split conformal
requires a specific (possibly augmented) order statistic.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class SplitConformalCalibration:
    """Result of calibrating one split-conformal threshold.

    ``rank`` is one-indexed and is computed as
    ``ceil((n_calibration + 1) * (1 - alpha))``.  ``finite_rank_target`` is
    ``rank / (n_calibration + 1)``, the finite-sample rank level actually used;
    it is generally a little larger than the nominal ``1 - alpha`` target.

    If ``rank == n_calibration + 1``, the augmented order statistic is the
    conventional extra ``+infinity`` value, so ``threshold`` is ``+infinity``.
    Calibration-score ties are retained and are not randomized.
    """

    alpha: float
    n_calibration: int
    rank: int
    threshold: float
    finite_rank_target: float

    @property
    def nominal_coverage(self) -> float:
        """Return the requested marginal coverage level ``1 - alpha``."""

        return 1.0 - self.alpha

    @property
    def is_vacuous(self) -> bool:
        """Whether the threshold is +infinity, including an observed infinity."""

        return self.threshold == math.inf


def exact_split_conformal(
    calibration_scores: Any,
    alpha: Real,
) -> SplitConformalCalibration:
    """Compute the exact split-conformal threshold without interpolation.

    Parameters
    ----------
    calibration_scores:
        A nonempty one-dimensional numeric array-like object. Extended-real
        values, including ``+infinity``, are allowed; NaNs are not.
    alpha:
        A finite scalar miscoverage level strictly between zero and one.

    Returns
    -------
    SplitConformalCalibration
        The one-indexed rank, selected threshold, and finite rank target.

    Raises
    ------
    ValueError
        If ``alpha`` is invalid, scores are empty or not one-dimensional, score
        conversion fails, or any score is NaN.
    """

    alpha_value = _validate_alpha(alpha)
    scores = _validate_scores(calibration_scores)
    n_calibration = int(scores.size)

    rank = math.ceil((n_calibration + 1) * (1.0 - alpha_value))
    if rank == n_calibration + 1:
        threshold = math.inf
    else:
        # np.partition selects an actual observed order statistic and therefore
        # preserves the required non-interpolated semantics in the presence of
        # ties and infinite values.
        threshold = float(np.partition(scores, rank - 1)[rank - 1])

    return SplitConformalCalibration(
        alpha=alpha_value,
        n_calibration=n_calibration,
        rank=rank,
        threshold=threshold,
        finite_rank_target=rank / (n_calibration + 1),
    )


def _validate_alpha(alpha: Real) -> float:
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, Real):
        raise ValueError("alpha must be a finite real scalar strictly between zero and one")
    alpha_value = float(alpha)
    if not math.isfinite(alpha_value) or not 0.0 < alpha_value < 1.0:
        raise ValueError("alpha must be a finite real scalar strictly between zero and one")
    return alpha_value


def _validate_scores(calibration_scores: Any) -> np.ndarray:
    try:
        raw_scores = np.asarray(calibration_scores)
    except (TypeError, ValueError) as exc:
        raise ValueError("calibration_scores must be a one-dimensional numeric array") from exc

    if raw_scores.ndim != 1:
        raise ValueError("calibration_scores must be one-dimensional")
    if raw_scores.size == 0:
        raise ValueError("calibration_scores must contain at least one score")
    if np.iscomplexobj(raw_scores):
        raise ValueError("calibration_scores must be real-valued")

    try:
        scores = raw_scores.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("calibration_scores must be numeric") from exc

    if np.isnan(scores).any():
        raise ValueError("calibration_scores must not contain NaN")
    return scores
