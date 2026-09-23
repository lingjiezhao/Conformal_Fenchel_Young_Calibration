"""Train-only ridge fitting, tune-only selection and a frozen risk scale."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def _readonly(value: np.ndarray) -> np.ndarray:
    result = np.array(value, dtype=float, copy=True)
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class FrozenRidge:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    ridge: float
    tune_mse: tuple[tuple[float, float], ...]
    train_rows: int
    tune_rows: int

    def transform(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != len(self.feature_mean) or not np.isfinite(features).all():
            raise ValueError("features must be a finite matrix with the fitted feature dimension")
        return (features - self.feature_mean) / self.feature_scale

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.transform(features) @ self.coefficients.T + self.intercept

    def manifest(self) -> dict:
        return {
            "kind": "multi_output_ridge", "ridge": self.ridge,
            "fit_split": "train", "standardizer_fit_split": "train", "selection_split": "tune",
            "train_rows": self.train_rows, "tune_rows": self.tune_rows,
            "tune_mse": [{"ridge": a, "mse": e} for a, e in self.tune_mse],
            "feature_mean": self.feature_mean.tolist(), "feature_scale": self.feature_scale.tolist(),
            "coefficients": self.coefficients.tolist(), "intercept": self.intercept.tolist(),
        }


def fit_ridge(
    train_features: np.ndarray, train_returns: np.ndarray,
    tune_features: np.ndarray, tune_returns: np.ndarray,
    ridge_grid: Sequence[float],
) -> FrozenRidge:
    arrays = [np.asarray(a, dtype=float) for a in (train_features, train_returns, tune_features, tune_returns)]
    x, y, xt, yt = arrays
    if any(a.ndim != 2 or not len(a) or not np.isfinite(a).all() for a in arrays):
        raise ValueError("train and tune inputs must be nonempty finite matrices")
    if x.shape[0] != y.shape[0] or xt.shape[0] != yt.shape[0] or x.shape[1] != xt.shape[1] or y.shape[1] != yt.shape[1]:
        raise ValueError("train and tune dimensions do not agree")
    grid = tuple(float(a) for a in ridge_grid)
    if not grid or any(not np.isfinite(a) or a <= 0 for a in grid) or tuple(sorted(set(grid))) != grid:
        raise ValueError("ridge grid must be positive, finite, unique and increasing")
    scaler = StandardScaler().fit(x)
    xs, xst = scaler.transform(x), scaler.transform(xt)
    candidates, errors = [], []
    for alpha in grid:
        fitted = Ridge(alpha=alpha, fit_intercept=True, solver="svd").fit(xs, y)
        candidates.append(fitted)
        errors.append(float(np.mean((fitted.predict(xst) - yt) ** 2)))
    selected = int(np.argmin(errors))  # Sorted grid fixes the smallest-ridge tie rule.
    model = candidates[selected]
    return FrozenRidge(
        _readonly(scaler.mean_), _readonly(scaler.scale_), _readonly(model.coef_), _readonly(model.intercept_),
        grid[selected], tuple(zip(grid, errors, strict=True)), len(x), len(xt),
    )


def risk_scale(tune_predictions: np.ndarray, covariance: np.ndarray, ratio: float = .25) -> dict:
    predictions, Q = np.asarray(tune_predictions, dtype=float), np.asarray(covariance, dtype=float)
    if predictions.ndim != 2 or not len(predictions) or Q.shape != (predictions.shape[1],) * 2:
        raise ValueError("risk scale needs tune predictions and a matching covariance")
    if not np.isfinite(predictions).all() or not np.isfinite(Q).all() or not np.isfinite(ratio) or ratio <= 0:
        raise ValueError("risk scale inputs must be finite and ratio positive")
    equal = np.full(predictions.shape[1], 1 / predictions.shape[1])
    numerator = 2 * float(np.median(np.abs(predictions @ equal)))
    denominator = max(float(equal @ Q @ equal), 1e-12)
    rho0 = numerator / denominator
    if rho0 <= 0:
        raise ValueError("zero tune prediction scale gives rho=0; the strictly convex protocol is undefined")
    return {"rho0": rho0, "rho_ratio": ratio, "rho": ratio * rho0,
            "numerator": numerator, "denominator": denominator, "selection_split": "tune"}
