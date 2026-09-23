"""Polynomial ridge prediction with a separate original-context scaler.

Contextual uncertainty baselines keep their original two-dimensional feature
metric when the shared return predictor gains nonlinear features.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .prediction import FrozenRidge, fit_ridge


@dataclass(frozen=True)
class FrozenPolynomialRidge:
    base: FrozenRidge
    polynomial: PolynomialFeatures
    context_mean: np.ndarray
    context_scale: np.ndarray

    @property
    def ridge(self):
        return self.base.ridge

    def transform(self, features):
        """Standardize original contexts for Box/KNN, without feature expansion."""
        features = np.asarray(features, dtype=float)
        if features.ndim != 2 or features.shape[1] != len(self.context_mean) or not np.isfinite(features).all():
            raise ValueError("invalid raw context matrix")
        return (features-self.context_mean)/self.context_scale

    def predict(self, features):
        self.transform(features)
        return self.base.predict(self.polynomial.transform(features))

    def manifest(self):
        return {**self.base.manifest(), "kind": "polynomial_multi_output_ridge",
                "selection_split": "fixed_supplied_penalty" if len(self.base.tune_mse) == 1 else "tune",
                "degree": int(self.polynomial.degree), "include_bias_feature": False,
                "feature_names": self.polynomial.get_feature_names_out(["z1", "z2"]).tolist(),
                "raw_context_mean": self.context_mean.tolist(), "raw_context_scale": self.context_scale.tolist(),
                "baseline_context_metric": "original train-standardized contexts; not polynomial features"}


def fit_polynomial_ridge(x, y, xt, yt, ridge_grid, degree):
    polynomial = PolynomialFeatures(degree=degree, include_bias=False).fit(x)
    raw_scaler = StandardScaler().fit(x)
    fitted = fit_ridge(polynomial.transform(x), y, polynomial.transform(xt), yt, ridge_grid)
    return FrozenPolynomialRidge(fitted, polynomial, raw_scaler.mean_.copy(), raw_scaler.scale_.copy())
