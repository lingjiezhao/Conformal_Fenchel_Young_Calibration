"""Train-only contextual Box and KNN geometries from solver notes T20/T21."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors

from .prediction import FrozenRidge
from .reproducibility import SeedRegistry


@dataclass
class LocalEllipsoid:
    center: np.ndarray
    covariance: np.ndarray
    neighbor_indices: np.ndarray
    shrinkage: float

    def score(self, theta):
        residual = np.asarray(theta)-self.center
        whitened = np.linalg.solve(np.linalg.cholesky(self.covariance), residual)
        return float(np.linalg.norm(whitened))

    def manifest(self):
        return {"center": self.center.tolist(), "covariance": self.covariance.tolist(),
                "neighbor_indices": self.neighbor_indices.tolist(),
                "shrinkage": self.shrinkage, "numerical_covariance_repair": 0.}


@dataclass
class ContextualBaselines:
    predictor: FrozenRidge
    scale_models: tuple
    scale_floor: float
    neighbor_model: NearestNeighbors
    train_returns: np.ndarray
    fit_manifest: dict

    def box_scales(self, features):
        standardized = self.predictor.transform(features)
        scales = np.column_stack([model.predict(standardized) for model in self.scale_models])
        return np.maximum(scales, self.scale_floor)

    def ellipsoids(self, features):
        standardized = self.predictor.transform(features)
        indices = self.neighbor_model.kneighbors(standardized, return_distance=False)
        result = []
        for selected in indices:
            fitted = LedoitWolf(assume_centered=False, store_precision=False).fit(self.train_returns[selected])
            covariance = (fitted.covariance_+fitted.covariance_.T)/2
            # The configured shrinkage covariance must be SPD. No silent ridge
            # or fallback changes the calibrated score if a fit is degenerate.
            np.linalg.cholesky(covariance)
            result.append(LocalEllipsoid(fitted.location_.copy(), covariance, selected.copy(),
                                         float(fitted.shrinkage_)))
        return result


def fit_contextual_baselines(predictor, train_features, train_returns,
                            method_config, master_seed, stream_prefix):
    started = perf_counter()
    x, y = np.asarray(train_features), np.asarray(train_returns)
    box, knn = method_config["contextual_box_ro"], method_config["knn_ellipsoid_ro"]
    if len(y) < knn["neighbors"]:
        raise ValueError("training sample is smaller than the configured KNN neighborhood")
    standardized = predictor.transform(x)
    residuals = np.abs(y-predictor.predict(x))
    names = [f"{stream_prefix}.box.asset{j}" for j in range(y.shape[1])]
    registry = SeedRegistry.with_streams(master_seed, names)
    seeds, models = [], []
    for j, name in enumerate(names):
        seed = registry.uint64_seed(name) % (2**32)
        model = GradientBoostingRegressor(
            loss=box["loss"], alpha=box["alpha"], n_estimators=box["n_estimators"],
            max_depth=box["max_depth"], random_state=seed).fit(standardized, residuals[:, j])
        models.append(model)
        seeds.append(seed)
    neighbors = NearestNeighbors(n_neighbors=knn["neighbors"], algorithm="brute",
                                 metric="euclidean", n_jobs=1).fit(standardized)
    report = {"fit_split": "train", "train_rows": len(x),
              "feature_standardization": "shared train-fitted ridge scaler",
              "box": {"target": "in_sample_absolute_residual", "parameters": box,
                      "asset_random_states": seeds},
              "knn": {"parameters": knn, "center": "local training-return mean",
                      "neighbor_algorithm": "brute", "metric": "euclidean",
                      "covariance_assume_centered": False},
              "fit_seconds": perf_counter()-started}
    return ContextualBaselines(predictor, tuple(models), box["scale_floor"], neighbors, y.copy(), report)


def box_scores(returns, centers, scales):
    return np.max(np.abs(np.asarray(returns)-centers)/scales, axis=1)
