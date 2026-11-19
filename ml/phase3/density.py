"""Full Ledoit-Wolf GDE on per-image L2-normalized features; raw Cholesky distances."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.covariance import LedoitWolf


def normalize_features(features: np.ndarray) -> np.ndarray:
    """Normalize each image independently in float64; reject zero/nonfinite norms."""
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid feature matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(values, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError("Zero/nonfinite feature norm")
    return values / norms


def covariance_factor(covariance: np.ndarray) -> np.ndarray:
    """Require finite symmetric SPD covariance; no ridge, clipping or fallback."""
    cov = np.asarray(covariance, dtype=np.float64)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or not np.isfinite(cov).all():
        raise ValueError("Invalid covariance shape/values")
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-12):
        raise ValueError("Nonsymmetric covariance")
    try:
        factor = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Covariance is not strictly positive definite") from exc
    if not np.isfinite(factor).all() or (np.diag(factor) <= 0).any():
        raise ValueError("Invalid Cholesky factor")
    if not np.allclose(factor @ factor.T, cov, rtol=1e-10, atol=1e-12):
        raise ValueError("Cholesky reconstruction failure")
    return factor


@dataclass(frozen=True)
class Gaussian:
    mean: np.ndarray
    covariance: np.ndarray
    cholesky: np.ndarray
    shrinkage: float
    count: int

    @classmethod
    def fit(cls, features: np.ndarray) -> Gaussian:
        values = normalize_features(features)
        if len(values) < 2:
            raise ValueError("At least two fit samples required")
        estimator = LedoitWolf(assume_centered=False, store_precision=False, block_size=1000).fit(values)
        covariance = np.asarray(estimator.covariance_, dtype=np.float64)
        factor = covariance_factor(covariance)
        shrinkage = float(estimator.shrinkage_)
        if not 0 <= shrinkage <= 1 or not np.isfinite(estimator.location_).all():
            raise ValueError("Invalid Gaussian parameters")
        return cls(estimator.location_, covariance, factor, shrinkage, len(values))

    def score(self, features: np.ndarray, chunk: int = 256) -> np.ndarray:
        """Raw square-root Mahalanobis distance on the same normalized representation."""
        values = normalize_features(features)
        if values.shape[1:] != self.mean.shape or not np.isfinite(self.mean).all() or chunk < 1:
            raise ValueError("Query/density dimensions or values invalid")
        if (
            self.cholesky.shape != self.covariance.shape
            or not np.isfinite(self.cholesky).all()
            or (np.diag(self.cholesky) <= 0).any()
        ):
            raise ValueError("Invalid scoring factor")
        output = []
        for start in range(0, len(values), chunk):
            solved = solve_triangular(self.cholesky, (values[start : start + chunk] - self.mean).T, lower=True)
            output.append(np.linalg.norm(solved, axis=0))
        scores = np.concatenate(output)
        if not np.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("Nonfinite/negative raw anomaly score")
        return scores

    def save(self, path: Path) -> None:
        np.savez(
            path,
            mean=self.mean,
            covariance=self.covariance,
            cholesky=self.cholesky,
            shrinkage=self.shrinkage,
            count=self.count,
        )

    @classmethod
    def load(cls, path: Path) -> Gaussian:
        with np.load(path, allow_pickle=False) as state:
            factor = covariance_factor(state["covariance"])
            if not np.array_equal(factor, state["cholesky"]):
                raise ValueError("Persisted Cholesky mismatch")
            result = cls(state["mean"], state["covariance"], factor, float(state["shrinkage"]), int(state["count"]))
        if (
            not np.isfinite(result.mean).all()
            or result.mean.shape != (factor.shape[0],)
            or not 0 <= result.shrinkage <= 1
            or result.count < 2
        ):
            raise ValueError("Invalid persisted density")
        return result
