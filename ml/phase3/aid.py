"""Exact class-specific AID equation; raw weights and derived probabilities remain separate."""

from __future__ import annotations

import numpy as np
import pandas as pd


def class_weights(scores: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute median, exp(-abs(score-median)), and separate class-normalized probabilities."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite score vector")
    ordered = np.sort(values)
    middle = len(values) // 2
    median = float(ordered[middle] if len(values) % 2 else ordered[middle - 1] / 2 + ordered[middle] / 2)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        distances = np.abs(values - median)
        weights = np.exp(-distances)
        probabilities = weights / weights.sum()
    if (
        not np.isfinite(distances).all()
        or not np.isfinite(weights).all()
        or (weights <= 0).any()
        or not np.isfinite(probabilities).all()
        or (probabilities <= 0).any()
    ):
        bad = np.where(~np.isfinite(distances) | (weights <= 0) | (probabilities <= 0))[0]
        raise ValueError(f"AID numerical failure: indices={bad.tolist()}, distances={distances[bad].tolist()}")
    if not np.isclose(probabilities.sum(), 1, rtol=1e-13, atol=1e-15):
        raise ValueError("Invalid probability sum")
    return median, weights, probabilities


def aid_table(scores: pd.DataFrame, expected: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate keyed score membership before applying the exact formula independently per class."""
    if len(scores) == 0 or scores.image.duplicated().any() or expected.image.duplicated().any():
        raise ValueError("Duplicate score or expected image IDs")
    left = scores.sort_values("image").reset_index(drop=True)
    right = expected.sort_values("image").reset_index(drop=True)
    if not left[["image", "class"]].equals(right[["image", "class"]]):
        raise ValueError("Missing/extra scores or image-label mismatch")
    result = left.copy()
    stats = {}
    for name, indices in result.groupby("class").groups.items():
        values = result.loc[indices, "raw_score"].to_numpy(dtype=np.float64)
        median, raw, probability = class_weights(values)
        result.loc[indices, "class_median"] = median
        result.loc[indices, "raw_AID_weight"] = raw
        result.loc[indices, "sampling_probability"] = probability
        stats[str(name)] = {
            "count": len(values),
            "median": median,
            "score_quantiles": np.quantile(values, [0, 0.25, 0.5, 0.75, 1]).tolist(),
            "score_std_diagnostic_only": float(np.std(values)),
            "weight_min": float(raw.min()),
            "weight_max": float(raw.max()),
            "weight_sum": float(raw.sum()),
            "probability_sum": float(probability.sum()),
        }
    return result, stats
