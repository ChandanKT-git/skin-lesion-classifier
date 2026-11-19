"""Agreement and geometry measurements, never reference-mask accuracy."""
from __future__ import annotations

import numpy as np

from ml.audit_diagnostics import topology


def agreement(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    intersection = np.count_nonzero(a.astype(bool) & b.astype(bool))
    union = np.count_nonzero(a.astype(bool) | b.astype(bool))
    total = np.count_nonzero(a) + np.count_nonzero(b)
    return {"iou": float(intersection / union) if union else 1.0,
            "dice": float(2 * intersection / total) if total else 1.0,
            "changed_pixel_fraction": float(np.mean(a != b))}


def measurements(a: np.ndarray, b: np.ndarray, exact_b: np.ndarray) -> dict:
    result = {"a_b_" + key: value for key, value in agreement(a, b).items()}
    for name, mask in (("a", a), ("b", b), ("b_exact_post", exact_b)):
        result.update({name + "_" + key: value for key, value in topology(mask).items()})
        result[name + "_foreground_pixels"] = int(mask.sum())
        result[name + "_foreground_percent"] = float(mask.mean() * 100)
    result["coverage_difference_percentage_points"] = float((b.mean() - a.mean()) * 100)
    result.update({"b_post_only_" + key: value for key, value in agreement(b, exact_b).items()})
    return result
