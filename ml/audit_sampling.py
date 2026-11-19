"""Reproducible visual-audit selection using image proxies, not clinical lesion labels."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ml.segmentation import otsu_box


def candidates(labels: pd.DataFrame, seed: int, per_class: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for _, group in labels.groupby("label", sort=True):
        group = group.sort_values("image")
        indices = np.sort(rng.choice(len(group), min(per_class, len(group)), replace=False))
        rows.append(group.iloc[indices])
    return pd.concat(rows, ignore_index=True)


def appearance(image: np.ndarray) -> dict[str, float]:
    """Cheap candidate-ranking proxies; these do not measure true lesion size or shape."""
    box = otsu_box(image, 0.1)
    gray = image.mean(-1)
    height, width = gray.shape
    crop = gray[height // 10:height * 9 // 10, width // 10:width * 9 // 10]
    dark = crop < np.median(crop)
    padded = np.pad(dark, 1)
    perimeter = np.count_nonzero(padded[1:] != padded[:-1]) + np.count_nonzero(padded[:, 1:] != padded[:, :-1])
    return {"box_area_fraction": float((box[2] - box[0]) * (box[3] - box[1]) / (height * width)),
            "darkness": float(np.percentile(crop, 10)),
            "contrast": float(np.percentile(crop, 90) - np.percentile(crop, 10)),
            "irregularity_proxy": float(perimeter ** 2 / max(int(dark.sum()), 1))}


def select_examples(pool: pd.DataFrame, images: np.ndarray, seed: int) -> pd.DataFrame:
    if len(pool) != len(images):
        raise ValueError("candidate table and images must have the same length")
    pool = pd.concat([pool.reset_index(drop=True), pd.DataFrame([appearance(image) for image in images])], axis=1)
    criteria = [("small_proxy", "box_area_fraction", True), ("large_proxy", "box_area_fraction", False),
                ("irregular_proxy", "irregularity_proxy", False), ("dark_proxy", "darkness", True),
                ("low_contrast_proxy", "contrast", True)]
    rows = []
    rng = np.random.default_rng(seed)
    for _, group in pool.groupby("label", sort=True):
        remaining = group.copy()
        for reason, column, ascending in criteria:
            if remaining.empty:
                break
            index = remaining.sort_values([column, "image"], ascending=[ascending, True]).index[0]
            rows.append(remaining.loc[index].to_dict() | {"selection_reason": reason})
            remaining = remaining.drop(index)
        for offset, index in enumerate(rng.permutation(remaining.index)[:2]):
            rows.append(remaining.loc[index].to_dict() | {"selection_reason": f"random_{offset + 1}"})
    return pd.DataFrame(rows)
