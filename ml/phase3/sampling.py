"""Downstream head-once and classwise AID replacement draws; distinct from SSL cycling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.phase3.config import CLASS_NAMES, TAILS
from ml.phase3.partitions import Partition


def sample_epoch(
    weights: pd.DataFrame, nv_ids: list[str], partition: Partition, seed: int, epoch: int = 0, replacement: bool = True
) -> pd.DataFrame:
    """Sample IDs only; validate all joins and retain each permitted head ID once."""
    partition.select(nv_ids, "NV")
    if weights.image.duplicated().any() or len(nv_ids) == 0 or epoch < 0:
        raise ValueError("Duplicate weights, empty head or invalid epoch")
    selected = partition.select(weights.image.tolist())
    labels = selected.set_index("image")["class"]
    if not weights["class"].eq(weights.image.map(labels)).all() or set(weights["class"]) != set(TAILS):
        raise ValueError("Missing tail class or class/image mismatch")
    rows = [{"image": image_id, "class": "NV"} for image_id in nv_ids]
    for name in TAILS:
        table = weights.loc[weights["class"].eq(name)].sort_values("image")
        raw = table.raw_AID_weight.to_numpy(dtype=np.float64)
        p = table.sampling_probability.to_numpy(dtype=np.float64)
        if (
            not np.isfinite(raw).all()
            or not np.isfinite(p).all()
            or (raw <= 0).any()
            or (p <= 0).any()
            or not np.isclose(p.sum(), 1, rtol=1e-13, atol=1e-15)
            or not np.allclose(p, raw / raw.sum(), rtol=1e-13, atol=1e-15)
        ):
            raise ValueError("Invalid raw weights/probabilities")
        if not replacement and len(nv_ids) > len(table):
            raise ValueError("Insufficient unique tail images without replacement")
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, partition.outer_fold, epoch, CLASS_NAMES.index(name)])
        )
        chosen = rng.choice(table.image.to_numpy(), size=len(nv_ids), replace=replacement, p=p)
        rows.extend({"image": str(image_id), "class": name} for image_id in chosen)
    rng = np.random.default_rng(np.random.SeedSequence([seed, partition.outer_fold, epoch, 0]))
    result = pd.DataFrame(rows).iloc[rng.permutation(len(rows))].reset_index(drop=True)
    result["draw_position"] = np.arange(len(result))
    result["outer_fold"] = partition.outer_fold
    return result
