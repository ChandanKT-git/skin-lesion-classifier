"""Construction and visualization of lesion-removed dermoscopy backgrounds."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ml.masks import validate_masks


def extract_background(images: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Create d_i by replacing lesion-mask pixels (foreground=1) with white, preserving all else."""
    if images.ndim not in (3, 4) or images.shape[-1] != 3 or images.dtype != np.uint8:
        raise ValueError(f"images must be uint8 RGB with shape (H,W,3) or (N,H,W,3), got {images.shape}")
    expected = images.shape[:-1]
    validate_masks(masks, expected)
    result = images.copy()
    result[masks.astype(bool, copy=False)] = 255
    return result


def save_grid(rows: list[np.ndarray], path: str | Path) -> None:
    """Save equally shaped NHWC uint8 RGB batches as horizontally arranged rows."""
    if not rows or any(row.ndim != 4 or row.shape[-1] != 3 or row.dtype != np.uint8 or len(row) == 0 for row in rows):
        raise ValueError("rows must be non-empty lists of non-empty NHWC uint8 RGB batches")
    shape = rows[0].shape[1:]
    if any(row.shape[1:] != shape for row in rows):
        raise ValueError("all grid images must share the same height, width, and channel shape")
    grid = np.concatenate([np.concatenate(list(row), axis=1) for row in rows], axis=0)
    Image.fromarray(grid).save(path)
