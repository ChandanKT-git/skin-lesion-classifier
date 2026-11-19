"""Binary lesion-mask postprocessing, validation, statistics, and mask preview grids."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def threshold_logits(logits: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    """Resize one-channel SAM logits and threshold at zero into binary uint8 masks."""
    if logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError(f"expected SAM logits shaped (N, 1, H, W), got {tuple(logits.shape)}")
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError(f"mask output dimensions must be positive, got {size}")
    resized = F.interpolate(logits.float(), size=size, mode="bilinear", align_corners=False)
    return (resized[:, 0] > 0).to(torch.uint8).cpu().numpy()


def validate_masks(masks: np.ndarray, expected_shape: tuple[int, ...] | None = None) -> None:
    """Raise on invalid mask rank, requested shape mismatch, or values outside binary {0,1}."""
    if masks.ndim not in (2, 3):
        raise ValueError(f"masks must be (H,W) or (N,H,W), got {masks.shape}")
    if expected_shape is not None and masks.shape != expected_shape:
        raise ValueError(f"mask shape {masks.shape} does not match expected {expected_shape}")
    if masks.dtype not in (np.dtype(bool), np.dtype(np.uint8)):
        raise TypeError(f"masks must have bool or uint8 dtype, got {masks.dtype}")
    if masks.size and np.any(masks > 1):
        raise ValueError("masks must be binary with foreground=1 and background=0")


def mask_statistics(masks: np.ndarray, chunk_size: int = 512) -> dict[str, float | int]:
    """Validate a mask cache in bounded batches and summarize foreground coverage and extremes."""
    if masks.ndim != 3:
        raise ValueError(f"mask cache must be (N,H,W), got {masks.shape}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    n, height, width = masks.shape
    if height < 1 or width < 1:
        raise ValueError(f"mask spatial dimensions must be positive, got {masks.shape}")
    fractions = np.empty(n, dtype=np.float32)
    pixels_per_mask = height * width
    for start in range(0, n, chunk_size):
        batch = masks[start: start + chunk_size]
        validate_masks(batch)
        fractions[start: start + len(batch)] = np.count_nonzero(batch, axis=(1, 2)) / pixels_per_mask
    if not n:
        return {"image_count": 0, "empty_mask_count": 0, "full_mask_count": 0,
                "mean_foreground_fraction": 0.0, "min_foreground_fraction": 0.0,
                "max_foreground_fraction": 0.0}
    return {
        "image_count": n,
        "empty_mask_count": int(np.count_nonzero(fractions == 0)),
        "full_mask_count": int(np.count_nonzero(fractions == 1)),
        "mean_foreground_fraction": float(fractions.mean()),
        "min_foreground_fraction": float(fractions.min()),
        "max_foreground_fraction": float(fractions.max()),
    }
