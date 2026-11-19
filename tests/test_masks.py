from __future__ import annotations

import numpy as np
import pytest
import torch

from ml.background import extract_background, save_grid
from ml.masks import mask_statistics, threshold_logits, validate_masks


def test_threshold_logits_resizes_and_returns_binary_uint8() -> None:
    logits = torch.tensor([[[[-1.0, 1.0], [-1.0, 1.0]]]])
    masks = threshold_logits(logits, (4, 4))
    assert masks.shape == (1, 4, 4)
    assert masks.dtype == np.uint8
    assert set(np.unique(masks)) == {0, 1}
    assert masks[0, :, :2].sum() == 0
    assert masks[0, :, 2:].sum() == 8


def test_mask_validation_catches_bad_shape_dtype_and_nonbinary_values() -> None:
    valid = np.zeros((2, 4, 5), dtype=np.uint8)
    validate_masks(valid, (2, 4, 5))
    with pytest.raises(ValueError, match="does not match expected"):
        validate_masks(valid, (2, 5, 4))
    with pytest.raises(TypeError, match="dtype"):
        validate_masks(valid.astype(np.float32))
    with pytest.raises(ValueError, match="binary"):
        validate_masks(np.full((1, 2, 2), 255, dtype=np.uint8))


def test_mask_statistics_reports_coverage_and_extreme_masks() -> None:
    masks = np.array([np.zeros((2, 2)), np.ones((2, 2)), [[0, 1], [0, 1]]], dtype=np.uint8)
    stats = mask_statistics(masks, chunk_size=2)
    assert stats == {
        "image_count": 3,
        "empty_mask_count": 1,
        "full_mask_count": 1,
        "mean_foreground_fraction": pytest.approx(0.5),
        "min_foreground_fraction": 0.0,
        "max_foreground_fraction": 1.0,
    }


def test_background_white_fills_foreground_and_preserves_every_other_pixel() -> None:
    images = np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3)
    masks = np.zeros((2, 3, 4), dtype=np.uint8)
    masks[0, 1, 2] = 1
    masks[1, 0, :] = 1
    result = extract_background(images, masks)
    assert result.shape == images.shape and result.dtype == images.dtype
    assert np.all(result[masks.astype(bool)] == 255)
    assert np.array_equal(result[~masks.astype(bool)], images[~masks.astype(bool)])
    assert np.array_equal(images, np.arange(2 * 3 * 4 * 3, dtype=np.uint8).reshape(2, 3, 4, 3))


def test_background_rejects_misaligned_and_nonbinary_masks() -> None:
    images = np.zeros((2, 4, 5, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="does not match expected"):
        extract_background(images, np.zeros((2, 5, 4), dtype=np.uint8))
    with pytest.raises(ValueError, match="binary"):
        extract_background(images, np.full((2, 4, 5), 255, dtype=np.uint8))


def test_save_grid_rejects_empty_and_mismatched_rows(tmp_path) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        save_grid([], tmp_path / "empty.png")
    rows = [np.zeros((1, 4, 5, 3), dtype=np.uint8), np.zeros((1, 3, 5, 3), dtype=np.uint8)]
    with pytest.raises(ValueError, match="share the same"):
        save_grid(rows, tmp_path / "mismatch.png")
