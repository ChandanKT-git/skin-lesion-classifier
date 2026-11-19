from __future__ import annotations

import numpy as np
import pytest

from ml.config import Config
from ml.masks import validate_masks
from ml.segmentation import load_medsam, otsu_box, segment


def test_otsu_prompt_bounds_dark_region_and_validates_margin() -> None:
    image = np.full((40, 60, 3), 220, dtype=np.uint8)
    image[12:28, 18:44] = 25
    assert np.array_equal(otsu_box(image, 0.1), np.array([18, 12, 44, 28], dtype=np.float32))
    with pytest.raises(ValueError, match="margin"):
        otsu_box(image, 0.5)
    with pytest.raises(ValueError, match="uint8 RGB"):
        otsu_box(image.astype(np.float32), 0.1)


@pytest.mark.parametrize("width", [48, 64])
def test_tiny_medsam_segment_is_batched_binary_and_deterministic(width: int) -> None:
    cfg = Config(tiny=True, sam_batch_size=2)
    images = np.full((3, 32, width, 3), 180, dtype=np.uint8)
    images[:, 8:24, 12:36] = 30
    model = load_medsam(cfg, "cpu")
    first = segment(model, images, cfg, "cpu")
    second = segment(model, images, cfg, "cpu")
    validate_masks(first, (3, 32, width))
    assert first.dtype == np.uint8
    assert np.array_equal(first, second)


def test_segment_handles_empty_batch_and_rejects_bad_input() -> None:
    cfg = Config(tiny=True)
    model = load_medsam(cfg, "cpu")
    assert segment(model, np.empty((0, 32, 48, 3), np.uint8), cfg, "cpu").shape == (0, 32, 48)
    with pytest.raises(ValueError, match="uint8 RGB"):
        segment(model, np.zeros((1, 32, 48, 3), np.float32), cfg, "cpu")
    with pytest.raises(ValueError, match="batch_size"):
        segment(model, np.zeros((1, 32, 48, 3), np.uint8), cfg, "cpu", batch_size=0)
