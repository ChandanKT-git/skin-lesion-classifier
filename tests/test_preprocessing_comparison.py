from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from experiments.comparison_metrics import agreement, measurements


@pytest.fixture
def reference_resize() -> None:
    pytest.importorskip("skimage.transform", reason="optional experiment dependency; set experimental PYTHONPATH")


def test_agreement_geometry_and_empty_convention() -> None:
    a = np.array([[0, 1], [1, 0]], np.uint8)
    b = np.array([[0, 1], [0, 1]], np.uint8)
    result = measurements(a, b, b)
    assert result["a_b_iou"] == pytest.approx(1 / 3)
    assert result["a_b_dice"] == 0.5
    assert result["a_foreground_pixels"] == result["b_foreground_pixels"] == 2
    assert result["a_foreground_percent"] == 50
    assert result["coverage_difference_percentage_points"] == 0
    assert agreement(a * 0, b * 0)["dice"] == 1


@pytest.mark.usefixtures("reference_resize")
def test_reference_input_handles_constant_images_and_channel_geometry() -> None:
    from experiments.medsam_preprocessing import official_input

    result = official_input(torch.full((1, 8, 12, 3), 128, dtype=torch.uint8), 32)
    assert result.shape == (1, 3, 32, 32) and torch.isfinite(result).all()
    assert not result.any()
    gradient = torch.arange(8 * 12 * 3).remainder(256).to(torch.uint8).reshape(1, 8, 12, 3)
    result = official_input(gradient, 32)
    assert result.min() == 0 and result.max() == 1


@pytest.mark.usefixtures("reference_resize")
def test_sigmoid_before_resize_is_separately_measured() -> None:
    from experiments.medsam_preprocessing import reference_postprocess
    from ml.masks import threshold_logits

    logits = torch.tensor([[[[-8.0, 1.0]]]])
    exact = reference_postprocess(logits, (1, 8))
    project = threshold_logits(logits, (1, 8))
    assert not np.array_equal(exact, project)


@pytest.mark.usefixtures("reference_resize")
def test_shared_inference_keeps_boxes_fixed_and_restores_production_functions() -> None:
    from experiments.medsam_preprocessing import infer_condition
    from ml import segmentation
    from ml.config import Config

    class RecordingModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))
            self.config = SimpleNamespace(vision_config=SimpleNamespace(image_size=32))
            self.boxes = []

        def forward(self, pixel_values, input_boxes, multimask_output):
            assert not multimask_output
            self.boxes.append(input_boxes.clone())
            n = len(pixel_values)
            logits = pixel_values.mean((1, 2, 3)).reshape(n, 1, 1, 1, 1).expand(n, 1, 1, 4, 4)
            return SimpleNamespace(pred_masks=logits)

    model = RecordingModel()
    images = np.full((2, 16, 24, 3), 128, np.uint8)
    boxes = np.array([[3, 4, 18, 12], [5, 6, 20, 14]], np.float32)
    before = (segmentation.otsu_box, segmentation.to_input, segmentation.threshold_logits)
    for official in (False, True):
        masks, _ = infer_condition(model, images, boxes, Config(), "cpu", official, 2)
        assert masks.shape == (2, 16, 24)
        assert (segmentation.otsu_box, segmentation.to_input, segmentation.threshold_logits) == before
    assert torch.equal(model.boxes[0], model.boxes[1])
    expected = torch.tensor(boxes * np.array([32 / 24, 2, 32 / 24, 2]))[:, None].float()
    assert torch.equal(model.boxes[0], expected)
