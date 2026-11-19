"""Experimental preprocessing adapter around the unchanged production segmenter."""
from __future__ import annotations

from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from skimage.transform import resize

from ml import segmentation
from ml.anomaly import to_input
from ml.config import Config
from ml.masks import threshold_logits


def official_input(images: torch.Tensor, size: int) -> torch.Tensor:
    """MedSAM_Inference.py input path; size is 1024 for the actual checkpoint."""
    batch = []
    for image in images.cpu().numpy():
        resized = resize(image, (size, size), order=3, preserve_range=True, anti_aliasing=True).astype(np.uint8)
        normalized = (resized - resized.min()) / np.clip(resized.max() - resized.min(), 1e-8, None)
        batch.append(normalized)
    return torch.tensor(np.stack(batch), dtype=torch.float32, device=images.device).permute(0, 3, 1, 2)


def reference_postprocess(logits: torch.Tensor, size: tuple[int, int]) -> np.ndarray:
    """Exact upstream ordering: sigmoid, bilinear probability resize, >0.5."""
    probabilities = F.interpolate(logits.sigmoid(), size=size, mode="bilinear", align_corners=False)
    return (probabilities[:, 0] > 0.5).to(torch.uint8).cpu().numpy()


def infer_condition(model, images: np.ndarray, boxes: np.ndarray, cfg: Config, device: str,
                    official: bool, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Inject only frozen prompts/input transformation; reuse segment's entire inference loop.

    Both A/B use production postprocessing. Also capture exact reference postprocessing from B's
    same logits, allowing its effect to be measured separately without another forward pass.
    Patches are scoped to this single-threaded experiment; production source is never edited.
    """
    if boxes.shape != (len(images), 4):
        raise ValueError("one frozen xyxy box is required per image")
    exact_masks = []

    def capture(logits, size):
        exact_masks.append(reference_postprocess(logits, size))
        return threshold_logits(logits, size)

    with (patch.object(segmentation, "otsu_box", side_effect=[box.copy() for box in boxes]),
          patch.object(segmentation, "to_input", side_effect=official_input if official else to_input),
          patch.object(segmentation, "threshold_logits", side_effect=capture)):
        masks = segmentation.segment(model, images, cfg, device, batch_size=batch_size)
    return masks, np.concatenate(exact_masks)
