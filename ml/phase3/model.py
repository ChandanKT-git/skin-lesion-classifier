"""Strictly initialized EfficientNet-B4 and its separate three-way surrogate head."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import EfficientNet_B4_Weights, efficientnet_b4

from ml.cache import file_digest
from ml.phase3.config import Config


class Detector(nn.Module):
    """The 1792-vector precedes dropout/classifier and is distinct from surrogate logits."""

    def __init__(self, cfg: Config, initialization: Path, expected_sha256: str) -> None:
        super().__init__()
        if file_digest(initialization) != expected_sha256 or len(expected_sha256) != 64:
            raise ValueError("Initialization content identity mismatch")
        # No automatic network or random-pretrained fallback. Load ALL ImageNet keys strictly first.
        backbone = efficientnet_b4(weights=None, stochastic_depth_prob=cfg.stochastic_depth)
        state = torch.load(initialization, map_location="cpu", weights_only=True)
        backbone.load_state_dict(state, strict=True)
        if backbone.classifier[1].in_features != 1792:
            raise ValueError("Unexpected B4 feature endpoint")
        backbone.classifier = nn.Identity()
        self.backbone = backbone
        a, b = cfg.head_widths
        self.head = nn.Sequential(
            nn.Linear(1792, a),
            nn.BatchNorm1d(a),
            nn.ReLU(),
            nn.Linear(a, b),
            nn.BatchNorm1d(b),
            nn.ReLU(),
            nn.Linear(b, 3),
        )
        self.cfg = cfg
        self.initialization_sha256 = expected_sha256
        self.weight_enum = str(EfficientNet_B4_Weights.IMAGENET1K_V1)

    def features(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 4 or inputs.shape[1:] != (3, 380, 380) or inputs.dtype != torch.float32:
            raise ValueError("Expected FP32 N,3,380,380 input")
        if not torch.isfinite(inputs).all():
            raise ValueError("Nonfinite input")
        spatial = self.backbone.features(inputs)
        if spatial.shape[1:] != (1792, 12, 12):
            raise ValueError("Unexpected final B4 tensor shape")
        return self.backbone.avgpool(spatial).flatten(1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(inputs))

    def training_phase(self, finetune: bool) -> None:
        """Freeze running statistics always; enable feature stochastic depth only in fine-tuning."""
        self.train()
        self.backbone.train(finetune)
        self.backbone.requires_grad_(finetune)
        for module in self.backbone.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        self.head.requires_grad_(True)

    def metadata(self) -> dict[str, Any]:
        return {
            "backbone": "EfficientNet-B4",
            "weights": self.weight_enum,
            "initialization_sha256": self.initialization_sha256,
            "endpoint": "features[8]->avgpool->flatten",
            "feature_dim": 1792,
            "feature_normalization": "float64 independent per-image L2",
            "head": [1792, *self.cfg.head_widths, 3],
        }
