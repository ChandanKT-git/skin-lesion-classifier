from typing import Optional

import torch
import torch.nn as nn

from skin_lesion.exceptions import InferenceError


class DINOv2Classifier(nn.Module):
    """Pretrained dinov2_vits14 backbone with a 7-class linear head."""

    def __init__(
        self,
        backbone_name: str = "dinov2_vits14",
        num_classes: int = 7,
        freeze_backbone: bool = True,
        pretrained: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        self.pretrained = pretrained
        self.backbone: Optional[nn.Module] = None
        self.head: Optional[nn.Linear] = None
        self.initialize_model()

    def initialize_model(self) -> "DINOv2Classifier":
        """Loads the DINOv2 visual backbone from torch.hub, sets freezing, and creates the linear head."""
        self.backbone = torch.hub.load(
            "facebookresearch/dinov2",
            self.backbone_name,
            pretrained=self.pretrained,
        )

        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        embed_dim = getattr(self.backbone, "embed_dim", 384)
        self.head = nn.Linear(embed_dim, self.num_classes)
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts the 384-dimensional DINOv2 CLS feature embedding prior to the linear head."""
        if self.backbone is None:
            self.initialize_model()
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass taking [B, 3, H, W] normalized images and returning [B, num_classes] unnormalized logits."""
        if self.backbone is None or self.head is None:
            self.initialize_model()

        if x.dim() != 4 or x.size(1) != 3:
            raise InferenceError(
                f"Expected 4D image tensor with shape [B, 3, H, W], got {list(x.shape)}"
            )

        features = self.backbone(x)
        logits = self.head(features)

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise InferenceError(
                "Non-finite (NaN or Inf) logits detected in classifier output."
            )

        return logits
