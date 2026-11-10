import torch
import torch.nn as nn


class DINOv2Classifier(nn.Module):
    """Pretrained dinov2_vits14 backbone with a 7-class linear head."""

    def __init__(
        self,
        backbone_name: str = "dinov2_vits14",
        num_classes: int = 7,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        self.backbone = None
        self.head = None

    def initialize_model(self) -> nn.Module:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
