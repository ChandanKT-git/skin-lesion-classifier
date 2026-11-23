import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from skin_lesion.exceptions import InferenceError


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with Low-Rank Adaptation (LoRA): y = W_0 x + (alpha/r) * B(A(dropout(x)))."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.base_linear = base_linear
        self.r = int(r)
        self.lora_alpha = float(lora_alpha)
        self.scaling = float(lora_alpha / r) if r > 0 else 1.0

        # Freeze base linear parameters
        self.base_linear.weight.requires_grad = False
        if self.base_linear.bias is not None:
            self.base_linear.bias.requires_grad = False

        if r > 0:
            self.lora_A = nn.Parameter(torch.empty(r, base_linear.in_features))
            self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, r))
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.lora_dropout = nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else nn.Identity()
        else:
            self.lora_A = None
            self.lora_B = None
            self.lora_dropout = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base_linear(x)
        if self.r > 0 and self.lora_A is not None and self.lora_B is not None:
            lora_out = self.lora_dropout(x)
            lora_out = F.linear(lora_out, self.lora_A)
            lora_out = F.linear(lora_out, self.lora_B)
            result = result + self.scaling * lora_out
        return result


class DINOv2Classifier(nn.Module):
    """Pretrained dinov2_vits14 backbone with optional LoRA attention adaptation and a 7-class linear head."""

    def __init__(
        self,
        backbone_name: str = "dinov2_vits14",
        num_classes: int = 7,
        freeze_backbone: bool = True,
        pretrained: bool = True,
        use_lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
        lora_dropout: float = 0.0,
        lora_target_blocks: int = 4,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.freeze_backbone = freeze_backbone
        self.pretrained = pretrained
        self.use_lora = use_lora
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.lora_dropout = float(lora_dropout)
        self.lora_target_blocks = int(lora_target_blocks)

        self.backbone: Optional[nn.Module] = None
        self.head: Optional[nn.Linear] = None
        self.initialize_model()

    def initialize_model(self) -> "DINOv2Classifier":
        """Loads the DINOv2 visual backbone from torch.hub, sets freezing, injects LoRA if configured, and creates the linear head."""
        self.backbone = torch.hub.load(
            "facebookresearch/dinov2",
            self.backbone_name,
            pretrained=self.pretrained,
        )

        if self.freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Inject LoRA into target self-attention blocks if enabled
        if self.use_lora and hasattr(self.backbone, "blocks"):
            total_blocks = len(self.backbone.blocks)
            if self.lora_target_blocks <= 0 or self.lora_target_blocks >= total_blocks:
                target_indices = range(total_blocks)
            else:
                target_indices = range(total_blocks - self.lora_target_blocks, total_blocks)

            for idx in target_indices:
                block = self.backbone.blocks[idx]
                if hasattr(block, "attn") and hasattr(block.attn, "qkv"):
                    block.attn.qkv = LoRALinear(
                        base_linear=block.attn.qkv,
                        r=self.lora_rank,
                        lora_alpha=self.lora_alpha,
                        lora_dropout=self.lora_dropout,
                    )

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


class ConvNeXtClassifier(nn.Module):
    """Pretrained ConvNeXt (e.g. convnext_tiny) convolutional backbone with a 7-class linear head."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        num_classes: int = 7,
        freeze_backbone: bool = True,
        pretrained: bool = True,
        fine_tune_last_stage: bool = False,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.num_classes = int(num_classes)
        self.freeze_backbone = bool(freeze_backbone)
        self.pretrained = bool(pretrained)
        self.fine_tune_last_stage = bool(fine_tune_last_stage)

        self.backbone: Optional[nn.Module] = None
        self.head: Optional[nn.Linear] = None
        self.initialize_model()

    def initialize_model(self) -> "ConvNeXtClassifier":
        """Loads torchvision ConvNeXt, freezes stages as configured, and mounts 7-class linear head."""
        import torchvision.models as tv_models

        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if self.pretrained else None
        base_model = tv_models.convnext_tiny(weights=weights)

        if self.freeze_backbone:
            for p in base_model.parameters():
                p.requires_grad = False
            if self.fine_tune_last_stage and hasattr(base_model, "features") and len(base_model.features) > 7:
                for p in base_model.features[7].parameters():
                    p.requires_grad = True

        in_features = base_model.classifier[2].in_features
        base_model.classifier[2] = nn.Linear(in_features, self.num_classes)
        for p in base_model.classifier[2].parameters():
            p.requires_grad = True

        self.backbone = base_model
        self.head = base_model.classifier[2]
        return self

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts the 768-dimensional normalized ConvNeXt feature embedding prior to the classification head."""
        if self.backbone is None:
            self.initialize_model()
        feats = self.backbone.features(x)
        pooled = self.backbone.avgpool(feats)
        normed = self.backbone.classifier[0](pooled)
        return torch.flatten(normed, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass taking [B, 3, H, W] images and returning [B, num_classes] unnormalized logits."""
        if self.backbone is None or self.head is None:
            self.initialize_model()

        if x.dim() != 4 or x.size(1) != 3:
            raise InferenceError(
                f"Expected 4D image tensor with shape [B, 3, H, W], got {list(x.shape)}"
            )

        logits = self.backbone(x)

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise InferenceError(
                "Non-finite (NaN or Inf) logits detected in classifier output."
            )

        return logits
