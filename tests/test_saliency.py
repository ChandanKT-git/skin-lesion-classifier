"""Unit and integration tests for multi-backbone Grad-CAM and ensemble late-fusion saliency."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn as nn

from skin_lesion.inference.saliency import (
    compute_convnext_gradcam_grids,
    compute_dinov2_gradcam_grids,
    generate_saliency_report,
    render_heatmap_overlay,
    select_target_classes,
    serialize_saliency_report,
)
from skin_lesion.model.preprocessor import DINOv2Preprocessor


class _SyntheticViTBlock(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=4, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class _SyntheticDINOv2Backbone(nn.Module):
    def __init__(self, dim: int = 32, grid_size: int = 16):
        super().__init__()
        self.embed_dim = dim
        self.grid_size = grid_size
        self.num_register_tokens = 0
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=14, stride=14)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.blocks = nn.ModuleList([_SyntheticViTBlock(dim), _SyntheticViTBlock(dim)])
        self.norm = nn.LayerNorm(dim)

    def prepare_tokens_with_masks(self, x: torch.Tensor, masks=None) -> torch.Tensor:
        patches = self.patch_embed(x).flatten(2).transpose(1, 2)  # [B, 256, dim]
        cls = self.cls_token.expand(x.size(0), -1, -1)
        return torch.cat([cls, patches], dim=1)


class _SyntheticDINOv2Classifier(nn.Module):
    def __init__(self, dim: int = 32, num_classes: int = 7):
        super().__init__()
        torch.manual_seed(7)
        self.backbone = _SyntheticDINOv2Backbone(dim=dim)
        self.head = nn.Linear(dim, num_classes)


class _SyntheticConvNeXtBackbone(nn.Module):
    def __init__(self, channels: int = 48):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, channels, kernel_size=32, stride=32),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.LayerNorm([channels, 1, 1]))


class _SyntheticConvNeXtClassifier(nn.Module):
    def __init__(self, channels: int = 48, num_classes: int = 7):
        super().__init__()
        torch.manual_seed(11)
        self.backbone = _SyntheticConvNeXtBackbone(channels=channels)
        self.head = nn.Linear(channels, num_classes)


def _sample_lesion_image() -> Image.Image:
    img = Image.new("RGB", (260, 260), (232, 204, 188))
    draw = ImageDraw.Draw(img)
    draw.ellipse((70, 65, 195, 190), fill=(92, 54, 38))
    draw.ellipse((105, 95, 155, 150), fill=(45, 25, 18))
    return img


def test_select_target_classes_prioritizes_competing_high_risk_flag():
    classes = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
    probs = {"nv": 0.52, "bkl": 0.23, "mel": 0.19, "bcc": 0.03, "akiec": 0.01, "df": 0.01, "vasc": 0.01}

    # Even though 'bkl' is #2 by raw probability, 'mel' is in risk_flags and should be chosen as secondary.
    primary, secondary = select_target_classes("nv", probs, risk_flags=["mel"], class_order=classes)
    assert primary == ("nv", 5, "primary")
    assert secondary == ("mel", 4, "competing_high_risk")

    # Without risk flags, #2 ranked class ('bkl') is chosen.
    primary2, secondary2 = select_target_classes("nv", probs, risk_flags=[], class_order=classes)
    assert primary2 == ("nv", 5, "primary")
    assert secondary2 == ("bkl", 2, "competing_differential")


def test_dinov2_and_convnext_gradcam_grids_are_class_discriminative():
    preprocessor = DINOv2Preprocessor(input_size=224)
    tensor = preprocessor.inference_transform(_sample_lesion_image()).unsqueeze(0)

    vit_model = _SyntheticDINOv2Classifier()
    vit_model.eval()
    vit_grids = compute_dinov2_gradcam_grids(vit_model, tensor, target_indices=[4, 5])
    assert set(vit_grids.keys()) == {4, 5}
    assert vit_grids[4].shape == (16, 16)
    assert vit_grids[5].shape == (16, 16)
    assert 0.0 <= float(vit_grids[4].min()) <= float(vit_grids[4].max()) <= 1.0
    assert not np.allclose(vit_grids[4], vit_grids[5])

    cnn_model = _SyntheticConvNeXtClassifier()
    cnn_model.eval()
    cnn_grids = compute_convnext_gradcam_grids(cnn_model, tensor, target_indices=[4, 5])
    assert set(cnn_grids.keys()) == {4, 5}
    assert cnn_grids[4].shape == (7, 7)
    assert cnn_grids[5].shape == (7, 7)
    assert 0.0 <= float(cnn_grids[4].min()) <= float(cnn_grids[4].max()) <= 1.0
    assert not np.allclose(cnn_grids[4], cnn_grids[5])


def test_ensemble_late_fusion_saliency_report_and_serialization():
    preprocessor = DINOv2Preprocessor(input_size=224)
    classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

    vit_srv = SimpleNamespace(
        model=_SyntheticDINOv2Classifier().eval(),
        preprocessor=preprocessor,
        device=torch.device("cpu"),
        model_bundle=SimpleNamespace(backbone_name="dinov2_vits14", class_order=classes),
    )
    cnn_srv = SimpleNamespace(
        model=_SyntheticConvNeXtClassifier().eval(),
        preprocessor=preprocessor,
        device=torch.device("cpu"),
        model_bundle=SimpleNamespace(backbone_name="convnext_tiny", class_order=classes),
    )
    ensemble_srv = SimpleNamespace(
        vit_service=vit_srv,
        cnn_service=cnn_srv,
        model_bundle=SimpleNamespace(
            backbone_name="dinov2_vits14_lora+convnext_tiny",
            class_order=classes,
            vit_weight=0.50,
            cnn_weight=0.50,
            is_ensemble=True,
        ),
    )

    probs = {"nv": 0.49, "mel": 0.28, "bkl": 0.11, "bcc": 0.05, "akiec": 0.03, "df": 0.02, "vasc": 0.02}
    report = generate_saliency_report(
        service=ensemble_srv,
        sanitized_image=_sample_lesion_image(),
        predicted_class="nv",
        class_probabilities=probs,
        risk_flags=["mel"],
    )
    assert report is not None
    assert report.is_ensemble is True
    assert report.method == "ensemble_late_fusion_gradcam"
    assert report.vit_grid_size == (16, 16)
    assert report.cnn_grid_size == (7, 7)
    assert report.primary.target_class == "nv"
    assert report.secondary is not None
    assert report.secondary.target_class == "mel"
    assert report.secondary.role_label == "competing_high_risk"
    assert report.primary.fused_heatmap.shape == (224, 224)
    assert report.primary.vit_heatmap is not None and report.primary.vit_heatmap.shape == (224, 224)
    assert report.primary.cnn_heatmap is not None and report.primary.cnn_heatmap.shape == (224, 224)
    assert report.primary.spatial_cosine_similarity is not None
    assert report.primary.hotspot_iou is not None

    overlay = render_heatmap_overlay(report.crop_image, report.primary.fused_heatmap)
    assert overlay.size == (224, 224)

    serialized = serialize_saliency_report(report)
    assert serialized["available"] is True
    assert serialized["is_ensemble"] is True
    assert serialized["crop_image_url"].startswith("data:image/png;base64,")
    assert serialized["primary"]["fused_overlay_url"].startswith("data:image/png;base64,")
    assert serialized["primary"]["vit_overlay_url"].startswith("data:image/png;base64,")
    assert serialized["primary"]["cnn_overlay_url"].startswith("data:image/png;base64,")
    assert serialized["secondary"]["target_class"] == "mel"
