import pytest
import torch
import torch.nn as nn

from skin_lesion.exceptions import InferenceError
from skin_lesion.model.classifier import DINOv2Classifier


@pytest.fixture(scope="module")
def classifier_model():
    """Initializes a shared DINOv2Classifier using cached weights for the test module."""
    model = DINOv2Classifier(backbone_name="dinov2_vits14", num_classes=7, freeze_backbone=True, pretrained=False)
    return model


def test_dinov2_classifier_structure(classifier_model):
    """Verify classification head matches embedding dimension 384 and 7 output classes."""
    assert classifier_model.backbone is not None
    assert isinstance(classifier_model.head, nn.Linear)
    assert classifier_model.head.in_features == 384
    assert classifier_model.head.out_features == 7


def test_forward_pass_output_shape_and_dtype(classifier_model):
    """Verify forward inference returns [B, 7] float32 tensor."""
    dummy_input = torch.randn(2, 3, 224, 224)
    logits = classifier_model(dummy_input)
    assert logits.shape == (2, 7)
    assert logits.dtype == torch.float32


def test_extract_features_shape(classifier_model):
    """Verify self-supervised feature extraction returns [B, 384] embeddings."""
    dummy_input = torch.randn(2, 3, 224, 224)
    features = classifier_model.extract_features(dummy_input)
    assert features.shape == (2, 384)
    assert features.dtype == torch.float32


def test_frozen_backbone_parameters_during_backward():
    """Verify backbone weights do not compute gradients while classification head does."""
    model = DINOv2Classifier(backbone_name="dinov2_vits14", num_classes=7, freeze_backbone=True, pretrained=False)

    # Check requires_grad flags
    for param in model.backbone.parameters():
        assert param.requires_grad is False
    assert model.head.weight.requires_grad is True
    assert model.head.bias.requires_grad is True

    # Run dummy backward pass
    dummy_input = torch.randn(2, 3, 224, 224)
    logits = model(dummy_input)
    loss = logits.sum()
    loss.backward()

    # Head parameters must have gradients
    assert model.head.weight.grad is not None
    assert model.head.bias.grad is not None

    # Backbone parameters must have zero gradients
    for name, param in model.backbone.named_parameters():
        assert param.grad is None, f"Backbone parameter {name} computed gradients despite being frozen"


def test_invalid_input_dimensions_raise_inference_error(classifier_model):
    """Verify 3D or mismatched channel tensors raise InferenceError."""
    # 3D tensor
    with pytest.raises(InferenceError, match="Expected 4D image tensor"):
        classifier_model(torch.randn(3, 224, 224))

    # Single-channel tensor
    with pytest.raises(InferenceError, match="Expected 4D image tensor"):
        classifier_model(torch.randn(2, 1, 224, 224))


def test_nan_input_triggers_inference_error(classifier_model):
    """Verify non-finite inputs/outputs raise InferenceError."""
    nan_input = torch.full((1, 3, 224, 224), float("nan"))
    with pytest.raises(InferenceError, match="Non-finite"):
        classifier_model(nan_input)


def test_lora_dinov2_classifier_structure_and_trainable_params():
    """Verify LoRA injected model only trains LoRA adapter weights and classifier head."""
    model = DINOv2Classifier(
        backbone_name="dinov2_vits14",
        num_classes=7,
        freeze_backbone=True,
        pretrained=False,
        use_lora=True,
        lora_rank=8,
        lora_alpha=16.0,
        lora_dropout=0.1,
        lora_target_blocks=4,
    )

    # 4 blocks adapted, each block has lora_A (8x384) + lora_B (1152x8)
    # Block params: 4 * (3072 + 9216) = 49152
    # Head params: 384 * 7 + 7 = 2695
    # Total trainable: 51847
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    assert trainable_count == 51847

    # Verify base backbone linear weights are frozen
    for block in model.backbone.blocks:
        if hasattr(block.attn.qkv, "base_linear"):
            assert block.attn.qkv.base_linear.weight.requires_grad is False
            assert block.attn.qkv.lora_A.requires_grad is True
            assert block.attn.qkv.lora_B.requires_grad is True
        else:
            for p in block.parameters():
                assert p.requires_grad is False

    # Forward pass check
    dummy_input = torch.randn(2, 3, 224, 224)
    logits = model(dummy_input)
    assert logits.shape == (2, 7)

    # Backward pass check
    loss = logits.sum()
    loss.backward()

    # LoRA and head must have grad, base weights must NOT have grad
    assert model.head.weight.grad is not None
    for block in model.backbone.blocks[-4:]:
        assert block.attn.qkv.lora_A.grad is not None
        assert block.attn.qkv.lora_B.grad is not None
        assert block.attn.qkv.base_linear.weight.grad is None


def test_convnext_classifier_structure_and_forward():
    """Verify ConvNeXtClassifier mounts 768->7 linear head and respects freezing flags."""
    from skin_lesion.model.classifier import ConvNeXtClassifier

    model = ConvNeXtClassifier(
        backbone_name="convnext_tiny",
        num_classes=7,
        freeze_backbone=True,
        pretrained=False,
        fine_tune_last_stage=False,
    )

    assert isinstance(model.head, torch.nn.Linear)
    assert model.head.in_features == 768
    assert model.head.out_features == 7

    dummy_input = torch.randn(2, 3, 224, 224)
    logits = model(dummy_input)
    assert logits.shape == (2, 7)

    features = model.extract_features(dummy_input)
    assert features.shape == (2, 768)

    # Backward pass check
    loss = logits.sum()
    loss.backward()

    assert model.head.weight.grad is not None
    # Frozen backbone feature layers should have no gradients
    assert model.backbone.features[0][0].weight.grad is None



