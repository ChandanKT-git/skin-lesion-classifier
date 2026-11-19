from pathlib import Path
import pytest
import torch

from skin_lesion.exceptions import ConfigError, InferenceError
from skin_lesion.model.bundle import ModelBundle, load_bundle, save_bundle
from skin_lesion.model.classifier import DINOv2Classifier
from skin_lesion.model.preprocessor import DINOv2Preprocessor

CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


@pytest.fixture(scope="module")
def base_model():
    """Shared fast DINOv2Classifier using cached weights."""
    return DINOv2Classifier(
        backbone_name="dinov2_vits14",
        num_classes=7,
        freeze_backbone=True,
        pretrained=False,
    )


@pytest.fixture
def sample_bundle(base_model):
    """Provides a valid ModelBundle fixture."""
    return ModelBundle(
        state_dict=base_model.state_dict(),
        model_version="0.1.0",
        config_hash="a1b2c3d4e5f67890abcdef1234567890abcdef1234567890abcdef1234567890",
        backbone_name="dinov2_vits14",
        input_size=224,
        class_order=CLASS_ORDER,
        preprocessing_config={
            "resize_shortest_edge": 256,
            "interpolation": "bicubic",
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
            "hair_removal": False,
            "vignette_crop": False,
        },
        temperature=1.25,
        global_confidence_threshold=0.35,
        high_risk_thresholds={"mel": 0.18, "bcc": 0.22, "akiec": 0.20},
        metadata={"deployment_fold": 0, "val_high_risk_recall": 0.85},
    )


def test_model_bundle_validation_checks():
    """Verify input validation rules in ModelBundle dataclass."""
    valid_state = {"linear.weight": torch.randn(7, 384)}

    # Invalid model_version
    with pytest.raises(ValueError, match="model_version"):
        ModelBundle(state_dict=valid_state, model_version="", config_hash="hash")

    # Invalid config_hash
    with pytest.raises(ValueError, match="config_hash"):
        ModelBundle(state_dict=valid_state, model_version="1.0.0", config_hash="")

    # Invalid state_dict
    with pytest.raises(ValueError, match="state_dict"):
        ModelBundle(state_dict="not_a_dict", model_version="1.0.0", config_hash="hash")

    # Invalid temperature <= 0
    with pytest.raises(ValueError, match="temperature"):
        ModelBundle(state_dict=valid_state, model_version="1.0.0", config_hash="hash", temperature=-0.5)

    with pytest.raises(ValueError, match="temperature"):
        ModelBundle(state_dict=valid_state, model_version="1.0.0", config_hash="hash", temperature=0.0)

    # Invalid global_confidence_threshold
    with pytest.raises(ValueError, match="global_confidence_threshold"):
        ModelBundle(state_dict=valid_state, model_version="1.0.0", config_hash="hash", global_confidence_threshold=1.5)

    with pytest.raises(ValueError, match="global_confidence_threshold"):
        ModelBundle(state_dict=valid_state, model_version="1.0.0", config_hash="hash", global_confidence_threshold=-0.1)

    # Invalid high_risk_thresholds
    with pytest.raises(ValueError, match="Threshold for class 'mel'"):
        ModelBundle(state_dict=valid_state, model_version="1.0.0", config_hash="hash", high_risk_thresholds={"mel": 1.2})

    # Invalid input_size
    with pytest.raises(ValueError, match="input_size"):
        ModelBundle(state_dict=valid_state, model_version="1.0.0", config_hash="hash", input_size=0)

    # Empty class_order
    with pytest.raises(ValueError, match="class_order"):
        ModelBundle(state_dict=valid_state, model_version="1.0.0", config_hash="hash", class_order=[])


def test_bundle_round_trip_serialization(sample_bundle, tmp_path):
    """Verify saving and loading preserves all attributes and tensor weights exactly."""
    bundle_path = tmp_path / "models" / "model_bundle.pth"
    saved_path = save_bundle(sample_bundle, bundle_path)

    assert saved_path == bundle_path
    assert bundle_path.is_file()

    loaded_bundle = load_bundle(bundle_path)
    assert loaded_bundle.model_version == sample_bundle.model_version
    assert loaded_bundle.config_hash == sample_bundle.config_hash
    assert loaded_bundle.backbone_name == sample_bundle.backbone_name
    assert loaded_bundle.input_size == sample_bundle.input_size
    assert loaded_bundle.class_order == sample_bundle.class_order
    assert loaded_bundle.temperature == pytest.approx(1.25)
    assert loaded_bundle.global_confidence_threshold == pytest.approx(0.35)
    assert loaded_bundle.high_risk_thresholds == sample_bundle.high_risk_thresholds
    assert loaded_bundle.metadata == sample_bundle.metadata

    # Check state_dict weight tensor parity
    for key, expected_tensor in sample_bundle.state_dict.items():
        assert key in loaded_bundle.state_dict
        loaded_tensor = loaded_bundle.state_dict[key]
        assert torch.equal(expected_tensor, loaded_tensor)


def test_bundle_build_model_and_forward_pass(sample_bundle, base_model, tmp_path):
    """Verify loaded bundle reconstructs model and produces identical forward logits."""
    bundle_path = tmp_path / "bundle.pth"
    save_bundle(sample_bundle, bundle_path)

    loaded_bundle = load_bundle(bundle_path, instantiate_model=True, pretrained_backbone=False)
    assert loaded_bundle.model is not None
    assert isinstance(loaded_bundle.model, DINOv2Classifier)

    dummy_input = torch.randn(2, 3, 224, 224)
    base_model.eval()
    with torch.no_grad():
        expected_logits = base_model(dummy_input)
        bundle_logits = loaded_bundle.model(dummy_input)

    assert torch.allclose(expected_logits, bundle_logits, atol=1e-5)


def test_bundle_config_hash_verification(sample_bundle, tmp_path):
    """Verify load_bundle enforces config_hash check when verify_hash is supplied."""
    bundle_path = tmp_path / "bundle.pth"
    save_bundle(sample_bundle, bundle_path)

    # Correct hash succeeds
    loaded = load_bundle(bundle_path, verify_hash=sample_bundle.config_hash)
    assert loaded.config_hash == sample_bundle.config_hash

    # Incorrect hash raises ConfigError
    wrong_hash = "0000000000000000000000000000000000000000000000000000000000000000"
    with pytest.raises(ConfigError, match="Configuration hash mismatch"):
        load_bundle(bundle_path, verify_hash=wrong_hash)


def test_preprocessing_parity(sample_bundle):
    """Verify create_preprocessor creates a preprocessor with matching config."""
    custom_preprocessing = {
        "resize_shortest_edge": 300,
        "mean": [0.5, 0.5, 0.5],
        "std": [0.2, 0.2, 0.2],
        "hair_removal": True,
        "vignette_crop": True,
        "vignette_crop_ratio": 0.80,
    }
    sample_bundle.preprocessing_config = custom_preprocessing

    preprocessor = sample_bundle.create_preprocessor()
    assert isinstance(preprocessor, DINOv2Preprocessor)
    assert preprocessor.input_size == sample_bundle.input_size
    assert preprocessor.resize_shortest_edge == 300
    assert preprocessor.mean == [0.5, 0.5, 0.5]
    assert preprocessor.std == [0.2, 0.2, 0.2]
    assert preprocessor.hair_removal is True
    assert preprocessor.vignette_crop is True
    assert preprocessor.vignette_crop_ratio == 0.80


def test_corrupted_and_invalid_bundle_rejection(sample_bundle, tmp_path):
    """Verify load_bundle rejects missing files, corrupted files, and incomplete payloads."""
    # 1. Missing file
    missing_path = tmp_path / "does_not_exist.pth"
    with pytest.raises(FileNotFoundError):
        load_bundle(missing_path)

    # 2. Corrupted file content (raw text instead of torch serialized)
    corrupt_path = tmp_path / "corrupt.pth"
    corrupt_path.write_bytes(b"not a valid torch binary")
    with pytest.raises(InferenceError, match="Corrupted or unreadable"):
        load_bundle(corrupt_path)

    # 3. Non-dict payload
    non_dict_path = tmp_path / "non_dict.pth"
    torch.save(["not", "a", "dict"], non_dict_path)
    with pytest.raises(InferenceError, match="Invalid bundle content"):
        load_bundle(non_dict_path)

    # 4. Missing required keys
    incomplete_path = tmp_path / "incomplete.pth"
    incomplete_payload = sample_bundle.to_dict()
    del incomplete_payload["state_dict"]
    del incomplete_payload["temperature"]
    torch.save(incomplete_payload, incomplete_path)
    with pytest.raises(InferenceError, match="missing mandatory keys"):
        load_bundle(incomplete_path)

    # 5. Invalid values inside saved payload (e.g. negative temperature)
    invalid_val_path = tmp_path / "invalid_val.pth"
    invalid_payload = sample_bundle.to_dict()
    invalid_payload["temperature"] = -2.0
    torch.save(invalid_payload, invalid_val_path)
    with pytest.raises(InferenceError, match="contains invalid parameters"):
        load_bundle(invalid_val_path)

