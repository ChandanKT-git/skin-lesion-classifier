import io
import time
from pathlib import Path
import cv2
import numpy as np
import pytest
from PIL import Image
import torch

from skin_lesion.dataclasses import PredictionResult
from skin_lesion.exceptions import InferenceError, QualityGateError
from skin_lesion.inference.prediction_service import PredictionService
from skin_lesion.inference.quality_gate import QualityGate
from skin_lesion.model.bundle import ModelBundle
from skin_lesion.model.classifier import DINOv2Classifier

CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def _create_sharp_image(width: int = 250, height: int = 250) -> Image.Image:
    """Creates a high-contrast pattern image with Laplacian variance > 100."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[::4, :] = 255
    arr[:, ::4] = 255
    return Image.fromarray(arr)


def _create_blurry_image(width: int = 250, height: int = 250) -> Image.Image:
    """Creates a blurred image with negligible Laplacian variance (< 100)."""
    arr = np.full((height, width, 3), 128, dtype=np.uint8)
    for y in range(height):
        arr[y, :, :] = int(120 + 10 * np.sin(y / 20.0))
    blurred = cv2.GaussianBlur(arr, (31, 31), 0)
    return Image.fromarray(blurred)


def _image_to_bytes(img: Image.Image, fmt: str = "JPEG") -> bytes:
    bio = io.BytesIO()
    img.save(bio, format=fmt)
    return bio.getvalue()


@pytest.fixture(scope="module")
def base_classifier():
    """Initializes a shared DINOv2Classifier using cached weights."""
    return DINOv2Classifier(
        backbone_name="dinov2_vits14",
        num_classes=7,
        freeze_backbone=True,
        pretrained=False,
    )


@pytest.fixture
def model_bundle(base_classifier):
    """Provides a realistic test ModelBundle."""
    return ModelBundle(
        state_dict=base_classifier.state_dict(),
        model_version="0.1.0",
        config_hash="test_config_hash_sha256",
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
        temperature=1.2,
        global_confidence_threshold=0.35,
        high_risk_thresholds={"mel": 0.18, "bcc": 0.22, "akiec": 0.20},
        metadata={"deployment_fold": 0},
    )


@pytest.fixture
def prediction_service(model_bundle):
    """Instantiates PredictionService with test bundle on CPU."""
    gate = QualityGate(blur_threshold=100.0, min_width=224, min_height=224)
    return PredictionService(model_bundle=model_bundle, quality_gate=gate, device="cpu")


def test_end_to_end_prediction_from_bytes(prediction_service, model_bundle):
    """Verify complete forward inference on sharp JPEG bytes."""
    sharp_img = _create_sharp_image(250, 250)
    img_bytes = _image_to_bytes(sharp_img, "JPEG")

    result = prediction_service.predict(img_bytes)

    assert isinstance(result, PredictionResult)
    assert result.predicted_class in CLASS_ORDER
    assert 0.0 <= result.confidence <= 1.0
    assert result.confidence == pytest.approx(max(result.class_probabilities.values()))
    assert isinstance(result.is_inconclusive, bool)
    assert isinstance(result.risk_flags, list)
    assert result.model_version == model_bundle.model_version
    assert result.config_hash == model_bundle.config_hash
    assert result.quality_gate_passed is True
    assert result.blur_score >= 100.0

    # Probabilities must sum to ~1.0
    prob_sum = sum(result.class_probabilities.values())
    assert prob_sum == pytest.approx(1.0, abs=1e-4)

    # Probabilities must be sorted descending
    probs = list(result.class_probabilities.values())
    assert probs == sorted(probs, reverse=True)


def test_prediction_from_pil_image_and_path(prediction_service, tmp_path):
    """Verify inference accepts PIL Image and file path inputs."""
    sharp_img = _create_sharp_image(250, 250)

    # 1. PIL Image input
    res_pil = prediction_service.predict(sharp_img)
    assert isinstance(res_pil, PredictionResult)
    assert res_pil.quality_gate_passed is True

    # 2. File Path input
    file_path = tmp_path / "test_lesion.png"
    sharp_img.save(file_path, format="PNG")
    res_path = prediction_service.predict(file_path)
    assert isinstance(res_path, PredictionResult)
    assert res_path.quality_gate_passed is True


def test_quality_gate_blur_rejection(prediction_service):
    """Verify blurry images raise QualityGateError."""
    blurry_img = _create_blurry_image(250, 250)
    blurry_bytes = _image_to_bytes(blurry_img, "JPEG")

    with pytest.raises(QualityGateError, match="blurry"):
        prediction_service.predict(blurry_bytes)


def test_quality_gate_small_resolution_rejection(prediction_service):
    """Verify images smaller than 224x224 raise QualityGateError."""
    small_img = _create_sharp_image(150, 150)
    small_bytes = _image_to_bytes(small_img, "JPEG")

    with pytest.raises(QualityGateError, match="resolution"):
        prediction_service.predict(small_bytes)


def test_quality_gate_corrupted_bytes_rejection(prediction_service):
    """Verify invalid/corrupted bytes raise QualityGateError."""
    corrupt_bytes = b"not_an_image_file_bytes"
    with pytest.raises(QualityGateError):
        prediction_service.predict(corrupt_bytes)


def test_bypass_quality_gate(prediction_service):
    """Verify bypass_quality_gate allows blurry images to proceed."""
    blurry_img = _create_blurry_image(250, 250)
    blurry_bytes = _image_to_bytes(blurry_img, "JPEG")

    # Bypass allows execution
    result = prediction_service.predict(blurry_bytes, bypass_quality_gate=True)
    assert isinstance(result, PredictionResult)
    assert result.predicted_class in CLASS_ORDER


def test_non_finite_logits_detection(prediction_service):
    """Verify non-finite model outputs raise InferenceError."""
    # Inject NaN into model head weight
    with torch.no_grad():
        prediction_service.model.head.weight.fill_(float("nan"))

    sharp_img = _create_sharp_image(250, 250)
    img_bytes = _image_to_bytes(sharp_img, "JPEG")

    with pytest.raises(InferenceError, match="Non-finite"):
        prediction_service.predict(img_bytes)


def test_predict_batch(prediction_service):
    """Verify batch prediction returns list of results."""
    sharp_img = _create_sharp_image(250, 250)
    batch_inputs = [sharp_img, _image_to_bytes(sharp_img, "PNG")]

    results = prediction_service.predict_batch(batch_inputs)
    assert len(results) == 2
    for res in results:
        assert isinstance(res, PredictionResult)
        assert res.quality_gate_passed is True


def test_inference_latency_benchmark(prediction_service):
    """Verify single-image inference finishes well within latency budget (< 3.0s CPU)."""
    sharp_img = _create_sharp_image(250, 250)
    img_bytes = _image_to_bytes(sharp_img, "JPEG")

    # Warmup pass
    _ = prediction_service.predict(img_bytes)

    # Benchmark timed pass
    start = time.perf_counter()
    result = prediction_service.predict(img_bytes)
    elapsed = time.perf_counter() - start

    assert isinstance(result, PredictionResult)
    assert elapsed < 3.0, f"Inference took {elapsed:.2f}s, exceeding 3.0s CPU limit"

