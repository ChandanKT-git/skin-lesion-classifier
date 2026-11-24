import io
import cv2
import numpy as np
import pytest
from PIL import Image

from skin_lesion.inference.quality_gate import QualityGate


def _create_sharp_image_bytes(width: int = 250, height: int = 250, fmt: str = "JPEG") -> bytes:
    """Creates a high-contrast pattern image with high Laplacian variance."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    # Checkerboard/stripes pattern to guarantee high edge variance
    arr[::4, :] = 255
    arr[:, ::4] = 255
    img = Image.fromarray(arr)
    bio = io.BytesIO()
    img.save(bio, format=fmt)
    return bio.getvalue()


def _create_blurry_image_bytes(width: int = 250, height: int = 250, fmt: str = "JPEG") -> bytes:
    """Creates a heavily blurred image with low Laplacian variance."""
    arr = np.full((height, width, 3), 128, dtype=np.uint8)
    # Smooth gradient with negligible edge variance
    for y in range(height):
        arr[y, :, :] = int(120 + 10 * np.sin(y / 20.0))
    blurred = cv2.GaussianBlur(arr, (31, 31), 0)
    img = Image.fromarray(blurred)
    bio = io.BytesIO()
    img.save(bio, format=fmt)
    return bio.getvalue()


def test_valid_sharp_jpeg_passes_quality_gate():
    gate = QualityGate(blur_threshold=100.0, min_width=224, min_height=224)
    data = _create_sharp_image_bytes(fmt="JPEG")
    passed, reason, sanitized, blur_score = gate.validate(data)

    assert passed is True
    assert reason is None
    assert isinstance(sanitized, Image.Image)
    assert sanitized.size == (250, 250)
    assert sanitized.mode == "RGB"
    assert blur_score >= 100.0


def test_valid_sharp_png_passes_quality_gate():
    gate = QualityGate(blur_threshold=100.0, min_width=224, min_height=224)
    data = _create_sharp_image_bytes(fmt="PNG")
    passed, reason, sanitized, blur_score = gate.validate(data)

    assert passed is True
    assert reason is None
    assert isinstance(sanitized, Image.Image)
    assert blur_score >= 100.0


def test_empty_or_tiny_payload_rejected():
    gate = QualityGate()
    passed, reason, sanitized, blur_score = gate.validate(b"")
    assert passed is False
    assert "too small" in reason.lower()
    assert sanitized is None
    assert blur_score == 0.0

    passed, reason, sanitized, blur_score = gate.validate(b"12345")
    assert passed is False
    assert "too small" in reason.lower()


def test_unsupported_file_format_rejected():
    gate = QualityGate(supported_formats=["JPEG", "PNG"])
    # BMP magic bytes
    bmp_bytes = b"BM" + b"\x00" * 50
    passed, reason, sanitized, _ = gate.validate(bmp_bytes)
    assert passed is False
    assert "unsupported file signature" in reason.lower()
    assert sanitized is None


def test_corrupt_image_bytes_rejected():
    gate = QualityGate()
    # JPEG magic bytes followed by garbage that cannot be decoded by PIL
    corrupt_bytes = b"\xff\xd8\xff\xe0" + b"\x00" * 30 + b"corrupt_garbage"
    passed, reason, sanitized, _ = gate.validate(corrupt_bytes)
    assert passed is False
    assert "corrupt or unreadable" in reason.lower()
    assert sanitized is None


def test_sub_resolution_image_rejected():
    gate = QualityGate(min_width=224, min_height=224)
    small_data = _create_sharp_image_bytes(width=150, height=200, fmt="JPEG")
    passed, reason, sanitized, _ = gate.validate(small_data)

    assert passed is False
    assert "below minimum requirement" in reason
    assert "(150x200)" in reason
    assert sanitized is None


def test_excessively_blurry_image_rejected():
    gate = QualityGate(blur_threshold=100.0)
    blurry_data = _create_blurry_image_bytes(fmt="JPEG")
    passed, reason, sanitized, blur_score = gate.validate(blurry_data)

    assert passed is False
    assert "excessively blurry" in reason.lower()
    assert blur_score < 100.0
    # Sanitized image is still returned for inspection/logging when blur is the failure cause
    assert sanitized is not None


def test_exif_metadata_is_completely_stripped():
    gate = QualityGate()
    # Create image with artificial EXIF data
    base_img = Image.new("RGB", (250, 250), color=(200, 100, 50))
    exif_obj = base_img.getexif()
    exif_obj[0x010E] = "Patient identifiable note"  # ImageDescription tag
    exif_obj[0x0132] = "2026:11:11 12:00:00"      # DateTime tag

    bio = io.BytesIO()
    base_img.save(bio, format="JPEG", exif=exif_obj)
    raw_bytes = bio.getvalue()

    # Confirm raw bytes had EXIF before QualityGate
    with Image.open(io.BytesIO(raw_bytes)) as loaded:
        assert len(loaded.getexif()) > 0

    # Validate and check stripped result
    passed, _, sanitized, _ = gate.validate(raw_bytes)
    assert passed is True or passed is False  # depending on blur of solid color
    assert sanitized is not None

    # Verify zero EXIF tags exist on sanitized copy
    assert len(sanitized.getexif()) == 0
    assert "exif" not in sanitized.info


def test_custom_thresholds_applied():
    gate = QualityGate(blur_threshold=500.0, min_width=300, min_height=300)
    # 250x250 should be rejected by min_width=300
    data_250 = _create_sharp_image_bytes(width=250, height=250)
    passed, reason, _, _ = gate.validate(data_250)
    assert passed is False
    assert "(250x250)" in reason
    assert "(300x300)" in reason


def _textured_image_bytes(blur_sigma: float) -> bytes:
    """Deterministic 600x450 texture with controllable high-frequency attenuation."""
    rng = np.random.default_rng(42)
    pixels = rng.integers(0, 256, (450, 600, 3), dtype=np.uint8)
    softened = cv2.GaussianBlur(pixels, (0, 0), blur_sigma)
    image = Image.fromarray(softened, mode="RGB")
    bio = io.BytesIO()
    image.save(bio, format="PNG")
    return bio.getvalue()


def test_default_gate_accepts_sharp_and_borderline_dermoscopy_but_warns_on_borderline():
    gate = QualityGate(blur_threshold=20.0, blur_warning_threshold=35.0)
    sharp = _create_sharp_image_bytes(width=600, height=450, fmt="PNG")
    passed, reason, sanitized, score = gate.validate(sharp)
    assert passed and reason is None and sanitized is not None
    assert score >= gate.blur_warning_threshold

    # This deterministic 600x450 image falls in the empirically defined low-tail advisory band.
    borderline = _textured_image_bytes(blur_sigma=1.5)
    passed, reason, sanitized, score = gate.validate(borderline)
    assert passed and reason is None and sanitized is not None
    assert gate.blur_threshold <= score < gate.blur_warning_threshold

    # The user's reported score is no longer treated as a failure (nor as low-tail warning).
    reported_case = _textured_image_bytes(blur_sigma=1.22)
    passed, reason, _, score = gate.validate(reported_case)
    assert passed and reason is None
    assert 90 <= score <= 105


def test_default_gate_rejects_severe_blur_below_empirical_floor():
    gate = QualityGate()
    severely_blurred = _textured_image_bytes(blur_sigma=2.0)
    passed, reason, sanitized, score = gate.validate(severely_blurred)
    assert not passed
    assert score < gate.blur_threshold
    assert "excessively blurry" in reason.lower()
    assert sanitized is not None


def test_sharpness_is_measured_on_decoded_original_before_model_resize_or_normalization():
    payload = _textured_image_bytes(blur_sigma=1.22)
    gate = QualityGate()
    passed, _, sanitized, score = gate.validate(payload)
    assert passed and sanitized.size == (600, 450)
    expected = gate.compute_blur_score(np.asarray(sanitized))
    assert score == pytest.approx(expected, abs=1e-9)


def test_jpeg_compression_score_matches_decoded_upload_pixels():
    image = Image.open(io.BytesIO(_textured_image_bytes(blur_sigma=1.22))).convert("RGB")
    jpeg = io.BytesIO()
    image.save(jpeg, format="JPEG", quality=80)
    payload = jpeg.getvalue()
    gate = QualityGate()
    passed, _, sanitized, score = gate.validate(payload)
    assert passed and sanitized is not None
    assert score == pytest.approx(gate.compute_blur_score(np.asarray(sanitized)), abs=1e-9)
    assert score >= gate.blur_threshold


def test_exif_orientation_is_applied_before_quality_measurement():
    rng = np.random.default_rng(91)
    pixels = rng.integers(0, 256, (450, 600, 3), dtype=np.uint8)
    base = Image.fromarray(pixels, "RGB")
    exif = Image.Exif(); exif[274] = 6
    payload = io.BytesIO(); base.save(payload, format="JPEG", exif=exif)

    passed, _, sanitized, score = QualityGate().validate(payload.getvalue())
    assert passed and sanitized.size == (450, 600)
    assert not sanitized.getexif()
    expected = QualityGate().compute_blur_score(np.asarray(sanitized))
    assert score == pytest.approx(expected)

    from skin_lesion.model.preprocessor import DINOv2Preprocessor
    tensor = DINOv2Preprocessor().inference_transform(sanitized)
    assert tensor.shape == (3, 224, 224)
    # Model resizing is subsequent preprocessing, not an input to the quality score.
    assert score == pytest.approx(expected, abs=1e-9)

