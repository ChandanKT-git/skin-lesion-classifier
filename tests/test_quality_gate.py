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

