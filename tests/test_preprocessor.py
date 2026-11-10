from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from skin_lesion.exceptions import DataLoadError
from skin_lesion.model.preprocessor import DINOv2Preprocessor


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    pixels = np.zeros((180, 260, 3), dtype=np.uint8)
    pixels[:, :130] = (255, 0, 0)
    pixels[:, 130:] = (0, 180, 50)
    path = tmp_path / "sample.png"
    Image.fromarray(pixels).save(path)
    return path


def test_safe_loading_converts_to_rgb_and_transforms_to_model_tensor(sample_image, tmp_path):
    processor = DINOv2Preprocessor()
    image = Image.new("L", (40, 80), color=128)
    assert processor.load_image(image).mode == "RGB"
    gray_path = tmp_path / "gray.png"
    image.save(gray_path)
    tensor = processor.validation_transform(gray_path)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32
    expected = (128 / 255 - 0.485) / 0.229
    assert tensor[:, 100, 100].tolist() == pytest.approx([expected, (128 / 255 - 0.456) / 0.224, (128 / 255 - 0.406) / 0.225], abs=0.02)


def test_validation_and_inference_are_deterministic(sample_image):
    processor = DINOv2Preprocessor()
    assert torch.equal(processor.validation_transform(sample_image), processor.validation_transform(sample_image))
    assert torch.equal(processor.inference_transform(sample_image), processor.inference_transform(sample_image))
    assert torch.equal(processor.validation_transform(sample_image), processor.inference_transform(sample_image))


def test_training_pipeline_applies_random_augmentation(sample_image):
    processor = DINOv2Preprocessor(config={
        "augmentation": {
            "horizontal_flip_probability": 1.0,
            "vertical_flip_probability": 1.0,
            "rotation_probability": 0.0,
            "color_jitter_probability": 0.0,
            "scale": [1.0, 1.0],
        }
    })
    training = processor.training_transform(sample_image)
    validation = processor.validation_transform(sample_image)
    assert training.shape == validation.shape == (3, 224, 224)
    assert training.dtype == torch.float32
    assert not torch.equal(training, validation)


@pytest.mark.parametrize("suffix", [".jpg", ".webp"])
def test_corrupt_and_unsupported_files_raise_project_error(tmp_path, suffix):
    path = tmp_path / f"invalid{suffix}"
    path.write_bytes(b"not an image")
    with pytest.raises(DataLoadError):
        DINOv2Preprocessor().inference_transform(path)


def test_unsupported_decodable_format_raises(tmp_path):
    path = tmp_path / "sample.bmp"
    Image.new("RGB", (32, 32)).save(path)
    with pytest.raises(DataLoadError, match="Unsupported image format"):
        DINOv2Preprocessor().load_image(path)


def test_missing_path_raises_project_error(tmp_path):
    with pytest.raises(DataLoadError, match="does not exist"):
        DINOv2Preprocessor().load_image(tmp_path / "missing.png")
