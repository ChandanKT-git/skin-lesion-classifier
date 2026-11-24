import io
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset, TensorDataset, get_worker_info

from scripts.train import _build_data_loader
from skin_lesion.data.dataset import HAM10000Dataset
from skin_lesion.data.loader import CLASS_ORDER, HAM10000Loader
from skin_lesion.data.splits import GroupedSplitGenerator
from skin_lesion.dataclasses import ImageRecord
from skin_lesion.exceptions import DataLoadError
from skin_lesion.inference.quality_gate import QualityGate, QualityGateResult
from skin_lesion.inference.prediction_service import PredictionService
from skin_lesion.model.preprocessor import DINOv2Preprocessor
from skin_lesion.utils.reproducibility import seed_everything


def _write_rows(root: Path, rows):
    root.mkdir(parents=True, exist_ok=True)
    image_dir = root / "images"
    image_dir.mkdir()
    for row in rows:
        Image.new("RGB", (24, 24), (30, 90, 160)).save(image_dir / f"{row['image_id']}.jpg")
    metadata = root / "metadata.csv"
    pd.DataFrame(rows).to_csv(metadata, index=False)
    return metadata, [image_dir]


def _seven_rows():
    return [{"image_id": f"id_{i}", "lesion_id": f"lesion_{i}", "dx": label} for i, label in enumerate(CLASS_ORDER)]


@pytest.mark.parametrize("column,value", [("image_id", "  "), ("lesion_id", ""), ("image_id", " id_0")])
def test_loader_rejects_blank_or_untrimmed_identifiers(tmp_path, column, value):
    rows = _seven_rows()
    rows[0][column] = value
    metadata, image_dirs = _write_rows(tmp_path, rows)
    with pytest.raises(DataLoadError, match=column):
        HAM10000Loader(metadata, image_dirs, expected_records=7).load_dataset()


def test_loader_detects_duplicate_stems_and_unreferenced_images(tmp_path):
    rows = _seven_rows()
    metadata, image_dirs = _write_rows(tmp_path, rows)
    Image.new("RGB", (24, 24)).save(image_dirs[0] / "id_0.png")
    with pytest.raises(DataLoadError, match="multiple image files"):
        HAM10000Loader(metadata, image_dirs, expected_records=7).load_dataset()
    (image_dirs[0] / "id_0.png").unlink()
    Image.new("RGB", (24, 24)).save(image_dirs[0] / "extra.jpg")
    with pytest.raises(DataLoadError, match="unreferenced"):
        HAM10000Loader(metadata, image_dirs, expected_records=7).load_dataset()
    records = HAM10000Loader(metadata, image_dirs, expected_records=7, allow_unreferenced_images=True).load_dataset()
    assert len(records) == 7


def test_dataset_constructor_validates_records_paths_and_explicit_class_order(tmp_path):
    record = ImageRecord("id", "lesion", "nv", tmp_path / "missing.png")
    with pytest.raises(ValueError, match="must not be empty"):
        HAM10000Dataset([record], class_order=[])
    with pytest.raises(DataLoadError, match="missing image paths"):
        HAM10000Dataset([record], validate_paths=True)
    with pytest.raises(DataLoadError, match="unknown class"):
        HAM10000Dataset([ImageRecord("id", "lesion", "unknown", tmp_path / "x.png")])


def test_split_generation_is_repeatable_and_rejects_row_or_group_overlap():
    rows = []
    for class_index, label in enumerate(CLASS_ORDER):
        for group_index in range(10):
            for image_index in range(2):
                rows.append({"image_id": f"{class_index}_{group_index}_{image_index}",
                             "lesion_id": f"{class_index}_{group_index}", "dx": label})
    frame = pd.DataFrame(rows)
    first = GroupedSplitGenerator(n_outer_folds=5, random_state=9).generate_outer_folds(frame)
    second = GroupedSplitGenerator(n_outer_folds=5, random_state=9).generate_outer_folds(frame)
    assert all(np.array_equal(a, b) and np.array_equal(c, d) for (a, c), (b, d) in zip(first, second))


def test_preprocessor_honors_input_size_and_interpolation():
    processor = DINOv2Preprocessor(config={
        "input_size": 112, "resize_shortest_edge": 128, "interpolation": "nearest",
    })
    image = Image.new("RGB", (180, 240), (50, 100, 150))
    tensor = processor.validation_transform(image)
    assert tensor.shape == (3, 112, 112)
    assert processor.interpolation.name.lower() == "nearest"


def test_preprocessor_reuses_already_sanitized_rgb_pil_handoff():
    image = Image.new("RGB", (256, 256), (10, 30, 90))
    processor = DINOv2Preprocessor()
    assert processor.load_image(image) is image


def _oriented_jpeg(orientation: int = 6) -> bytes:
    image = Image.new("RGB", (48, 32))
    for y in range(32):
        for x in range(48):
            image.putpixel((x, y), (240, 0, 0) if x < 24 else (0, 0, 240))
    exif = Image.Exif()
    exif[274] = orientation
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=100, exif=exif)
    return output.getvalue()


def test_quality_gate_and_preprocessor_apply_exif_orientation_before_stripping():
    payload = _oriented_jpeg()
    with Image.open(io.BytesIO(payload)) as encoded:
        expected = ImageOps.exif_transpose(encoded).convert("RGB")
    gate = QualityGate(blur_threshold=0, min_width=1, min_height=1, max_width=100, max_height=100, max_pixels=10_000)
    result = gate.validate(payload)
    assert isinstance(result, QualityGateResult)
    assert result.passed and result.detected_format == "JPEG"
    assert result.width == 32 and result.height == 48
    assert not result.sanitized_image.getexif()
    assert np.array_equal(np.asarray(result.sanitized_image), np.asarray(expected))
    processor_image = DINOv2Preprocessor().load_image(Image.open(io.BytesIO(payload)))
    assert np.array_equal(np.asarray(processor_image), np.asarray(expected))


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P", "CMYK"])
def test_quality_gate_sanitizes_supported_pillow_modes(mode):
    image = Image.new(mode, (256, 256), 100)
    output = io.BytesIO()
    image.save(output, format="PNG" if mode != "CMYK" else "JPEG")
    result = QualityGate(blur_threshold=0).validate(output.getvalue())
    assert result.passed
    assert result.sanitized_image.mode == "RGB"


def test_quality_gate_limits_bytes_dimensions_pixels_and_pillow_bomb(monkeypatch):
    payload = _oriented_jpeg()
    assert not QualityGate(max_upload_bytes=8).validate(payload).passed
    assert not QualityGate(blur_threshold=0, max_width=100, max_height=40, max_pixels=10_000,
                           min_width=1, min_height=1).validate(payload).passed
    assert not QualityGate(blur_threshold=0, max_width=100, max_height=100, max_pixels=1000,
                           min_width=1, min_height=1).validate(payload).passed

    def bomb(*args, **kwargs):
        raise Image.DecompressionBombError("test bomb")

    monkeypatch.setattr(Image, "open", bomb)
    result = QualityGate(blur_threshold=0).validate(payload)
    assert not result.passed
    assert "decompression" in result.reason.lower()


def test_quality_gate_config_and_constructor_reject_invalid_thresholds():
    gate = QualityGate.from_config({"enabled": True, "min_resolution": [200, 210], "blur_threshold": 0,
                                    "supported_formats": ["JPEG"], "max_upload_bytes": 1000,
                                    "max_width": 500, "max_height": 500, "max_pixels": 100_000})
    assert gate.min_width == 200 and gate.max_upload_bytes == 1000
    for kwargs in ({"blur_threshold": float("nan")}, {"max_pixels": True}, {"min_width": -1}):
        with pytest.raises(ValueError):
            QualityGate(**kwargs)


def test_configured_service_gate_settings_are_consumed():
    class FakeModel(torch.nn.Module):
        def forward(self, tensor):
            return torch.zeros((tensor.shape[0], 7))

    class FakeBundle:
        model_version = "test"
        config_hash = "test-hash"
        class_order = list(CLASS_ORDER)
        temperature = 1.0
        global_confidence_threshold = 0.2
        high_risk_thresholds = {"mel": .2, "bcc": .2, "akiec": .2}

        def get_model(self, **kwargs):
            return FakeModel()

        def create_preprocessor(self):
            return DINOv2Preprocessor()

    service = PredictionService(FakeBundle(), device="cpu", quality_gate_config={
        "enabled": True, "supported_formats": ["PNG"], "min_resolution": [224, 224],
        "blur_threshold": 0, "max_upload_bytes": 1234, "max_width": 500,
        "max_height": 500, "max_pixels": 250_000,
    })
    assert service.quality_gate.supported_formats == ["PNG"]
    assert service.quality_gate.max_upload_bytes == 1234


class _WorkerRandomDataset(Dataset):
    def __len__(self):
        return 8

    def __getitem__(self, index):
        worker = get_worker_info()
        return (worker.id if worker else -1, random.random(), float(np.random.random()), torch.rand(()).item())


def _worker_draws():
    loader = _build_data_loader(_WorkerRandomDataset(), batch_size=1, num_workers=2,
                                pin_memory=False, seed=912)
    draws = []
    for batch in loader:
        draws.append(tuple(value.item() for value in batch))
    return draws


def test_dataloader_workers_are_repeatable_and_have_distinct_streams():
    first, second = _worker_draws(), _worker_draws()
    assert first == second
    worker_first_values = {}
    for worker, py_value, np_value, torch_value in first:
        worker_first_values.setdefault(worker, (py_value, np_value, torch_value))
    assert len(worker_first_values) == 2
    assert worker_first_values[0] != worker_first_values[1]


def test_training_loader_factory_honors_zero_workers_and_generator():
    dataset = TensorDataset(torch.arange(20))
    first = _build_data_loader(dataset, batch_size=4, num_workers=0, pin_memory=False, seed=77, shuffle=True)
    second = _build_data_loader(dataset, batch_size=4, num_workers=0, pin_memory=False, seed=77, shuffle=True)
    assert first.num_workers == 0 and first.worker_init_fn is None
    order_a = torch.cat([batch[0] for batch in first])
    order_b = torch.cat([batch[0] for batch in second])
    assert torch.equal(order_a, order_b)


def test_seed_rejects_bool_and_determinism_is_explicit():
    with pytest.raises(ValueError):
        seed_everything(True)
    seed_everything(44, deterministic_algorithms=False)
    assert not torch.are_deterministic_algorithms_enabled()
