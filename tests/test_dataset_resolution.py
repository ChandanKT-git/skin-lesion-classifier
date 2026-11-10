from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from skin_lesion.dataclasses import ImageRecord
from skin_lesion.exceptions import DataLoadError
from skin_lesion.data.loader import CLASS_ORDER, HAM10000Loader
from skin_lesion.data.splits import GroupedSplitGenerator


def _write_dataset(root: Path, rows=None):
    rows = rows or [
        {"image_id": f"image_{i}", "lesion_id": f"lesion_{i}", "dx": label}
        for i, label in enumerate(CLASS_ORDER)
    ]
    first, second = root / "images_part1", root / "images_part2"
    first.mkdir(parents=True)
    second.mkdir()
    for index, row in enumerate(rows):
        destination = first if index % 2 == 0 else second
        Image.new("RGB", (20, 30), color=(index, 20, 40)).save(destination / f"{row['image_id']}.jpg")
    metadata = root / "metadata.csv"
    pd.DataFrame(rows).to_csv(metadata, index=False)
    return metadata, [first, second], rows


def test_loader_resolves_images_from_both_directories_and_returns_image_records(tmp_path):
    metadata, dirs, rows = _write_dataset(tmp_path)
    loader = HAM10000Loader(metadata, dirs, expected_records=len(rows))
    records = loader.load_dataset()
    assert len(records) == len(rows)
    assert all(isinstance(record, ImageRecord) for record in records)
    assert {record.image_path.parent for record in records} == set(dirs)
    assert [(r.image_id, r.lesion_id, r.dx) for r in records] == [
        (row["image_id"], row["lesion_id"], row["dx"]) for row in rows
    ]
    assert loader.get_class_distribution() == {label: 1 for label in CLASS_ORDER}
    assert loader.validate_image_paths() == [record.image_path for record in records]


def test_loader_rejects_missing_image(tmp_path):
    metadata, dirs, rows = _write_dataset(tmp_path)
    (dirs[0] / f"{rows[0]['image_id']}.jpg").unlink()
    loader = HAM10000Loader(metadata, dirs, expected_records=len(rows))
    with pytest.raises(DataLoadError, match="Missing image files"):
        loader.load_dataset()


def test_loader_rejects_corrupt_image(tmp_path):
    metadata, dirs, rows = _write_dataset(tmp_path)
    (dirs[0] / f"{rows[0]['image_id']}.jpg").write_bytes(b"corrupt")
    loader = HAM10000Loader(metadata, dirs, expected_records=len(rows))
    with pytest.raises(DataLoadError, match="Invalid or corrupt images"):
        loader.load_dataset()


def test_loader_rejects_incomplete_or_unknown_seven_class_labels(tmp_path):
    rows = [
        {"image_id": f"image_{i}", "lesion_id": f"lesion_{i}", "dx": label}
        for i, label in enumerate(CLASS_ORDER[:-1])
    ]
    metadata, dirs, rows = _write_dataset(tmp_path, rows)
    with pytest.raises(DataLoadError, match="labels do not match configured classes"):
        HAM10000Loader(metadata, dirs, expected_records=len(rows)).load_dataset()


@pytest.mark.skipif(
    not Path("data/HAM10000/HAM10000_metadata.csv").exists(),
    reason="Full HAM10000 dataset is not available",
)
def test_full_ham10000_has_10015_resolved_images():
    loader = HAM10000Loader(
        Path("data/HAM10000/HAM10000_metadata.csv"),
        [Path("data/HAM10000/images_part1"), Path("data/HAM10000/images_part2")],
    )
    records = loader.load_dataset()
    assert len(records) == 10_015
    assert len({record.image_id for record in records}) == 10_015
    assert loader.get_class_distribution() == {
        "akiec": 327, "bcc": 514, "bkl": 1099, "df": 115,
        "mel": 1113, "nv": 6705, "vasc": 142,
    }
    splitter = GroupedSplitGenerator()
    for train_idx, test_idx in splitter.generate_outer_folds(records):
        outer_train = [records[index] for index in train_idx]
        test = [records[index] for index in test_idx]
        train, val = splitter.generate_inner_validation(outer_train)
        assert splitter.validate_split_integrity(train, val, test)
        assert set(record.dx for record in val) == set(CLASS_ORDER)
