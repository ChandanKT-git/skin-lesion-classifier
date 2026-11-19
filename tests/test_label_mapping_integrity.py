from pathlib import Path

import pandas as pd
import pytest
import torch
from PIL import Image

from skin_lesion.data.dataset import HAM10000Dataset
from skin_lesion.data.loader import CLASS_ORDER
from skin_lesion.dataclasses import ImageRecord


def test_class_order_maps_all_seven_labels_to_distinct_indices(tmp_path):
    records = []
    for index, label in enumerate(CLASS_ORDER):
        path = tmp_path / f"{label}.png"
        Image.new("RGB", (8, 8), color=(index, 0, 0)).save(path)
        records.append(ImageRecord(label, f"lesion_{label}", label, path))
    dataset = HAM10000Dataset(records, transform=lambda image: torch.zeros(3, 224, 224))
    observed = [dataset[index]["label"] for index in range(len(dataset))]
    assert observed == list(range(7))


def test_loader_metadata_preserves_diagnostic_labels(tmp_path):
    rows = [{"image_id": f"i{i}", "lesion_id": f"l{i}", "dx": dx} for i, dx in enumerate(CLASS_ORDER)]
    metadata = tmp_path / "metadata.csv"
    pd.DataFrame(rows).to_csv(metadata, index=False)
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for row in rows:
        Image.new("RGB", (10, 10)).save(image_dir / f"{row['image_id']}.jpg")
    from skin_lesion.data.loader import HAM10000Loader

    loaded = HAM10000Loader(metadata, [image_dir], expected_records=7).load_dataset()
    assert [record.dx for record in loaded] == list(CLASS_ORDER)
