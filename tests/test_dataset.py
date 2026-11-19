import torch
from PIL import Image

from skin_lesion.data.dataset import HAM10000Dataset
from skin_lesion.dataclasses import ImageRecord
from skin_lesion.model.preprocessor import DINOv2Preprocessor


def test_dataset_getitem_loads_label_identifiers_and_f02_transform(tmp_path):
    path = tmp_path / "case.png"
    Image.new("RGB", (270, 200), (150, 80, 35)).save(path)
    processor = DINOv2Preprocessor()
    record = ImageRecord("case_id", "lesion_id", "mel", path)
    dataset = HAM10000Dataset([record], transform=processor.validation_transform)

    item = dataset[0]
    assert item["image"].shape == (3, 224, 224)
    assert item["image"].dtype == torch.float32
    assert item["label"] == 4
    assert item["dx"] == "mel"
    assert item["image_id"] == "case_id"
    assert item["lesion_id"] == "lesion_id"
    assert torch.equal(item["image"], dataset[0]["image"])


def test_dataset_routes_train_and_evaluation_records_to_correct_f02_transforms(tmp_path):
    path = tmp_path / "pattern.png"
    image = Image.new("RGB", (260, 220), (30, 120, 210))
    for x in range(130):
        for y in range(220):
            image.putpixel((x, y), (220, 20, 40))
    image.save(path)
    records = [
        ImageRecord("train", "lesion_train", "nv", path, split="train"),
        ImageRecord("test", "lesion_test", "nv", path, split="test"),
    ]
    dataset = HAM10000Dataset(records)
    processor = DINOv2Preprocessor()

    torch.manual_seed(13)
    expected_train = processor.training_transform(path)
    torch.manual_seed(13)
    assert torch.equal(dataset[0]["image"], expected_train)
    assert torch.equal(dataset[1]["image"], processor.validation_transform(path))
    assert torch.equal(dataset[1]["image"], dataset[1]["image"])
