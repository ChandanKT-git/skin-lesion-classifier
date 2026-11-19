"""PyTorch Dataset wrapper over resolved HAM10000 image paths."""

from typing import Any, Callable, Optional

import pandas as pd
from PIL import Image
from skin_lesion.dataclasses import ImageRecord
from skin_lesion.exceptions import DataLoadError
from skin_lesion.model.preprocessor import DINOv2Preprocessor
from torch.utils.data import Dataset


class HAM10000Dataset(Dataset):
    def __init__(
        self,
        records: Any,
        transform: Optional[Callable] = None,
        class_order: Optional[list] = None,
    ):
        self.class_order = class_order or [
            "akiec",
            "bcc",
            "bkl",
            "df",
            "mel",
            "nv",
            "vasc",
        ]
        if isinstance(records, pd.DataFrame):
            self.records = records.reset_index(drop=True).to_dict("records")
        else:
            self.records = list(records)
        self.transform = transform
        self.preprocessor = DINOv2Preprocessor() if transform is None else None
        self.label_to_index = {label: index for index, label in enumerate(self.class_order)}
        if len(self.label_to_index) != len(self.class_order):
            raise ValueError("class_order must contain unique labels")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Any:
        row = self.records[idx]
        if isinstance(row, ImageRecord):
            image_id, lesion_id, label, path = row.image_id, row.lesion_id, row.dx, row.image_path
            split = row.split
        else:
            image_id = str(row["image_id"])
            lesion_id = str(row["lesion_id"])
            label = str(row["dx"])
            path = row["image_path"]
            split = row.get("split")
        if label not in self.label_to_index:
            raise ValueError(f"Unknown class label: {label}")
        if self.preprocessor is not None:
            transform = (
                self.preprocessor.training_transform
                if split == "train"
                else self.preprocessor.validation_transform
            )
            tensor = transform(path)
        else:
            try:
                with Image.open(path) as source:
                    source.load()
                    image = source.convert("RGB")
            except (OSError, ValueError) as exc:
                raise DataLoadError(f"Could not load dataset image: {path}") from exc
            tensor = self.transform(image)
        return {
            "image": tensor,
            "label": self.label_to_index[label],
            "image_id": image_id,
            "lesion_id": lesion_id,
            "dx": label,
        }
