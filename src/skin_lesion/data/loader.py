from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
from PIL import Image, UnidentifiedImageError

from skin_lesion.dataclasses import ImageRecord
from skin_lesion.exceptions import DataLoadError

CLASS_ORDER = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
EXPECTED_RECORDS = 10_015


class HAM10000Loader:
    """Parses metadata CSV, verifies 10,015 images, and checks the 7 classes."""

    def __init__(
        self,
        metadata_path: Path,
        image_dirs: List[Path],
        class_order: Optional[List[str]] = None,
        expected_records: Optional[int] = EXPECTED_RECORDS,
    ):
        self.metadata_path = Path(metadata_path)
        self.image_dirs = [Path(d) for d in image_dirs]
        self.class_order = tuple(class_order or CLASS_ORDER)
        self.expected_records = expected_records
        self.records: List[ImageRecord] = []
        self._image_paths: List[Path] = []

    def load_dataset(self) -> List[ImageRecord]:
        """Load metadata and return one verified record for each image."""
        if not self.metadata_path.is_file():
            raise DataLoadError(f"Metadata CSV does not exist: {self.metadata_path}")
        try:
            metadata = pd.read_csv(self.metadata_path, dtype={"image_id": str, "lesion_id": str, "dx": str})
        except (OSError, pd.errors.ParserError, UnicodeError) as exc:
            raise DataLoadError(f"Could not read metadata CSV: {self.metadata_path}") from exc
        required = {"image_id", "lesion_id", "dx"}
        missing_columns = required.difference(metadata.columns)
        if missing_columns:
            raise DataLoadError(f"Metadata is missing required columns: {sorted(missing_columns)}")
        if metadata[list(required)].isna().any().any():
            raise DataLoadError("Metadata contains empty image_id, lesion_id, or dx values")
        if metadata["image_id"].duplicated().any():
            raise DataLoadError("Metadata contains duplicate image_id values")
        labels = set(metadata["dx"].unique())
        invalid_labels = labels.difference(self.class_order)
        if invalid_labels or labels != set(self.class_order):
            raise DataLoadError(
                f"Metadata labels do not match configured classes; invalid={sorted(invalid_labels)}, "
                f"missing={sorted(set(self.class_order) - labels)}"
            )
        if self.expected_records is not None and len(metadata) != self.expected_records:
            raise DataLoadError(
                f"Expected {self.expected_records} metadata records, found {len(metadata)}"
            )

        path_by_id: Dict[str, Path] = {}
        duplicates = set()
        for directory in self.image_dirs:
            if not directory.is_dir():
                raise DataLoadError(f"Image directory does not exist: {directory}")
            for path in directory.iterdir():
                if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                    continue
                if path.stem not in path_by_id:
                    path_by_id[path.stem] = path
                else:
                    duplicates.add(path.stem)
        if duplicates:
            raise DataLoadError(f"Image IDs occur in multiple image files: {sorted(duplicates)[:10]}")

        missing_ids = [image_id for image_id in metadata["image_id"] if image_id not in path_by_id]
        if missing_ids:
            raise DataLoadError(f"Missing image files for {len(missing_ids)} metadata IDs: {missing_ids[:10]}")

        records = [
            ImageRecord(
                image_id=row.image_id,
                lesion_id=row.lesion_id,
                dx=row.dx,
                image_path=path_by_id[row.image_id],
            )
            for row in metadata[["image_id", "lesion_id", "dx"]].itertuples(index=False)
        ]
        self.records = records
        self._image_paths = [record.image_path for record in records]
        try:
            self.validate_image_paths()
        except DataLoadError:
            self.records = []
            self._image_paths = []
            raise
        return records

    def get_class_distribution(self) -> Dict[str, int]:
        """Return counts in configured class order."""
        if not self.records:
            self.load_dataset()
        counts = {label: 0 for label in self.class_order}
        for record in self.records:
            counts[record.dx] += 1
        return counts

    def validate_image_paths(self) -> List[Path]:
        """Verify all resolved images exist and can be decoded."""
        if not self.records:
            if not self.metadata_path.is_file():
                raise DataLoadError(f"Metadata CSV does not exist: {self.metadata_path}")
            # load_dataset performs path resolution and calls this validation.
            return [record.image_path for record in self.load_dataset()]
        invalid = []
        for record in self.records:
            try:
                with Image.open(record.image_path) as image:
                    image.verify()
                    if image.format not in ("JPEG", "PNG"):
                        invalid.append((record.image_id, "unsupported format"))
            except (OSError, ValueError, UnidentifiedImageError) as exc:
                invalid.append((record.image_id, str(exc)))
        if invalid:
            raise DataLoadError(f"Invalid or corrupt images ({len(invalid)}): {invalid[:10]}")
        return list(self._image_paths)
