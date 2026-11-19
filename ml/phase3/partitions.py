"""Read approved outer folds without rebuilding assignments or accessing official test data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ml.cache import file_digest, identity
from ml.data import load_isic, split_paths
from ml.phase3.config import CLASS_NAMES


@dataclass(frozen=True)
class Partition:
    outer_fold: int
    frame: pd.DataFrame
    manifest_sha256: str
    parent_identity: str

    def select(self, image_ids: list[str], class_name: str | None = None) -> pd.DataFrame:
        """Validate keyed membership, including class and forbidden-fold exclusion."""
        if not image_ids or len(set(image_ids)) != len(image_ids):
            raise ValueError("Empty or duplicate image IDs")
        available = self.frame.set_index("image")
        if not set(image_ids) <= set(available.index):
            raise ValueError("Unknown/held-out/official-test image IDs")
        selected = available.loc[image_ids].reset_index()
        if class_name is not None and not selected["class"].eq(class_name).all():
            raise ValueError("Class/image alignment mismatch")
        return selected

    def subset_identity(self, frame: pd.DataFrame) -> str:
        self.select(frame.image.tolist())
        return identity(
            {
                "parent": self.parent_identity,
                "membership": frame.sort_values("image")[["image", "class"]].values.tolist(),
                "role": "smoke_fit",
            }
        )


def read_partition(manifest: Path, expected_sha256: str, data_root: Path, outer_fold: int) -> Partition:
    """Verify original training labels and leakage groups; return all permitted outer-fit rows."""
    digest = file_digest(manifest)
    if len(expected_sha256) != 64 or digest != expected_sha256:
        raise ValueError("Approved manifest content hash mismatch")
    if outer_fold not in range(5):
        raise ValueError("Outer fold must be 0..4")
    frame = pd.read_csv(manifest)
    required = {"image", "label", "group", "sha256", "test_fold"}
    if not required <= set(frame) or frame.image.duplicated().any() or frame[list(required)].isna().any().any():
        raise ValueError("Invalid manifest schema/membership")
    if not frame.test_fold.isin(range(5)).all() or not frame.label.isin(range(8)).all():
        raise ValueError("Invalid fold or class labels")
    for column in ("group", "sha256", "lesion_id"):
        if column in frame and (frame.groupby(column).test_fold.nunique() > 1).any():
            raise ValueError(f"Leakage across approved folds: {column}")
    labels = load_isic(data_root, check_counts=False)[["image", "label"]]
    joined = frame.merge(labels, on="image", how="outer", suffixes=("", "_source"), validate="1:1")
    if joined.isna()[["label", "label_source"]].any().any() or not joined.label.eq(joined.label_source).all():
        raise ValueError("Manifest/source training labels differ")
    frame["class"] = [CLASS_NAMES[int(label)] for label in frame.label]
    fit = frame.loc[frame.test_fold.ne(outer_fold)].sort_values("image").reset_index(drop=True)
    parent = identity(
        {
            "manifest": digest,
            "outer_fold": outer_fold,
            "fit": fit[["image", "class"]].values.tolist(),
            "no_inner_holdout": True,
        }
    )
    return Partition(outer_fold, fit, digest, parent)


def training_paths(data_root: Path, selected: pd.DataFrame) -> dict[str, Path]:
    """Resolve only the existing training-image directory and verify selected image bytes."""
    images = split_paths(data_root, "train").images
    if images is None:
        raise FileNotFoundError("Extracted training images required; no automatic extraction")
    paths: dict[str, Path] = {}
    for row in selected.itertuples(index=False):
        image_id = str(row.image)
        if Path(image_id).name != image_id or "/" in image_id or "\\" in image_id:
            raise ValueError("Unsafe image ID")
        path = images / f"{image_id}.jpg"
        if file_digest(path) != row.sha256:
            raise ValueError(f"Image content no longer matches approved manifest: {image_id}")
        paths[image_id] = path
    return paths
