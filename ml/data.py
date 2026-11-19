"""ISIC2019 dataset discovery, integrity checks, fold manifests and image caches."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from ml.config import CLASSES, FOLD_SEED, PAPER_COUNTS, PAPER_N, Config

TRAIN_GT = "ISIC_2019_Training_GroundTruth.csv"
TRAIN_META = "ISIC_2019_Training_Metadata.csv"
TEST_GT = "ISIC_2019_Test_GroundTruth.csv"
TEST_META = "ISIC_2019_Test_Metadata.csv"
TRAIN_ZIP = "ISIC_2019_Training_Input.zip"
TEST_ZIP = "ISIC_2019_Test_Input.zip"
GT_CSV = TRAIN_GT  # Backward-compatible names used by existing tests and callers.
META_CSV = TRAIN_META
IMG_DIR = "ISIC_2019_Training_Input"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class SplitPaths:
    """Resolved files for one official partition; test paths are never used by the train loader."""

    ground_truth: Path
    metadata: Path
    images: Path | None
    archive: Path | None


def _existing(candidates: list[Path]) -> Path | None:
    return next((path for path in candidates if path.is_file()), None)


def split_paths(root: Path, split: str = "train") -> SplitPaths:
    """Resolve incoming, extracted-clean, and legacy ISIC layouts without copying source CSVs."""
    if split not in {"train", "test"}:
        raise ValueError("split must be 'train' or 'test'")
    title = "Training" if split == "train" else "Test"
    short = "train" if split == "train" else "test"
    gt_name, meta_name = f"ISIC_2019_{title}_GroundTruth.csv", f"ISIC_2019_{title}_Metadata.csv"
    image_name, zip_name = f"ISIC_2019_{title}_Input", f"ISIC_2019_{title}_Input.zip"
    incoming = root / "incoming"
    gt = _existing([root / short / "ground_truth.csv", root / gt_name, incoming / gt_name])
    meta = _existing([root / short / "metadata.csv", root / meta_name, incoming / meta_name])
    images = next((p for p in (root / short / "images", root / image_name) if p.is_dir()), None)
    archive = _existing([root / zip_name, incoming / zip_name])
    if gt is None or meta is None:
        raise FileNotFoundError(f"ISIC2019 not found: missing {title} ground truth or metadata under {root.resolve()}")
    return SplitPaths(gt, meta, images, archive)


def _image_ids_from_archive(path: Path) -> tuple[list[str], int, int]:
    with zipfile.ZipFile(path) as archive:
        members = [i for i in archive.infolist() if PurePosixPath(i.filename).suffix.lower() in IMAGE_SUFFIXES]
    ids = [PurePosixPath(i.filename).stem for i in members]
    return ids, len(ids), sum(i.file_size for i in members)


def load_isic(root: Path, check_counts: bool = True) -> pd.DataFrame:
    """Load training labels and lesion groups only; official test labels/metadata are never joined here.

    Rows with absent metadata or lesion IDs are retained and receive image-specific singleton groups.
    The missing counts remain visible in the returned ``metadata_missing`` and ``lesion_id_missing`` columns.
    """
    paths = split_paths(root, "train")
    gt = pd.read_csv(paths.ground_truth)
    missing = set(CLASSES) - set(gt.columns)
    if missing:
        raise ValueError(f"{paths.ground_truth.name} lacks class columns {missing}; found {list(gt.columns)}")
    onehot = gt[list(CLASSES)].to_numpy()
    if not np.isfinite(onehot).all() or not np.all(onehot.sum(1) == 1):
        raise ValueError("training ground truth must have exactly one finite positive class per image")
    if "UNK" in gt.columns and gt["UNK"].sum() != 0:
        raise ValueError("UNK-labelled training images present; unexpected for ISIC2019 training set")
    labels = pd.DataFrame({"image": gt["image"].astype(str), "label": onehot.argmax(1)})
    if labels.image.duplicated().any():
        raise ValueError("duplicate training image IDs in ground truth")

    meta = pd.read_csv(paths.metadata)
    if "image" not in meta:
        raise ValueError(f"{paths.metadata.name} has no image column")
    if meta.image.duplicated().any():
        raise ValueError("duplicate training image IDs in metadata")
    keep = [c for c in ("image", "lesion_id") if c in meta.columns]
    if "lesion_id" not in meta:
        raise ValueError(f"{paths.metadata.name} has no lesion_id column")
    df = labels.merge(meta[keep], on="image", how="left", validate="1:1", indicator=True)
    df["metadata_missing"] = df["_merge"].eq("left_only")
    df["lesion_id_missing"] = df["lesion_id"].isna()
    df["group"] = df["lesion_id"].fillna(df["image"])

    if check_counts:
        counts = {c: int((df.label == i).sum()) for i, c in enumerate(CLASSES)}
        if counts != PAPER_COUNTS or len(df) != PAPER_N:
            raise ValueError(f"class counts {counts} (n={len(df)}) differ from paper {PAPER_COUNTS}")
    return df.drop(columns="_merge")


def validate_downloads(root: Path, check_crc: bool = False, check_images: bool = False) -> dict:
    """Audit source CSVs and ZIP manifests without extracting or modifying downloaded files."""
    result: dict = {"root": str(root.resolve()), "partitions": {}}
    for split in ("train", "test"):
        paths = split_paths(root, split)
        gt, meta = pd.read_csv(paths.ground_truth), pd.read_csv(paths.metadata)
        if "image" not in gt or "image" not in meta:
            raise ValueError(f"{split} CSV files must both contain an image column")
        if gt.image.duplicated().any() or meta.image.duplicated().any():
            raise ValueError(f"duplicate {split} image IDs in CSV files")
        if paths.archive is None and paths.images is None:
            raise FileNotFoundError(f"No extracted image directory or input archive for {split}")
        ids: list[str]
        archive_images = None
        uncompressed_bytes = 0
        crc_bad_member = None
        unreadable_images: list[str] = []
        if paths.archive:
            ids, archive_images, uncompressed_bytes = _image_ids_from_archive(paths.archive)
            if check_crc:
                with zipfile.ZipFile(paths.archive) as archive:
                    crc_bad_member = archive.testzip()
            if check_images:
                if paths.images:
                    for file in paths.images.iterdir():
                        if file.suffix.lower() not in IMAGE_SUFFIXES:
                            continue
                        try:
                            with Image.open(file) as image:
                                image.verify()
                        except (OSError, ValueError):
                            unreadable_images.append(file.stem)
                else:
                    with zipfile.ZipFile(paths.archive) as archive:
                        for member in archive.infolist():
                            if PurePosixPath(member.filename).suffix.lower() not in IMAGE_SUFFIXES:
                                continue
                            image_id = PurePosixPath(member.filename).stem
                            try:
                                with archive.open(member) as stream, Image.open(stream) as image:
                                    image.verify()
                            except (OSError, ValueError, zipfile.BadZipFile):
                                unreadable_images.append(image_id)
        else:
            assert paths.images is not None
            ids = sorted(p.stem for p in paths.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        gt_ids, meta_ids, image_ids = set(gt.image.astype(str)), set(meta.image.astype(str)), set(ids)
        extracted_ids = None
        if paths.images:
            extracted_ids = [p.stem for p in paths.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
        extracted_set = set(extracted_ids) if extracted_ids is not None else set()
        record = {
            "ground_truth_rows": len(gt), "metadata_rows": len(meta), "archive_image_members": archive_images,
            "extracted_image_files": (
                len(extracted_ids) if extracted_ids is not None else (len(ids) if archive_images is None else None)
            ),
            "uncompressed_image_bytes": uncompressed_bytes,
            "duplicate_ground_truth_ids": int(gt.image.duplicated().sum()),
            "duplicate_metadata_ids": int(meta.image.duplicated().sum()),
            "duplicate_archive_ids": len(ids) - len(image_ids),
            "duplicate_extracted_ids": (
                len(extracted_ids) - len(extracted_set) if extracted_ids is not None else None
            ),
            "ground_truth_missing_images": sorted(gt_ids - image_ids),
            "images_missing_ground_truth": sorted(image_ids - gt_ids),
            "extracted_images_missing_ground_truth": sorted(extracted_set - gt_ids),
            "ground_truth_missing_extracted_images": (
                sorted(gt_ids - extracted_set) if extracted_ids is not None else None
            ),
            "metadata_missing_ground_truth": sorted(gt_ids - meta_ids),
            "metadata_extra_ids": sorted(meta_ids - gt_ids),
            "metadata_rows_missing_lesion_id": int(meta.lesion_id.isna().sum()) if "lesion_id" in meta else None,
            "metadata_has_lesion_id": "lesion_id" in meta.columns,
            "zip_crc_bad_member": crc_bad_member,
            "zip_crc_checked": bool(check_crc or (check_images and paths.images is None)),
            "unreadable_image_ids": unreadable_images if check_images else None,
            "ground_truth_columns": list(gt.columns), "metadata_columns": list(meta.columns),
            "image_id_examples": ids[:5],
        }
        result["partitions"][split] = record
    train_gt = pd.read_csv(split_paths(root, "train").ground_truth)
    class_cols = list(CLASSES)
    result["training_class_counts"] = {c: int(train_gt[c].sum()) for c in class_cols}
    result["training_onehot_invalid_rows"] = int((train_gt[class_cols].sum(axis=1) != 1).sum())
    result["training_unk_count"] = int(train_gt["UNK"].sum()) if "UNK" in train_gt else 0
    result["official_test_separate"] = True
    return result


def extract_images(root: Path) -> dict[str, int]:
    """Extract both image archives into train/images and test/images, without overwriting originals.

    Performs a combined free-space preflight before writing anything. Existing complete outputs are reused.
    """
    plans: list[tuple[str, Path, Path, list[zipfile.ZipInfo]]] = []
    required = 0
    for split in ("train", "test"):
        paths = split_paths(root, split)
        if paths.archive is None:
            if paths.images is not None:
                continue
            raise FileNotFoundError(f"No image archive for {split}")
        with zipfile.ZipFile(paths.archive) as archive:
            members = [i for i in archive.infolist() if PurePosixPath(i.filename).suffix.lower() in IMAGE_SUFFIXES]
        if any(PurePosixPath(i.filename).is_absolute() or ".." in PurePosixPath(i.filename).parts for i in members):
            raise ValueError(f"unsafe image path in archive {paths.archive.name}")
        ids = [PurePosixPath(i.filename).stem for i in members]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate image IDs inside {paths.archive.name}")
        target = root / split / "images"
        missing_members = []
        for member in members:
            destination = target / PurePosixPath(member.filename).name
            if destination.exists():
                if destination.stat().st_size != member.file_size:
                    raise FileExistsError(f"existing extracted image has a different size: {destination}")
            else:
                missing_members.append(member)
        plans.append((split, paths.archive, target, missing_members))
        required += sum(member.file_size for member in missing_members)
    free = shutil.disk_usage(root).free
    if required > free:
        raise OSError(f"insufficient disk space: extraction needs {required:,} bytes, only {free:,} bytes free")
    extracted: dict[str, int] = {}
    for split, archive_path, target, missing_members in plans:
        target.mkdir(parents=True, exist_ok=True)
        count = 0
        with zipfile.ZipFile(archive_path) as archive:
            for member in missing_members:
                rel = PurePosixPath(member.filename)
                if rel.is_absolute() or ".." in rel.parts:
                    raise ValueError(f"unsafe archive path {member.filename!r}")
                destination = target / rel.name
                if destination.exists():
                    raise FileExistsError(f"refusing to overwrite extracted image {destination}")
                with archive.open(member) as source, destination.open("xb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                count += 1
        extracted[split] = count
    return extracted


def validate_extracted_images(root: Path, split: str = "train") -> list[str]:
    """Decode-check extracted images; return IDs whose files are missing or unreadable."""
    paths = split_paths(root, split)
    if paths.images is None:
        raise FileNotFoundError(f"{split} images have not been extracted")
    gt = pd.read_csv(paths.ground_truth)
    broken = []
    for image_id in gt.image.astype(str):
        matches = [paths.images / f"{image_id}{suffix}" for suffix in (".jpg", ".jpeg", ".png")]
        file = next((p for p in matches if p.is_file()), None)
        if file is None:
            broken.append(image_id)
            continue
        try:
            with Image.open(file) as image:
                image.verify()
        except (OSError, ValueError):
            broken.append(image_id)
    return broken


class _UnionFind:
    """Small disjoint-set structure for transitive lesion and exact-image relationships."""

    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: int, right: int) -> None:
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.rank[a] < self.rank[b]:
            a, b = b, a
        self.parent[b] = a
        if self.rank[a] == self.rank[b]:
            self.rank[a] += 1


def _file_sha256(path: Path, chunk_bytes: int = 1024 * 1024) -> str:
    """Hash a file in bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def connect_split_groups(df: pd.DataFrame, root: Path) -> tuple[pd.DataFrame, dict]:
    """Build transitive components from known lesion IDs and exact image SHA-256 matches.

    No demographic field is used to infer identity. Missing-lesion-ID images remain singletons unless
    exact image bytes connect them to another row. The function reads training images only.
    """
    image_root = next((p for p in (root / "train" / "images", root / IMG_DIR) if p.is_dir()), None)
    if image_root is None:
        raise FileNotFoundError("training images are not extracted; exact-duplicate grouping requires image files")
    records = df.reset_index(drop=True).copy()
    n = len(records)
    union = _UnionFind(n)
    image_to_row = {str(image): i for i, image in enumerate(records.image)}
    if len(image_to_row) != n:
        raise ValueError("duplicate image IDs in rows passed to connected-group construction")

    hashes = []
    for image_id in records.image.astype(str):
        file = _image_path_in(image_root, image_id)
        if not file.is_file():
            raise FileNotFoundError(f"training image missing for {image_id}: {file}")
        hashes.append(_file_sha256(file))

    by_lesion: dict[str, int] = {}
    for row, lesion_id in enumerate(records.lesion_id):
        if pd.isna(lesion_id) or not str(lesion_id):
            continue
        key = str(lesion_id)
        if key in by_lesion:
            union.union(row, by_lesion[key])
        else:
            by_lesion[key] = row
    by_hash: dict[str, list[int]] = defaultdict(list)
    for row, digest in enumerate(hashes):
        by_hash[digest].append(row)
    duplicate_rows = [members for members in by_hash.values() if len(members) > 1]
    for members in duplicate_rows:
        first = members[0]
        for row in members[1:]:
            union.union(first, row)

    components: dict[int, list[int]] = defaultdict(list)
    for row in range(n):
        components[union.find(row)].append(row)
    component_ids = np.empty(n, dtype=object)
    for members in components.values():
        representative = min(str(records.image.iloc[row]) for row in members)
        component_id = f"component:{representative}"
        component_ids[members] = component_id
    records["sha256"] = hashes
    records["group"] = component_ids

    duplicate_label_conflicts = []
    for members in duplicate_rows:
        labels = sorted(set(int(records.label.iloc[row]) for row in members))
        if len(labels) > 1:
            duplicate_label_conflicts.append({"images": [str(records.image.iloc[row]) for row in members],
                                              "labels": labels})
    lesion_component_conflicts = []
    for members in duplicate_rows:
        lesion_ids = sorted({str(records.lesion_id.iloc[row]) for row in members
                             if not pd.isna(records.lesion_id.iloc[row])})
        if len(lesion_ids) > 1:
            lesion_component_conflicts.append({"images": [str(records.image.iloc[row]) for row in members],
                                                "lesion_ids": lesion_ids})
    missing_rows = records.lesion_id_missing.to_numpy(dtype=bool)
    exact_linked_missing = sorted(
        str(records.image.iloc[row]) for members in duplicate_rows for row in members if missing_rows[row]
    )
    stats = {
        "algorithm": "union-find connected components over non-missing lesion_id and exact SHA-256",
        "training_image_hashes_recalculated": n,
        "sha256_algorithm": "SHA-256 over original extracted image file bytes",
        "connected_component_count": len(components),
        "non_missing_lesion_id_count": len(by_lesion),
        "exact_duplicate_group_count": len(duplicate_rows),
        "images_in_exact_duplicate_groups": sum(len(members) for members in duplicate_rows),
        "exact_duplicate_pair_count": sum(len(members) * (len(members) - 1) // 2 for members in duplicate_rows),
        "exact_duplicate_groups_with_conflicting_class_labels": duplicate_label_conflicts,
        "exact_duplicate_groups_with_multiple_lesion_ids": lesion_component_conflicts,
        "missing_lesion_id_images_linked_by_exact_hash": exact_linked_missing,
        "missing_lesion_id_singletons": int(missing_rows.sum() - len(exact_linked_missing)),
    }
    return records, stats


def _balance_objective(class_counts: np.ndarray, fold_sizes: np.ndarray, target_classes: np.ndarray,
                       target_size: float) -> float:
    class_error = np.mean(np.square((class_counts - target_classes[None, :]) / target_classes[None, :]))
    size_error = np.mean(np.square((fold_sizes - target_size) / target_size))
    return float(class_error + size_error)


def assign_folds(df: pd.DataFrame, n_folds: int, seed: int) -> pd.DataFrame:
    """Deterministically balance whole connected components across folds.

    Components are indivisible. A seeded greedy assignment processes larger/rarer components first,
    followed by deterministic whole-component relocation while the class-and-size objective improves.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    if "group" not in df or "sha256" not in df:
        raise ValueError("assign_folds requires connected group IDs and SHA-256 values")
    y = df.label.to_numpy(dtype=np.int64)
    classes = np.unique(y)
    class_to_pos = {int(label): pos for pos, label in enumerate(classes)}
    group_rows = [np.asarray(rows, dtype=np.int64) for rows in df.groupby("group", sort=False).indices.values()]
    vectors = np.zeros((len(group_rows), len(classes)), dtype=np.int64)
    for i, rows in enumerate(group_rows):
        for label in y[rows]:
            vectors[i, class_to_pos[int(label)]] += 1
    class_totals = np.bincount([class_to_pos[int(label)] for label in y], minlength=len(classes))
    targets = class_totals.astype(float) / n_folds
    target_size = len(df) / n_folds
    rng = np.random.default_rng(seed)
    tie_order = rng.permutation(len(group_rows))
    tie_rank = np.empty(len(group_rows), dtype=np.int64)
    tie_rank[tie_order] = np.arange(len(group_rows))
    priority = np.sum(np.square(vectors / class_totals[None, :]), axis=1) + np.square(vectors.sum(1) / len(df))
    order = sorted(tie_order.tolist(), key=lambda i: (-priority[i], -len(group_rows[i]), tie_rank[i]))

    fold_classes = np.zeros((n_folds, len(classes)), dtype=np.int64)
    fold_sizes = np.zeros(n_folds, dtype=np.int64)
    group_fold = np.full(len(group_rows), -1, dtype=np.int16)
    for group_pos in order:
        scores = []
        for fold_idx in range(n_folds):
            fold_classes[fold_idx] += vectors[group_pos]
            fold_sizes[fold_idx] += len(group_rows[group_pos])
            scores.append(_balance_objective(fold_classes, fold_sizes, targets, target_size))
            fold_classes[fold_idx] -= vectors[group_pos]
            fold_sizes[fold_idx] -= len(group_rows[group_pos])
        best = np.flatnonzero(np.isclose(scores, min(scores), rtol=0, atol=1e-12))
        chosen = int(best[rng.integers(len(best))])
        group_fold[group_pos] = chosen
        fold_classes[chosen] += vectors[group_pos]
        fold_sizes[chosen] += len(group_rows[group_pos])

    # Improve the objective by moving complete components only; no image-level split is permitted.
    for _ in range(3):
        changed = False
        for group_pos in rng.permutation(len(group_rows)):
            old = int(group_fold[group_pos])
            old_objective = _balance_objective(fold_classes, fold_sizes, targets, target_size)
            fold_classes[old] -= vectors[group_pos]
            fold_sizes[old] -= len(group_rows[group_pos])
            scores = []
            for fold_idx in range(n_folds):
                fold_classes[fold_idx] += vectors[group_pos]
                fold_sizes[fold_idx] += len(group_rows[group_pos])
                scores.append(_balance_objective(fold_classes, fold_sizes, targets, target_size))
                fold_classes[fold_idx] -= vectors[group_pos]
                fold_sizes[fold_idx] -= len(group_rows[group_pos])
            best_score = min(scores)
            if best_score < old_objective - 1e-12:
                best = np.flatnonzero(np.isclose(scores, best_score, rtol=0, atol=1e-12))
                new = int(best[rng.integers(len(best))])
                group_fold[group_pos] = new
                fold_classes[new] += vectors[group_pos]
                fold_sizes[new] += len(group_rows[group_pos])
                changed |= new != old
            else:
                fold_classes[old] += vectors[group_pos]
                fold_sizes[old] += len(group_rows[group_pos])
        if not changed:
            break

    fold_assignment = np.full(len(df), -1, dtype=np.int16)
    for group_pos, rows in enumerate(group_rows):
        fold_assignment[rows] = group_fold[group_pos]
    if (fold_assignment < 0).any():
        raise RuntimeError("fold assignment did not cover every training row")
    if any(np.unique(y[fold_assignment == k]).size != len(classes) for k in range(n_folds)):
        raise RuntimeError("at least one fold does not contain every class")
    return df.assign(test_fold=fold_assignment)


def make_fold_manifest(grouped_df: pd.DataFrame, n_folds: int = 5, seed: int = FOLD_SEED) -> pd.DataFrame:
    """Create the training-only image, class, lesion-component, SHA-256 and fold manifest."""
    assigned = assign_folds(grouped_df, n_folds, seed)
    return assigned[["image", "label", "lesion_id", "group", "sha256", "test_fold"]].copy()


def make_splits(df: pd.DataFrame, cfg: Config, root: Path) -> pd.DataFrame:
    """Build exact-duplicate/lesion connected groups and assign test and validation folds."""
    grouped, _ = connect_split_groups(df, root)
    folded = assign_folds(grouped, cfg.n_folds, cfg.fold_seed)
    y, groups = folded.label.to_numpy(), folded.group.to_numpy()
    test, val = folded.test_fold.to_numpy(), np.full(len(df), -1, dtype=int)
    n_val = round(1 / cfg.val_frac)
    for k in range(cfg.n_folds):
        train_idx = np.flatnonzero(test != k)
        splitter = StratifiedGroupKFold(n_splits=n_val, shuffle=True, random_state=cfg.fold_seed + k)
        _, val_local = next(splitter.split(train_idx, y[train_idx], groups[train_idx]))
        val[train_idx[val_local]] = k
    return folded.assign(val_fold=val)


def fold_indices(splits: pd.DataFrame, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return row indices (train, val, test) for test fold k."""
    test = splits.test_fold.to_numpy() == k
    val = splits.val_fold.to_numpy() == k
    return np.flatnonzero(~test & ~val), np.flatnonzero(val), np.flatnonzero(test)


def stage(marker: Path, key: str, fn: Callable[[], None]) -> None:
    """Run fn unless marker records the same config key. Marker is written only after fn completes."""
    if marker.exists() and marker.read_text() == key:
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    fn()
    marker.write_text(key)


def _image_path(root: Path, name: str) -> Path:
    paths = split_paths(root, "train")
    if paths.images is None:
        raise FileNotFoundError("training images are not extracted; run the Phase 1 dataset preparation command")
    return _image_path_in(paths.images, name)


def _image_path_in(images: Path, name: str) -> Path:
    for suffix in (".jpg", ".jpeg", ".png"):
        candidate = images / f"{name}{suffix}"
        if candidate.is_file():
            return candidate
    return images / f"{name}.jpg"


def _load_resized(path: Path, res: int) -> np.ndarray:
    """Decode and resize one RGB image using the existing project preprocessing."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((res, res), Image.Resampling.BICUBIC))


def cache_images(root: Path, images: list[str], res: int, out: Path, workers: int = 8) -> None:
    """Write an (N, res, res, 3) uint8 memmap using sorted, format-aware dataset paths."""
    dataset_images = split_paths(root, "train").images
    if dataset_images is None:
        raise FileNotFoundError("training images are not extracted; run the Phase 1 dataset preparation command")
    arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint8, shape=(len(images), res, res, 3))
    paths = [_image_path_in(dataset_images, name) for name in images]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, image in enumerate(executor.map(lambda p: _load_resized(p, res), paths)):
            arr[i] = image
    arr.flush()


def load_cache(path: Path) -> np.ndarray:
    """Open a cached array read-only as a memory map."""
    return np.load(path, mmap_mode="r")


def write_validation_report(
    root: Path, out: Path, check_crc: bool = False, check_images: bool = False, fold_seed: int = FOLD_SEED
) -> dict:
    """Validate source data, then atomically write the connected-group fold manifest and report."""
    report = validate_downloads(root, check_crc=check_crc, check_images=check_images)
    train = load_isic(root)
    grouped, duplicate_stats = connect_split_groups(train, root)
    manifest = make_fold_manifest(grouped, n_folds=5, seed=fold_seed)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "fold_manifest.csv"
    historical_path = None
    if manifest_path.exists():
        historical_path = out / "fold_manifest_historical_lesion_only_seed21.csv"
        suffix = 1
        while historical_path.exists():
            historical_path = out / f"fold_manifest_historical_lesion_only_seed21_{suffix}.csv"
            suffix += 1
        shutil.copy2(manifest_path, historical_path)

    fold_ids = manifest.test_fold.to_numpy()
    fold_sizes = np.bincount(fold_ids, minlength=5)
    fold_counts = {
        str(f): {c: int(((manifest.test_fold == f) & (manifest.label == i)).sum())
                 for i, c in enumerate(CLASSES)}
        for f in range(5)
    }
    component_folds = manifest.groupby("group").test_fold.nunique()
    lesion_rows = manifest[manifest.lesion_id.notna()]
    lesion_folds = lesion_rows.groupby("lesion_id").test_fold.nunique()
    duplicate_folds = manifest.groupby("sha256").test_fold.nunique()
    class_counts = np.stack([[fold_counts[str(f)][c] for c in CLASSES] for f in range(5)])
    total_by_class = np.bincount(manifest.label.to_numpy(), minlength=len(CLASSES))

    previous_cross_duplicates = []
    if manifest_path.exists():
        previous = pd.read_csv(manifest_path)
        old_hashes = grouped.set_index("image").sha256.to_dict()
        previous["sha256"] = previous.image.map(old_hashes)
        for digest, rows in previous.groupby("sha256", sort=True):
            folds = sorted(int(v) for v in rows.test_fold.unique())
            if len(rows) > 1 and len(folds) > 1:
                previous_cross_duplicates.append({"sha256": str(digest), "images": sorted(rows.image.astype(str)),
                                                  "previous_folds": folds})

    failures = {
        "rows_covered_once": len(manifest) == len(train) == int(np.unique(manifest.image).size),
        "connected_components_cross_folds": int((component_folds > 1).sum()),
        "known_lesion_ids_cross_folds": int((lesion_folds > 1).sum()),
        "exact_sha256_groups_cross_folds": int((duplicate_folds > 1).sum()),
        "all_classes_in_every_fold": bool(np.all(class_counts > 0)),
    }
    if (not failures["rows_covered_once"] or failures["connected_components_cross_folds"]
            or failures["known_lesion_ids_cross_folds"] or failures["exact_sha256_groups_cross_folds"]
            or not failures["all_classes_in_every_fold"]):
        raise RuntimeError(f"refusing to write invalid fold manifest: {failures}")

    manifest_tmp = manifest_path.with_suffix(".csv.tmp")
    manifest.to_csv(manifest_tmp, index=False)
    manifest_tmp.replace(manifest_path)
    report["fold_counts"] = {
        str(f): fold_counts[str(f)] for f in range(5)
    }
    report["fold_sizes"] = {str(f): int(v) for f, v in enumerate(fold_sizes)}
    report["fold_seed"] = fold_seed
    report["split_algorithm"] = "seeded greedy whole-component assignment with three improving relocation passes"
    report["split_objective"] = (
        "minimize normalized per-class count error plus normalized fold-size error; components are indivisible"
    )
    report["group_construction"] = duplicate_stats["algorithm"]
    report["fold_policy"] = (
        "union non-missing lesion_id and exact SHA-256 image components; group integrity is a hard constraint"
    )
    report["duplicate_statistics"] = duplicate_stats
    report["leakage_checks"] = failures
    report["previous_manifest_historical_copy"] = str(historical_path) if historical_path else None
    report["previous_manifest_cross_fold_exact_duplicate_pairs"] = previous_cross_duplicates
    report["fold_balance"] = {
        "expected_total_per_fold": len(manifest) / 5,
        "total_min": int(fold_sizes.min()), "total_max": int(fold_sizes.max()),
        "total_max_abs_deviation_pct": float(
            np.max(np.abs(fold_sizes - len(manifest) / 5) / (len(manifest) / 5) * 100)
        ),
        "expected_per_class": {c: float(total_by_class[i] / 5) for i, c in enumerate(CLASSES)},
        "class_min": {c: int(class_counts[:, i].min()) for i, c in enumerate(CLASSES)},
        "class_max": {c: int(class_counts[:, i].max()) for i, c in enumerate(CLASSES)},
    }
    report["missing_metadata_rows_retained"] = int(train.metadata_missing.sum())
    report["missing_lesion_id_rows_retained"] = int(train.lesion_id_missing.sum())
    report_tmp = out / "validation_report.json.tmp"
    report_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report_tmp.replace(out / "validation_report.json")
    return report


def main() -> None:
    """Audit downloaded archives and optionally extract images to the clean partition layout."""
    parser = argparse.ArgumentParser(description="Validate and organize the official ISIC2019 download")
    parser.add_argument("--data_root", type=Path, default=Path("data/raw/isic2019"))
    parser.add_argument("--report_dir", type=Path, default=Path("data/processed/isic2019"))
    parser.add_argument("--fold_seed", type=int, default=FOLD_SEED)
    parser.add_argument("--check_crc", action="store_true", help="stream all archive members and verify ZIP CRCs")
    parser.add_argument(
        "--check_images", action="store_true", help="decode-check every archived image without extraction"
    )
    parser.add_argument("--extract", action="store_true", help="extract to train/images and test/images")
    args = parser.parse_args()
    report = write_validation_report(
        args.data_root, args.report_dir, check_crc=args.check_crc, check_images=args.check_images,
        fold_seed=args.fold_seed,
    )
    print(json.dumps(report, indent=2))
    if args.extract:
        print("extracted_images", extract_images(args.data_root))


if __name__ == "__main__":
    main()
