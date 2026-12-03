import shutil
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

pytest.importorskip("kagglehub")

from scripts import download_ham10000 as downloader
from skin_lesion.data.loader import CLASS_ORDER
from skin_lesion.exceptions import DataLoadError


def _make_source(root: Path, prefix: str = "ISIC") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    part1 = root / "HAM10000_images_part_1"
    part2 = root / "HAM10000_images_part_2"
    part1.mkdir()
    part2.mkdir()
    rows = []
    for index, label in enumerate(CLASS_ORDER):
        image_id = f"{prefix}_{index:04d}"
        rows.append({"image_id": image_id, "lesion_id": f"lesion_{prefix}_{index}", "dx": label})
        destination = part1 if index % 2 == 0 else part2
        Image.new("RGB", (32, 32), (index * 20, 60, 120)).save(destination / f"{image_id}.jpg")
    pd.DataFrame(rows).to_csv(root / "HAM10000_metadata.csv", index=False)
    return root


def _make_active(root: Path, prefix: str = "ISIC") -> Path:
    source = _make_source(root / "active-source", prefix)
    active = root / "HAM10000"
    active.mkdir()
    shutil.copy2(source / "HAM10000_metadata.csv", active / "HAM10000_metadata.csv")
    for source_name, active_name in (("HAM10000_images_part_1", "images_part1"), ("HAM10000_images_part_2", "images_part2")):
        shutil.copytree(source / source_name, active / active_name)
    return active


def _stage(source: Path, parent: Path):
    return downloader.stage_dataset(source, parent, expected_records=len(CLASS_ORDER))


def test_stage_validates_and_reports_destination_file_count(tmp_path):
    source = _make_source(tmp_path / "cache")
    stage = _stage(source, tmp_path)
    assert len(list((stage / "images_part1").glob("*.jpg"))) + len(list((stage / "images_part2").glob("*.jpg"))) == 7
    assert (stage / "HAM10000_metadata.csv").is_file()


def test_existing_identical_dataset_is_idempotent(tmp_path):
    active = _make_active(tmp_path)
    original_hash = downloader.dataset_fingerprint(active, expected_records=7)
    stage = _stage(tmp_path / "active-source", tmp_path)
    assert downloader.promote_staged_dataset(stage, active, expected_records=7) is False
    assert downloader.dataset_fingerprint(active, expected_records=7) == original_hash
    assert stage.exists()


def test_different_existing_dataset_requires_explicit_replace_and_retains_backup(tmp_path):
    active = _make_active(tmp_path, "OLD")
    old_hash = downloader.dataset_fingerprint(active, expected_records=7)
    stage = _stage(_make_source(tmp_path / "new-source", "NEW"), tmp_path)
    with pytest.raises(downloader.DatasetPromotionError, match="--replace-existing"):
        downloader.promote_staged_dataset(stage, active, expected_records=7)
    assert downloader.dataset_fingerprint(active, expected_records=7) == old_hash

    assert downloader.promote_staged_dataset(stage, active, replace_existing=True, expected_records=7)
    backups = list(tmp_path.glob(".HAM10000-backup-*"))
    assert len(backups) == 1
    assert downloader.dataset_fingerprint(backups[0], expected_records=7) == old_hash
    assert "NEW_" in (active / "HAM10000_metadata.csv").read_text(encoding="utf-8")


def test_corrupt_active_destination_is_preserved_until_explicit_valid_replacement(tmp_path):
    active = _make_active(tmp_path, "ACTIVE")
    active_image = next((active / "images_part1").glob("*.jpg"))
    active_image.write_bytes(b"pre-existing corrupt user data")
    original_bytes = active_image.read_bytes()
    stage = _stage(_make_source(tmp_path / "new-source", "REPLACEMENT"), tmp_path)
    with pytest.raises(downloader.DatasetPromotionError, match="different or invalid dataset"):
        downloader.promote_staged_dataset(stage, active, expected_records=7)
    assert active_image.read_bytes() == original_bytes

    assert downloader.promote_staged_dataset(stage, active, replace_existing=True, expected_records=7)
    backup = next(tmp_path.glob(".HAM10000-backup-*"))
    assert next((backup / "images_part1").glob("*.jpg")).read_bytes() == original_bytes
    assert len(downloader._validate_dataset(active, 7)) == 7


@pytest.mark.parametrize("damage", ["missing_metadata", "missing_image", "extra_image", "duplicate_metadata", "duplicate_stem", "corrupt_image", "empty_part"])
def test_stage_rejects_invalid_source_without_touching_active(tmp_path, damage):
    active = _make_active(tmp_path, "ACTIVE")
    active_hash = downloader.dataset_fingerprint(active, expected_records=7)
    source = _make_source(tmp_path / "bad-source", "BAD")
    part1, part2 = source / "HAM10000_images_part_1", source / "HAM10000_images_part_2"
    if damage == "missing_metadata":
        (source / "HAM10000_metadata.csv").unlink()
    elif damage == "missing_image":
        next(iter(part1.glob("*.jpg"))).unlink()
    elif damage == "extra_image":
        Image.new("RGB", (32, 32)).save(part1 / "unreferenced.jpg")
    elif damage == "duplicate_metadata":
        metadata = pd.read_csv(source / "HAM10000_metadata.csv")
        pd.concat([metadata, metadata.iloc[[0]]]).to_csv(source / "HAM10000_metadata.csv", index=False)
    elif damage == "duplicate_stem":
        original = next(iter(part1.glob("*.jpg")))
        shutil.copy2(original, part2 / original.name)
    elif damage == "corrupt_image":
        next(iter(part1.glob("*.jpg"))).write_bytes(b"not an image")
    elif damage == "empty_part":
        for path in part2.iterdir():
            path.unlink()

    with pytest.raises((DataLoadError, FileNotFoundError, downloader.DatasetPromotionError)):
        _stage(source, tmp_path)
    assert downloader.dataset_fingerprint(active, expected_records=7) == active_hash
    assert not list(tmp_path.glob(".HAM10000-staging-*"))


def test_copy_failure_cleans_only_owned_staging_and_preserves_active(tmp_path, monkeypatch):
    active = _make_active(tmp_path, "ACTIVE")
    old_hash = downloader.dataset_fingerprint(active, expected_records=7)
    source = _make_source(tmp_path / "source", "NEXT")
    original_copy = downloader.shutil.copy2

    def fail_image_copy(src, dst, *args, **kwargs):
        if Path(src).suffix == ".jpg":
            raise OSError("simulated copy failure")
        return original_copy(src, dst, *args, **kwargs)

    monkeypatch.setattr(downloader.shutil, "copy2", fail_image_copy)
    with pytest.raises(OSError, match="simulated copy failure"):
        _stage(source, tmp_path)
    assert downloader.dataset_fingerprint(active, expected_records=7) == old_hash
    assert not list(tmp_path.glob(".HAM10000-staging-*"))


def test_promotion_failure_restores_original_destination(tmp_path, monkeypatch):
    active = _make_active(tmp_path, "ACTIVE")
    old_hash = downloader.dataset_fingerprint(active, expected_records=7)
    stage = _stage(_make_source(tmp_path / "source", "NEXT"), tmp_path)
    original_replace = downloader.os.replace
    failed = False

    def fail_stage_promotion(src, dst):
        nonlocal failed
        if Path(src) == stage and Path(dst) == active and not failed:
            failed = True
            raise OSError("simulated promotion failure")
        return original_replace(src, dst)

    monkeypatch.setattr(downloader.os, "replace", fail_stage_promotion)
    with pytest.raises(downloader.DatasetPromotionError, match="original dataset was restored"):
        downloader.promote_staged_dataset(stage, active, replace_existing=True, expected_records=7)
    assert downloader.dataset_fingerprint(active, expected_records=7) == old_hash
    assert stage.exists()
