import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml.config import CLASSES, PAPER_COUNTS, Config
from ml.data import (
    GT_CSV,
    IMG_DIR,
    META_CSV,
    assign_folds,
    cache_images,
    connect_split_groups,
    extract_images,
    fold_indices,
    load_cache,
    load_isic,
    make_fold_manifest,
    make_splits,
    stage,
)


def test_counts_mismatch_fails_loudly(fake_isic: Path) -> None:
    with pytest.raises(ValueError, match="differ from paper"):
        load_isic(fake_isic)


def test_missing_data_message(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="ISIC2019 not found"):
        load_isic(tmp_path)


def test_folds_grouped_stratified_disjoint(fake_isic: Path) -> None:
    df = load_isic(fake_isic, check_counts=False)
    s = make_splits(df, Config(val_frac=0.2), fake_isic)
    for k in range(5):
        tr, va, te = fold_indices(s, k)
        assert len(np.intersect1d(tr, va)) == len(np.intersect1d(tr, te)) == len(np.intersect1d(va, te)) == 0
        assert len(tr) + len(va) + len(te) == len(df)
        g = df.group.to_numpy()
        assert not set(g[tr]) & set(g[te]) and not set(g[tr]) & set(g[va]) and not set(g[va]) & set(g[te])


def test_fold_manifest_is_reproducible_grouped_and_complete(fake_isic: Path) -> None:
    df = load_isic(fake_isic, check_counts=False)
    grouped, _ = connect_split_groups(df, fake_isic)
    one = make_fold_manifest(grouped, n_folds=5, seed=17)
    two = make_fold_manifest(grouped, n_folds=5, seed=17)
    assert one.equals(two)
    assert len(one) == len(df) and set(one.test_fold) == set(range(5))
    for fold in range(5):
        test_groups = set(one.loc[one.test_fold == fold, "group"])
        train_groups = set(one.loc[one.test_fold != fold, "group"])
        assert not test_groups & train_groups
        test_hashes = set(one.loc[one.test_fold == fold, "sha256"])
        train_hashes = set(one.loc[one.test_fold != fold, "sha256"])
        assert not test_hashes & train_hashes


def test_connected_components_are_transitive_and_missing_ids_stay_singleton(tmp_path: Path) -> None:
    from PIL import Image

    root = tmp_path / "dataset"
    images_dir = root / "train" / "images"
    images_dir.mkdir(parents=True)
    Image.new("RGB", (12, 12), (10, 20, 30)).save(images_dir / "A.jpg")
    Image.new("RGB", (12, 12), (40, 50, 60)).save(images_dir / "B.jpg")
    (images_dir / "C.jpg").write_bytes((images_dir / "B.jpg").read_bytes())
    Image.new("RGB", (12, 12), (70, 80, 90)).save(images_dir / "D.jpg")
    labels = pd.DataFrame({
        "image": ["A", "B", "C", "D"], "label": [0, 0, 0, 0],
        "lesion_id": ["L1", "L1", None, None], "lesion_id_missing": [False, False, True, True],
        "metadata_missing": [False, False, False, False], "group": ["L1", "L1", "C", "D"],
    })
    grouped, stats = connect_split_groups(labels, root)
    assert grouped.group.iloc[0] == grouped.group.iloc[1] == grouped.group.iloc[2]
    assert grouped.group.iloc[3] not in set(grouped.group.iloc[:3])
    assert stats["exact_duplicate_group_count"] == 1
    assert stats["missing_lesion_id_images_linked_by_exact_hash"] == ["C"]


def test_exact_duplicate_conflicting_classes_are_reported_not_dropped(tmp_path: Path) -> None:
    from PIL import Image

    root = tmp_path / "dataset"
    images_dir = root / "train" / "images"
    images_dir.mkdir(parents=True)
    Image.new("RGB", (12, 12), (10, 20, 30)).save(images_dir / "A.jpg")
    (images_dir / "B.jpg").write_bytes((images_dir / "A.jpg").read_bytes())
    labels = pd.DataFrame({
        "image": ["A", "B"], "label": [0, 1], "lesion_id": [None, None],
        "lesion_id_missing": [True, True], "metadata_missing": [False, False], "group": ["A", "B"],
    })
    grouped, stats = connect_split_groups(labels, root)
    assert len(grouped) == 2
    assert grouped.group.nunique() == 1
    assert stats["exact_duplicate_groups_with_conflicting_class_labels"] == [
        {"images": ["A", "B"], "labels": [0, 1]}
    ]


def test_balanced_assignment_keeps_components_intact_and_deterministic() -> None:
    rows = []
    for label in range(8):
        for group_index in range(25):
            for member in range(2):
                image = f"c{label}_g{group_index}_i{member}"
                rows.append({"image": image, "label": label, "group": f"c{label}_g{group_index}",
                             "sha256": f"hash-{image}"})
    df = pd.DataFrame(rows)
    first = assign_folds(df, n_folds=5, seed=31)
    second = assign_folds(df, n_folds=5, seed=31)
    assert first.test_fold.tolist() == second.test_fold.tolist()
    for fold in range(5):
        rows_in_fold = first[first.test_fold == fold]
        assert rows_in_fold.groupby("group").test_fold.nunique().max() == 1
        assert set(rows_in_fold.label) == set(range(8))
        assert rows_in_fold.label.value_counts().to_dict() == {label: 10 for label in range(8)}
        assert len(rows_in_fold) == 80


def test_loader_retains_and_reports_missing_lesion_ids(fake_isic: Path) -> None:
    df = load_isic(fake_isic, check_counts=False)
    assert df.lesion_id_missing.any()
    missing = df.lesion_id_missing
    assert (df.loc[missing, "group"] == df.loc[missing, "image"]).all()


def test_extract_images_preserves_archives_and_is_idempotent(fake_isic: Path, tmp_path: Path) -> None:
    import shutil
    import zipfile

    root = tmp_path / "organized"
    incoming = root / "incoming"
    incoming.mkdir(parents=True)
    shutil.copy(fake_isic / GT_CSV, incoming / GT_CSV)
    shutil.copy(fake_isic / META_CSV, incoming / META_CSV)
    test_gt = incoming / "ISIC_2019_Test_GroundTruth.csv"
    test_meta = incoming / "ISIC_2019_Test_Metadata.csv"
    test_gt.write_text("image,MEL,NV,BCC,AK,BKL,DF,VASC,SCC,UNK\nISIC_TEST,0,1,0,0,0,0,0,0,0\n")
    test_meta.write_text("image,age_approx,anatom_site_general,sex\nISIC_TEST,50,torso,female\n")
    source_image = next((fake_isic / IMG_DIR).glob("*.jpg"))
    train_name = source_image.stem
    with zipfile.ZipFile(incoming / "ISIC_2019_Training_Input.zip", "w") as archive:
        archive.write(source_image, f"ISIC_2019_Training_Input/{train_name}.jpg")
    with zipfile.ZipFile(incoming / "ISIC_2019_Test_Input.zip", "w") as archive:
        archive.write(source_image, "ISIC_2019_Test_Input/ISIC_TEST.jpg")

    original_names = sorted(path.name for path in incoming.iterdir())
    assert extract_images(root) == {"train": 1, "test": 1}
    assert extract_images(root) == {"train": 0, "test": 0}
    assert sorted(path.name for path in incoming.iterdir()) == original_names
    assert (root / "train" / "images" / f"{train_name}.jpg").is_file()
    assert (root / "test" / "images" / "ISIC_TEST.jpg").is_file()


def test_stage_resumes(tmp_path: Path) -> None:
    calls: list[int] = []
    stage(tmp_path / "m", "a", lambda: calls.append(1))
    stage(tmp_path / "m", "a", lambda: calls.append(1))
    stage(tmp_path / "m", "b", lambda: calls.append(1))
    assert len(calls) == 2


def test_cache_images(fake_isic: Path, tmp_path: Path) -> None:
    df = load_isic(fake_isic, check_counts=False)
    cache_images(fake_isic, list(df.image[:5]), 32, tmp_path / "c.npy")
    arr = load_cache(tmp_path / "c.npy")
    assert arr.shape == (5, 32, 32, 3) and arr.dtype == np.uint8


@pytest.mark.skipif(not os.environ.get("ISIC_ROOT"), reason="set ISIC_ROOT to the real ISIC2019 folder")
def test_real_isic_counts_and_groups() -> None:
    root = Path(os.environ["ISIC_ROOT"])
    df = load_isic(root)
    assert {c: int((df.label == i).sum()) for i, c in enumerate(CLASSES)} == PAPER_COUNTS
    grouped, stats = connect_split_groups(df, root)
    s = make_fold_manifest(grouped, n_folds=5, seed=Config().fold_seed)
    assert stats["training_image_hashes_recalculated"] == len(df)
    assert len(s) == len(df) and s.image.nunique() == len(df)
    for k in range(5):
        fold_rows = s.test_fold.to_numpy() == k
        assert set(s.loc[fold_rows, "label"]) == set(range(len(CLASSES)))
    assert s.groupby("group").test_fold.nunique().max() == 1
    assert s.groupby("sha256").test_fold.nunique().max() == 1
    assert s.dropna(subset=["lesion_id"]).groupby("lesion_id").test_fold.nunique().max() == 1
