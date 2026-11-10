import pandas as pd
import pytest

from skin_lesion.data.loader import CLASS_ORDER
from skin_lesion.data.splits import GroupedSplitGenerator
from skin_lesion.exceptions import SplitIntegrityError


@pytest.fixture
def grouped_data():
    rows = []
    # Ten independent lesion groups per class, with two images per lesion.
    for class_index, label in enumerate(CLASS_ORDER):
        for group_index in range(10):
            lesion_id = f"lesion_{class_index}_{group_index}"
            for image_index in range(2):
                rows.append({
                    "image_id": f"image_{class_index}_{group_index}_{image_index}",
                    "lesion_id": lesion_id,
                    "dx": label,
                })
    return pd.DataFrame(rows)


def _groups(frame):
    return set(frame.lesion_id)


def test_five_outer_folds_are_grouped_stratified_and_cover_each_row_once(grouped_data):
    splitter = GroupedSplitGenerator(n_outer_folds=5, random_state=9)
    folds = splitter.generate_outer_folds(grouped_data)
    assert len(folds) == 5
    test_indices = []
    for train_indices, test_indices_fold in folds:
        train = grouped_data.iloc[train_indices]
        test = grouped_data.iloc[test_indices_fold]
        assert not (_groups(train) & _groups(test))
        train_counts = train.dx.value_counts()
        test_counts = test.dx.value_counts()
        assert all(abs(train_counts.get(label, 0) - 16) <= 4 for label in CLASS_ORDER)
        assert all(abs(test_counts.get(label, 0) - 4) <= 4 for label in CLASS_ORDER)
        test_indices.extend(test_indices_fold.tolist())
    assert sorted(test_indices) == list(range(len(grouped_data)))


def test_inner_validation_is_disjoint_and_near_configured_fraction(grouped_data):
    splitter = GroupedSplitGenerator(val_fraction=0.15, random_state=11)
    outer_train_indices, test_indices = splitter.generate_outer_folds(grouped_data)[0]
    outer_train = grouped_data.iloc[outer_train_indices]
    test = grouped_data.iloc[test_indices]
    train, val = splitter.generate_inner_validation(outer_train)
    assert not (_groups(train) & _groups(val))
    assert set(train.dx) == set(val.dx) == set(CLASS_ORDER)
    assert abs(len(val) / len(outer_train) - 0.15) < 0.04
    assert splitter.validate_split_integrity(train, val, test)
    assert set(val.dx) == set(CLASS_ORDER)


def test_integrity_check_rejects_leakage(grouped_data):
    train = grouped_data.iloc[:30]
    val = grouped_data.iloc[20:40]
    test = grouped_data.iloc[60:]
    with pytest.raises(SplitIntegrityError, match="lesion_id leakage"):
        GroupedSplitGenerator().validate_split_integrity(train, val, test)


def test_outer_splits_accept_and_preserve_imagerecords(grouped_data):
    from skin_lesion.dataclasses import ImageRecord

    from pathlib import Path

    records = [ImageRecord(row.image_id, row.lesion_id, row.dx, Path("unused"))
               for row in grouped_data.itertuples(index=False)]
    folds = GroupedSplitGenerator().generate_outer_folds(records)
    assert len(folds) == 5
    train, val = GroupedSplitGenerator(val_fraction=0.15).generate_inner_validation(records)
    assert all(isinstance(record, ImageRecord) for record in train + val)
    assert not ({item.lesion_id for item in train} & {item.lesion_id for item in val})
