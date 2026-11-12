from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from skin_lesion.exceptions import TrainingError
from skin_lesion.training.oof_recorder import (
    DEFAULT_CLASS_ORDER,
    OOFRecorder,
)


@pytest.fixture
def valid_oof_records():
    """Generates 14 valid mock OOF prediction records across 2 folds."""
    records = []
    for i in range(14):
        dx = DEFAULT_CLASS_ORDER[i % len(DEFAULT_CLASS_ORDER)]
        fold_idx = i % 2

        # Create calibrated probs where dx has highest probability
        probs = [0.05] * len(DEFAULT_CLASS_ORDER)
        target_idx = DEFAULT_CLASS_ORDER.index(dx)
        probs[target_idx] = 1.0 - 0.05 * (len(DEFAULT_CLASS_ORDER) - 1)

        row = {
            "image_id": f"ISIC_{i:04d}",
            "lesion_id": f"HAM_L_{i:04d}",
            "dx": dx,
            "fold_idx": fold_idx,
            "temperature": 1.0,
            "high_risk_threshold": 0.4 + 0.1 * fold_idx,
            "high_risk_val_sensitivity": 0.8,
            "high_risk_val_specificity": 0.92,
            "high_risk_specificity_feasible": True,
            "predicted_class": dx,
            "model_version": "0.1.0",
        }
        for c_idx, c_name in enumerate(DEFAULT_CLASS_ORDER):
            row[f"logits_{c_name}"] = float(1.0 if c_name == dx else -1.0)
            row[f"prob_{c_name}"] = float(probs[c_idx])
        records.append(row)
    return records


def test_oof_recorder_schema_and_columns():
    """Verify required columns list contains all identifiers, logits, and probabilities."""
    recorder = OOFRecorder()
    cols = recorder.required_columns

    assert "image_id" in cols
    assert "lesion_id" in cols
    assert "dx" in cols
    assert "fold_idx" in cols
    assert "temperature" in cols
    assert "high_risk_threshold" in cols
    assert "predicted_class" in cols
    assert "model_version" in cols

    for c in DEFAULT_CLASS_ORDER:
        assert f"logits_{c}" in cols
        assert f"prob_{c}" in cols


def test_oof_recorder_validation_success(valid_oof_records):
    """Verify clean OOF predictions pass all validation invariants."""
    recorder = OOFRecorder(expected_records=14)
    recorder.add_predictions(valid_oof_records)

    df = recorder.validate()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 14
    assert df["image_id"].nunique() == 14


def test_oof_recorder_duplicate_image_id_rejection(valid_oof_records):
    """Verify duplicate image_ids are caught and raise TrainingError."""
    recorder = OOFRecorder()
    # Duplicate the first record
    bad_records = valid_oof_records + [valid_oof_records[0]]
    recorder.add_predictions(bad_records)

    with pytest.raises(TrainingError, match="Duplicate image_id entries"):
        recorder.validate()


def test_oof_recorder_coverage_count_mismatch(valid_oof_records):
    """Verify count mismatch with expected_records raises TrainingError."""
    recorder = OOFRecorder(expected_records=10_015)
    recorder.add_predictions(valid_oof_records)

    with pytest.raises(TrainingError, match="Expected exactly 10015 OOF prediction rows, found 14"):
        recorder.validate()


def test_oof_recorder_probability_sum_rejection(valid_oof_records):
    """Verify rows whose probabilities do not sum to 1.0 are rejected."""
    recorder = OOFRecorder()
    bad_records = [dict(r) for r in valid_oof_records]
    # Corrupt prob sum in row 0
    bad_records[0]["prob_mel"] = 0.99
    recorder.add_predictions(bad_records)

    with pytest.raises(TrainingError, match="probabilities do not sum to 1.0"):
        recorder.validate()


def test_oof_recorder_predicted_class_mismatch(valid_oof_records):
    """Verify predicted_class must match argmax probability."""
    recorder = OOFRecorder()
    bad_records = [dict(r) for r in valid_oof_records]
    # Wrong predicted class label
    bad_records[0]["predicted_class"] = "wrong_class"
    recorder.add_predictions(bad_records)

    with pytest.raises(TrainingError, match="predicted_class does not match"):
        recorder.validate()


def test_oof_recorder_nan_inf_detection(valid_oof_records):
    """Verify NaN or Inf values in logits or probs raise TrainingError."""
    recorder = OOFRecorder()
    # 1. Test NaN rejection
    bad_records_nan = [dict(r) for r in valid_oof_records]
    bad_records_nan[0]["logits_mel"] = float("nan")
    recorder.add_predictions(bad_records_nan)

    with pytest.raises(TrainingError, match="contain null or NaN values"):
        recorder.validate()

    # 2. Test Inf rejection
    recorder_inf = OOFRecorder()
    bad_records_inf = [dict(r) for r in valid_oof_records]
    bad_records_inf[0]["logits_mel"] = float("inf")
    recorder_inf.add_predictions(bad_records_inf)

    with pytest.raises(TrainingError, match="contains non-finite"):
        recorder_inf.validate()


def test_oof_recorder_save_and_load_round_trip(valid_oof_records, tmp_path):
    """Verify saving to Parquet & CSV and loading back preserves records and schema."""
    recorder = OOFRecorder(expected_records=14)
    recorder.add_predictions(valid_oof_records)

    parquet_path = tmp_path / "reports" / "oof_predictions.parquet"
    saved_path = recorder.save(parquet_path, save_csv=True)

    assert saved_path == parquet_path
    assert parquet_path.is_file()
    assert (tmp_path / "reports" / "oof_predictions.csv").is_file()

    # Load and validate parquet
    loaded_df = OOFRecorder.load(parquet_path, expected_records=14)
    assert len(loaded_df) == 14
    assert set(loaded_df["image_id"]) == set(r["image_id"] for r in valid_oof_records)

    # Load and validate CSV fallback
    csv_df = OOFRecorder.load(tmp_path / "reports" / "oof_predictions.csv", expected_records=14)
    assert len(csv_df) == 14


def test_exact_full_run_coverage_rejects_missing_unexpected_and_duplicate_ids(valid_oof_records):
    recorder = OOFRecorder()
    recorder.add_predictions(valid_oof_records)
    expected = pd.DataFrame({
        "image_id": [row["image_id"] for row in valid_oof_records],
        "lesion_id": [row["lesion_id"] for row in valid_oof_records],
    })
    assert len(recorder.validate_exact_coverage(expected)) == len(expected)

    missing = expected.iloc[:-1].copy()
    with pytest.raises(TrainingError, match="coverage mismatch"):
        recorder.validate_exact_coverage(missing)

    unexpected = expected.copy()
    unexpected.loc[0, "image_id"] = "unknown-image"
    with pytest.raises(TrainingError, match="coverage mismatch"):
        recorder.validate_exact_coverage(unexpected)

    duplicate = pd.concat([expected, expected.iloc[[0]]], ignore_index=True)
    with pytest.raises(TrainingError, match="unique"):
        recorder.validate_exact_coverage(duplicate)


def test_oof_rejects_lesion_assigned_to_multiple_outer_folds(valid_oof_records):
    records = [dict(row) for row in valid_oof_records]
    records[1]["lesion_id"] = records[0]["lesion_id"]
    records[1]["fold_idx"] = 1 - records[0]["fold_idx"]
    recorder = OOFRecorder()
    recorder.add_predictions(records)
    with pytest.raises(TrainingError, match="lesion_id appears in multiple"):
        recorder.validate()
