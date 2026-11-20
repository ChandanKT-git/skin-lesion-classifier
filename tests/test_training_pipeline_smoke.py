import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch

from scripts.train import run_training_pipeline
from skin_lesion.model.bundle import load_bundle

CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


@pytest.fixture
def smoke_synthetic_dataset(tmp_path):
    """Creates a lightweight synthetic dataset (28 samples across 7 classes)."""
    img_dir = tmp_path / "smoke_images"
    img_dir.mkdir(parents=True, exist_ok=True)

    records = []
    # 28 samples, 4 per class, each with distinct lesion_id
    for i in range(28):
        img_id = f"SMOKE_{i:04d}"
        lesion_id = f"LESION_{i:04d}"
        dx = CLASS_ORDER[i % len(CLASS_ORDER)]

        # 224x224 RGB image with synthetic pattern
        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        arr[::8, :] = 200
        arr[:, ::8] = 200
        img = Image.fromarray(arr)
        img_path = img_dir / f"{img_id}.jpg"
        img.save(img_path, format="JPEG")

        records.append({
            "image_id": img_id,
            "lesion_id": lesion_id,
            "dx": dx,
            "image_path": str(img_path),
        })

    return pd.DataFrame(records)


def test_training_pipeline_smoke_e2e(smoke_synthetic_dataset, tmp_path):
    """End-to-end smoke test verifying 2-fold, 2-epoch training, calibration,

    checkpoint selection, and OOF artifact generation.
    """
    output_dir = tmp_path / "artifacts"
    config_path = "configs/config.yaml"

    results = run_training_pipeline(
        config_path=config_path,
        dataset_df=smoke_synthetic_dataset,
        output_dir=output_dir,
        n_folds_override=2,
        val_fraction_override=0.5,
        epochs_override=2,
        device_override="cpu",
        pretrained=False,
    )

    # 1. Verify fold checkpoints exist
    checkpoints_dir = output_dir / "checkpoints"
    assert (checkpoints_dir / "fold_0_checkpoint.pth").is_file()
    assert (checkpoints_dir / "fold_1_checkpoint.pth").is_file()

    # 2. Verify model bundle export
    bundle_path = Path(results["deployment_bundle_path"])
    assert bundle_path.is_file()
    bundle = load_bundle(bundle_path)
    assert bundle.temperature > 0
    assert bundle.global_confidence_threshold > 0
    assert set(bundle.high_risk_thresholds.keys()) == {"mel", "bcc", "akiec"}

    # 3. Verify OOF artifacts (parquet, csv)
    oof_parquet = output_dir / "reports" / "oof_predictions.parquet"
    oof_csv = output_dir / "reports" / "oof_predictions.csv"
    assert oof_parquet.is_file()
    assert oof_csv.is_file()

    oof_df = results["oof_df"]
    assert len(oof_df) == len(smoke_synthetic_dataset)
    assert set(oof_df["image_id"]) == set(smoke_synthetic_dataset["image_id"])

    prob_cols = [f"prob_{c}" for c in CLASS_ORDER]
    prob_sums = oof_df[prob_cols].sum(axis=1)
    np.testing.assert_allclose(prob_sums.to_numpy(), 1.0, atol=1e-4)

    # 4. Verify CV summary report
    summary_path = output_dir / "reports" / "cv_summary.json"
    assert summary_path.is_file()
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["n_folds_executed"] == 2
    assert summary["oof_run_scope"] == "partial_fold_run"
    assert summary["oof_coverage_validation"] == "not_applicable_to_partial_run"
    assert len(summary["folds"]) == 2


def test_training_pipeline_resume_smoke(smoke_synthetic_dataset, tmp_path):
    """Smoke test verifying that --resume reuses saved checkpoints without retraining."""
    output_dir = tmp_path / "artifacts"
    config_path = "configs/config.yaml"

    # Initial run: 1 epoch
    run_training_pipeline(
        config_path=config_path,
        dataset_df=smoke_synthetic_dataset,
        output_dir=output_dir,
        n_folds_override=2,
        val_fraction_override=0.5,
        epochs_override=1,
        device_override="cpu",
        pretrained=False,
    )

    # Record checkpoint modification timestamps
    chk_0 = output_dir / "checkpoints" / "fold_0_checkpoint.pth"
    chk_1 = output_dir / "checkpoints" / "fold_1_checkpoint.pth"
    mtime_0 = chk_0.stat().st_mtime
    mtime_1 = chk_1.stat().st_mtime

    # Resume run: should load existing checkpoints directly
    results_resumed = run_training_pipeline(
        config_path=config_path,
        dataset_df=smoke_synthetic_dataset,
        output_dir=output_dir,
        n_folds_override=2,
        val_fraction_override=0.5,
        epochs_override=1,
        device_override="cpu",
        pretrained=False,
        resume=True,
    )

    # Verify checkpoints were NOT rewritten/retrained
    assert chk_0.stat().st_mtime == mtime_0
    assert chk_1.stat().st_mtime == mtime_1

    # Verify OOF predictions and bundle were still produced cleanly
    assert len(results_resumed["oof_df"]) == len(smoke_synthetic_dataset)
    assert Path(results_resumed["deployment_bundle_path"]).is_file()
