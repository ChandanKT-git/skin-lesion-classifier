import io
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image
import pytest
import torch
import yaml
from torch.utils.data import WeightedRandomSampler

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.train import run_training_pipeline
from skin_lesion.model.bundle import load_bundle

CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


@pytest.fixture
def mini_synthetic_dataset(tmp_path):
    """Creates a temporary miniature HAM10000 dataset (28 images across 7 classes and 28 distinct lesions)."""
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    records = []
    # 28 samples: 4 of each of the 7 classes, each with a unique lesion_id
    for i in range(28):
        img_id = f"ISIC_{i:04d}"
        lesion_id = f"HAM_L_{i:04d}"
        dx = CLASS_ORDER[i % len(CLASS_ORDER)]

        # Generate a sharp image with high edge variance
        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        arr[::4, :] = 255
        arr[:, ::4] = 255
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


def test_run_training_pipeline_mini_cv(mini_synthetic_dataset, tmp_path, monkeypatch):
    """Verify 2-fold CV executes end-to-end, selects best bundle, and exports artifacts."""
    import scripts.train as train_script

    out_dir = tmp_path / "artifacts"
    config = yaml.safe_load(Path("configs/config.yaml").read_text(encoding="utf-8"))
    config["training"]["imbalance_strategy"] = "weighted_ce_oversample"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    training_loaders = []
    test_loaders = []
    original_train_fold = train_script.DINOv2Trainer.train_fold
    original_evaluate_test_fold = train_script.evaluate_test_fold

    def capture_train_fold(self, train_loader, val_loader, *args, **kwargs):
        training_loaders.append((train_loader, val_loader, kwargs["train_df"].copy()))
        return original_train_fold(self, train_loader, val_loader, *args, **kwargs)

    def capture_test_fold(*args, **kwargs):
        test_loaders.append(kwargs["test_loader"])
        return original_evaluate_test_fold(*args, **kwargs)

    monkeypatch.setattr(train_script.DINOv2Trainer, "train_fold", capture_train_fold)
    monkeypatch.setattr(train_script, "evaluate_test_fold", capture_test_fold)

    results = run_training_pipeline(
        config_path=config_path,
        dataset_df=mini_synthetic_dataset,
        output_dir=out_dir,
        n_folds_override=2,
        val_fraction_override=0.5,
        epochs_override=1,
        device_override="cpu",
        pretrained=False,
    )

    assert len(training_loaders) == len(test_loaders) == 2
    for train_loader, val_loader, train_df in training_loaders:
        assert isinstance(train_loader.sampler, WeightedRandomSampler)
        assert len(train_loader.sampler.weights) == len(train_df)
        assert [row["dx"] for row in train_loader.dataset.records] == train_df["dx"].tolist()
        assert not isinstance(val_loader.sampler, WeightedRandomSampler)
    assert all(not isinstance(loader.sampler, WeightedRandomSampler) for loader in test_loaders)

    # 1. Deployment model bundle verified
    bundle_path = Path(results["deployment_bundle_path"])
    assert bundle_path.is_file()
    loaded_bundle = load_bundle(bundle_path)
    assert loaded_bundle.temperature > 0
    assert loaded_bundle.global_confidence_threshold > 0
    assert "mel" in loaded_bundle.high_risk_thresholds
    assert "bcc" in loaded_bundle.high_risk_thresholds
    assert "akiec" in loaded_bundle.high_risk_thresholds
    assert loaded_bundle.metadata["deployment_fold"] in (0, 1)

    # 2. Checkpoints saved for each fold
    assert (out_dir / "checkpoints" / "fold_0_checkpoint.pth").is_file()
    assert (out_dir / "checkpoints" / "fold_1_checkpoint.pth").is_file()

    # 3. OOF predictions generated
    oof_df = results["oof_df"]
    assert len(oof_df) == len(mini_synthetic_dataset)
    assert set(oof_df["image_id"]) == set(mini_synthetic_dataset["image_id"])
    assert "prob_mel" in oof_df.columns
    assert "logits_mel" in oof_df.columns
    assert "predicted_class" in oof_df.columns

    # 4. CV summary JSON generated
    summary_path = out_dir / "reports" / "cv_summary.json"
    assert summary_path.is_file()
    with open(summary_path, encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["n_folds_executed"] == 2
    assert len(summary["folds"]) == 2


def test_run_training_pipeline_ablation_mode(mini_synthetic_dataset, tmp_path):
    """Verify ablation mode runs 3 strategies on Fold 0 and writes summary JSON."""
    out_dir = tmp_path / "ablation_artifacts"

    results = run_training_pipeline(
        config_path="configs/config.yaml",
        dataset_df=mini_synthetic_dataset,
        output_dir=out_dir,
        n_folds_override=2,
        val_fraction_override=0.5,
        epochs_override=1,
        device_override="cpu",
        run_ablation_only=True,
        pretrained=False,
    )

    assert "ablation_results" in results
    ablation_res = results["ablation_results"]
    assert set(ablation_res.keys()) == {"plain_ce", "weighted_ce", "weighted_ce_oversample"}

    ablation_json = Path(results["ablation_path"])
    assert ablation_json.is_file()
    with open(ablation_json, encoding="utf-8") as f:
        data = json.load(f)
    assert "weighted_ce" in data
