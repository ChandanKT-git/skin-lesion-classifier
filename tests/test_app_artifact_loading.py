import json
from types import SimpleNamespace

from skin_lesion.app.services import load_json_artifact
from skin_lesion.evaluation.model_card import build_metadata


def test_json_artifact_refreshes_when_file_changes(tmp_path):
    path = tmp_path / "oof_evaluation.json"
    path.write_text(json.dumps({"macro_f1": 0.41}), encoding="utf-8")
    first = load_json_artifact(path)
    assert first == {"macro_f1": 0.41}

    path.write_text(json.dumps({"macro_f1": 0.72}), encoding="utf-8")
    # The public helper keys the cached reader by filesystem signature.
    assert load_json_artifact(path) == {"macro_f1": 0.72}


def test_bundle_metadata_overrides_config_and_cv_summary():
    config = {
        "model": {"backbone_name": "configured-backbone", "input_size": 224, "class_order": ["x"]},
        "training": {"imbalance_strategy": "configured"},
        "data": {"n_outer_folds": 5},
    }
    summary = {
        "model_version": "cv-version", "config_hash": "cv-hash", "deployed_fold_idx": 0,
        "n_folds_executed": 5,
        "folds": [{"fold_idx": 0, "temperature": 1.2, "high_risk_thresholds": {"mel": 0.2}}],
    }
    bundle = SimpleNamespace(
        model_version="served-version", config_hash="served-hash", backbone_name="served-backbone",
        input_size=256, class_order=["a", "b"], temperature=1.7,
        high_risk_thresholds={"mel": 0.31}, global_confidence_threshold=0.18,
        preprocessing_config={"resize": "bilinear"},
        metadata={"deployment_fold": 3, "validation_metrics": {"accuracy": 0.71}},
    )

    metadata = build_metadata(config, "current-config-hash", summary, bundle)
    assert metadata["model_version"] == "served-version"
    assert metadata["config_hash"] == "served-hash"
    assert metadata["backbone_name"] == "served-backbone"
    assert metadata["input_size"] == 256
    assert metadata["deployed_fold_idx"] == 3
    assert metadata["temperature"] == 1.7
    assert metadata["high_risk_thresholds"] == {"mel": 0.31}
    # In-bundle validation metrics are authoritative over any CV-summary fold data.
    assert metadata["deployed_validation_metrics"] == {"accuracy": 0.71}


def test_missing_json_artifact_is_explicit(tmp_path):
    assert load_json_artifact(tmp_path / "missing.json") is None
