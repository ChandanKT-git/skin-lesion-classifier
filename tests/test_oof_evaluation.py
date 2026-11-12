import json

import numpy as np
import pandas as pd
import pytest
import torch

from skin_lesion.exceptions import TrainingError
from skin_lesion.evaluation.oof import OOFEvaluator
from skin_lesion.training.calibration import TemperatureScaler
from skin_lesion.training.oof_recorder import DEFAULT_CLASS_ORDER
from scripts.evaluate import main as evaluate_main
from scripts.train import evaluate_test_fold


def make_oof_frame(lesions_per_class=4):
    scaler = TemperatureScaler(temperature=2.0)
    records = []
    for class_idx, label in enumerate(DEFAULT_CLASS_ORDER):
        for lesion_idx in range(lesions_per_class):
            for image_idx in range(2):
                logits = np.full(7, -0.5, dtype=np.float64)
                logits[class_idx] = 2.5 if lesion_idx < lesions_per_class - 1 else 0.5
                if lesion_idx == lesions_per_class - 1:
                    logits[(class_idx + 1) % 7] = 0.8
                calibrated = scaler.get_calibrated_probs(logits[None, :])[0]
                row = {
                    "image_id": f"img-{class_idx}-{lesion_idx}-{image_idx}",
                    "lesion_id": f"lesion-{class_idx}-{lesion_idx}",
                    "dx": label,
                    "fold_idx": lesion_idx % 2,
                    "temperature": 2.0,
                    "high_risk_threshold": 0.35 if lesion_idx % 2 == 0 else 0.65,
                    "high_risk_val_sensitivity": 0.80,
                    "high_risk_val_specificity": 0.92,
                    "high_risk_specificity_feasible": True,
                    "predicted_class": DEFAULT_CLASS_ORDER[int(calibrated.argmax())],
                    "model_version": "synthetic",
                }
                row.update({f"logits_{c}": float(logits[i]) for i, c in enumerate(DEFAULT_CLASS_ORDER)})
                row.update({f"prob_{c}": float(calibrated[i]) for i, c in enumerate(DEFAULT_CLASS_ORDER)})
                records.append(row)
    return pd.DataFrame(records)


def test_oof_metrics_include_confusion_roc_pr_f1_and_priority_order():
    frame = make_oof_frame()
    evaluator = OOFEvaluator(seed=19)
    report = evaluator.compute_metrics(frame)

    assert report["class_order"][:3] == ["mel", "bcc", "akiec"]
    assert list(report["per_class_recall"]) == report["class_order"]
    assert report["sample_count"] == len(frame)
    assert np.asarray(report["confusion_matrix"]).shape == (7, 7)
    assert sum(map(sum, report["confusion_matrix"])) == len(frame)
    normalized = np.asarray(report["row_normalized_confusion_matrix"])
    assert normalized.shape == (7, 7)
    assert np.allclose(normalized.sum(axis=1), 1.0)
    assert list(report["roc_curves"]) == report["class_order"]
    assert list(report["pr_curves"]) == report["class_order"]
    assert all(0.0 <= report["roc_curves"][c]["auc"] <= 1.0 for c in report["class_order"])
    assert all(0.0 <= report["pr_curves"][c]["auc"] <= 1.0 for c in report["class_order"])
    assert 0.0 <= report["macro_f1"] <= 1.0
    assert 0.0 <= report["weighted_f1"] <= 1.0
    assert report["mel_nv_confusion"]["rate"] is not None
    assert "Pool outer-test decisions image-wise" in report["metric_definitions"]["high_risk_sensitivity_at_90_specificity"]


def test_ece_uses_raw_logits_before_and_saved_probabilities_after_scaling():
    frame = make_oof_frame()
    report = OOFEvaluator(ece_bins=10).compute_metrics(frame)
    labels = np.asarray([DEFAULT_CLASS_ORDER.index(x) for x in frame.dx])
    logits = frame[[f"logits_{c}" for c in DEFAULT_CLASS_ORDER]].to_numpy()
    shifted = logits - logits.max(axis=1, keepdims=True)
    raw_probs = np.exp(shifted) / np.exp(shifted).sum(axis=1, keepdims=True)
    calibrated_probs = frame[[f"prob_{c}" for c in DEFAULT_CLASS_ORDER]].to_numpy()
    scaler = TemperatureScaler()

    assert report["ece_before_temperature_scaling"] == pytest.approx(
        scaler.compute_ece(raw_probs, labels, n_bins=10)
    )
    assert report["ece_after_temperature_scaling"] == pytest.approx(
        scaler.compute_ece(calibrated_probs, labels, n_bins=10)
    )


def test_high_risk_operating_point_uses_combined_probability_and_at_least_90_specificity():
    report = OOFEvaluator().compute_metrics(make_oof_frame())
    operating_point = report["high_risk_vs_benign_sensitivity_at_90_specificity"]
    assert operating_point["threshold_source"] == "corresponding fold inner-validation predictions and labels"
    assert len(operating_point["folds"]) == 2
    assert [fold["threshold"] for fold in operating_point["folds"]] == [0.35, 0.65]
    assert operating_point["pooled_outer_test"]["sensitivity"] is not None
    assert operating_point["pooled_outer_test"]["specificity"] is not None


def test_outer_test_labels_do_not_select_or_change_fold_thresholds():
    frame = make_oof_frame()
    first = OOFEvaluator().compute_metrics(frame)["high_risk_vs_benign_sensitivity_at_90_specificity"]
    changed = frame.copy()
    changed["dx"] = changed["dx"].map(lambda label: "nv" if label != "nv" else "mel")
    second = OOFEvaluator().compute_metrics(changed)["high_risk_vs_benign_sensitivity_at_90_specificity"]
    assert [x["threshold"] for x in first["folds"]] == [x["threshold"] for x in second["folds"]]
    assert first["threshold_source"] == second["threshold_source"]


def test_fold_threshold_decisions_and_pooled_metrics_use_row_fold_policy():
    frame = make_oof_frame()
    report = OOFEvaluator().compute_metrics(frame)
    result = report["high_risk_vs_benign_sensitivity_at_90_specificity"]
    high_risk = frame["dx"].isin(["mel", "bcc", "akiec"]).to_numpy()
    scores = frame[[f"prob_{c}" for c in ("mel", "bcc", "akiec")]].sum(axis=1).to_numpy()
    decisions = scores >= frame["high_risk_threshold"].to_numpy()
    expected_sensitivity = (decisions & high_risk).sum() / high_risk.sum()
    expected_specificity = ((~decisions) & (~high_risk)).sum() / (~high_risk).sum()
    assert result["pooled_outer_test"]["sensitivity"] == pytest.approx(expected_sensitivity)
    assert result["pooled_outer_test"]["specificity"] == pytest.approx(expected_specificity)
    assert result["folds"][0]["threshold"] != result["folds"][1]["threshold"]


def test_lesion_bootstrap_retains_all_images_and_is_reproducible():
    frame = make_oof_frame(lesions_per_class=1)
    evaluator = OOFEvaluator(seed=731)
    observed_repeated_group = []

    def check_sampled_lesions(sample):
        counts = sample.groupby("lesion_id").size()
        assert (counts % 2 == 0).all()
        observed_repeated_group.append(sample["lesion_id"].duplicated().any())
        return evaluator._recall_values_from_oof_rows(sample)

    first = evaluator.compute_bootstrap_ci(frame, metric_func=check_sampled_lesions, n_iter=40)
    second = evaluator.compute_bootstrap_ci(frame, metric_func=check_sampled_lesions, n_iter=40)
    assert first == second
    assert len(observed_repeated_group) == 80
    assert any(observed_repeated_group)


def test_bootstrap_skips_replicates_without_class_safely():
    frame = make_oof_frame(lesions_per_class=1)
    result = OOFEvaluator(seed=3).compute_bootstrap_ci(frame, n_iter=50)
    assert all(result[c]["lower"] is not None for c in DEFAULT_CLASS_ORDER)
    assert any(result[c]["valid_replicates"] < 50 for c in DEFAULT_CLASS_ORDER)


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "invalid_label", "nonfinite", "bad_sum"])
def test_invalid_oof_records_are_rejected(corruption):
    frame = make_oof_frame()
    if corruption == "missing":
        frame = frame.drop(columns=["lesion_id"])
    elif corruption == "duplicate":
        frame.loc[1, "image_id"] = frame.loc[0, "image_id"]
    elif corruption == "invalid_label":
        frame.loc[0, "dx"] = "not-a-class"
    elif corruption == "nonfinite":
        frame.loc[0, "prob_mel"] = np.inf
    else:
        frame.loc[0, "prob_mel"] += 0.2
    with pytest.raises(TrainingError):
        OOFEvaluator().compute_metrics(frame)


def test_bootstrap_rejects_missing_lesion_ids_and_probability_arrays_reject_invalid_sums():
    frame = make_oof_frame().drop(columns=["lesion_id"])
    with pytest.raises(TrainingError):
        OOFEvaluator().compute_bootstrap_ci(frame, n_iter=5)

    labels = np.arange(7)
    probs = np.eye(7, dtype=float)
    probs[0, 0] = 0.5
    with pytest.raises(ValueError, match="sum to 1.0"):
        OOFEvaluator().compute_metrics(labels, probs)


def test_evaluator_does_not_fit_temperature_scaler():
    evaluator = OOFEvaluator()
    evaluator._calibrator.fit = lambda *_: (_ for _ in ()).throw(AssertionError("fit called"))
    assert evaluator.compute_metrics(make_oof_frame())["sample_count"] == len(make_oof_frame())


def test_oof_calibration_provenance_must_match_raw_logits():
    frame = make_oof_frame()
    frame["temperature"] = 3.0
    with pytest.raises(TrainingError, match="do not match logits and fold temperatures"):
        OOFEvaluator().compute_metrics(frame)


def test_outer_test_fold_records_its_temperature_and_validation_policy():
    class FixedLogitModel(torch.nn.Module):
        def forward(self, images):
            return torch.tensor([[0.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0]], dtype=torch.float32)

    batch = {
        "image": torch.zeros((1, 3, 224, 224)),
        "label": torch.tensor([4]),
        "image_id": ["outer-image"],
        "lesion_id": ["outer-lesion"],
        "dx": ["mel"],
    }
    scaler = TemperatureScaler(temperature=2.0)
    policy = {
        "threshold": 0.6,
        "sensitivity": 0.75,
        "specificity": 0.92,
        "specificity_feasible": True,
    }
    row = evaluate_test_fold(
        FixedLogitModel(), [batch], scaler, torch.device("cpu"), DEFAULT_CLASS_ORDER, 3, policy
    )[0]
    score = sum(row[f"prob_{name}"] for name in ("mel", "bcc", "akiec"))
    assert row["fold_idx"] == 3
    assert row["temperature"] == 2.0
    assert row["high_risk_threshold"] == 0.6
    assert row["high_risk_val_specificity"] == 0.92
    assert (score >= row["high_risk_threshold"]) is False


def test_evaluation_cli_exports_synthetic_oof_report(tmp_path):
    predictions_path = tmp_path / "synthetic_oof.csv"
    report_path = tmp_path / "report.json"
    make_oof_frame().to_csv(predictions_path, index=False)

    evaluate_main([
        "--config", "configs/config.yaml",
        "--oof", str(predictions_path),
        "--output", str(report_path),
    ])

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["class_order"][:3] == ["mel", "bcc", "akiec"]
    assert report["sample_count"] == 56
    assert report["bootstrap_method"] == "lesion_id cluster percentile bootstrap"
    assert 0 < report["per_class_recall_95_ci"]["mel"]["valid_replicates"] <= 1000
