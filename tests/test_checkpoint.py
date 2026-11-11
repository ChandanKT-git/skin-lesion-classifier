import pytest
import numpy as np

from skin_lesion.training.checkpoint import CheckpointSelector

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def test_select_maximizes_high_risk_recall_subject_to_specificity():
    selector = CheckpointSelector(min_specificity=0.80)

    candidates = [
        {
            "epoch": 1,
            "metrics": {
                "high_risk_recall_mean": 0.82,
                "high_risk_specificity_mean": 0.82,
                "macro_f1": 0.70,
            },
        },
        {
            "epoch": 2,
            "metrics": {
                "high_risk_recall_mean": 0.88,
                "high_risk_specificity_mean": 0.84,
                "macro_f1": 0.72,
            },
        },
        {
            "epoch": 3,
            "metrics": {
                "high_risk_recall_mean": 0.96,
                "high_risk_specificity_mean": 0.72,  # Violates spec >= 0.80
                "macro_f1": 0.80,
            },
        },
    ]

    best = selector.select(candidates)
    assert best["epoch"] == 2
    assert best["constraint_violated"] is False
    assert best["metrics"]["high_risk_recall_mean"] == 0.88


def test_tie_breaking_by_macro_f1():
    selector = CheckpointSelector(min_specificity=0.80)

    candidates = [
        {
            "epoch": 1,
            "metrics": {
                "high_risk_recall_mean": 0.85,
                "high_risk_specificity_mean": 0.83,
                "macro_f1": 0.71,
            },
        },
        {
            "epoch": 2,
            "metrics": {
                "high_risk_recall_mean": 0.85,  # Identical recall
                "high_risk_specificity_mean": 0.81,  # Both >= 0.80
                "macro_f1": 0.78,  # Higher macro-F1
            },
        },
    ]

    best = selector.select(candidates)
    assert best["epoch"] == 2
    assert best["constraint_violated"] is False


def test_fallback_when_all_candidates_violate_specificity():
    selector = CheckpointSelector(min_specificity=0.80)

    candidates = [
        {
            "epoch": 1,
            "metrics": {
                "high_risk_recall_mean": 0.80,
                "high_risk_specificity_mean": 0.65,
                "macro_f1": 0.62,
            },
        },
        {
            "epoch": 2,
            "metrics": {
                "high_risk_recall_mean": 0.90,
                "high_risk_specificity_mean": 0.70,
                "macro_f1": 0.75,  # Winner by fallback
            },
        },
        {
            "epoch": 3,
            "metrics": {
                "high_risk_recall_mean": 0.85,
                "high_risk_specificity_mean": 0.68,
                "macro_f1": 0.71,
            },
        },
    ]

    best = selector.select(candidates)
    assert best["epoch"] == 2
    assert best["constraint_violated"] is True


def test_online_update_tracks_best_checkpoint():
    selector = CheckpointSelector(min_specificity=0.80)

    # Epoch 1: first qualifying
    up1 = selector.update(1, {"high_risk_recall_mean": 0.80, "high_risk_specificity_mean": 0.85, "macro_f1": 0.65})
    assert up1 is True
    assert selector.best_checkpoint["epoch"] == 1

    # Epoch 2: worse recall
    up2 = selector.update(2, {"high_risk_recall_mean": 0.78, "high_risk_specificity_mean": 0.88, "macro_f1": 0.70})
    assert up2 is False
    assert selector.best_checkpoint["epoch"] == 1

    # Epoch 3: higher recall with valid specificity
    up3 = selector.update(3, {"high_risk_recall_mean": 0.86, "high_risk_specificity_mean": 0.82, "macro_f1": 0.71})
    assert up3 is True
    assert selector.best_checkpoint["epoch"] == 3

    # Epoch 4: higher recall but violates specificity (spec = 0.75)
    up4 = selector.update(4, {"high_risk_recall_mean": 0.92, "high_risk_specificity_mean": 0.75, "macro_f1": 0.80})
    assert up4 is False
    assert selector.best_checkpoint["epoch"] == 3


def test_compute_metrics_accuracy():
    selector = CheckpointSelector()

    # akiec=0, bcc=1, mel=4, nv=5
    y_true = np.array([0, 1, 4, 5, 5])
    y_pred = np.array([0, 1, 4, 5, 4])  # 1 nevus misclassified as melanoma

    metrics = selector.compute_metrics(y_true, y_pred, CLASS_NAMES)

    assert "high_risk_recall_mean" in metrics
    assert "high_risk_specificity_mean" in metrics
    assert "macro_f1" in metrics

    # akiec: 1/1=1.0, bcc: 1/1=1.0, mel: 1/1=1.0 -> hr recall = 1.0
    assert metrics["high_risk_recall_mean"] == pytest.approx(1.0, abs=1e-3)
    # nv: 1 true negative for mel, 1 false positive -> specificity mel is 3/4=0.75
    assert metrics["per_class_recall"]["akiec"] == 1.0
    assert metrics["per_class_recall"]["bcc"] == 1.0
    assert metrics["per_class_recall"]["mel"] == 1.0


def test_empty_inputs_raise_errors():
    selector = CheckpointSelector()

    with pytest.raises(ValueError, match="empty"):
        selector.select([])

    with pytest.raises(ValueError, match="empty"):
        selector.compute_metrics([], [], CLASS_NAMES)

