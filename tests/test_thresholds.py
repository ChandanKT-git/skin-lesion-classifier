import numpy as np
import pytest
import torch

from skin_lesion.training.thresholds import ThresholdOptimizer

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def test_fit_high_risk_thresholds_achieves_target_and_specificity():
    optimizer = ThresholdOptimizer(
        high_risk_classes=["mel", "bcc", "akiec"],
        min_specificity=0.80,
        recall_targets={"mel": 0.85, "bcc": 0.85, "akiec": 0.70},
    )

    # 100 samples across 7 classes
    np.random.seed(42)
    n_samples = 200
    labels = np.random.choice(7, size=n_samples, p=[0.05, 0.05, 0.1, 0.05, 0.15, 0.55, 0.05])
    probs = np.full((n_samples, 7), 0.05)

    # Positive class gets boosted probability
    for i, label in enumerate(labels):
        probs[i, label] = 0.70
    # Normalize rows
    probs = probs / probs.sum(axis=1, keepdims=True)

    thresholds = optimizer.fit_high_risk_thresholds(probs, labels, CLASS_NAMES)

    assert set(thresholds.keys()) == {"mel", "bcc", "akiec"}
    for c in ["mel", "bcc", "akiec"]:
        meta = optimizer.high_risk_metadata[c]
        assert meta["specificity"] >= 0.80
        assert meta["recall"] >= optimizer.recall_targets[c]
        assert meta["constraint_violated"] is False
        assert 0.01 <= thresholds[c] <= 0.99


def test_infeasible_target_fallback_enforces_specificity():
    """Verify that when 85% recall cannot be reached at 80% specificity,

    the optimizer prioritizes the specificity constraint and flags constraint_violated=True.
    """
    optimizer = ThresholdOptimizer(
        high_risk_classes=["mel"],
        min_specificity=0.80,
        recall_targets={"mel": 0.95},
    )

    # Completely overlapping scores: positive and negative samples have identical distributions
    n_samples = 100
    labels = np.array([4] * 20 + [5] * 80)  # 20 mel (idx 4), 80 nv (idx 5)
    probs = np.full((n_samples, 7), 0.14)
    # Give random noise so positive and negative scores are indistinguishable
    np.random.seed(99)
    probs[:, 4] = np.random.uniform(0.1, 0.5, size=n_samples)
    probs = probs / probs.sum(axis=1, keepdims=True)

    thresholds = optimizer.fit_high_risk_thresholds(probs, labels, CLASS_NAMES)
    meta = optimizer.high_risk_metadata["mel"]

    # Specificity must still be maintained
    assert meta["specificity"] >= 0.80
    # Constraint violation must be explicitly flagged
    assert meta["constraint_violated"] is True


def test_fit_with_torch_tensors():
    optimizer = ThresholdOptimizer()
    probs = torch.tensor([
        [0.8, 0.1, 0.1],
        [0.2, 0.7, 0.1],
        [0.1, 0.2, 0.7],
        [0.7, 0.2, 0.1],
    ])
    labels = torch.tensor([0, 1, 2, 0])
    classes = ["mel", "bcc", "akiec"]

    thresholds = optimizer.fit_high_risk_thresholds(probs, labels, classes)
    assert "mel" in thresholds
    assert isinstance(thresholds["mel"], float)


def test_fit_global_threshold():
    optimizer = ThresholdOptimizer()

    # Confidences: top predictions
    # Samples with confidence < 0.40 are always wrong
    # Samples with confidence >= 0.40 are always correct
    probs = np.array([
        [0.9, 0.1],  # correct
        [0.8, 0.2],  # correct
        [0.7, 0.3],  # correct
        [0.6, 0.4],  # correct
        [0.55, 0.45], # correct
        [0.45, 0.55], # wrong (label 0)
        [0.3, 0.7],  # wrong (label 0)
        [0.2, 0.8],  # wrong (label 0)
    ])
    labels = np.array([0, 0, 0, 0, 0, 0, 0, 0])

    tau = optimizer.fit_global_threshold(probs, labels, max_inconclusive_rate=0.40)
    assert isinstance(tau, float)
    assert 0.14 <= tau <= 0.60
    assert "inconclusive_rate" in optimizer.global_threshold_metadata
    assert "conclusive_accuracy" in optimizer.global_threshold_metadata


def test_combined_high_risk_threshold_is_validation_fitted_with_specificity_tiebreak():
    optimizer = ThresholdOptimizer()
    labels = np.array([4, 4, 5, 5, 5, 5])
    high_risk_scores = [0.8, 0.2, 0.3, 0.1, 0.25, 0.15]
    probs = np.zeros((len(labels), 7))
    probs[:, 4] = high_risk_scores
    probs[:, 5] = 1.0 - probs[:, 4]
    policy = optimizer.fit_combined_high_risk_threshold(probs, labels, CLASS_NAMES)
    assert policy["specificity_feasible"] is True
    assert policy["specificity"] >= 0.90
    assert policy["sensitivity"] == pytest.approx(0.5)


def test_combined_threshold_reports_undefined_specificity_when_no_validation_negatives():
    optimizer = ThresholdOptimizer()
    probs = np.full((2, 7), 1.0 / 7)
    labels = np.array([0, 4])  # both labels are in the configured high-risk set
    policy = optimizer.fit_combined_high_risk_threshold(probs, labels, CLASS_NAMES)
    assert policy["specificity"] is None
    assert policy["specificity_feasible"] is False
    assert policy["sensitivity"] == 1.0


def test_threshold_optimizer_input_validation_errors():
    optimizer = ThresholdOptimizer()

    # Empty inputs
    with pytest.raises(ValueError, match="empty probabilities"):
        optimizer.fit_high_risk_thresholds(np.array([]), np.array([]), CLASS_NAMES)

    # Sample mismatch
    with pytest.raises(ValueError, match="Sample count mismatch"):
        optimizer.fit_high_risk_thresholds(np.zeros((5, 7)), np.zeros(4), CLASS_NAMES)

    # Class names length mismatch
    with pytest.raises(ValueError, match="class_names length"):
        optimizer.fit_high_risk_thresholds(np.zeros((5, 7)), np.zeros(5), ["mel", "bcc"])

    # Non-finite values
    with pytest.raises(ValueError, match="non-finite"):
        nan_probs = np.zeros((3, 7))
        nan_probs[0, 0] = np.nan
        optimizer.fit_high_risk_thresholds(nan_probs, np.zeros(3), CLASS_NAMES)

    # High-risk class not in class_names
    with pytest.raises(ValueError, match="High-risk class 'mel' not found"):
        optimizer.fit_high_risk_thresholds(np.zeros((3, 3)), np.zeros(3), ["a", "b", "c"])

