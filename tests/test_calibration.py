import numpy as np
import pytest
import torch

from skin_lesion.training.calibration import TemperatureScaler


def test_temperature_scaler_initialization():
    scaler = TemperatureScaler()
    assert scaler.temperature == 1.0

    with pytest.raises(ValueError, match="strictly positive"):
        TemperatureScaler(temperature=0.0)

    with pytest.raises(ValueError, match="strictly positive"):
        TemperatureScaler(temperature=-1.5)


def test_fit_temperature_decreases_validation_nll():
    # Overconfident incorrect predictions should yield T > 1.0
    logits = np.array([
        [10.0, 0.0],
        [10.0, 0.0],
        [0.0, 10.0],
        [0.0, 10.0],
    ])
    labels = np.array([0, 1, 1, 0])

    scaler = TemperatureScaler()
    uncalibrated_probs = scaler.get_calibrated_probs(logits)
    initial_nll = -np.mean(np.log(uncalibrated_probs[np.arange(4), labels] + 1e-12))

    opt_temp = scaler.fit(logits, labels)
    assert opt_temp > 1.0  # Temperature increased to soften overconfidence
    assert 0.05 <= opt_temp <= 10.0

    calibrated_probs = scaler.get_calibrated_probs(logits)
    calibrated_nll = -np.mean(np.log(calibrated_probs[np.arange(4), labels] + 1e-12))

    assert calibrated_nll < initial_nll


def test_fit_with_torch_tensors():
    logits = torch.tensor([[4.0, 1.0, 0.5], [0.5, 3.5, 1.0], [1.0, 0.5, 4.0]])
    labels = torch.tensor([0, 1, 2])

    scaler = TemperatureScaler()
    t = scaler.fit(logits, labels)
    assert isinstance(t, float)
    assert t > 0.0

    probs = scaler.get_calibrated_probs(logits)
    assert isinstance(probs, torch.Tensor)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(3))


def test_apply_and_probs_numpy_vs_torch():
    logits_np = np.array([[2.0, -1.0], [0.5, 1.5]])
    logits_torch = torch.from_numpy(logits_np)

    scaler = TemperatureScaler(temperature=2.0)

    scaled_np = scaler.apply(logits_np)
    scaled_torch = scaler.apply(logits_torch)
    assert np.allclose(scaled_np, scaled_torch.numpy())

    probs_np = scaler.get_calibrated_probs(logits_np)
    probs_torch = scaler.get_calibrated_probs(logits_torch)
    assert np.allclose(probs_np, probs_torch.numpy(), atol=1e-6)
    assert np.allclose(probs_np.sum(axis=1), np.ones(2))


def test_compute_ece_bounds_and_accuracy():
    # 1. Perfectly calibrated model: 100% confidence, 100% correct
    perfect_probs = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    perfect_labels = np.array([0, 1, 0, 1])
    scaler = TemperatureScaler()
    assert scaler.compute_ece(perfect_probs, perfect_labels) == pytest.approx(0.0, abs=1e-5)

    # 2. Complete miscalibration: 100% confident, 0% correct
    wrong_labels = np.array([1, 0, 1, 0])
    ece_worst = scaler.compute_ece(perfect_probs, wrong_labels)
    assert ece_worst == pytest.approx(1.0, abs=1e-5)


def test_input_validation_errors():
    scaler = TemperatureScaler()

    # Empty inputs
    with pytest.raises(ValueError, match="empty logits"):
        scaler.fit(np.array([]), np.array([]))

    # Length mismatch
    with pytest.raises(ValueError, match="mismatch"):
        scaler.fit(np.zeros((3, 2)), np.zeros(2))

    # NaN in logits
    with pytest.raises(ValueError, match="non-finite"):
        scaler.fit(np.array([[np.nan, 1.0], [1.0, 2.0]]), np.array([0, 1]))

    # Length mismatch in compute_ece
    with pytest.raises(ValueError, match="mismatch"):
        scaler.compute_ece(np.zeros((3, 2)), np.zeros(2))

