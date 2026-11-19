import numpy as np
import pytest
import torch

from skin_lesion.dataclasses import PredictionResult
from skin_lesion.exceptions import InferenceError
from skin_lesion.inference.decision_policy import DecisionPolicy

CLASS_ORDER = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]


def test_decision_policy_ranks_probabilities_descending():
    policy = DecisionPolicy()
    probs = {
        "akiec": 0.05,
        "bcc": 0.10,
        "bkl": 0.15,
        "df": 0.02,
        "mel": 0.18,
        "nv": 0.48,
        "vasc": 0.02,
    }
    risk_thresh = {"mel": 0.25, "bcc": 0.30, "akiec": 0.20}

    result = policy.apply_decision_logic(
        probs=probs,
        global_thresh=0.40,
        risk_thresh=risk_thresh,
        model_version="v0.1.0",
        config_hash="abc123hash",
    )

    assert isinstance(result, PredictionResult)
    assert result.predicted_class == "nv"
    assert result.confidence == 0.48
    assert result.is_inconclusive is False
    assert result.risk_flags == []
    assert result.model_version == "v0.1.0"
    assert result.config_hash == "abc123hash"

    # Check probabilities are strictly sorted descending
    prob_values = list(result.class_probabilities.values())
    assert prob_values == sorted(prob_values, reverse=True)


def test_independent_high_risk_flag_when_not_top_ranked():
    """Verify that high-risk classes trigger escalation flags EVEN when ranked 3rd or 4th."""
    policy = DecisionPolicy()
    # nv is #1, bkl is #2, mel is #3 (22%)
    probs = {
        "nv": 0.45,
        "bkl": 0.25,
        "mel": 0.22,  # exceeds mel threshold 0.18
        "bcc": 0.04,
        "akiec": 0.02,
        "df": 0.01,
        "vasc": 0.01,
    }
    risk_thresh = {"mel": 0.18, "bcc": 0.25, "akiec": 0.20}

    result = policy.apply_decision_logic(
        probs=probs,
        global_thresh=0.40,
        risk_thresh=risk_thresh,
    )

    # Top class is benign nevus
    assert result.predicted_class == "nv"
    # Independent melanoma alert MUST trigger
    assert "mel" in result.risk_flags


def test_multiple_high_risk_flags_trigger():
    policy = DecisionPolicy()
    probs = {
        "nv": 0.35,
        "mel": 0.30,  # exceeds 0.25
        "bcc": 0.25,  # exceeds 0.20
        "akiec": 0.05,
        "bkl": 0.03,
        "df": 0.01,
        "vasc": 0.01,
    }
    risk_thresh = {"mel": 0.25, "bcc": 0.20, "akiec": 0.15}

    result = policy.apply_decision_logic(
        probs=probs,
        global_thresh=0.30,
        risk_thresh=risk_thresh,
    )

    assert "mel" in result.risk_flags
    assert "bcc" in result.risk_flags
    assert "akiec" not in result.risk_flags


def test_inconclusive_flagging():
    policy = DecisionPolicy()
    probs = {
        "nv": 0.32,
        "bkl": 0.28,
        "mel": 0.15,
        "bcc": 0.10,
        "akiec": 0.08,
        "df": 0.04,
        "vasc": 0.03,
    }
    risk_thresh = {"mel": 0.25, "bcc": 0.25, "akiec": 0.20}

    # Low confidence (0.32 < 0.35) -> inconclusive
    res_inc = policy.apply_decision_logic(probs=probs, global_thresh=0.35, risk_thresh=risk_thresh)
    assert res_inc.is_inconclusive is True

    # Higher confidence threshold met (0.32 >= 0.30) -> conclusive
    res_con = policy.apply_decision_logic(probs=probs, global_thresh=0.30, risk_thresh=risk_thresh)
    assert res_con.is_inconclusive is False


def test_array_and_torch_tensor_inputs():
    policy = DecisionPolicy()
    # Index 4 is 'mel' with 0.70
    arr = np.array([0.05, 0.05, 0.05, 0.05, 0.70, 0.05, 0.05])
    t_tensor = torch.from_numpy(arr)
    risk_thresh = {"mel": 0.20, "bcc": 0.20, "akiec": 0.20}

    # Numpy array input
    res_np = policy.apply_decision_logic(
        probs=arr,
        global_thresh=0.40,
        risk_thresh=risk_thresh,
        class_order=CLASS_ORDER,
    )
    assert res_np.predicted_class == "mel"
    assert res_np.confidence == 0.70
    assert "mel" in res_np.risk_flags

    # Torch tensor input
    res_torch = policy.apply_decision_logic(
        probs=t_tensor,
        global_thresh=0.40,
        risk_thresh=risk_thresh,
        class_order=CLASS_ORDER,
    )
    assert res_torch.predicted_class == "mel"
    assert res_torch.confidence == 0.70


def test_nan_or_inf_raises_inference_error():
    policy = DecisionPolicy()
    bad_probs = {"mel": float("nan"), "nv": 0.5}

    with pytest.raises(InferenceError, match="Non-finite probability"):
        policy.apply_decision_logic(bad_probs, 0.40, {"mel": 0.20})


def test_input_validation_errors():
    policy = DecisionPolicy()

    # Empty dict
    with pytest.raises(ValueError, match="cannot be empty"):
        policy.apply_decision_logic({}, 0.40, {})

    # Array without class_order
    with pytest.raises(ValueError, match="class_order must be provided"):
        policy.apply_decision_logic([0.5, 0.5], 0.40, {})

    # Length mismatch
    with pytest.raises(ValueError, match="Dimension mismatch"):
        policy.apply_decision_logic([0.5, 0.5], 0.40, {}, class_order=["a", "b", "c"])

