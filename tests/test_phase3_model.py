"""Real B4 structure tests require the explicitly verified S0 initialization artifact."""

import os
from pathlib import Path

import pytest
import torch

from ml.cache import file_digest
from ml.phase3.config import Config
from ml.phase3.model import Detector
from ml.phase3.records import verify_artifact
from ml.phase3.training import deterministic


@pytest.fixture
def model():
    initialization = os.environ.get("PHASE3_B4_INITIALIZATION")
    s0 = os.environ.get("PHASE3_S0")
    if not initialization or not s0:
        pytest.skip("Requires PHASE3_B4_INITIALIZATION and PHASE3_S0 from explicit verified S0")
    report = verify_artifact(Path(s0), "S0")
    path = Path(initialization)
    assert file_digest(path) == report["checkpoint"]["sha256"]
    deterministic(21)
    return Detector(Config(), path, report["checkpoint"]["sha256"])


def test_b4_shape_endpoint_pooling_and_freeze(model):
    model.eval()
    inputs = torch.zeros(1, 3, 380, 380)
    with torch.inference_mode():
        spatial = model.backbone.features(inputs)
        features = model.features(inputs)
        logits = model(inputs)
    assert spatial.shape == (1, 1792, 12, 12)
    assert features.shape == (1, 1792) and features.dtype == torch.float32
    torch.testing.assert_close(features, spatial.mean((2, 3)))
    assert logits.shape == (1, 3) and torch.isfinite(logits).all()
    model.training_phase(False)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    model.training_phase(True)
    assert all(p.requires_grad for p in model.backbone.parameters())
    assert all(
        not module.training
        for module in model.backbone.modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)
    )
    with pytest.raises(ValueError):
        model.features(torch.zeros(1, 3, 224, 224))
    with pytest.raises(ValueError):
        model.features(inputs.double())


def test_strict_load_and_roundtrip(model, tmp_path):
    model.eval()
    path = tmp_path / "roundtrip.pt"
    torch.save(model.state_dict(), path)
    state = torch.load(path, weights_only=True)
    model.load_state_dict(state, strict=True)
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, state[name])
    state.pop(next(iter(state)))
    with pytest.raises(RuntimeError):
        model.load_state_dict(state, strict=True)


def test_bad_initialization_hash_before_model_construction(tmp_path):
    path = tmp_path / "bad.pth"
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="identity"):
        Detector(Config(), path, "0" * 64)
