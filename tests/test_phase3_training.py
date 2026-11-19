"""Trainer mechanics use a tiny surrogate fixture, never a substitute scientific detector."""

import copy
import time
from dataclasses import replace

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from ml.phase3.config import Budget, Config
from ml.phase3.training import ShuffledCycle, Trainer, deterministic


class TrainingFixture(nn.Module):
    """Small gradient fixture for optimizer/resume tests only."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 4))
        self.head = nn.Sequential(nn.Linear(4, 4), nn.BatchNorm1d(4), nn.ReLU(), nn.Linear(4, 3))

    def training_phase(self, finetune):
        self.train()
        self.backbone.requires_grad_(finetune)

    def forward(self, inputs):
        return self.head(self.backbone(inputs))


@pytest.fixture
def fixture_inputs(tmp_path):
    path = tmp_path / "image.png"
    Image.fromarray(np.random.default_rng(7).integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(path)
    return {"one": path}


def trainer(seed=21):
    deterministic(seed)
    cfg = replace(Config(), workers=0, amp=False)
    return Trainer(TrainingFixture(), cfg, ShuffledCycle(["one"], 3), "a" * 64, torch.device("cpu"))


def test_skip_consumption_success_counters_and_caps(fixture_inputs):
    run = trainer()
    budget = Budget("S2")
    start = time.perf_counter()
    assert not run.attempt(fixture_inputs, "MEL", 0, start, budget, force_skip=True)
    assert run.successful == 0 and run.attempts == 1 and run.skipped == 1 and run.cycle.presentation == 16
    assert run.attempt(fixture_inputs, "MEL", 0, start, budget)
    assert run.attempt(fixture_inputs, "MEL", 0, start, budget)
    assert run.successful == 2 and run.cycle.presentation == 48 and run.microbatches == 24
    assert [row["finetune"] for row in run.history] == [False, False, True]
    with pytest.raises(ValueError, match="cap"):
        run.attempt(fixture_inputs, "MEL", 0, start, budget)


def test_uninterrupted_vs_resumed_training(fixture_inputs):
    run = trainer()
    start = time.perf_counter()
    budget = Budget("S2")
    run.attempt(fixture_inputs, "DF", 0, start, budget)
    checkpoint = copy.deepcopy(run.state_dict())
    run.attempt(fixture_inputs, "DF", 0, start, budget)
    expected = copy.deepcopy(run.model.state_dict())
    resumed = trainer(999)
    resumed.load_state_dict(checkpoint)
    resumed.attempt(fixture_inputs, "DF", 0, time.perf_counter(), budget)
    for name, value in expected.items():
        assert torch.equal(value, resumed.model.state_dict()[name]), name
    assert resumed.history == run.history
    assert resumed.cycle.take(10) == run.cycle.take(10)
    invalid = {**checkpoint, "identity": "different"}
    with pytest.raises(ValueError, match="Incompatible"):
        trainer().load_state_dict(invalid)
    resumed.pending = True
    with pytest.raises(RuntimeError, match="pending"):
        resumed.state_dict()


def test_four_skipped_attempts_stop(fixture_inputs):
    run = trainer()
    for _ in range(4):
        run.attempt(fixture_inputs, "DF", 0, time.perf_counter(), Budget("S2"), force_skip=True)
    assert run.attempts == 4 and run.successful == 0 and run.cycle.presentation == 64
    with pytest.raises(ValueError):
        run.attempt(fixture_inputs, "DF", 0, time.perf_counter(), Budget("S2"))
