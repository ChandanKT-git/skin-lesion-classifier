"""Synthetic Gate F2 integration, without a B4 research training invocation."""

import copy
import time
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ml.phase3 import partitions
from ml.phase3.config import Config
from ml.phase3.partitions import Partition
from ml.phase3.training import ShuffledCycle, deterministic
from ml.phase3_research import run, training
from ml.phase3_research.checkpoints import IDENTITIES, InvalidCheckpoint, RecoveryStore
from ml.phase3_research.preflight import ResourceSnapshot


class TinyDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Linear(3, 3)
        self.head = nn.Linear(3, 3)
        self.phases = []

    def training_phase(self, finetune):
        self.backbone.requires_grad_(finetune)
        self.phases.append(finetune)

    def forward(self, x):
        return self.head(self.backbone(x + torch.rand_like(x) / 10))


class TinyPresentations(Dataset):
    def __init__(self, entries, *_):
        self.entries = entries

    def __getitem__(self, index):
        _, position = self.entries[index]
        return {"views": torch.eye(3) * (1 + position % 7 / 10), "labels": torch.arange(3)}

    def __len__(self):
        return len(self.entries)


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    monkeypatch.setattr(training, "Presentations", TinyPresentations)

    def inline_loader(*args, **kwargs):
        kwargs.pop("prefetch_factor")
        return DataLoader(*args, **{**kwargs, "num_workers": 0, "pin_memory": False})

    monkeypatch.setattr(training, "DataLoader", inline_loader)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    original_state = training.Trainer.state_dict

    def state_with_synthetic_cuda_rng(self):
        state = original_state(self)
        state["rng"]["cuda"] = [torch.tensor([0], dtype=torch.uint8)]
        return state

    monkeypatch.setattr(training.Trainer, "state_dict", state_with_synthetic_cuda_rng)
    original_restore = training.restore_rng
    monkeypatch.setattr(training, "restore_rng", lambda state: original_restore({**state, "cuda": []}))
    budget = training.ResearchBudget(256, 60, 3_000_000_000)
    cfg = Config.research()
    metadata = dict.fromkeys(IDENTITIES, "a" * 64)
    metadata.update(config_identity=training.config_identity(cfg, budget), outer_fold=0, class_name="MEL")

    def make(name):
        deterministic(23)
        store = RecoveryStore(tmp_path / name, metadata)
        trainer = training.ResearchTrainer(TinyDetector(), cfg, ShuffledCycle(["a", "b"], 3), store,
                                           torch.device("cpu"), budget)
        trainer.scaler = torch.amp.GradScaler("cpu", init_scale=32)
        return trainer

    return make


PATHS = {name: Path(name) for name in ("a", "b")}


def seed_boundary(trainer, successes, skips=0):
    """Construct counters near a boundary without hundreds of optimizer updates."""
    attempts = successes + skips
    trainer.cycle.take(attempts * 16)
    trainer.successful, trainer.skipped, trainer.attempts = successes, skips, attempts
    trainer.microbatches = 8 * attempts
    trainer.epoch_attempts = successes % 256 + skips
    trainer.scheduler.last_epoch = successes
    trainer.history = [
        {"attempt": i + 1, "success": i < successes, "finetune": i >= trainer.WARMUP,
         "loss": 1.0, "presentations": 16, "views": 48}
        for i in range(attempts)
    ]
    trainer.store.commit(trainer.state_dict())


class Interrupted(RuntimeError):
    pass


def run_until(trainer, last_attempt, monkeypatch):
    commit = trainer.store.commit

    def stop_after_commit(state):
        commit(state)
        if state["attempts"] == last_attempt:
            raise Interrupted

    monkeypatch.setattr(trainer.store, "commit", stop_after_commit)
    with pytest.raises(Interrupted):
        trainer.run_committed(PATHS, resume=True, start=time.perf_counter())


def test_schedule_and_committed_replay_across_stage_boundary(fixture, monkeypatch):
    uninterrupted = fixture("uninterrupted")
    split = fixture("split")
    warmup = uninterrupted.WARMUP
    assert (warmup, uninterrupted.FINETUNE, uninterrupted.TOTAL) == (5120, 20480, 25600)
    assert [uninterrupted.lr_factor(step) for step in (0, warmup, warmup + 10240, 25600)] == [1, 1, 0.5, 0]
    for trainer in (uninterrupted, split):
        seed_boundary(trainer, warmup - 1)
    run_until(uninterrupted, warmup + 1, monkeypatch)
    run_until(split, warmup, monkeypatch)
    resumed = fixture("split")
    run_until(resumed, warmup + 1, monkeypatch)
    assert uninterrupted.model.phases == [False, True]
    assert split.model.phases == [False] and resumed.model.phases == [True]
    expected = uninterrupted.store.recover()[1]
    actual = resumed.store.recover()[1]
    assert expected["progress"] == actual["progress"]
    assert actual["progress"]["completed_epochs"] == 20
    for name in ("history", "scheduler", "scaler"):
        assert expected[name] == actual[name]
    for key, value in expected["model"].items():
        assert torch.equal(value, actual["model"][key]), key
    for key, state in expected["optimizer"]["state"].items():
        assert torch.equal(state["momentum_buffer"], actual["optimizer"]["state"][key]["momentum_buffer"])
    assert torch.equal(expected["rng"]["torch"], actual["rng"]["torch"])
    assert expected["rng"]["python"] == actual["rng"]["python"]
    assert (expected["rng"]["numpy"][1] == actual["rng"]["numpy"][1]).all()
    assert resumed.cycle.take(32) == uninterrupted.cycle.take(32)
    with pytest.raises(RuntimeError, match="failed"):
        resumed.state_dict()


def test_amp_overflow_consumes_presentations_and_exhausts_epoch_limit(fixture):
    trainer = fixture("overflow")
    seed_boundary(trainer, 255)
    trainer.model.head.weight.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    with pytest.raises(RuntimeError, match="255/256 successful updates"):
        trainer.run_committed(PATHS, resume=True, start=time.perf_counter())
    _, committed = trainer.store.recover()
    assert committed["progress"] == {
        "stage": "A", "completed_epochs": 0, "epoch_updates": 255, "epoch_attempts": 256,
        "attempts": 256, "successful": 255, "skipped": 1, "presentations": 4096, "views": 12288,
    }
    assert committed["scheduler"]["last_epoch"] == 255
    assert committed["scaler"]["scale"] == 16
    assert not committed["optimizer"]["state"]


def test_failed_commit_stops_and_requires_explicit_resume(fixture, monkeypatch):
    trainer = fixture("failure")
    original = trainer.store.commit

    def fail(state):
        if state["attempts"]:
            raise OSError("injected disk failure")
        original(state)

    monkeypatch.setattr(trainer.store, "commit", fail)
    with pytest.raises(OSError, match="disk failure"):
        trainer.run_committed(PATHS, resume=False, start=time.perf_counter())
    assert trainer.attempts == 1
    assert trainer.store.recover()[1]["attempts"] == 0

    with pytest.raises(InvalidCheckpoint, match="must increase"):
        fixture("failure").run_committed(PATHS, resume=False, start=time.perf_counter())
    run_until(fixture("failure"), 1, monkeypatch)
    assert trainer.store.recover()[1]["attempts"] == 1


def test_invalid_recovery_does_not_start_over(fixture):
    trainer = fixture("empty")
    with pytest.raises(InvalidCheckpoint, match="inspect both recovery slots"):
        trainer.run_committed(PATHS, resume=True, start=time.perf_counter())
    assert list(trainer.store.root.glob("slot*.pt")) == []


def test_recovery_rejects_incompatible_epoch_accounting(fixture):
    trainer = fixture("invalid")
    seed_boundary(trainer, 255)
    state = copy.deepcopy(trainer.store.recover()[1])
    state["progress"]["epoch_attempts"] = 0
    with pytest.raises(InvalidCheckpoint, match="counters disagree"):
        fixture("invalid").load_state_dict(state)


def test_orchestration_selects_entire_permitted_class_before_cuda(monkeypatch, tmp_path):
    manifest = tmp_path / "manifest.csv"
    initialization = tmp_path / "b4.pth"
    store_root = tmp_path / "research"
    partition = Partition(
        2,
        pd.DataFrame({"image": ["c", "b", "a"], "class": ["MEL", "DF", "MEL"], "sha256": ["c", "b", "a"]}),
        run.MANIFEST_SHA256,
        "fit",
    )

    def read(path, expected, root, fold):
        assert (path, expected, root, fold) == (manifest, run.MANIFEST_SHA256, tmp_path, 2)
        return partition

    def paths(root, frame):
        assert root == tmp_path
        assert frame.image.tolist() == ["a", "c"]
        return {name: root / name for name in frame.image}

    monkeypatch.setattr(partitions, "read_partition", read)
    monkeypatch.setattr(partitions, "training_paths", paths)
    monkeypatch.setattr(run, "file_digest", lambda _: run.INITIALIZATION_SHA256)
    order = []

    def preflight(**kwargs):
        order.append("preflight")
        return ResourceSnapshot(16 * 1024**3, 9 * 1024**3, 3 * 1024**3, 2 * 1024**3,
                                8 * 1024**3, 2 * 1024**3, 832 * 1024**2, 256 * 1024**2, 2, 1, 2, "spawn")

    def cuda_is_available():
        order.append("cuda-query")
        return False

    monkeypatch.setattr(torch.cuda, "is_available", cuda_is_available)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with pytest.raises(RuntimeError, match="requires CUDA"):
        run.train_detector(
            manifest=manifest, data_root=tmp_path, initialization=initialization, store_root=store_root,
            outer_fold=2, class_name="MEL", budget=training.ResearchBudget(256, 60, 3_000_000_000), resume=False,
            preflight_provider=preflight,
        )
    assert not store_root.exists()
    assert order == ["preflight", "cuda-query"]
