"""Synthetic-only checkpoint-store tests; no model, GPU, images or training."""

import hashlib
import io
import subprocess
import sys
import time
from unittest.mock import patch

import numpy as np
import pytest
import torch

from ml.phase3_research.checkpoints import MAGIC, InvalidCheckpoint, RecoveryStore, StoreBusy


def metadata():
    keys = ("identity", "config_identity", "manifest_sha256", "fit_identity", "initialization_sha256",
            "implementation_identity", "runtime_identity")
    return {**{key: format(index + 1, "064x") for index, key in enumerate(keys)},
            "outer_fold": 0, "class_name": "MEL"}


def state(attempts, skipped=0):
    return {"schema": "research-1", "identity": metadata()["identity"],
            "config_identity": metadata()["config_identity"], "pending_accumulation": False,
            "successful": attempts - skipped, "attempts": attempts, "skipped": skipped,
            "microbatches": attempts * 8,
            "history": [{"attempt": i + 1, "success": i >= skipped, "finetune": False,
                         "loss": 1.0, "presentations": 16, "views": 48} for i in range(attempts)],
            "model": {"weight": torch.tensor([attempts])},
            "optimizer": {"state": {}, "param_groups": [{"lr": 0.003, "params": [0]},
                                                        {"lr": 0.03, "params": [1]}]},
            "scheduler": {"last_epoch": attempts - skipped},
            "scaler": {"scale": 1024.0, "growth_factor": 2.0, "backoff_factor": 0.5,
                       "growth_interval": 2000, "_growth_tracker": 0},
            "rng": {"python": (1,), "numpy": (1,), "torch": torch.tensor([1]), "cuda": [torch.tensor([1])]},
            "cycle": {"membership": "a" * 64, "permutation": np.arange(16), "cursor": 16 if attempts else 0,
                      "pass_index": attempts - 1 if attempts else 0, "presentation": attempts * 16,
                      "generator": {"state": 1}}}


@pytest.fixture
def store(tmp_path):
    return RecoveryStore(tmp_path / "recovery", metadata())


def test_atomic_write_roundtrip_and_retention(store):
    store.commit(state(1))
    store.commit(state(2))
    store.commit(state(3))
    assert store.recover()[1]["attempts"] == 3
    assert sorted(store.read(i)["attempts"] for i in (0, 1)) == [2, 3]
    assert not (store.root / "checkpoint.tmp").exists()
    assert sum(p.stat().st_size for p in store.root.iterdir()) <= store.MAX_STORE_BYTES


@pytest.mark.parametrize("failure", ["save", "replace", "after_replace"])
def test_interrupted_write_retains_known_good(store, failure):
    store.commit(state(1))
    store.commit(state(2))
    if failure == "save":
        target = "ml.phase3_research.checkpoints.torch.save"
    elif failure == "replace":
        target = "ml.phase3_research.checkpoints.os.replace"
    else:
        target = "ml.phase3_research.checkpoints.RecoveryStore._read"
    if failure == "after_replace":
        real_read = store._read
        calls = 0

        def fail_last(slot):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise OSError("injected after replace")
            return real_read(slot)

        effect = fail_last
    else:
        effect = OSError("injected interrupted write")
    with patch(target, side_effect=effect), pytest.raises(OSError):
        store.commit(state(3))
    assert not (store.root / "checkpoint.tmp").exists()
    selected = store.recover()[1]["attempts"]
    assert selected == (3 if failure == "after_replace" else 2)
    assert any(store.read(i)["attempts"] == 2 for i in (0, 1))


def test_stale_temporary_cleanup_and_other_files_preserved(store):
    store.commit(state(1))
    (store.root / "checkpoint.tmp").write_bytes(b"interrupted")
    historical = store.root / "historical.pt"
    historical.write_bytes(b"preserve")
    store.commit(state(2))
    assert not (store.root / "checkpoint.tmp").exists()
    assert historical.read_bytes() == b"preserve"


def test_disk_full_mid_write_removes_partial_and_preserves_good(store):
    store.commit(state(1))

    def partial_write(_payload, handle):
        handle.write(b"partial checkpoint")
        raise OSError("simulated disk full")

    with patch("ml.phase3_research.checkpoints.torch.save", side_effect=partial_write):
        with pytest.raises(OSError, match="disk full"):
            store.commit(state(2))
    assert not (store.root / "checkpoint.tmp").exists()
    assert store.recover()[1]["attempts"] == 1


def test_checksum_valid_but_incomplete_state_falls_back(store):
    store.commit(state(1))
    store.commit(state(2))
    slot, item = store.recover()
    del item["rng"]["cuda"]
    buffer = io.BytesIO()
    torch.save({"metadata": metadata(), "state": item}, buffer)
    payload = buffer.getvalue()
    (store.root / f"slot{slot}.pt").write_bytes(
        MAGIC + hashlib.sha256(payload).hexdigest().encode("ascii") + b"\n" + payload
    )
    with pytest.raises(InvalidCheckpoint, match="RNG"):
        store.read(slot)
    assert store.recover()[1]["attempts"] == 1


def test_corruption_rejected_and_newest_falls_back(store):
    store.commit(state(1))
    store.commit(state(2))
    newest, _ = store.recover()
    path = store.root / f"slot{newest}.pt"
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(data)
    with pytest.raises(InvalidCheckpoint, match="checksum"):
        store.read(newest)
    assert store.recover()[1]["attempts"] == 1
    store.commit(state(3))
    assert store.recover()[1]["attempts"] == 3
    assert 1 in [store.read(i)["attempts"] for i in (0, 1)]


def test_no_valid_slot_refuses_overwrite(store):
    store.commit(state(1))
    slot, _ = store.recover()
    path = store.root / f"slot{slot}.pt"
    path.write_bytes(b"broken")
    with pytest.raises(InvalidCheckpoint):
        store.commit(state(2))
    assert path.read_bytes() == b"broken"


def test_unowned_directory_and_metadata_mismatch(tmp_path, store):
    other = tmp_path / "unowned"
    other.mkdir()
    (other / "historical").write_text("keep")
    with pytest.raises((ValueError, FileNotFoundError)):
        RecoveryStore(other, metadata())
    store.commit(state(1))
    wrong = {**metadata(), "outer_fold": 1}
    incompatible = RecoveryStore(store.root, wrong)
    with pytest.raises(InvalidCheckpoint, match="No valid"):
        incompatible.recover()
    with pytest.raises(InvalidCheckpoint, match="refuse"):
        incompatible.commit(state(2))
    assert (other / "historical").read_text() == "keep"


@pytest.mark.parametrize("change", ["pending", "identity", "rng", "optimizer", "cycle", "counter", "metadata"])
def test_incomplete_incompatible_and_nonboundary_states_rejected(store, change):
    item = state(1)
    if change == "pending":
        item["pending_accumulation"] = True
    elif change == "identity":
        item["identity"] = "f" * 64
    elif change == "rng":
        del item["rng"]["cuda"]
    elif change == "optimizer":
        del item["optimizer"]["param_groups"]
    elif change == "cycle":
        item["cycle"]["presentation"] = 15
    elif change == "counter":
        item["microbatches"] = 7
    else:
        with pytest.raises(InvalidCheckpoint):
            RecoveryStore(store.root, {**metadata(), "fit_identity": "invalid"})
        return
    with pytest.raises(InvalidCheckpoint):
        store.commit(item)


def test_skipped_attempt_is_committed_boundary(store):
    store.commit(state(1, skipped=1))
    result = store.recover()[1]
    assert (result["successful"], result["skipped"], result["cycle"]["presentation"]) == (0, 1, 16)


def test_disk_preflight_and_hard_limit_preserve_slot(store, monkeypatch):
    store.commit(state(1))
    usage = shutil_usage = __import__("shutil").disk_usage(store.root)
    monkeypatch.setattr("ml.phase3_research.checkpoints.shutil.disk_usage",
                        lambda _: shutil_usage._replace(free=store.SLOT_LIMIT + store.DISK_RESERVE - 1))
    with pytest.raises(OSError, match="Insufficient"):
        store.commit(state(2))
    monkeypatch.setattr("ml.phase3_research.checkpoints.shutil.disk_usage", lambda _: usage)
    monkeypatch.setattr(store, "SLOT_LIMIT", (store.root / "slot0.pt").stat().st_size + 100)
    oversized = state(2)
    oversized["model"]["weight"] = torch.ones(10000)
    with pytest.raises(OSError, match="slot limit"):
        store.commit(oversized)
    assert not (store.root / "checkpoint.tmp").exists()
    monkeypatch.undo()
    assert store.recover()[1]["attempts"] == 1


def test_concurrent_process_fails_fast_and_lock_releases(store):
    script = ("import sys; from pathlib import Path; from ml.phase3_research.checkpoints import RecoveryStore; "
              "import json; s=RecoveryStore(Path(sys.argv[1]),json.loads(sys.argv[2])); "
              "c=s._lock(); c.__enter__(); print('locked',flush=True); "
              "sys.stdin.readline(); c.__exit__(None,None,None)")
    import json

    child = subprocess.Popen([sys.executable, "-B", "-c", script, str(store.root), json.dumps(metadata())],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(StoreBusy):
            store.commit(state(1))
        child.terminate()
        child.wait(timeout=20)
        for _ in range(50):
            try:
                store.commit(state(1))
                break
            except StoreBusy:
                time.sleep(0.1)
        else:
            pytest.fail("Lock was not released after process termination")
        assert store.recover()[1]["attempts"] == 1
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=20)
