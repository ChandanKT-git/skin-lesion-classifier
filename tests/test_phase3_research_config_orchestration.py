"""CPU-only research configuration/planning/preflight tests."""

import subprocess
import sys
from dataclasses import replace

import pandas as pd
import pytest

from ml.phase3.config import TAILS, Config
from ml.phase3.partitions import Partition
from ml.phase3_research import orchestrator
from ml.phase3_research.preflight import (
    CHECKPOINT_DISK_RESERVE,
    CHECKPOINT_SLOT_LIMIT,
    FREE_VRAM_FLOOR_BYTES,
    RAM_FLOOR_BYTES,
    PreflightError,
    ResourcePolicy,
    ResourceSnapshot,
    run_preflight,
)


def test_smoke_defaults_are_unchanged_and_research_is_explicit():
    smoke = Config()
    research = Config.research()
    assert smoke.mode == "smoke"
    assert smoke.record() | {"mode": "research"} == research.record()
    assert Config(mode="research") == research


@pytest.mark.parametrize(
    "changes",
    [
        {"resolution": 224},
        {"microbatch": 1},
        {"accumulation": 4},
        {"workers": 4},
        {"amp": False},
        {"updates_per_epoch": 255},
        {"warmup_epochs": 10},
        {"optimizer": "Adam"},
    ],
)
def test_research_rejects_methodology_changes(changes):
    with pytest.raises(ValueError):
        replace(Config.research(), **changes)


def test_unknown_mode_fails_clearly():
    with pytest.raises(ValueError, match="smoke.*research"):
        Config(mode="automatic")


def test_planner_produces_exact_deterministic_35_unique_jobs(tmp_path):
    first = orchestrator.plan_detectors(config=Config.research(), output_root=tmp_path)
    second = orchestrator.plan_detectors(config=Config.research(), output_root=tmp_path)
    assert first == second
    assert len(first) == 35
    assert {job.outer_fold for job in first} == set(range(5))
    assert {job.class_name for job in first} == set(TAILS)
    assert len({job.job_id for job in first}) == len({job.config_identity for job in first}) == 35
    assert all(job.class_name != "NV" for job in first)
    assert len({job.store_path for job in first}) == 35
    with pytest.raises(ValueError, match="research configuration"):
        orchestrator.plan_detectors(config=Config(), output_root=tmp_path)


def test_membership_is_fold_and_tail_scoped_and_rejects_outer_test():
    fit = Partition(
        2,
        pd.DataFrame({
            "image": ["b", "a", "c"],
            "class": ["MEL", "MEL", "DF"],
            "test_fold": [0, 4, 1],
        }),
        "a" * 64,
        "b" * 64,
    )
    selected = orchestrator.select_membership(fit, outer_fold=2, class_name="MEL")
    assert selected.image.tolist() == ["a", "b"]
    with pytest.raises(ValueError, match="Outer-test"):
        orchestrator.select_membership(
            Partition(2, pd.concat([fit.frame, pd.DataFrame([{"image": "held", "class": "MEL", "test_fold": 2}])]),
                      "a" * 64, "b" * 64),
            outer_fold=2,
            class_name="MEL",
        )
    official_rows = fit.frame.copy()
    official_rows["official_test"] = [True, False, False]
    with pytest.raises(ValueError, match="Official-test"):
        orchestrator.select_membership(
            Partition(2, official_rows, "a" * 64, "b" * 64),
            outer_fold=2,
            class_name="MEL",
        )
    with pytest.raises(ValueError, match="do not agree"):
        orchestrator.select_membership(fit, outer_fold=1, class_name="MEL")
    with pytest.raises(ValueError, match="tail-class"):
        orchestrator.select_membership(fit, outer_fold=2, class_name="NV")


def test_preflight_success_reports_measurements_and_store_retention(tmp_path):
    policy = ResourcePolicy(expected_checkpoint_bytes=100 * 1024**2)
    required_disk = 3 * policy.expected_checkpoint_bytes + CHECKPOINT_DISK_RESERVE
    snapshot = run_preflight(
        store_path=tmp_path / "fold-0" / "MEL" / "recovery",
        workers=2,
        resume=False,
        policy=policy,
        ram_provider=lambda: (16 * 1024**3, RAM_FLOOR_BYTES),
        vram_provider=lambda: FREE_VRAM_FLOOR_BYTES,
        disk_provider=lambda _: required_disk,
        start_method_provider=lambda: "spawn",
    )
    assert snapshot.available_ram_bytes == RAM_FLOOR_BYTES
    assert snapshot.free_vram_bytes == FREE_VRAM_FLOOR_BYTES
    assert snapshot.required_disk_bytes == required_disk
    assert (snapshot.workers, snapshot.process_start_method) == (2, "spawn")
    assert snapshot.retained_slots == 2 and snapshot.temporary_slots == 1


@pytest.mark.parametrize("resource", ["ram", "vram", "disk"])
def test_preflight_fails_closed_one_byte_below_each_floor(tmp_path, resource):
    policy = ResourcePolicy(expected_checkpoint_bytes=CHECKPOINT_SLOT_LIMIT)
    values = {
        "ram_provider": lambda: (16 * 1024**3, RAM_FLOOR_BYTES),
        "vram_provider": lambda: FREE_VRAM_FLOOR_BYTES,
        "disk_provider": lambda _: 3 * CHECKPOINT_SLOT_LIMIT + CHECKPOINT_DISK_RESERVE,
    }
    required = {"ram": "ram_provider", "vram": "vram_provider", "disk": "disk_provider"}[resource]
    if resource == "ram":
        values[required] = lambda: (16 * 1024**3, RAM_FLOOR_BYTES - 1)
    elif resource == "vram":
        values[required] = lambda: FREE_VRAM_FLOOR_BYTES - 1
    else:
        values[required] = lambda _: 3 * CHECKPOINT_SLOT_LIMIT + CHECKPOINT_DISK_RESERVE - 1
    kwargs = {
        "store_path": tmp_path / "store",
        "workers": 0,
        "resume": False,
        "policy": policy,
        **values,
        "start_method_provider": lambda: "spawn",
    }
    with pytest.raises(PreflightError, match="Resource preflight blocked"):
        run_preflight(**kwargs)


def test_resume_disk_preflight_accounts_for_temp_without_replacing_two_slots(tmp_path):
    expected = 12 * 1024**2
    policy = ResourcePolicy(expected_checkpoint_bytes=expected)
    snapshot = run_preflight(
        store_path=tmp_path / "existing" / "recovery",
        workers=2,
        resume=True,
        policy=policy,
        ram_provider=lambda: (16 * 1024**3, RAM_FLOOR_BYTES),
        vram_provider=lambda: FREE_VRAM_FLOOR_BYTES,
        disk_provider=lambda _: expected + CHECKPOINT_DISK_RESERVE,
        start_method_provider=lambda: "spawn",
    )
    assert snapshot.required_disk_bytes == expected + CHECKPOINT_DISK_RESERVE


@pytest.mark.parametrize(
    "ram,vram",
    [
        (lambda: (0, 0), lambda: FREE_VRAM_FLOOR_BYTES),
        (lambda: (RAM_FLOOR_BYTES, RAM_FLOOR_BYTES + 1), lambda: FREE_VRAM_FLOOR_BYTES),
        (lambda: (16 * 1024**3, RAM_FLOOR_BYTES), lambda: 0),
    ],
)
def test_invalid_resource_measurements_fail_closed(tmp_path, ram, vram):
    with pytest.raises(PreflightError, match="Invalid resource measurement"):
        run_preflight(
            store_path=tmp_path / "store",
            workers=1,
            resume=False,
            ram_provider=ram,
            vram_provider=vram,
            disk_provider=lambda _: 2 * CHECKPOINT_SLOT_LIMIT + CHECKPOINT_DISK_RESERVE,
            start_method_provider=lambda: "spawn",
        )


def test_resource_policy_cannot_lower_approved_floors_or_retention():
    with pytest.raises(ValueError, match="cannot be lower"):
        ResourcePolicy(available_ram_floor=RAM_FLOOR_BYTES - 1)
    with pytest.raises(ValueError, match="two-slot"):
        ResourcePolicy(retained_slots=1)


def test_preflight_entry_modules_do_not_import_torch():
    code = (
        "import sys; import ml.phase3_research.orchestrator; import ml.phase3_research.run; "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-B", "-c", code], check=True, capture_output=True, text=True)


def test_execution_requires_one_valid_job_and_preflights_before_dispatch(tmp_path, monkeypatch):
    config = Config.research()
    jobs = orchestrator.plan_detectors(config=config, output_root=tmp_path)
    jobs[3].store_path.mkdir(parents=True)
    observed = []

    snapshot = ResourceSnapshot(
        RAM_FLOOR_BYTES * 2, RAM_FLOOR_BYTES, FREE_VRAM_FLOOR_BYTES,
        10**10, RAM_FLOOR_BYTES, FREE_VRAM_FLOOR_BYTES, 1,
        CHECKPOINT_SLOT_LIMIT, 2, 1, 2, "spawn",
    )

    def preflight(**kwargs):
        observed.append(("preflight", kwargs["resume"], kwargs["store_path"]))
        return snapshot

    def train_detector(**kwargs):
        observed.append(("train", kwargs["resume"], kwargs["store_root"]))
        return {"progress": {"successful": 0}, "preflight": kwargs["resource_snapshot"].__dict__}

    import ml.phase3_research.run as research_run

    monkeypatch.setattr(research_run, "_train_detector_after_preflight", train_detector, raising=False)
    result = orchestrator.execute_selected(
        job_id=jobs[3].job_id,
        config=config,
        output_root=tmp_path,
        manifest=tmp_path / "manifest.csv",
        data_root=tmp_path / "data",
        initialization=tmp_path / "b4.pth",
        mode="resume",
        seconds=10,
        max_vram_bytes=4 * 1024**3,
        attempts_per_epoch=256,
        preflight=preflight,
    )
    assert observed == [
        ("preflight", True, jobs[3].store_path),
        ("train", True, jobs[3].store_path),
    ]
    assert result["job_id"] == jobs[3].job_id
    assert len(observed) == 2
    observed.clear()
    orchestrator.execute_selected(
        job_id=jobs[4].job_id,
        config=config,
        output_root=tmp_path,
        manifest=tmp_path / "manifest.csv",
        data_root=tmp_path / "data",
        initialization=tmp_path / "b4.pth",
        mode="fresh",
        seconds=10,
        max_vram_bytes=4 * 1024**3,
        attempts_per_epoch=256,
        preflight=preflight,
    )
    assert observed == [
        ("preflight", False, jobs[4].store_path),
        ("train", False, jobs[4].store_path),
    ]
    with pytest.raises(ValueError, match="Unknown research detector"):
        orchestrator.execute_selected(
            job_id="missing", config=config, output_root=tmp_path, manifest=tmp_path / "m",
            data_root=tmp_path, initialization=tmp_path / "b4", mode="fresh", seconds=10,
            max_vram_bytes=1, attempts_per_epoch=256, preflight=preflight,
        )
