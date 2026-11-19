"""Deterministic planning and explicit single-detector research dispatch."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from ml.cache import identity
from ml.phase3.config import TAILS, Config
from ml.phase3_research.preflight import ResourcePolicy, ResourceSnapshot, run_preflight

FOLDS = tuple(range(5))
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class DetectorJob:
    job_id: str
    outer_fold: int
    class_name: str
    config_identity: str
    store_path: Path


RunMode = Literal["fresh", "resume"]


class PartitionLike(Protocol):
    @property
    def outer_fold(self) -> int: ...

    @property
    def frame(self) -> Any: ...


def plan_detectors(*, config: Config, output_root: Path) -> tuple[DetectorJob, ...]:
    """Return all 35 independent detector descriptors without executing any of them."""
    if config.mode != "research" or config != Config.research():
        raise ValueError("Explicit approved research configuration required")
    jobs = []
    for fold in FOLDS:
        for class_name in TAILS:
            config_id = identity({
                "schema": "phase3-research-detector-v1",
                "fold": fold,
                "class": class_name,
                "method": config.record(),
            })
            job_id = f"fold-{fold}-{class_name.lower()}-{config_id[:12]}"
            jobs.append(DetectorJob(
                job_id=job_id,
                outer_fold=fold,
                class_name=class_name,
                config_identity=config_id,
                store_path=Path(output_root) / f"fold-{fold}" / class_name / "recovery",
            ))
    if len({job.job_id for job in jobs}) != 35 or len({job.config_identity for job in jobs}) != 35:
        raise RuntimeError("Research detector plan contains duplicate identities")
    return tuple(jobs)


def select_membership(partition: PartitionLike, *, outer_fold: int, class_name: str) -> Any:
    """Validate one outer-fit tail class before any model or worker is created."""
    if outer_fold not in FOLDS or class_name not in TAILS or partition.outer_fold != outer_fold:
        raise ValueError("Partition, fold, and tail-class configuration do not agree")
    frame = partition.frame
    if "test_fold" in frame and frame.test_fold.eq(outer_fold).any():
        raise ValueError("Outer-test rows are present in detector fitting membership")
    if "official_test" in frame and frame.official_test.astype(bool).any():
        raise ValueError("Official-test rows are forbidden from detector fitting membership")
    selected = frame.loc[frame["class"].eq(class_name)].sort_values("image").reset_index(drop=True)
    if selected.empty or not selected["class"].eq(class_name).all():
        raise ValueError("No approved training membership for selected tail class")
    return selected


def execute_selected(
    *,
    job_id: str,
    config: Config,
    output_root: Path,
    manifest: Path,
    data_root: Path,
    initialization: Path,
    mode: RunMode,
    seconds: float,
    max_vram_bytes: int,
    attempts_per_epoch: int,
    policy: ResourcePolicy | None = None,
    preflight: Callable[..., ResourceSnapshot] = run_preflight,
) -> dict[str, Any]:
    """Preflight then dispatch exactly one selected detector; never iterate/run all jobs."""
    if mode not in ("fresh", "resume"):
        raise ValueError("Select mode='fresh' or mode='resume' explicitly")
    if (not isinstance(seconds, (int, float)) or seconds <= 0 or max_vram_bytes <= 0
            or type(attempts_per_epoch) is not int or attempts_per_epoch < 256):
        raise ValueError("Invalid research stage budget")
    jobs = plan_detectors(config=config, output_root=output_root)
    matches = [job for job in jobs if job.job_id == job_id]
    if len(matches) != 1:
        raise ValueError(f"Unknown research detector job id: {job_id}")
    job = matches[0]
    if mode == "resume" and not job.store_path.is_dir():
        raise FileNotFoundError(f"Resume store does not exist: {job.store_path}")
    if mode == "fresh" and job.store_path.exists():
        raise FileExistsError(f"Fresh store already exists; choose resume or a new output root: {job.store_path}")
    snapshot = preflight(
        store_path=job.store_path,
        workers=config.workers,
        resume=(mode == "resume"),
        policy=policy or ResourcePolicy(),
    )
    LOG.info(
        "Research preflight PASS job=%s available_ram=%d required_ram=%d free_vram=%d required_vram=%d "
        "free_disk=%d required_disk=%d workers=%d start_method=%s",
        job.job_id,
        snapshot.available_ram_bytes,
        snapshot.required_ram_bytes,
        snapshot.free_vram_bytes,
        snapshot.required_vram_bytes,
        snapshot.free_disk_bytes,
        snapshot.required_disk_bytes,
        snapshot.workers,
        snapshot.process_start_method,
    )
    # Import Torch and the detector trainer only after resource measurements pass.
    from ml.phase3_research.run import _train_detector_after_preflight
    from ml.phase3_research.training import ResearchBudget

    result = _train_detector_after_preflight(
        manifest=manifest,
        data_root=data_root,
        initialization=initialization,
        store_root=job.store_path,
        outer_fold=job.outer_fold,
        class_name=job.class_name,
        budget=ResearchBudget(attempts_per_epoch, seconds, max_vram_bytes),
        resume=(mode == "resume"),
        resource_snapshot=snapshot,
    )
    result["job_id"] = job.job_id
    return result
