"""Explicit single-fold, single-tail research training orchestration."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ml.cache import file_digest, identity
from ml.phase3.config import Config, detector_seed, seed_for
from ml.phase3_research.preflight import ResourcePolicy, ResourceSnapshot, run_preflight

if TYPE_CHECKING:
    from ml.phase3_research.training import ResearchBudget

MANIFEST_SHA256 = "959d857c32e0a89399548de684c21514effc067706181179a5423d127d93e813"
INITIALIZATION_SHA256 = "23ab8bcd5bdbef61a7a43b91adcad81f622fd7f36fb4935a569828d77888c44e"
LOG = logging.getLogger(__name__)


def train_detector(
    *,
    manifest: Path,
    data_root: Path,
    initialization: Path,
    store_root: Path,
    outer_fold: int,
    class_name: str,
    budget: ResearchBudget,
    resume: bool,
    resource_policy: ResourcePolicy | None = None,
    preflight_provider: Callable[..., ResourceSnapshot] = run_preflight,
) -> dict[str, Any]:
    """Preflight, then train one approved B4 detector."""
    cfg = Config.research()
    detector_seed(cfg, outer_fold, class_name)
    if type(resume) is not bool:
        raise ValueError("Explicit fresh or resume selection required")
    if resume and not store_root.is_dir():
        raise FileNotFoundError(f"Research recovery store missing: {store_root}")
    if not resume and store_root.exists():
        raise FileExistsError(f"Use a new research store directory or explicitly resume: {store_root}")
    preflight_snapshot = preflight_provider(
        store_path=store_root,
        workers=cfg.workers,
        resume=resume,
        policy=resource_policy or ResourcePolicy(),
    )
    LOG.info(
        "Resource preflight PASS: total_ram=%d available_ram=%d required_ram=%d free_vram=%d "
        "required_vram=%d free_disk=%d required_disk=%d expected_checkpoint=%d retained_slots=%d "
        "temporary_slots=%d workers=%d process_start_method=%s",
        preflight_snapshot.total_ram_bytes,
        preflight_snapshot.available_ram_bytes,
        preflight_snapshot.required_ram_bytes,
        preflight_snapshot.free_vram_bytes,
        preflight_snapshot.required_vram_bytes,
        preflight_snapshot.free_disk_bytes,
        preflight_snapshot.required_disk_bytes,
        preflight_snapshot.expected_checkpoint_bytes,
        preflight_snapshot.retained_slots,
        preflight_snapshot.temporary_slots,
        preflight_snapshot.workers,
        preflight_snapshot.process_start_method,
    )
    return _train_detector_after_preflight(
        manifest=manifest,
        data_root=data_root,
        initialization=initialization,
        store_root=store_root,
        outer_fold=outer_fold,
        class_name=class_name,
        budget=budget,
        resume=resume,
        resource_snapshot=preflight_snapshot,
    )


def _train_detector_after_preflight(
    *,
    manifest: Path,
    data_root: Path,
    initialization: Path,
    store_root: Path,
    outer_fold: int,
    class_name: str,
    budget: ResearchBudget,
    resume: bool,
    resource_snapshot: ResourceSnapshot,
) -> dict[str, Any]:
    """Internal allocation path; callers must provide a successful preflight result."""
    import torch
    from PIL import __version__ as pillow_version

    from ml.phase3.model import Detector
    from ml.phase3.partitions import read_partition, training_paths
    from ml.phase3.records import implementation_identity
    from ml.phase3.stages import runtime
    from ml.phase3.training import ShuffledCycle, deterministic
    from ml.phase3_research.checkpoints import RecoveryStore
    from ml.phase3_research.orchestrator import select_membership
    from ml.phase3_research.training import ResearchTrainer, config_identity

    start = time.perf_counter()
    cfg = Config.research()
    seed = detector_seed(cfg, outer_fold, class_name)
    partition = read_partition(manifest, MANIFEST_SHA256, data_root, outer_fold)
    selected = select_membership(partition, outer_fold=outer_fold, class_name=class_name)
    ids = selected.image.tolist()
    paths = training_paths(data_root, partition.select(ids, class_name))
    fit_identity = identity({
        "outer_fit": partition.parent_identity,
        "membership": selected[["image", "class", "sha256"]].values.tolist(),
    })
    if file_digest(initialization) != INITIALIZATION_SHA256:
        raise ValueError("Initialization SHA-256 differs from the approved B4 ImageNet-V1 artifact")

    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") not in {":4096:8", ":16:8"}:
        raise ValueError("Set a deterministic CUBLAS_WORKSPACE_CONFIG before initializing CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("Research training requires CUDA FP16 autocast and GradScaler")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.reset_peak_memory_stats(device)
    deterministic(seed)
    runtime_record = {
        **runtime(),
        "pillow": pillow_version,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_index": device.index,
        "cuda_devices": [
            (torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i))
            for i in range(torch.cuda.device_count())
        ],
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    ml_root = Path(__file__).resolve().parents[1]
    metadata = {
        "config_identity": config_identity(cfg, budget),
        "manifest_sha256": partition.manifest_sha256,
        "fit_identity": fit_identity,
        "initialization_sha256": INITIALIZATION_SHA256,
        "implementation_identity": identity({
            "shared": implementation_identity(),
            "research": {p.name: file_digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
            "upstream": {name: file_digest(ml_root / name) for name in ("cache.py", "config.py", "data.py")},
        }),
        "runtime_identity": identity(runtime_record),
        "outer_fold": outer_fold,
        "class_name": class_name,
    }
    metadata["identity"] = identity(metadata)
    budget.check(start, device)
    model = Detector(cfg, initialization, INITIALIZATION_SHA256).to(device)
    deterministic(seed_for(seed, "training"))
    cycle = ShuffledCycle(ids, seed_for(seed, "order"))
    trainer = ResearchTrainer(model, cfg, cycle, RecoveryStore(store_root, metadata), device, budget)
    trainer.run_committed(paths, resume=resume, start=start)
    return {
        "progress": trainer.progress(),
        "metadata": metadata,
        "runtime": runtime_record,
        "preflight": resource_snapshot.__dict__,
    }
