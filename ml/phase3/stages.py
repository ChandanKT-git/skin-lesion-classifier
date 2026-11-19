"""Independent bounded S0--S4 operations. No stage invokes another stage."""

from __future__ import annotations

import json
import logging
import os
import platform
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
import torch
import torchvision
from PIL import Image

from ml.cache import array_digest, file_digest, identity
from ml.phase3.aid import aid_table
from ml.phase3.config import (
    ASSUMPTION,
    TAILS,
    TRANSFORM_REFERENCE,
    WEIGHTS_URL,
    Budget,
    Config,
    detector_seed,
    seed_for,
)
from ml.phase3.density import Gaussian
from ml.phase3.model import Detector
from ml.phase3.partitions import Partition, training_paths
from ml.phase3.records import (
    cached_artifact,
    implementation_identity,
    load_scores,
    save_scores,
    verify_artifact,
    write_json,
)
from ml.phase3.sampling import sample_epoch
from ml.phase3.training import ShuffledCycle, Trainer, deterministic, resource_check
from ml.phase3.transforms import Presentations, scoring_tensor

LOG = logging.getLogger(__name__)


def runtime() -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "cuda": torch.version.cuda,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cpu": platform.processor(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cublas": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def _cpu_peak_bytes() -> int | None:
    """Process peak working set on Windows, peak RSS on Unix; no extra dependency."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("faults", wintypes.DWORD),
                *[
                    (name, ctypes.c_size_t)
                    for name in ("peak", "working", "pool_peak", "pool", "nonpool_peak", "nonpool", "page", "page_peak")
                ],
            ]

        counter = Counters()
        counter.cb = ctypes.sizeof(counter)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        query = ctypes.WinDLL("psapi", use_last_error=True).GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if not query(kernel.GetCurrentProcess(), ctypes.byref(counter), counter.cb):
            raise OSError(ctypes.get_last_error(), "GetProcessMemoryInfo failed")
        return int(counter.peak)
    import importlib

    resource = importlib.import_module("resource")
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (1 if platform.system() == "Darwin" else 1024)


def checkpoint_descriptor(path: Path, expected: str | None = None) -> dict:
    digest = file_digest(path)
    if expected and digest != expected:
        raise ValueError("Checkpoint SHA-256 mismatch")
    if not digest.startswith("23ab8bcd"):
        raise ValueError("File does not match official B4 artifact hash prefix")
    return {"sha256": digest, "url": WEIGHTS_URL, "enum": "EfficientNet_B4_Weights.IMAGENET1K_V1"}


def resolve_initialization(destination: Path, allow_download: bool, timeout: float) -> dict:
    """S0-only resolution. Stream to a new partial file; never replace an existing checkpoint."""
    if not destination.is_file():
        if not allow_download:
            raise FileNotFoundError("Missing B4 checkpoint; S0 --download is required to resolve it")
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(".download")
        if temporary.exists():
            raise FileExistsError(f"Unverified partial download preserved: {temporary}")
        start = time.perf_counter()
        with urllib.request.urlopen(WEIGHTS_URL, timeout=min(timeout, 60)) as response, temporary.open("xb") as output:
            while block := response.read(1024 * 1024):
                if time.perf_counter() - start > timeout:
                    raise TimeoutError("Checkpoint download time budget exceeded")
                output.write(block)
        checkpoint_descriptor(temporary)
        temporary.rename(destination)
    return checkpoint_descriptor(destination)


def _device_memory(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"device": str(device), "gpu_peak_allocated": None, "gpu_peak_reserved": None}
    torch.cuda.synchronize(device)
    free, total = torch.cuda.mem_get_info(device)
    return {
        "device": torch.cuda.get_device_name(device),
        "gpu_peak_allocated": torch.cuda.max_memory_allocated(device),
        "gpu_peak_reserved": torch.cuda.max_memory_reserved(device),
        "gpu_free": free,
        "gpu_total": total,
    }


def _start(device: torch.device) -> float:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    return time.perf_counter()


def _report(stage: str, cfg: Config, start: float, device: torch.device, **extra: Any) -> dict:
    return {
        "stage": stage,
        "status": "PASS",
        "assumption": ASSUMPTION,
        "mode": "smoke",
        "config": cfg.record(),
        "config_identity": cfg.key,
        "implementation_identity": implementation_identity(),
        "runtime": runtime(),
        "execution_device": str(device),
        "transform_reference": TRANSFORM_REFERENCE,
        "cpu_process_peak_bytes": _cpu_peak_bytes(),
        "elapsed_seconds": time.perf_counter() - start,
        **_device_memory(device),
        **extra,
    }


def _require_smoke(cfg: Config) -> None:
    if cfg.mode != "smoke":
        raise ValueError("S0-S4 are smoke-only stages; research mode uses the explicit research orchestrator")


def stage_s0(
    cfg: Config, budget: Budget, initialization: Path, out: Path, device: torch.device, download: bool = False
) -> bool:
    _require_smoke(cfg)
    if budget.stage != "S0":
        raise ValueError("S0 stage budget required")
    start = _start(device)
    descriptor = resolve_initialization(initialization, download, budget.seconds)
    dependencies = {
        "stage": "S0",
        "config": cfg.record(),
        "budget": asdict(budget),
        "initialization": descriptor,
        "implementation": implementation_identity(),
        "runtime": runtime(),
        "execution_device": str(device),
    }

    def build() -> None:
        deterministic(cfg.seed)
        model = Detector(cfg, initialization, descriptor["sha256"]).to(device)
        resource_check(start, budget, device)
        report = _report(
            "S0",
            cfg,
            start,
            device,
            checkpoint=descriptor,
            model=model.metadata(),
            unique_ids=0,
            decoded_images=0,
            optimizer_updates=0,
        )
        write_json(out / "checkpoint_identity.json", descriptor)
        write_json(out / "report.json", report)

    return cached_artifact(
        out / ".complete.json", dependencies, [out / "checkpoint_identity.json", out / "report.json"], build
    )


def _prerequisite(s0: Path, cfg: Config, initialization: Path) -> dict:
    report = verify_artifact(s0, "S0")
    if report["config_identity"] != cfg.key or report["implementation_identity"] != implementation_identity():
        raise ValueError("Incompatible S0 artifact")
    return checkpoint_descriptor(initialization, report["checkpoint"]["sha256"])


def _selected(partition: Partition, ids: list[str], name: str, data_root: Path) -> tuple[pd.DataFrame, dict[str, Path]]:
    if name not in TAILS or not 2 <= len(ids) <= 8:
        raise ValueError("One tail class and 2..8 explicitly permitted IDs required")
    frame = partition.select(ids, name).sort_values("image").reset_index(drop=True)
    return frame, training_paths(data_root, frame)


def _dependencies(
    stage: str,
    cfg: Config,
    budget: Budget,
    descriptor: dict,
    partition: Partition,
    frame: pd.DataFrame,
    paths: dict[str, Path],
    **extra: Any,
) -> dict:
    return {
        "stage": stage,
        "config": cfg.record(),
        "budget": asdict(budget),
        "initialization": descriptor,
        "parent_fit": partition.parent_identity,
        "fit": partition.subset_identity(frame),
        "source_images": {key: file_digest(path) for key, path in paths.items()},
        "implementation": implementation_identity(),
        "runtime": runtime(),
        **extra,
    }


def stage_s1(
    cfg: Config,
    budget: Budget,
    initialization: Path,
    s0: Path,
    out: Path,
    device: torch.device,
    partition: Partition,
    ids: list[str],
    name: str,
    data_root: Path,
) -> bool:
    _require_smoke(cfg)
    if budget.stage != "S1":
        raise ValueError("S1 stage budget required")
    descriptor = _prerequisite(s0, cfg, initialization)
    frame, paths = _selected(partition, ids, name, data_root)
    if len(ids) != 2:
        raise ValueError("S1 requires exactly two original IDs")
    dependencies = _dependencies("S1", cfg, budget, descriptor, partition, frame, paths, execution_device=str(device))

    def build() -> None:
        start = _start(device)
        deterministic(detector_seed(cfg, partition.outer_fold, name))
        model = Detector(cfg, initialization, descriptor["sha256"]).to(device)
        model.training_phase(True)
        data = Presentations(
            [(image_id, i) for i, image_id in enumerate(frame.image)], paths, cfg, name, partition.outer_fold
        )
        inputs = torch.cat([data[i]["views"] for i in range(2)]).to(device)
        labels = torch.arange(3, device=device).repeat(2)
        with torch.autocast(device.type, dtype=torch.float16, enabled=cfg.amp and device.type == "cuda"):
            loss = torch.nn.functional.cross_entropy(model(inputs), labels)
        scaler = torch.amp.GradScaler(
            device.type, enabled=cfg.amp and device.type == "cuda", init_scale=cfg.amp_initial_scale
        )
        scaler.scale(loss).backward()
        grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
        bad_names = [
            name for name, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()
        ]
        diagnostics = {
            "loss": float(loss.detach()),
            "scale": scaler.get_scale(),
            "nonfinite_scaled_gradient_parameters": bad_names,
            "unique_ids": 2,
            "decoded_images": 2,
            "presentations": 2,
            "augmented_views": 6,
            "optimizer_updates": 0,
            "elapsed_seconds": time.perf_counter() - start,
            **_device_memory(device),
        }
        write_json(out / "probe_diagnostics.json", diagnostics)
        if not torch.isfinite(loss) or not grads or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError("S1 nonfinite loss/gradients")
        resource_check(start, budget, device)
        report = _report(
            "S1",
            cfg,
            start,
            device,
            unique_ids=2,
            decoded_images=2,
            presentations=2,
            augmented_views=6,
            optimizer_updates=0,
            loss=float(loss.detach()),
            parent_fit=partition.parent_identity,
            membership=frame.image.tolist(),
            class_name=name,
            outer_fold=partition.outer_fold,
            budget=asdict(budget),
        )
        write_json(out / "report.json", report)

    return cached_artifact(
        out / ".complete.json", dependencies, [out / "report.json", out / "probe_diagnostics.json"], build
    )


def stage_s2(
    cfg: Config,
    budget: Budget,
    initialization: Path,
    s0: Path,
    s1: Path,
    out: Path,
    device: torch.device,
    partition: Partition,
    ids: list[str],
    name: str,
    data_root: Path,
    resume: Path | None = None,
) -> bool:
    _require_smoke(cfg)
    if budget.stage != "S2":
        raise ValueError("S2 stage budget required")
    descriptor = _prerequisite(s0, cfg, initialization)
    probe = verify_artifact(s1, "S1")
    if (
        probe["config_identity"] != cfg.key
        or probe["parent_fit"] != partition.parent_identity
        or probe["class_name"] != name
        or probe["implementation_identity"] != implementation_identity()
        or probe["execution_device"] != str(device)
    ):
        raise ValueError("S1 probe configuration/class/fold mismatch")
    frame, paths = _selected(partition, ids, name, data_root)
    if not set(probe["membership"]) <= set(ids):
        raise ValueError("S1 probe IDs must belong to the same S2 pool")
    dependencies = _dependencies(
        "S2",
        cfg,
        budget,
        descriptor,
        partition,
        frame,
        paths,
        probe=file_digest(s1 / ".complete.json"),
        execution_device=str(device),
    )
    trainer_identity = identity(dependencies)
    if resume is not None:
        requested = torch.load(resume, map_location="cpu", weights_only=False)
        if requested.get("identity") != trainer_identity or requested.get("config_identity") != cfg.key:
            raise ValueError("Incompatible explicitly requested resume artifact")

    def build() -> None:
        start = _start(device)
        deterministic(detector_seed(cfg, partition.outer_fold, name))
        model = Detector(cfg, initialization, descriptor["sha256"]).to(device)
        cycle = ShuffledCycle(frame.image.tolist(), seed_for(detector_seed(cfg, partition.outer_fold, name), "order"))
        trainer = Trainer(model, cfg, cycle, trainer_identity, device)
        if resume is not None:
            # Only locally produced, explicitly supplied checkpoint; no external pickle input.
            trainer.load_state_dict(torch.load(resume, map_location="cpu", weights_only=False))
        out.mkdir(parents=True, exist_ok=True)

        def commit(state: dict) -> None:
            path = out / f"attempt{state['attempts']}.pt"
            if path.exists():
                raise FileExistsError(path)
            temporary = path.with_suffix(".tmp")
            torch.save(state, temporary)
            temporary.rename(path)
            LOG.info(json.dumps({"stage": "S2", "attempt": state["attempts"], "successful": state["successful"]}))

        trainer.run(paths, name, partition.outer_fold, budget, commit)
        torch.save(trainer.state_dict(), out / "detector.pt")
        membership = {
            "class_name": name,
            "outer_fold": partition.outer_fold,
            "parent_fit": partition.parent_identity,
            "fit_identity": partition.subset_identity(frame),
            "ids": frame.image.tolist(),
            "eligible_count": int(partition.frame["class"].eq(name).sum()),
            "trainer_identity": trainer_identity,
            "initialization_sha256": descriptor["sha256"],
        }
        write_json(out / "membership.json", membership)
        report = _report(
            "S2",
            cfg,
            start,
            device,
            **membership,
            unique_ids=len(frame),
            decoded_images=cycle.presentation,
            presentations=cycle.presentation,
            augmented_views=3 * cycle.presentation,
            optimizer_updates=trainer.successful,
            attempts=trainer.attempts,
            skipped=trainer.skipped,
            history=trainer.history,
            budget=asdict(budget),
            checkpoint_sha256=file_digest(out / "detector.pt"),
        )
        write_json(out / "report.json", report)

    return cached_artifact(
        out / ".complete.json", dependencies, [out / "detector.pt", out / "membership.json", out / "report.json"], build
    )


def stage_s3(
    cfg: Config,
    budget: Budget,
    initialization: Path,
    s0: Path,
    s2: Path,
    out: Path,
    device: torch.device,
    partition: Partition,
    ids: list[str],
    name: str,
    data_root: Path,
) -> bool:
    _require_smoke(cfg)
    if budget.stage != "S3":
        raise ValueError("S3 stage budget required")
    descriptor = _prerequisite(s0, cfg, initialization)
    trained = verify_artifact(s2, "S2")
    frame, paths = _selected(partition, ids, name, data_root)
    if (
        trained["config_identity"] != cfg.key
        or trained["implementation_identity"] != implementation_identity()
        or trained["fit_identity"] != partition.subset_identity(frame)
        or trained["class_name"] != name
    ):
        raise ValueError("S3 requires the exact S2 fit/checkpoint configuration")
    dependencies = _dependencies(
        "S3",
        cfg,
        budget,
        descriptor,
        partition,
        frame,
        paths,
        checkpoint=file_digest(s2 / "detector.pt"),
        execution_device=str(device),
    )

    def build() -> None:
        start = _start(device)
        deterministic(detector_seed(cfg, partition.outer_fold, name))
        model = Detector(cfg, initialization, descriptor["sha256"]).to(device)
        state = torch.load(s2 / "detector.pt", map_location="cpu", weights_only=False)
        if state["identity"] != trained["trainer_identity"] or state["successful"] != 2:
            raise ValueError("Invalid S2 checkpoint state")
        model.load_state_dict(state["model"], strict=True)
        model.eval()
        feature_batches = []
        with torch.inference_mode():
            for offset in range(0, len(frame), cfg.feature_batch):
                batch = []
                for image_id in frame.image.iloc[offset : offset + cfg.feature_batch]:
                    with Image.open(paths[image_id]) as image:
                        batch.append(scoring_tensor(image, cfg))
                feature_batches.append(model.features(torch.stack(batch).to(device)).cpu().numpy())
                resource_check(start, budget, device)
        features = np.concatenate(feature_batches)
        del model
        density_start = time.perf_counter()
        gaussian = Gaussian.fit(features)
        scores = gaussian.score(features)
        resource_check(start, budget, device)
        np.save(out / "features.npy", features)
        gaussian.save(out / "density.npz")
        scoring_identity = identity(
            {
                "density": file_digest(out / "density.npz"),
                "representation": "per-image float64 L2 1792",
                "score": "raw sqrt Mahalanobis via Cholesky",
            }
        )
        table = frame[["image", "class"]].copy()
        for key, value in {
            "outer_fold": partition.outer_fold,
            "raw_score": scores,
            "checkpoint_identity": dependencies["checkpoint"],
            "preprocessing_identity": cfg.preprocessing,
            "scoring_identity": scoring_identity,
            "fit_partition_identity": trained["fit_identity"],
            "role": "smoke_fit",
        }.items():
            table[key] = value
        save_scores(out / "scores.csv", table)
        if not np.array_equal(load_scores(out / "scores.csv").raw_score.to_numpy(), scores):
            raise ValueError("Score persistence changed raw values")
        report = _report(
            "S3",
            cfg,
            start,
            device,
            unique_ids=len(frame),
            decoded_images=len(frame),
            features_extracted=len(features),
            scored_images=len(scores),
            optimizer_updates=0,
            class_name=name,
            outer_fold=partition.outer_fold,
            parent_fit=partition.parent_identity,
            fit_identity=trained["fit_identity"],
            membership=frame.image.tolist(),
            checkpoint_sha256=dependencies["checkpoint"],
            feature_shape=list(features.shape),
            feature_digest=array_digest(features),
            density_seconds=time.perf_counter() - density_start,
            shrinkage=gaussian.shrinkage,
            cholesky_min_diagonal=float(gaussian.cholesky.diagonal().min()),
            raw_score_min=float(scores.min()),
            raw_score_max=float(scores.max()),
            budget=asdict(budget),
        )
        write_json(out / "report.json", report)

    return cached_artifact(
        out / ".complete.json",
        dependencies,
        [out / "features.npy", out / "density.npz", out / "scores.csv", out / "report.json"],
        build,
    )


def stage_s4(
    cfg: Config, budget: Budget, directories: list[Path], nv_ids: list[str], partition: Partition, out: Path
) -> bool:
    """Existing seven tail artifacts only. No model loading or image decoding."""
    _require_smoke(cfg)
    if budget.stage != "S4":
        raise ValueError("S4 stage budget required")
    if len(directories) != 7 or not 1 <= len(nv_ids) <= 8:
        raise ValueError("S4 requires seven S3 artifacts and 1..8 NV fit IDs; no implicit training")
    partition.select(nv_ids, "NV")
    reports = [verify_artifact(directory, "S3") for directory in directories]
    if {report["class_name"] for report in reports} != set(TAILS):
        raise ValueError("Missing/duplicate S3 tail classes")
    for report in reports:
        if (
            report["config_identity"] != cfg.key
            or report["parent_fit"] != partition.parent_identity
            or report["implementation_identity"] != implementation_identity()
        ):
            raise ValueError("S4 incompatible class/fold/configuration artifacts")
    tables = [load_scores(directory / "scores.csv") for directory in directories]
    for table, report in zip(tables, reports, strict=True):
        if (
            set(table.image) != set(report["membership"])
            or not table["class"].eq(report["class_name"]).all()
            or not table.outer_fold.eq(partition.outer_fold).all()
            or not table.fit_partition_identity.eq(report["fit_identity"]).all()
        ):
            raise ValueError("S4 score/artifact keyed membership mismatch")
    combined = pd.concat(tables, ignore_index=True)
    expected = partition.select(combined.image.tolist())[["image", "class"]]
    dependencies = {
        "stage": "S4",
        "config": cfg.record(),
        "budget": asdict(budget),
        "parent": partition.parent_identity,
        "NV": sorted(nv_ids),
        "scores": [file_digest(directory / ".complete.json") for directory in directories],
        "implementation": implementation_identity(),
    }

    def build() -> None:
        start = time.perf_counter()
        weights, statistics = aid_table(combined, expected)
        sampled = sample_epoch(weights, nv_ids, partition, cfg.seed)
        np.savez(
            out / "raw_weights.npz",
            image=weights.image.to_numpy(dtype=str),
            raw_AID_weight=weights.raw_AID_weight.to_numpy(dtype=np.float64),
            sampling_probability=weights.sampling_probability.to_numpy(dtype=np.float64),
        )
        weights.to_csv(out / "weights.csv", index=False, float_format="%.17g")
        sampled.to_csv(out / "sampled_ids.csv", index=False)
        write_json(out / "class_statistics.json", statistics)
        write_json(out / "NV_membership.json", {"ids": nv_ids, "parent": partition.parent_identity})
        resource_check(start, budget, torch.device("cpu"))
        write_json(
            out / "report.json",
            _report(
                "S4",
                cfg,
                start,
                torch.device("cpu"),
                score_records=len(combined),
                sample_positions=len(sampled),
                head_count=len(nv_ids),
                optimizer_updates=0,
                decoded_images=0,
            ),
        )

    outputs = [
        out / name
        for name in (
            "raw_weights.npz",
            "weights.csv",
            "sampled_ids.csv",
            "class_statistics.json",
            "NV_membership.json",
            "report.json",
        )
    ]
    return cached_artifact(out / ".complete.json", dependencies, outputs, build)
