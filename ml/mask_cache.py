"""Production mask-stage dependencies, checkpoint resolution, and cache orchestration."""
from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

from ml.background import extract_background, save_grid
from ml.cache import array_digest, cached_stage, chunked, file_identities, identity
from ml.config import Config
from ml.data import _image_path, cache_images, load_cache
from ml.masks import mask_statistics
from ml.segmentation import load_medsam, segment


@dataclass(frozen=True)
class Checkpoint:
    path: Path | None
    fingerprint: dict


def resolve_checkpoint(cfg: Config) -> Checkpoint:
    """Resolve a single immutable Hub revision or local directory; hash exact load files once.

    The returned fingerprint is reused for this request, never memoized from file timestamps.
    Separate requests rehash, detecting same-size edits even if modification time is restored.
    """
    if cfg.tiny:
        return Checkpoint(None, {"tiny_seed": cfg.seed})
    local = Path(cfg.medsam_checkpoint)
    if local.is_dir():
        directory = local.resolve()
    else:
        config = Path(hf_hub_download(cfg.medsam_checkpoint, "config.json", revision=cfg.medsam_revision))
        directory = config.parent
        try:
            hf_hub_download(cfg.medsam_checkpoint, "model.safetensors", revision=directory.name)
        except (EntryNotFoundError, LocalEntryNotFoundError):
            hf_hub_download(cfg.medsam_checkpoint, "pytorch_model.bin", revision=directory.name)
    weights = directory / "model.safetensors"
    if not weights.is_file():
        weights = directory / "pytorch_model.bin"
    files = [directory / "config.json", weights]
    # Identity uses logical filenames, not machine-specific cache paths.
    fingerprints = file_identities(files)
    return Checkpoint(directory, {path.name: fingerprints[str(path)] for path in files})


def runtime_identity(device: str) -> dict:
    return {"libraries": {name: version(name) for name in ("torch", "transformers", "numpy", "pillow")},
            "device": device, "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "matmul_precision": torch.get_float32_matmul_precision(),
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32}


def mask_dependencies(cfg: Config, images: np.ndarray, device: str, checkpoint: Checkpoint) -> dict:
    source = Path(__file__).parent
    implementation = file_identities([source / name for name in (
        "segmentation.py", "masks.py", "background.py", "anomaly.py", "config.py", "mask_cache.py", "cache.py")])
    return {"input_pixels": array_digest(images), "checkpoint": checkpoint.fingerprint,
            "configuration": {"resolution": cfg.gen_res, "margin": cfg.sam_box_margin,
                              "batch_size": cfg.sam_batch_size, "tiny": cfg.tiny},
            "implementation": {Path(path).name: digest for path, digest in implementation.items()},
            "runtime": runtime_identity(device)}


def prepare_images(cfg: Config, image_ids: list[str], directory: Path) -> str:
    """Verify source image bytes/order before accepting the resized image cache."""
    paths = [_image_path(cfg.data_root, name) for name in image_ids]
    hashes = file_identities(paths)
    dependencies = {"images": [[name, hashes[str(path)]] for name, path in zip(image_ids, paths, strict=True)],
                    "resolution": cfg.gen_res, "pillow": version("pillow"),
                    "implementation": file_identities([Path(__file__).with_name("data.py")])}
    cached_stage(directory / ".images", dependencies, [directory / "images.npy"],
                 lambda: cache_images(cfg.data_root, image_ids, cfg.gen_res, directory / "images.npy"))
    return identity(dependencies)


def prepare_masks(cfg: Config, images: np.ndarray, directory: Path, device: str,
                  checkpoint: Checkpoint | None = None) -> str:
    """Reuse verified masks or infer once; keep diagnostics and cache provenance together."""
    checkpoint = resolve_checkpoint(cfg) if checkpoint is None else checkpoint
    dependencies = mask_dependencies(cfg, images, device, checkpoint)
    key = identity(dependencies)
    outputs = [directory / name for name in ("masks.npy", "mask_validation.json", "masks_grid.png")]

    def build() -> None:
        model = load_medsam(cfg, device, checkpoint.path)
        chunked(outputs[0], len(images), images.shape[1:3], np.uint8,
                lambda start, end: segment(model, images[start:end], cfg, device))
        masks = load_cache(outputs[0])
        report = {"shape": list(masks.shape), "dtype": str(masks.dtype), **mask_statistics(masks),
                  "cache_identity": key, "dependencies": dependencies}
        outputs[1].write_text(json.dumps(report, indent=2))
        count = min(8, len(images))
        save_grid([images[:count], np.repeat(masks[:count, ..., None] * 255, 3, -1),
                   extract_background(images[:count], masks[:count])], outputs[2])

    cached_stage(directory / ".masks", dependencies, outputs, build)
    return key
