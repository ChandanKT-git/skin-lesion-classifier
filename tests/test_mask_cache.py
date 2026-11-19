from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from ml import mask_cache
from ml.cache import identity
from ml.config import Config
from ml.data import load_cache
from ml.mask_cache import Checkpoint, mask_dependencies, prepare_images, prepare_masks, resolve_checkpoint


@pytest.mark.parametrize("change", ["pixels", "order", "checkpoint", "margin", "batch", "implementation"])
def test_production_mask_hit_and_dependency_invalidation(tmp_path: Path, monkeypatch, change: str) -> None:
    cfg = Config(tiny=True, gen_res=8)
    images = np.full((2, 8, 8, 3), 200, dtype=np.uint8)
    images[0, 2:6, 2:6] = 30
    calls = []
    checkpoint = Checkpoint(None, {"weights": "a"})
    monkeypatch.setattr(mask_cache, "load_medsam", lambda *args: calls.append("loaded"))
    monkeypatch.setattr(mask_cache, "segment", lambda model, batch, *args: (batch[..., 0] < 128).astype(np.uint8))
    first = prepare_masks(cfg, images, tmp_path, "cpu", checkpoint)
    assert prepare_masks(cfg, images, tmp_path, "cpu", checkpoint) == first
    assert len(calls) == 1
    if change == "pixels":
        images[0, 0, 0] = 0
    elif change == "order":
        images = images[::-1]
    elif change == "checkpoint":
        checkpoint = Checkpoint(None, {"weights": "b"})
    elif change == "margin":
        cfg = replace(cfg, sam_box_margin=0.2)
    elif change == "batch":
        cfg = replace(cfg, sam_batch_size=1)
    else:
        original = mask_cache.file_identities
        monkeypatch.setattr(mask_cache, "file_identities", lambda paths: original(paths) | {"segmentation.py": "new"})
    assert prepare_masks(cfg, images, tmp_path, "cpu", checkpoint) != first
    assert len(calls) == 2
    assert (load_cache(tmp_path / "masks.npy") == (images[..., 0] < 128)).all()


def test_mask_identity_determinism_and_resolution_dependency() -> None:
    images = np.zeros((1, 8, 8, 3), np.uint8)
    checkpoint = Checkpoint(None, {"config": "a", "weights": "b"})
    first = mask_dependencies(Config(tiny=True), images, "cpu", checkpoint)
    assert identity(first) == identity(mask_dependencies(Config(tiny=True), images.copy(), "cpu", checkpoint))
    assert identity(first) != identity(mask_dependencies(Config(tiny=True, gen_res=128), images, "cpu", checkpoint))


def test_checkpoint_exact_content_fingerprint_not_mtime(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text("{}")
    weights = tmp_path / "pytorch_model.bin"
    weights.write_bytes(b"old weights")
    cfg = Config(medsam_checkpoint=str(tmp_path))
    first = resolve_checkpoint(cfg)
    assert first == resolve_checkpoint(cfg)
    stat = weights.stat()
    weights.write_bytes(b"new weights")
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert first.fingerprint != resolve_checkpoint(cfg).fingerprint
    (tmp_path / "config.json").write_text('{"changed":true}')
    assert first.fingerprint["config.json"] != resolve_checkpoint(cfg).fingerprint["config.json"]


def test_image_cache_detects_source_edits_and_input_order(fake_isic: Path, tmp_path: Path) -> None:
    from PIL import Image

    from ml.data import _image_path, load_isic

    cfg = Config(data_root=fake_isic, gen_res=8)
    ids = load_isic(fake_isic, check_counts=False).image[:2].tolist()
    first = prepare_images(cfg, ids, tmp_path)
    assert first == prepare_images(cfg, ids, tmp_path)
    Image.new("RGB", (48, 48), "red").save(_image_path(fake_isic, ids[0]))
    second = prepare_images(cfg, ids, tmp_path)
    assert second != first
    assert prepare_images(cfg, ids[::-1], tmp_path) != second
