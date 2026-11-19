from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from ml.cache import array_digest, cached_stage, file_digest, identity


def test_identity_is_canonical_and_array_identity_covers_order_shape_dtype_and_pixels() -> None:
    assert identity({"b": [2, 3], "a": 1}) == identity({"a": 1, "b": [2, 3]})
    images = np.arange(24, dtype=np.uint8).reshape(2, 2, 2, 3)
    first = array_digest(images)
    assert first == array_digest(images.copy())
    for changed in (images[::-1], images.reshape(4, 2, 3), images.astype(np.int16), images + 1):
        assert first != array_digest(changed)


def test_file_content_change_with_same_size_and_restored_mtime_invalidates(tmp_path: Path) -> None:
    path = tmp_path / "weights"
    path.write_bytes(b"aaaa")
    before = path.stat()
    first = file_digest(path)
    path.write_bytes(b"bbbb")
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert path.stat().st_size == before.st_size and path.stat().st_mtime_ns == before.st_mtime_ns
    assert first != file_digest(path)


def test_verified_hit_and_legacy_archive_and_changed_dependency(tmp_path: Path) -> None:
    marker, payload = tmp_path / ".masks", tmp_path / "masks.npy"
    marker.write_text("unverified legacy configuration key")
    payload.write_bytes(b"legacy masks")
    calls = []

    def build() -> None:
        calls.append(1)
        payload.write_bytes(b"new masks")

    assert not cached_stage(marker, {"input": "a"}, [payload], build)
    history = list((tmp_path / "cache_history").iterdir())
    assert len(history) == 1
    assert (history[0] / payload.name).read_bytes() == b"legacy masks"
    before = (file_digest(payload), payload.stat().st_mtime_ns)
    assert cached_stage(marker, {"input": "a"}, [payload], build)
    assert len(calls) == 1 and before == (file_digest(payload), payload.stat().st_mtime_ns)
    assert not cached_stage(marker, {"input": "b"}, [payload], build)
    assert len(calls) == 2 and len(list((tmp_path / "cache_history").iterdir())) == 2


@pytest.mark.parametrize("damage", ["missing", "corrupt", "malformed_marker"])
def test_missing_or_corrupt_outputs_and_malformed_markers_rebuild(tmp_path: Path, damage: str) -> None:
    marker, payload = tmp_path / ".stage", tmp_path / "data"

    def build() -> None:
        payload.write_bytes(b"valid")

    cached_stage(marker, {}, [payload], build)
    if damage == "missing":
        payload.unlink()
    elif damage == "corrupt":
        payload.write_bytes(b"wrong")
    else:
        marker.write_text("{broken")
    assert not cached_stage(marker, {}, [payload], build)
    assert payload.read_bytes() == b"valid"


def test_failed_rebuild_has_no_valid_marker_and_preserves_previous_output(tmp_path: Path) -> None:
    marker, payload = tmp_path / ".stage", tmp_path / "data"
    cached_stage(marker, {"version": 1}, [payload], lambda: payload.write_bytes(b"old"))

    def failed() -> None:
        payload.write_bytes(b"partial")
        raise RuntimeError("inference failed")

    with pytest.raises(RuntimeError, match="inference failed"):
        cached_stage(marker, {"version": 2}, [payload], failed)
    assert not marker.exists()
    assert next((tmp_path / "cache_history").glob("*/data")).read_bytes() == b"old"


def test_failed_build_never_leaves_a_valid_marker(tmp_path: Path) -> None:
    marker, payload = tmp_path / ".stage", tmp_path / "data"

    def fail() -> None:
        payload.write_bytes(b"partial")
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        cached_stage(marker, {}, [payload], fail)
    assert not marker.exists()
