"""Canonical content identities and verified, non-destructive stage caching."""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

CACHE_SCHEMA = 1


def identity(dependencies: Mapping[str, Any]) -> str:
    blob = json.dumps({"schema": CACHE_SCHEMA, "dependencies": dependencies},
                      sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode()).hexdigest()


def file_digest(path: Path) -> str:
    """Hash bytes, never infer content from timestamps. Detect ordinary concurrent writes."""
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_size, after.st_mtime_ns, after.st_ctime_ns):
        raise RuntimeError(f"file changed while hashing: {path}")
    return digest.hexdigest()


def array_digest(array: np.ndarray) -> str:
    """Bounded-memory digest includes dtype, shape, row order, and all pixel bytes."""
    digest = hashlib.sha256(identity({"shape": list(array.shape), "dtype": str(array.dtype)}).encode())
    for start in range(0, len(array), 32):
        digest.update(np.ascontiguousarray(array[start:start + 32]).tobytes())
    return digest.hexdigest()


def file_identities(paths: Sequence[Path]) -> dict[str, str]:
    return {str(path): file_digest(path) for path in paths}


def chunked(path: Path, n: int, shape: tuple[int, ...], dtype: type,
            fn: Callable[[int, int], np.ndarray], chunk: int = 512) -> None:
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(n, *shape))
    for start in range(0, n, chunk):
        arr[start:start + chunk] = fn(start, min(n, start + chunk))
    arr.flush()
    del arr


def cached_stage(marker: Path, dependencies: Mapping[str, Any], outputs: Sequence[Path],
                 build: Callable[[], None]) -> bool:
    """Return True on a verified hit. Preserve legacy/stale outputs before rebuilding.

    Single-writer stage, like the original pipeline. Publish a marker only after all outputs exist.
    Output content hashes detect deletion/corruption as well as invalid dependency identities.
    """
    key = identity(dependencies)
    record: Any = None
    if marker.is_file():
        try:
            record = json.loads(marker.read_text())
        except (ValueError, UnicodeError):
            pass  # Legacy text/malformed manifests are explicitly unverified misses.
    if (isinstance(record, dict) and record.get("schema") == CACHE_SCHEMA and record.get("identity") == key
            and record.get("outputs") == [path.name for path in outputs]
            and all(path.is_file() for path in outputs)
            and record.get("sha256") == file_identities(outputs)):
        return True
    old = [path for path in [marker, *outputs] if path.exists()]
    if old:
        history = marker.parent / "cache_history" / f"{marker.name.lstrip('.')}-{uuid.uuid4().hex}"
        history.mkdir(parents=True)
        for path in old:
            shutil.move(str(path), str(history / path.name))
    marker.parent.mkdir(parents=True, exist_ok=True)
    build()
    record = {"schema": CACHE_SCHEMA, "identity": key, "dependencies": dependencies,
              "outputs": [path.name for path in outputs], "sha256": file_identities(outputs)}
    temporary = marker.with_name(f"{marker.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True))
    temporary.replace(marker)
    return False
