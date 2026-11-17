"""Private EXIF-sanitized PNG store for opt-in case history images."""

import os
import re
import tempfile
import uuid
from pathlib import Path
from typing import Set, Union

import numpy as np
from PIL import Image

from skin_lesion.exceptions import PersistenceError

_KEY_PATTERN = re.compile(r"^[0-9a-f]{32}\.png$")


class ImageStore:
    """Private EXIF-sanitized PNG store outside the public web root.

    Keys are random ``uuid4().hex + ".png"`` names; only keys of that exact form
    are accepted, so callers can never address files outside ``storage_dir``.
    """

    def __init__(self, storage_dir: Union[str, Path]):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def sanitize(image: Image.Image) -> Image.Image:
        """Rebuilds the image from raw RGB pixels, dropping EXIF and all other metadata."""
        rgb = image.convert("RGB")
        return Image.fromarray(np.array(rgb, dtype=np.uint8, copy=True), mode="RGB")

    def _path_for(self, storage_key: str) -> Path:
        if not isinstance(storage_key, str) or not _KEY_PATTERN.match(storage_key):
            raise PersistenceError(f"Invalid image storage key: {storage_key!r}")
        return self.storage_dir / storage_key

    def save(self, image: Image.Image) -> str:
        """Writes a sanitized PNG atomically and returns its storage key."""
        if not isinstance(image, Image.Image):
            raise PersistenceError(f"Expected a PIL image, got {type(image)}")
        clean = self.sanitize(image)
        storage_key = f"{uuid.uuid4().hex}.png"
        target = self._path_for(storage_key)
        fd, tmp_name = tempfile.mkstemp(dir=self.storage_dir, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                clean.save(handle, format="PNG")
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(tmp_name, 0o600)
            os.replace(tmp_name, target)
        except Exception as exc:
            try:
                os.unlink(tmp_name)
            except FileNotFoundError:
                pass
            raise PersistenceError(f"Failed to store image: {exc}") from exc
        return storage_key

    def load(self, storage_key: str) -> Image.Image:
        path = self._path_for(storage_key)
        if not path.is_file():
            raise PersistenceError(f"Stored image not found: {storage_key}")
        with Image.open(path) as img:
            return img.convert("RGB")

    def exists(self, storage_key: str) -> bool:
        return self._path_for(storage_key).is_file()

    def delete(self, storage_key: str) -> bool:
        """Deletes a stored image. Returns False if it was already gone."""
        path = self._path_for(storage_key)
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise PersistenceError(f"Failed to delete image {storage_key}: {exc}") from exc

    def list_keys(self) -> Set[str]:
        """All stored image keys (used for orphan reconciliation)."""
        return {p.name for p in self.storage_dir.iterdir() if _KEY_PATTERN.match(p.name)}
