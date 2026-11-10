from pathlib import Path

from PIL import Image


class ImageStore:
    """Private EXIF-sanitized PNG store outside the public web root."""

    def __init__(self, storage_dir: Path):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def save(self, image: Image.Image) -> str:
        raise NotImplementedError

    def delete(self, storage_key: str) -> bool:
        raise NotImplementedError
