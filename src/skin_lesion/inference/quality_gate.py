from typing import List, Optional, Tuple

import numpy as np
from PIL import Image


class QualityGate:
    def __init__(
        self,
        blur_threshold: float = 100.0,
        min_width: int = 224,
        min_height: int = 224,
        supported_formats: Optional[List[str]] = None,
    ):
        self.blur_threshold = blur_threshold
        self.min_width = min_width
        self.min_height = min_height
        self.supported_formats = supported_formats or ["JPEG", "PNG"]

    def validate(
        self, image_bytes: bytes
    ) -> Tuple[bool, Optional[str], Optional[Image.Image], float]:
        """Runs decodability, dimension, format, blur checks, and strips EXIF."""
        raise NotImplementedError

    def compute_blur_score(self, image_array: np.ndarray) -> float:
        """Calculates the Laplacian variance of the grayscale image."""
        raise NotImplementedError

    def strip_exif(self, pil_image: Image.Image) -> Image.Image:
        raise NotImplementedError
