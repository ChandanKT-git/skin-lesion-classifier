import io
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


class QualityGate:
    """Pre-inference validation gate enforcing format, dimensions, sharpness, and EXIF sanitization."""

    MAGIC_SIGNATURES = {
        "JPEG": (b"\xff\xd8",),
        "PNG": (b"\x89PNG\r\n\x1a\n", b"\x89PNG"),
    }

    def __init__(
        self,
        blur_threshold: float = 100.0,
        min_width: int = 224,
        min_height: int = 224,
        supported_formats: Optional[List[str]] = None,
    ):
        self.blur_threshold = float(blur_threshold)
        self.min_width = int(min_width)
        self.min_height = int(min_height)
        self.supported_formats = [
            fmt.upper() for fmt in (supported_formats or ["JPEG", "PNG"])
        ]

    def _matches_magic_bytes(self, image_bytes: bytes) -> bool:
        """Checks if the byte stream matches any supported format magic signatures."""
        for fmt in self.supported_formats:
            signatures = self.MAGIC_SIGNATURES.get(fmt, ())
            if any(image_bytes.startswith(sig) for sig in signatures):
                return True
        return False

    def strip_exif(self, pil_image: Image.Image) -> Image.Image:
        """Creates a new in-memory RGB Image with all EXIF tags and metadata stripped."""
        rgb_image = pil_image.convert("RGB")
        # Rebuilding from pure pixel data guarantees no metadata or EXIF tags persist
        return Image.fromarray(np.array(rgb_image, copy=True))

    def compute_blur_score(self, image_array: np.ndarray) -> float:
        """Calculates image sharpness score via the variance of the Laplacian.

        Higher score = sharper image; scores below blur_threshold are considered blurry.
        """
        if len(image_array.shape) == 3:
            gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = image_array
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())

    def validate(
        self, image_bytes: bytes
    ) -> Tuple[bool, Optional[str], Optional[Image.Image], float]:
        """Runs magic byte check, decodability, dimension, format, blur checks, and strips EXIF.

        Returns:
            Tuple of:
              - passed: bool
              - failure_reason: Optional[str] (None if passed)
              - sanitized_image: Optional[Image.Image] (None if unreadable/corrupt)
              - blur_score: float (0.0 if not computed)
        """
        if not image_bytes or len(image_bytes) < 8:
            return (
                False,
                "Image payload is empty or too small to be a valid image file.",
                None,
                0.0,
            )

        # 1. Format check via magic bytes
        if not self._matches_magic_bytes(image_bytes):
            supported_str = ", ".join(self.supported_formats)
            return (
                False,
                f"Unsupported file signature. Uploaded file does not match supported formats: {supported_str}.",
                None,
                0.0,
            )

        # 2. Image decodability
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.load()
                detected_format = img.format.upper() if img.format else "UNKNOWN"
                if detected_format not in self.supported_formats:
                    return (
                        False,
                        f"Decoded format '{detected_format}' is not among supported formats: {', '.join(self.supported_formats)}.",
                        None,
                        0.0,
                    )

                # 3. Minimum dimension check
                if img.width < self.min_width or img.height < self.min_height:
                    return (
                        False,
                        f"Image resolution ({img.width}x{img.height}) is below minimum requirement ({self.min_width}x{self.min_height}).",
                        None,
                        0.0,
                    )

                # 4. EXIF stripping & sanitization
                sanitized_image = self.strip_exif(img)

        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return (
                False,
                f"Corrupt or unreadable image bytes: {exc}",
                None,
                0.0,
            )

        # 5. Blur detection via Laplacian variance
        img_array = np.array(sanitized_image)
        blur_score = self.compute_blur_score(img_array)
        if blur_score < self.blur_threshold:
            return (
                False,
                f"Image is excessively blurry (sharpness score {blur_score:.1f} < threshold {self.blur_threshold:.1f}).",
                sanitized_image,
                blur_score,
            )

        return True, None, sanitized_image, blur_score
