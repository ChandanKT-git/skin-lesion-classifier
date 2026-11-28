import io
import math
from typing import Any, List, Optional, Tuple

try:
    import cv2
except ImportError:  # pragma: no cover - fallback when opencv is not installed
    cv2 = None  # type: ignore[assignment]
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class QualityGateResult(tuple):
    """Result tuple supporting both 4-tuple unpacking and named attributes."""

    def __new__(
        cls,
        passed: bool,
        failure_reason: Optional[str] = None,
        sanitized_image: Optional[Image.Image] = None,
        blur_score: float = 0.0,
        detected_format: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ):
        return super().__new__(cls, (passed, failure_reason, sanitized_image, blur_score))

    def __init__(
        self,
        passed: bool,
        failure_reason: Optional[str] = None,
        sanitized_image: Optional[Image.Image] = None,
        blur_score: float = 0.0,
        detected_format: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ):
        self.passed = passed
        self.failure_reason = failure_reason
        self.reason = failure_reason
        self.sanitized_image = sanitized_image
        self.blur_score = blur_score
        self.detected_format = detected_format
        self.width = width
        self.height = height


class QualityGate:
    """Pre-inference validation gate enforcing format, dimensions, sharpness, and EXIF sanitization."""

    MAGIC_SIGNATURES = {
        "JPEG": (b"\xff\xd8",),
        "PNG": (b"\x89PNG\r\n\x1a\n", b"\x89PNG"),
    }

    def __init__(
        self,
        blur_threshold: float = 20.0,
        blur_warning_threshold: Optional[float] = None,
        min_width: int = 224,
        min_height: int = 224,
        max_width: int = 8192,
        max_height: int = 8192,
        max_pixels: int = 12_000_000,
        max_upload_bytes: int = 20_000_000,
        supported_formats: Optional[List[str]] = None,
    ):
        if isinstance(blur_threshold, bool) or not isinstance(blur_threshold, (int, float)):
            raise ValueError("blur_threshold must be a numeric value")
        self.blur_threshold = float(blur_threshold)
        if not math.isfinite(self.blur_threshold) or self.blur_threshold < 0:
            raise ValueError("blur_threshold must be finite and non-negative")
        if blur_warning_threshold is None:
            blur_warning_threshold = max(35.0, self.blur_threshold)
        if isinstance(blur_warning_threshold, bool) or not isinstance(blur_warning_threshold, (int, float)):
            raise ValueError("blur_warning_threshold must be a numeric value")
        self.blur_warning_threshold = float(blur_warning_threshold)
        if (not math.isfinite(self.blur_warning_threshold)
                or self.blur_warning_threshold < self.blur_threshold):
            raise ValueError("blur_warning_threshold must be finite and at least blur_threshold")

        self.min_width = self._validate_pos_int(min_width, "min_width")
        self.min_height = self._validate_pos_int(min_height, "min_height")
        self.max_width = self._validate_pos_int(max_width, "max_width")
        self.max_height = self._validate_pos_int(max_height, "max_height")
        self.max_pixels = self._validate_pos_int(max_pixels, "max_pixels")
        self.max_upload_bytes = self._validate_pos_int(max_upload_bytes, "max_upload_bytes")

        self.supported_formats = [
            fmt.upper() for fmt in (supported_formats or ["JPEG", "PNG"])
        ]

    @staticmethod
    def _validate_pos_int(val: Any, name: str) -> int:
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ValueError(f"{name} must be a positive integer, got {val!r}")
        return val

    @classmethod
    def from_config(cls, cfg: dict) -> "QualityGate":
        min_res = cfg.get("min_resolution", [224, 224])
        return cls(
            blur_threshold=cfg.get("blur_threshold", 20.0),
            blur_warning_threshold=cfg.get("blur_warning_threshold"),
            min_width=min_res[0] if isinstance(min_res, (list, tuple)) else cfg.get("min_width", 224),
            min_height=min_res[1] if isinstance(min_res, (list, tuple)) else cfg.get("min_height", 224),
            max_width=cfg.get("max_width", 8192),
            max_height=cfg.get("max_height", 8192),
            max_pixels=cfg.get("max_pixels", 12_000_000),
            max_upload_bytes=cfg.get("max_upload_bytes", 20_000_000),
            supported_formats=cfg.get("supported_formats", ["JPEG", "PNG"]),
        )

    def _matches_magic_bytes(self, image_bytes: bytes) -> bool:
        """Checks if the byte stream matches any supported format magic signatures."""
        for fmt in self.supported_formats:
            signatures = self.MAGIC_SIGNATURES.get(fmt, ())
            if any(image_bytes.startswith(sig) for sig in signatures):
                return True
        return False

    def strip_exif(self, pil_image: Image.Image) -> Image.Image:
        """Creates a new in-memory RGB Image with all EXIF tags and metadata stripped."""
        oriented = ImageOps.exif_transpose(pil_image)
        rgb_image = oriented.convert("RGB")
        # Rebuilding from pure pixel data guarantees no metadata or EXIF tags persist
        return Image.fromarray(np.array(rgb_image, copy=True))

    def compute_blur_score(self, image_array: np.ndarray) -> float:
        """Calculates image sharpness score via the variance of the Laplacian.

        Higher score = sharper image. This is computed on the decoded, EXIF-stripped
        upload at its original dimensions, before any model resize or normalization.
        Scores below blur_threshold are rejected; scores below
        blur_warning_threshold pass with a focus advisory in the UI.
        """
        if cv2 is not None:
            if len(image_array.shape) == 3:
                gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = image_array
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            return float(laplacian.var())

        # Pure numpy 3x3 Laplacian fallback when OpenCV is unavailable
        arr = image_array.astype(np.float64)
        if arr.ndim == 3:
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        else:
            gray = arr
        padded = np.pad(gray, 1, mode="edge")
        lap = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4.0 * gray
        )
        return float(lap.var())

    def validate(
        self, image_bytes: bytes
    ) -> QualityGateResult:
        """Runs magic byte check, decodability, dimension, format, blur checks, and strips EXIF."""
        if not image_bytes or len(image_bytes) < 8:
            return QualityGateResult(
                False,
                "Image payload is empty or too small to be a valid image file.",
                None,
                0.0,
            )

        if len(image_bytes) > self.max_upload_bytes:
            return QualityGateResult(
                False,
                f"Upload size {len(image_bytes)} bytes exceeds maximum {self.max_upload_bytes} bytes.",
                None,
                0.0,
            )

        # 1. Format check via magic bytes
        if not self._matches_magic_bytes(image_bytes):
            supported_str = ", ".join(self.supported_formats)
            return QualityGateResult(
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
                    return QualityGateResult(
                        False,
                        f"Decoded format '{detected_format}' is not among supported formats: {', '.join(self.supported_formats)}.",
                        None,
                        0.0,
                    )

                # Apply EXIF orientation before dimensions and sharpness are assessed.
                sanitized_image = self.strip_exif(img)

                # 3. Minimum / maximum dimension check uses the displayed orientation.
                width, height = sanitized_image.size
                if width < self.min_width or height < self.min_height:
                    return QualityGateResult(
                        False,
                        f"Image resolution ({width}x{height}) is below minimum requirement ({self.min_width}x{self.min_height}).",
                        None,
                        0.0,
                        detected_format=detected_format,
                        width=width,
                        height=height,
                    )
                if width > self.max_width or height > self.max_height or (width * height) > self.max_pixels:
                    return QualityGateResult(
                        False,
                        f"Image dimensions ({width}x{height}, {width * height} pixels) exceed limits ({self.max_width}x{self.max_height}, {self.max_pixels} pixels).",
                        None,
                        0.0,
                        detected_format=detected_format,
                        width=width,
                        height=height,
                    )

        except Image.DecompressionBombError as exc:
            return QualityGateResult(
                False,
                f"Decompression bomb error: {exc}",
                None,
                0.0,
            )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            return QualityGateResult(
                False,
                f"Corrupt or unreadable image bytes: {exc}",
                None,
                0.0,
            )

        # 5. Blur detection via Laplacian variance
        img_array = np.array(sanitized_image)
        blur_score = self.compute_blur_score(img_array)
        if blur_score < self.blur_threshold:
            return QualityGateResult(
                False,
                f"Image is excessively blurry (severe-blur rejection; sharpness score {blur_score:.1f} < minimum {self.blur_threshold:.1f}).",
                sanitized_image,
                blur_score,
                detected_format=detected_format,
                width=width,
                height=height,
            )

        return QualityGateResult(
            True,
            None,
            sanitized_image,
            blur_score,
            detected_format=detected_format,
            width=width,
            height=height,
        )
