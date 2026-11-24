"""Shared EXIF-aware sanitation for decoded images."""

from PIL import Image, ImageOps


def sanitize_pil_image(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation, convert to detached RGB pixels, and discard metadata."""
    if image.mode == "RGB" and image.format is None and not image.info and not image.getexif():
        # This is already a metadata-free in-memory RGB image (for example, the
        # QualityGate handoff). Returning it avoids a second full-resolution copy.
        return image
    oriented = ImageOps.exif_transpose(image)
    sanitized = oriented.convert("RGB")
    # PIL copies pixel data during conversion; clearing this detached object's
    # info removes EXIF, ICC, comments, and other ancillary metadata.
    sanitized.info.clear()
    return sanitized
