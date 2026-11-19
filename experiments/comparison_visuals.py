"""Presentation of paired masks, backgrounds and agreement overlays."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ml.background import extract_background, save_grid


def comparison_panel(image: np.ndarray, a: np.ndarray, b: np.ndarray, path: Path) -> None:
    """Presentation tiles are 256px; native masks are saved separately without resizing."""
    backgrounds = [extract_background(image, mask) for mask in (a, b)]
    for mask, background in zip((a, b), backgrounds, strict=True):
        foreground = mask.astype(bool)
        if not np.all(background[foreground] == 255) or not np.array_equal(background[~foreground], image[~foreground]):
            raise RuntimeError("background preservation failed")
    overlay = image.copy().astype(np.float32)
    colors = np.zeros_like(image)
    colors[(a == 1) & (b == 0)] = (255, 0, 0)
    colors[(a == 0) & (b == 1)] = (0, 255, 0)
    colors[(a == 1) & (b == 1)] = (255, 255, 0)
    covered = (a == 1) | (b == 1)
    overlay[covered] = 0.5 * overlay[covered] + 0.5 * colors[covered]
    mask_rgb = [np.repeat(mask[..., None] * 255, 3, -1) for mask in (a, b)]
    tiles = [image, *mask_rgb, *backgrounds, overlay.astype(np.uint8)]
    previews = [np.asarray(Image.fromarray(tile).resize((256, 256),
                Image.Resampling.NEAREST if i in (1, 2) else Image.Resampling.BILINEAR))
                for i, tile in enumerate(tiles)]
    save_grid([np.stack(previews[:3]), np.stack(previews[3:])], path)
    with Image.open(path) as grid:
        labelled = Image.new("RGB", (768, 552), "white")
        draw = ImageDraw.Draw(labelled)
        for row, labels in enumerate((("Original", "A current mask", "B official-input mask"),
                                      ("A background", "B background", "A-only red; B-only green; both yellow"))):
            y = row * 276
            for column, text in enumerate(labels):
                draw.text((column * 256 + 3, y + 3), text, fill="black")
            labelled.paste(grid.crop((0, row * 256, 768, (row + 1) * 256)), (0, y + 20))
        labelled.save(path)
