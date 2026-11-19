"""Mask diagnostics and labelled visual sheets; no segmentation implementation here."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.ndimage import label

from ml.background import extract_background, save_grid
from ml.masks import validate_masks


def topology(mask: np.ndarray) -> dict[str, float | int]:
    validate_masks(mask)
    components, count = label(mask, structure=np.ones((3, 3)))
    areas = np.bincount(components.ravel())[1:]
    foreground = int(mask.sum())
    return {"foreground_fraction": float(mask.mean()), "component_count": count,
            "components_at_least_16px": int(np.count_nonzero(areas >= 16)),
            "largest_component_fraction": float(areas.max() / foreground) if foreground else 0.0,
            "empty": int(foreground == 0), "full": int(foreground == mask.size)}


def save_sheets(selected: pd.DataFrame, images: np.ndarray, masks: np.ndarray, directory: Path) -> list[str]:
    """One sheet per class, seven labelled rows of original / mask / white-filled background."""
    validate_masks(masks, images.shape[:-1])
    files = []
    for class_name, rows in selected.groupby("class", sort=False):
        indices = rows.index.to_numpy()
        originals, batch_masks = images[indices], masks[indices]
        backgrounds = extract_background(originals, batch_masks)
        grid_rows = [np.stack([image, np.repeat(mask[..., None] * 255, 3, axis=-1), background])
                     for image, mask, background in zip(originals, batch_masks, backgrounds, strict=True)]
        path = directory / f"{class_name}.png"
        save_grid(grid_rows, path)
        # Labels are a presentation layer over the shared pixel-grid implementation.
        with Image.open(path) as grid:
            height, width = originals.shape[1:3]
            labelled = Image.new("RGB", (3 * width, len(indices) * (height + 32)), "white")
            draw = ImageDraw.Draw(labelled)
            for offset, (_, row) in enumerate(rows.iterrows()):
                y = offset * (height + 32)
                draw.text((4, y + 3), f"{row.image} {class_name} {row.selection_reason}", fill="black")
                draw.text((4, y + 17),
                          "original                      mask (white=lesion)             background", fill="black")
                labelled.paste(grid.crop((0, offset * height, 3 * width, (offset + 1) * height)), (0, y + 32))
            labelled.save(path)
        files.append(str(path))
    return files
