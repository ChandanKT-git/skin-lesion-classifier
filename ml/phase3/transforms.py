"""Presentation-keyed CutPaste-3Way; PIL coordinates and resampling are explicit.

Normal/scar algorithm adapted from MedIAnomaly ssl/two_stage/anatpaste.py (MIT).
Only the approved subset is implemented; no anatomical/lung prompting routines.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter
from torchvision.transforms import functional as TF

from ml.phase3.config import Config, detector_seed, seed_for


def resized(image: Image.Image, cfg: Config) -> Image.Image:
    if image.width < 1 or image.height < 1:
        raise ValueError("Empty image")
    return image.convert("RGB").resize((cfg.resolution, cfg.resolution), Image.Resampling.BICUBIC)


def tensor(image: Image.Image, cfg: Config) -> torch.Tensor:
    result = TF.normalize(TF.to_tensor(image), cfg.mean, cfg.std)
    if result.shape != (3, 380, 380) or not torch.isfinite(result).all():
        raise ValueError("Invalid 380px RGB tensor")
    return result


def scoring_tensor(image: Image.Image, cfg: Config) -> torch.Tensor:
    return tensor(resized(image, cfg), cfg)


def three_views(image: Image.Image, cfg: Config, presentation_seed: int) -> torch.Tensor:
    """Return base/normal/scar in that order; local randomness independent of worker scheduling."""
    rng = random.Random(presentation_seed)
    # ColorJitter uses torch RNG: isolate and restore it without touching CUDA RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(presentation_seed)
        jitter = ColorJitter(cfg.jitter, cfg.jitter, cfg.jitter, cfg.jitter)
        base = jitter(resized(image, cfg))
        width, height = base.size
        area = rng.uniform(*cfg.area) * width * height
        aspect = math.exp(rng.uniform(math.log(cfg.aspect), math.log(1 / cfg.aspect)))
        cut_w, cut_h = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
        x, y = int(rng.uniform(0, width - cut_w)), int(rng.uniform(0, height - cut_h))
        patch = jitter(base.crop((x, y, x + cut_w, y + cut_h)))
        target = (int(rng.uniform(0, width - cut_w)), int(rng.uniform(0, height - cut_h)))
        normal = base.copy()
        normal.paste(patch, target)
        scar_w, scar_h = rng.uniform(*cfg.scar_width), rng.uniform(*cfg.scar_height)
        x, y = int(rng.uniform(0, width - scar_w)), int(rng.uniform(0, height - scar_h))
        scar_patch = jitter(base.crop((x, y, x + scar_w, y + scar_h)))
        # PIL default rotate interpolation is NEAREST in the cited implementation.
        scar_patch = scar_patch.convert("RGBA").rotate(
            rng.uniform(*cfg.rotation), resample=Image.Resampling.NEAREST, expand=True
        )
        pw, ph = scar_patch.size
        if pw > width or ph > height:
            raise ValueError("Scar patch cannot fit input")
        target = (int(rng.uniform(0, width - pw)), int(rng.uniform(0, height - ph)))
        scar = base.copy()
        scar.paste(scar_patch.convert("RGB"), target, mask=scar_patch.getchannel("A"))
        return torch.stack([tensor(view, cfg) for view in (base, normal, scar)])


class Presentations(Dataset):
    """Finite requested presentations; keys survive collation and repeated image selection."""

    def __init__(
        self, entries: list[tuple[str, int]], paths: dict[str, Path], cfg: Config, class_name: str, fold: int
    ) -> None:
        self.entries, self.paths, self.cfg = entries, paths, cfg
        self.class_name, self.fold = class_name, fold

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict:
        image_id, presentation = self.entries[index]
        seed = seed_for(detector_seed(self.cfg, self.fold, self.class_name), image_id, presentation, "augmentation")
        with Image.open(self.paths[image_id]) as image:
            views = three_views(image, self.cfg, seed)
        return {
            "views": views,
            "labels": torch.arange(3),
            "image": image_id,
            "presentation": presentation,
            "class": self.class_name,
            "fold": self.fold,
        }
