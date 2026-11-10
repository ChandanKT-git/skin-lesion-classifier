"""Image transforms for the configured DINOv2 backbone."""

from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from skin_lesion.exceptions import DataLoadError

ImageSource = Union[Image.Image, str, Path]


class DINOv2Preprocessor:
    """Build deterministic evaluation and stochastic training transforms."""

    def __init__(
        self,
        input_size: int = 224,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
        config: Optional[Mapping[str, Any]] = None,
    ):
        cfg = config or {}
        self.input_size = int(cfg.get("input_size", input_size))
        self.mean = list(cfg.get("mean", mean))
        self.std = list(cfg.get("std", std))
        self.resize_shortest_edge = int(cfg.get("resize_shortest_edge", round(self.input_size * 256 / 224)))
        self.supported_formats = tuple(str(x).upper() for x in cfg.get("supported_formats", ("JPEG", "PNG")))
        if self.input_size <= 0 or len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("input_size and three-channel normalization values are required")
        aug = cfg.get("augmentation", {})
        scale = aug.get("scale", (0.8, 1.0))
        self._train = transforms.Compose([
            transforms.RandomResizedCrop(
                self.input_size, scale=tuple(scale),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomHorizontalFlip(p=float(aug.get("horizontal_flip_probability", 0.5))),
            transforms.RandomVerticalFlip(p=float(aug.get("vertical_flip_probability", 0.5))),
            transforms.RandomApply([transforms.RandomRotation(
                degrees=float(aug.get("rotation_degrees", 15)),
                interpolation=InterpolationMode.BICUBIC,
            )], p=float(aug.get("rotation_probability", 0.5))),
            transforms.RandomApply([transforms.ColorJitter(
                brightness=float(aug.get("brightness", 0.2)),
                contrast=float(aug.get("contrast", 0.2)),
                saturation=float(aug.get("saturation", 0.2)),
                hue=float(aug.get("hue", 0.05)),
            )], p=float(aug.get("color_jitter_probability", 0.8))),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])
        self._eval = transforms.Compose([
            transforms.Resize(self.resize_shortest_edge, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(self.input_size),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])

    def load_image(self, source: ImageSource) -> Image.Image:
        """Safely decode an image and return a detached RGB copy."""
        if isinstance(source, Image.Image):
            try:
                source.load()
                return source.convert("RGB")
            except (OSError, ValueError) as exc:
                raise DataLoadError("Image could not be decoded") from exc
        path = Path(source)
        if not path.is_file():
            raise DataLoadError(f"Image file does not exist: {path}")
        try:
            with Image.open(path) as image:
                image.load()
                if image.width <= 0 or image.height <= 0:
                    raise DataLoadError(f"Image has invalid dimensions: {path}")
                if image.format not in self.supported_formats:
                    raise DataLoadError(f"Unsupported image format: {image.format or 'unknown'}")
                return image.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise DataLoadError(f"Image could not be decoded: {path}") from exc

    def preprocess(self, pil_image: Image.Image) -> torch.Tensor:
        """Apply the deterministic validation/inference preprocessing."""
        return self.validation_transform(pil_image)

    def training_transform(self, source: ImageSource) -> torch.Tensor:
        return self._train(self.load_image(source))

    def validation_transform(self, source: ImageSource) -> torch.Tensor:
        return self._eval(self.load_image(source))

    def inference_transform(self, source: ImageSource) -> torch.Tensor:
        return self.validation_transform(source)

    def train_transform(self, source: ImageSource) -> torch.Tensor:
        """Callable transform alias suitable for dataset wiring."""
        return self.training_transform(source)

    def val_transform(self, source: ImageSource) -> torch.Tensor:
        return self.validation_transform(source)
