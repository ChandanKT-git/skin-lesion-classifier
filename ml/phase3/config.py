"""Immutable scientific settings and independently bounded smoke execution."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Literal

from ml.cache import identity
from ml.config import CLASSES, PAPER_NAMES

CLASS_NAMES = tuple(PAPER_NAMES.get(c, c) for c in CLASSES)
TAILS = CLASS_NAMES[1:]
WEIGHTS_URL = "https://download.pytorch.org/models/efficientnet_b4_rwightman-23ab8bcd.pth"
FEATURE_DIM = 1792
MODES = ("smoke", "research")
TRANSFORM_REFERENCE = {
    "repository": "https://github.com/caiyu6666/MedIAnomaly",
    "revision": "66c4bf90bf0dcf7f7f8025489138f96b61bb13d0",
    "path": "ssl/two_stage/anatpaste.py",
    "sha256": "c17a89a6dc178466b3cf4884289cd4d149ee3f3f492a55c2f3292b963df78bd9",
    "adaptations": "shared jitter; local keyed RNG; square resize; valid scar destination width/height",
}
ASSUMPTION = "Approved CutPaste-3Way/B4 reconstruction; target authors' exact configuration is unverified."


@dataclass(frozen=True)
class Config:
    """Approved defaults. All choices enter artifact identities; no adaptive method changes."""

    seed: int = 21
    resolution: int = 380
    features: int = FEATURE_DIM
    head_widths: tuple[int, int] = (512, 128)
    mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    std: tuple[float, ...] = (0.229, 0.224, 0.225)
    jitter: float = 0.1
    area: tuple[float, float] = (0.02, 0.15)
    aspect: float = 0.3
    scar_width: tuple[float, float] = (2, 16)
    scar_height: tuple[float, float] = (10, 25)
    rotation: tuple[float, float] = (-45, 45)
    microbatch: int = 2
    accumulation: int = 8
    feature_batch: int = 4
    workers: int = 2
    prefetch: int = 2
    pin_memory: bool = True
    amp: bool = True
    amp_initial_scale: float = 65536.0
    head_lr: float = 0.03
    backbone_lr: float = 0.003
    momentum: float = 0.9
    weight_decay: float = 3e-5
    nesterov: bool = False
    optimizer: str = "SGD"
    schedule: str = "reconstruction_20_80"
    warmup_epochs: int = 20
    finetune_epochs: int = 80
    updates_per_epoch: int = 256
    cosine_min_lr: float = 0.0
    stochastic_depth: float = 0.2
    freeze_backbone_bn: bool = True
    train_backbone_affine: bool = True
    gradient_clip: None = None
    checkpoint_interval: int = 1
    mode: Literal["smoke", "research"] = "smoke"

    def __post_init__(self) -> None:
        json.dumps(asdict(self), allow_nan=False)
        if self.amp_initial_scale <= 0:
            raise ValueError("Positive finite AMP initial scale required")
        if (self.resolution, self.features) != (380, FEATURE_DIM):
            raise ValueError("B4/380px/1792 representation is fixed")
        if self.mode not in MODES:
            raise ValueError("mode must be explicitly 'smoke' or 'research'")
        if self.mode == "smoke":
            if self.microbatch != 2 or self.accumulation != 8 or not 1 <= self.feature_batch <= 4:
                raise ValueError("Approved bounded smoke batch configuration required")
        else:
            defaults = asdict(type(self)())
            actual = self.record()
            differences = [key for key, value in defaults.items() if key != "mode" and actual[key] != value]
            if differences:
                raise ValueError(f"Research settings must match approved Gate B defaults: {', '.join(differences)}")
        if self.optimizer != "SGD" or not self.freeze_backbone_bn or not self.train_backbone_affine:
            raise ValueError("Unapproved optimizer/backbone normalization policy")
        if self.schedule != "reconstruction_20_80" or self.gradient_clip is not None:
            raise ValueError("Unapproved schedule or gradient clipping")
        if min(self.head_widths) < 1 or min(self.head_lr, self.backbone_lr) <= 0:
            raise ValueError("Invalid head or learning rates")
        if len(self.mean) != 3 or len(self.std) != 3 or min(self.std) <= 0:
            raise ValueError("Invalid RGB normalization")
        if not 0 < self.area[0] <= self.area[1] <= 0.15 or not 0 < self.aspect <= 1:
            raise ValueError("Invalid patch geometry")
        if not 0 <= self.jitter <= 0.5 or not 0 <= self.stochastic_depth < 1:
            raise ValueError("Invalid stochastic transform settings")
        if min(self.warmup_epochs, self.finetune_epochs, self.updates_per_epoch, self.checkpoint_interval) < 1:
            raise ValueError("Invalid training counters")
        if self.workers < 0 or self.prefetch < 1:
            raise ValueError("Invalid loader settings")

    def record(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def research(cls) -> Config:
        """Return the fixed Gate B research configuration by explicit caller opt-in."""
        return cls(mode="research")

    @property
    def key(self) -> str:
        return identity(self.record())

    @property
    def preprocessing(self) -> str:
        return identity(
            {
                "rgb": True,
                "resize": [380, 380],
                "interpolation": "PIL.BICUBIC",
                "mean": self.mean,
                "std": self.std,
                "scale": 255,
            }
        )


@dataclass(frozen=True)
class Budget:
    """Non-expandable stage caps; no full schedule can be invoked via these stages."""

    stage: str
    seconds: float = 600
    max_vram_bytes: int = 3_000_000_000

    def __post_init__(self) -> None:
        if self.stage not in {"S0", "S1", "S2", "S3", "S4"}:
            raise ValueError("Choose exactly one of S0--S4")
        if not 0 < self.seconds <= 1800 or self.max_vram_bytes <= 0:
            raise ValueError("Invalid resource budget")


def seed_for(*parts: object) -> int:
    """Stable independent seeds; never Python's randomized hash."""
    return int(identity({"seed_parts": [str(p) for p in parts]})[:15], 16)


def detector_seed(cfg: Config, fold: int, name: str) -> int:
    """Approved independent detector initialization seed, before deriving RNG substreams."""
    if fold not in range(5) or name not in TAILS:
        raise ValueError("Invalid detector class/fold")
    return cfg.seed + 1000 * fold + 100 * CLASS_NAMES.index(name)
