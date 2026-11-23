"""Model bundle specification, serialization, deserialization, and integrity validation."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import torch
import torch.nn as nn

from skin_lesion.exceptions import ConfigError, InferenceError
from skin_lesion.model.classifier import DINOv2Classifier
from skin_lesion.model.preprocessor import DINOv2Preprocessor


@dataclass
class ModelBundle:
    """Self-contained deployable bundle containing model weights, preprocessor parameters, and calibration."""

    state_dict: Dict[str, Any]
    model_version: str
    config_hash: str
    backbone_name: str = "dinov2_vits14"
    input_size: int = 224
    class_order: List[str] = field(
        default_factory=lambda: ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    )
    preprocessing_config: Dict[str, Any] = field(default_factory=dict)
    temperature: float = 1.0
    global_confidence_threshold: float = 0.35
    high_risk_thresholds: Dict[str, float] = field(
        default_factory=lambda: {"mel": 0.20, "bcc": 0.20, "akiec": 0.20}
    )
    metadata: Dict[str, Any] = field(default_factory=dict)
    use_lora: bool = False
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_target_blocks: int = 4
    model: Optional[DINOv2Classifier] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validates internal invariants of the bundle."""
        if not self.model_version or not isinstance(self.model_version, str):
            raise ValueError("model_version must be a non-empty string.")

        if not self.config_hash or not isinstance(self.config_hash, str):
            raise ValueError("config_hash must be a non-empty string.")

        if not isinstance(self.state_dict, dict):
            raise ValueError("state_dict must be a dictionary.")

        if not self.backbone_name:
            raise ValueError("backbone_name must be specified.")

        if self.input_size <= 0:
            raise ValueError(f"input_size must be positive, got {self.input_size}.")

        if not self.class_order or len(self.class_order) == 0:
            raise ValueError("class_order must be a non-empty list of class names.")

        if self.temperature <= 0.0:
            raise ValueError(f"temperature must be strictly positive (> 0), got {self.temperature}.")

        if not (0.0 <= self.global_confidence_threshold <= 1.0):
            raise ValueError(
                f"global_confidence_threshold must be in [0.0, 1.0], got {self.global_confidence_threshold}."
            )

        for c, tau in self.high_risk_thresholds.items():
            if not (0.0 <= tau <= 1.0):
                raise ValueError(
                    f"Threshold for class '{c}' must be in [0.0, 1.0], got {tau}."
                )

    def to_dict(self) -> Dict[str, Any]:
        """Converts bundle contents to a serializable dictionary."""
        return {
            "state_dict": self.state_dict,
            "model_version": self.model_version,
            "config_hash": self.config_hash,
            "backbone_name": self.backbone_name,
            "input_size": self.input_size,
            "class_order": list(self.class_order),
            "preprocessing_config": dict(self.preprocessing_config),
            "temperature": float(self.temperature),
            "global_confidence_threshold": float(self.global_confidence_threshold),
            "high_risk_thresholds": {k: float(v) for k, v in self.high_risk_thresholds.items()},
            "metadata": dict(self.metadata),
            "use_lora": bool(self.use_lora),
            "lora_rank": int(self.lora_rank),
            "lora_alpha": float(self.lora_alpha),
            "lora_dropout": float(self.lora_dropout),
            "lora_target_blocks": int(self.lora_target_blocks),
        }

    def build_model(
        self,
        device: str = "cpu",
        pretrained: bool = False,
    ) -> Union[DINOv2Classifier, nn.Module]:
        """Instantiates DINOv2Classifier or ConvNeXtClassifier with bundle weights in eval mode."""
        if self.backbone_name.startswith("convnext"):
            from skin_lesion.model.classifier import ConvNeXtClassifier

            model = ConvNeXtClassifier(
                backbone_name=self.backbone_name,
                num_classes=len(self.class_order),
                freeze_backbone=True,
                pretrained=pretrained,
            )
        else:
            model = DINOv2Classifier(
                backbone_name=self.backbone_name,
                num_classes=len(self.class_order),
                freeze_backbone=True,
                pretrained=pretrained,
                use_lora=self.use_lora,
                lora_rank=self.lora_rank,
                lora_alpha=self.lora_alpha,
                lora_dropout=self.lora_dropout,
                lora_target_blocks=self.lora_target_blocks,
            )
        try:
            model.load_state_dict(self.state_dict)
        except Exception as e:
            raise InferenceError(f"Failed to load state_dict into {self.backbone_name}: {e}") from e

        model.to(device)
        model.eval()
        self.model = model
        return model

    def get_model(
        self,
        device: str = "cpu",
        pretrained: bool = False,
    ) -> DINOv2Classifier:
        """Returns existing model or builds it."""
        if self.model is None:
            self.build_model(device=device, pretrained=pretrained)
        return self.model

    def create_preprocessor(self) -> DINOv2Preprocessor:
        """Builds a DINOv2Preprocessor instance consistent with bundle preprocessing settings."""
        cfg = dict(self.preprocessing_config)
        cfg.setdefault("input_size", self.input_size)
        return DINOv2Preprocessor(config=cfg)


def save_bundle(bundle: ModelBundle, path: Union[str, Path]) -> Path:
    """Serializes a ModelBundle to disk using torch.save."""
    bundle.validate()
    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    payload = bundle.to_dict()
    torch.save(payload, target_path)
    return target_path


def load_bundle(
    path: Union[str, Path],
    device: str = "cpu",
    verify_hash: Optional[str] = None,
    instantiate_model: bool = False,
    pretrained_backbone: bool = False,
) -> ModelBundle:
    """Loads and validates a ModelBundle from disk.

    Raises:
        FileNotFoundError: If the bundle path does not exist.
        InferenceError: If the file is corrupt or missing mandatory keys.
        ConfigError: If verify_hash is supplied and does not match the bundle config_hash.
    """
    target_path = Path(path)
    if not target_path.exists() or not target_path.is_file():
        raise FileNotFoundError(f"Model bundle not found at: {target_path}")

    try:
        data = torch.load(target_path, map_location=device, weights_only=False)
    except Exception as e:
        raise InferenceError(f"Corrupted or unreadable model bundle file '{target_path}': {e}") from e

    if not isinstance(data, dict):
        raise InferenceError(f"Invalid bundle content in '{target_path}': expected dict, got {type(data)}")

    required_keys = {
        "state_dict",
        "model_version",
        "config_hash",
        "backbone_name",
        "input_size",
        "class_order",
        "preprocessing_config",
        "temperature",
        "global_confidence_threshold",
        "high_risk_thresholds",
    }
    missing = required_keys - set(data.keys())
    if missing:
        raise InferenceError(
            f"Model bundle '{target_path}' is missing mandatory keys: {sorted(missing)}"
        )

    if verify_hash is not None and data.get("config_hash") != verify_hash:
        raise ConfigError(
            f"Configuration hash mismatch in '{target_path}': "
            f"bundle has '{data.get('config_hash')}' but expected '{verify_hash}'"
        )

    try:
        bundle = ModelBundle(
            state_dict=data["state_dict"],
            model_version=str(data["model_version"]),
            config_hash=str(data["config_hash"]),
            backbone_name=str(data.get("backbone_name", "dinov2_vits14")),
            input_size=int(data.get("input_size", 224)),
            class_order=list(data.get("class_order", [])),
            preprocessing_config=dict(data.get("preprocessing_config", {})),
            temperature=float(data.get("temperature", 1.0)),
            global_confidence_threshold=float(data.get("global_confidence_threshold", 0.35)),
            high_risk_thresholds=dict(data.get("high_risk_thresholds", {})),
            metadata=dict(data.get("metadata", {})),
            use_lora=bool(data.get("use_lora", False)),
            lora_rank=int(data.get("lora_rank", 8)),
            lora_alpha=float(data.get("lora_alpha", 16.0)),
            lora_dropout=float(data.get("lora_dropout", 0.0)),
            lora_target_blocks=int(data.get("lora_target_blocks", 4)),
        )
    except (ValueError, TypeError) as e:
        raise InferenceError(f"Model bundle contains invalid parameters: {e}") from e

    if instantiate_model:
        bundle.build_model(device=device, pretrained=pretrained_backbone)

    return bundle

