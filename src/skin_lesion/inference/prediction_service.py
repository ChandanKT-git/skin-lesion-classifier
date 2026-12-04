"""End-to-end inference prediction service coordinating quality gate, preprocessor, model, calibration, and policy."""

import hashlib
import io
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from PIL import Image
import torch

from skin_lesion.dataclasses import PredictionResult
from skin_lesion.exceptions import InferenceError, QualityGateError
from skin_lesion.inference.decision_policy import DecisionPolicy
from skin_lesion.inference.quality_gate import QualityGate
from skin_lesion.model.bundle import ModelBundle
from skin_lesion.training.calibration import TemperatureScaler

ImageInput = Union[bytes, bytearray, Image.Image, str, Path]


@dataclass(frozen=True)
class PredictionEvidence:
    """Request-local snapshot of one inference, safe to retain without shared mutable state."""

    result: PredictionResult
    sanitized_image: Image.Image
    model_image: Optional[Image.Image]
    embedding: Optional[np.ndarray]
    branch_results: Dict[str, PredictionResult] = field(default_factory=dict)
    member_breakdown: Optional[Dict[str, Any]] = None
    frame_id: str = ""
    preprocessing: Dict[str, Any] = field(default_factory=dict)
    geometry_matched: bool = True


class PredictionService:
    """Coordinates end-to-end inference:

    QualityGate -> DINOv2Preprocessor -> DINOv2Classifier -> TemperatureScaler -> DecisionPolicy.
    """

    def __init__(
        self,
        model_bundle: ModelBundle,
        quality_gate: Optional[QualityGate] = None,
        device: Optional[Union[str, torch.device]] = None,
        quality_gate_config: Optional[dict] = None,
    ):
        self.model_bundle = model_bundle
        if quality_gate is not None:
            self.quality_gate = quality_gate
        elif quality_gate_config is not None:
            self.quality_gate = QualityGate.from_config(quality_gate_config)
        else:
            self.quality_gate = QualityGate()

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = self.model_bundle.get_model(device=str(self.device))
        self.model.to(self.device)
        self.model.eval()

        self.preprocessor = self.model_bundle.create_preprocessor()
        self.scaler = TemperatureScaler(temperature=self.model_bundle.temperature)
        self.decision_policy = DecisionPolicy()
        self.last_embedding: Optional[np.ndarray] = None
        self.model_lock = threading.RLock()

    def _resolve_image_bytes(self, image_input: ImageInput) -> bytes:
        """Converts supported image inputs into standard byte buffer."""
        if isinstance(image_input, (bytes, bytearray)):
            return bytes(image_input)
        if isinstance(image_input, (str, Path)):
            p = Path(image_input)
            if not p.is_file():
                raise FileNotFoundError(f"Image file not found: {p}")
            return p.read_bytes()
        if isinstance(image_input, Image.Image):
            bio = io.BytesIO()
            fmt = image_input.format or "PNG"
            if fmt.upper() not in ("JPEG", "JPG", "PNG"):
                fmt = "PNG"
            image_input.save(bio, format=fmt)
            return bio.getvalue()
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    def preprocessing_signature(self) -> Dict[str, Any]:
        """Returns the preprocessing fields that determine model-frame alignment."""
        prep = self.preprocessor
        return {
            "input_size": getattr(prep, "input_size", None),
            "resize_shortest_edge": getattr(prep, "resize_shortest_edge", None),
            "mean": list(getattr(prep, "mean", ()) or ()),
            "std": list(getattr(prep, "std", ()) or ()),
            "hair_removal": bool(getattr(prep, "hair_removal", False)),
            "vignette_crop": bool(getattr(prep, "vignette_crop", False)),
        }

    def predict(
        self,
        image_input: ImageInput,
        bypass_quality_gate: bool = False,
    ) -> PredictionResult:
        """Executes the full inference pipeline for a single image."""
        return self.predict_with_evidence(image_input, bypass_quality_gate=bypass_quality_gate).result

    def predict_with_evidence(
        self,
        image_input: ImageInput,
        bypass_quality_gate: bool = False,
    ) -> PredictionEvidence:
        """Runs inference and returns request-local evidence alongside the unchanged result."""
        image_bytes = self._resolve_image_bytes(image_input)

        # 1. Quality Gate validation
        quality_passed, reason, sanitized_image, blur_score = self.quality_gate.validate(image_bytes)

        if not bypass_quality_gate:
            if not quality_passed:
                raise QualityGateError(reason or "Image failed quality gate validation.")
            if sanitized_image is None:
                raise QualityGateError("Failed to decode sanitized image.")
        else:
            if sanitized_image is None:
                try:
                    pil_img = Image.open(io.BytesIO(image_bytes))
                    sanitized_image = self.quality_gate.strip_exif(pil_img)
                except Exception as e:
                    raise QualityGateError(f"Failed to decode image: {e}") from e

        # 2. Preprocessing
        tensor = self.preprocessor.inference_transform(sanitized_image)
        tensor = tensor.unsqueeze(0).to(self.device)

        # 3. Model forward pass under the shared-model lock, capturing evidence locally.
        with self.model_lock:
            with torch.no_grad():
                if hasattr(self.model, "extract_features") and hasattr(self.model, "head") and self.model.head is not None:
                    features = self.model.extract_features(tensor)
                    embedding = features.detach().squeeze(0).cpu().numpy().astype(np.float32)
                    logits = self.model.head(features)
                else:
                    embedding = None
                    logits = self.model(tensor)
            self.last_embedding = embedding

            from skin_lesion.inference.saliency import _unnormalize_tensor_to_pil

            model_image = _unnormalize_tensor_to_pil(
                tensor,
                mean=getattr(self.preprocessor, "mean", (0.485, 0.456, 0.406)),
                std=getattr(self.preprocessor, "std", (0.229, 0.224, 0.225)),
            )

        if logits.dim() != 2 or logits.size(0) != 1 or logits.size(1) != len(self.model_bundle.class_order):
            raise InferenceError(
                f"Unexpected logits shape: expected [1, {len(self.model_bundle.class_order)}], got {list(logits.shape)}"
            )

        if torch.isnan(logits).any() or torch.isinf(logits).any():
            raise InferenceError("Non-finite (NaN or Inf) logits detected during inference.")

        # 4. Temperature Scaling Calibration
        scaled_logits = self.scaler.apply(logits)
        probs = torch.softmax(scaled_logits, dim=-1).squeeze(0).cpu().numpy()

        if np.isnan(probs).any() or np.isinf(probs).any():
            raise InferenceError("Non-finite (NaN or Inf) probabilities detected post-calibration.")

        # 5. Decision Policy
        result = self.decision_policy.apply_decision_logic(
            probs=probs,
            global_thresh=self.model_bundle.global_confidence_threshold,
            risk_thresh=self.model_bundle.high_risk_thresholds,
            class_order=self.model_bundle.class_order,
            model_version=self.model_bundle.model_version,
            config_hash=self.model_bundle.config_hash,
            quality_gate_passed=quality_passed,
            blur_score=blur_score,
        )

        preprocessing = self.preprocessing_signature()
        digest = hashlib.sha256()
        digest.update(sanitized_image.tobytes())
        digest.update(
            f"|{sanitized_image.width}x{sanitized_image.height}|{self.model_bundle.model_version}|"
            f"{json.dumps(preprocessing, sort_keys=True, default=str)}".encode("utf-8")
        )
        return PredictionEvidence(
            result=result,
            sanitized_image=sanitized_image,
            model_image=model_image,
            embedding=embedding,
            frame_id=digest.hexdigest()[:24],
            preprocessing=preprocessing,
        )

    def predict_batch(
        self,
        images: Sequence[ImageInput],
        bypass_quality_gate: bool = False,
    ) -> List[PredictionResult]:
        """Runs batch inference sequentially over multiple image inputs."""
        return [self.predict(img, bypass_quality_gate=bypass_quality_gate) for img in images]
