"""End-to-end inference prediction service coordinating quality gate, preprocessor, model, calibration, and policy."""

import io
from pathlib import Path
from typing import List, Optional, Sequence, Union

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

    def predict(
        self,
        image_input: ImageInput,
        bypass_quality_gate: bool = False,
    ) -> PredictionResult:
        """Executes the full inference pipeline for a single image.

        Args:
            image_input: Raw image bytes, PIL Image, or file path.
            bypass_quality_gate: If True, bypasses blur and dimension rejection (for tests).

        Returns:
            Structured PredictionResult containing calibrated probabilities, predicted class,
            confidence, risk flags, and quality gate telemetry.

        Raises:
            QualityGateError: When image fails format, resolution, or blur checks.
            InferenceError: When non-finite logits or probabilities occur during scoring.
        """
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

        # 3. Model forward pass (extract pre-head embedding when supported so Visual RAG uses zero extra forward passes)
        with torch.no_grad():
            if hasattr(self.model, "extract_features") and hasattr(self.model, "head") and self.model.head is not None:
                features = self.model.extract_features(tensor)
                self.last_embedding = features.detach().squeeze(0).cpu().numpy().astype(np.float32)
                logits = self.model.head(features)
            else:
                self.last_embedding = None
                logits = self.model(tensor)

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
        return self.decision_policy.apply_decision_logic(
            probs=probs,
            global_thresh=self.model_bundle.global_confidence_threshold,
            risk_thresh=self.model_bundle.high_risk_thresholds,
            class_order=self.model_bundle.class_order,
            model_version=self.model_bundle.model_version,
            config_hash=self.model_bundle.config_hash,
            quality_gate_passed=quality_passed,
            blur_score=blur_score,
        )

    def predict_batch(
        self,
        images: Sequence[ImageInput],
        bypass_quality_gate: bool = False,
    ) -> List[PredictionResult]:
        """Runs batch inference sequentially over multiple image inputs."""
        return [self.predict(img, bypass_quality_gate=bypass_quality_gate) for img in images]
