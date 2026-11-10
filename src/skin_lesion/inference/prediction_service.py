from typing import Any

from skin_lesion.dataclasses import PredictionResult
from skin_lesion.inference.quality_gate import QualityGate


class PredictionService:
    def __init__(self, model_bundle: Any, quality_gate: QualityGate):
        self.model_bundle = model_bundle
        self.quality_gate = quality_gate

    def predict(self, image_bytes: bytes) -> PredictionResult:
        """Coordinates quality check, preprocessing, forward pass, calibration, and policy."""
        raise NotImplementedError
