import math
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from skin_lesion.dataclasses import PredictionResult
from skin_lesion.exceptions import InferenceError


class DecisionPolicy:
    """Evaluates global confidence gating and independent high-risk threshold escalation."""

    CANONICAL_RISK_ORDER = ("mel", "bcc", "akiec")

    def apply_decision_logic(
        self,
        probs: Union[Dict[str, float], Sequence[float], np.ndarray, torch.Tensor],
        global_thresh: float,
        risk_thresh: Dict[str, float],
        class_order: Optional[Sequence[str]] = None,
        model_version: str = "",
        config_hash: str = "",
        quality_gate_passed: bool = True,
        blur_score: float = 0.0,
    ) -> PredictionResult:
        """Applies triage decision policy:

        1. Ranks all classes in descending order of calibrated probabilities.
        2. Sets confidence = max(probs).
        3. Evaluates global inconclusive flag: is_inconclusive = (confidence < global_thresh).
        4. Evaluates independent high-risk flags: triggers if p_c >= tau_c, REGARDLESS of rank position.
        5. Returns typed PredictionResult.
        """
        probs_dict: Dict[str, float] = {}

        if isinstance(probs, dict):
            probs_dict = {str(k): float(v) for k, v in probs.items()}
        elif isinstance(probs, (list, tuple, np.ndarray, torch.Tensor)):
            if class_order is None:
                raise ValueError("class_order must be provided when probs is a sequence or array.")
            if isinstance(probs, torch.Tensor):
                raw_values = probs.detach().cpu().numpy().flatten().tolist()
            elif isinstance(probs, np.ndarray):
                raw_values = probs.flatten().tolist()
            else:
                raw_values = [float(v) for v in probs]

            if len(raw_values) != len(class_order):
                raise ValueError(
                    f"Dimension mismatch: probs length ({len(raw_values)}) "
                    f"does not match class_order length ({len(class_order)})."
                )
            probs_dict = {class_order[i]: float(raw_values[i]) for i in range(len(class_order))}
        else:
            raise TypeError(f"Unsupported probabilities type: {type(probs)}")

        if not probs_dict:
            raise ValueError("Input probabilities cannot be empty.")

        # Guard against NaN/Inf values
        for cls_name, val in probs_dict.items():
            if math.isnan(val) or math.isinf(val):
                raise InferenceError(
                    f"Non-finite probability ({val}) detected for class '{cls_name}'."
                )

        # 1. Rank classes descending
        sorted_probs = dict(
            sorted(probs_dict.items(), key=lambda item: item[1], reverse=True)
        )
        predicted_class = next(iter(sorted_probs.keys()))
        confidence = float(sorted_probs[predicted_class])

        # 2. Evaluate inconclusive status
        is_inconclusive = bool(confidence < float(global_thresh))

        # 3. Evaluate independent high-risk flags (regardless of class rank)
        risk_flags: List[str] = []
        for class_name in self.CANONICAL_RISK_ORDER:
            if class_name in risk_thresh:
                tau = float(risk_thresh[class_name])
                if probs_dict.get(class_name, 0.0) >= tau:
                    risk_flags.append(class_name)

        # Also check any other high-risk classes in risk_thresh not in CANONICAL_RISK_ORDER
        for class_name, tau in risk_thresh.items():
            if class_name not in self.CANONICAL_RISK_ORDER:
                if probs_dict.get(class_name, 0.0) >= float(tau) and class_name not in risk_flags:
                    risk_flags.append(class_name)

        return PredictionResult(
            predicted_class=predicted_class,
            confidence=confidence,
            class_probabilities=sorted_probs,
            is_inconclusive=is_inconclusive,
            risk_flags=risk_flags,
            model_version=model_version,
            config_hash=config_hash,
            quality_gate_passed=quality_gate_passed,
            blur_score=blur_score,
        )
