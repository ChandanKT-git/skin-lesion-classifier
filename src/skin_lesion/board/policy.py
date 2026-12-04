"""Deterministic, experimental disagreement eligibility for ensemble analyses."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Sequence

from skin_lesion.dataclasses import PredictionResult

EXPERIMENTAL_JSD_THRESHOLD_BITS = 0.10
BRANCH_KEYS = ("vit", "cnn")


@dataclass(frozen=True)
class DisagreementAssessment:
    eligible: bool
    reasons: List[str] = field(default_factory=list)
    js_divergence_bits: Optional[float] = None
    top1_agreement: Optional[bool] = None
    branch_classes: Dict[str, str] = field(default_factory=dict)
    experimental: bool = True

    def as_payload(self) -> dict:
        return {
            "eligible": self.eligible,
            "reasons": list(self.reasons),
            "js_divergence_bits": self.js_divergence_bits,
            "top1_agreement": self.top1_agreement,
            "branch_classes": dict(self.branch_classes),
            "experimental": self.experimental,
        }


def _valid_probabilities(probabilities: Dict[str, float], class_order: Sequence[str]) -> bool:
    if not isinstance(probabilities, dict) or not probabilities:
        return False
    ordered = [float(probabilities.get(name, float("nan"))) for name in class_order]
    if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in ordered):
        return False
    return abs(sum(ordered) - 1.0) <= 1e-2


def jensen_shannon_bits(p: Dict[str, float], q: Dict[str, float]) -> float:
    epsilon = 1e-12
    keys = set(p) | set(q)
    total = 0.0
    for key in keys:
        left = max(epsilon, float(p.get(key, 0.0)))
        right = max(epsilon, float(q.get(key, 0.0)))
        middle = 0.5 * (left + right)
        total += 0.5 * left * math.log2(left / middle) + 0.5 * right * math.log2(right / middle)
    return max(0.0, float(total))


def assess_disagreement(
    branch_results: Dict[str, PredictionResult],
    class_order: Sequence[str],
    threshold_bits: float = EXPERIMENTAL_JSD_THRESHOLD_BITS,
) -> DisagreementAssessment:
    """Eligibility is deterministic and intentionally labelled experimental."""
    if not branch_results or any(key not in branch_results for key in BRANCH_KEYS):
        return DisagreementAssessment(eligible=False, reasons=["single_model_analysis"])

    vit_result = branch_results["vit"]
    cnn_result = branch_results["cnn"]
    if not (
        _valid_probabilities(vit_result.class_probabilities, class_order)
        and _valid_probabilities(cnn_result.class_probabilities, class_order)
    ):
        return DisagreementAssessment(eligible=False, reasons=["invalid_branch_evidence"])

    jsd = round(jensen_shannon_bits(vit_result.class_probabilities, cnn_result.class_probabilities), 4)
    agreement = vit_result.predicted_class == cnn_result.predicted_class
    reasons: List[str] = []
    if not agreement:
        reasons.append("top1_mismatch")
    if jsd >= float(threshold_bits):
        reasons.append("jsd_threshold")
    return DisagreementAssessment(
        eligible=bool(reasons),
        reasons=reasons or ["agreement"],
        js_divergence_bits=jsd,
        top1_agreement=agreement,
        branch_classes={
            "vit": vit_result.predicted_class,
            "cnn": cnn_result.predicted_class,
        },
    )
