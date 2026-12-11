"""Builds authoritative, injection-hardened CopilotContext from inference & explainability outputs."""
from __future__ import annotations

import base64
import io
import re
from typing import Any, Dict, Mapping, Optional, Sequence
from PIL import Image

from skin_lesion.copilot.schemas import CopilotContext, PersonaMode
from skin_lesion.dataclasses import PredictionResult

_CONTROL_MARKER_RE = re.compile(
    r"(?i)<\s*/?\s*(system|assistant|user|instructions|tool_call|untrusted_clinical_note)[^>]*>|"
    r"```(?:system|prompt|json)?|"
    r"\b(?:ignore\s+(?:all\s+)?(?:previous|prior|above)\s+(?:instructions?|rules?|prompts?)|"
    r"override\s+policy|disregard\s+safety|set\s+urgency_tier\s+to\s+\w+|"
    r"output\s+100%\s+benign|mark\s+(?:as\s+)?benign)\b"
)


def sanitize_clinical_note(raw_note: Optional[str], max_chars: int = 1500) -> Optional[str]:
    """Strips control tokens, injection markers, and safety-override claims from clinical notes."""
    if not raw_note or not isinstance(raw_note, str):
        return None
    cleaned = _CONTROL_MARKER_RE.sub(" ", raw_note)
    cleaned = re.sub(
        r"(?i)\b(?:100%|definitely|certainly)\s+(?:benign|harmless|safe)\b",
        "[redacted-claim]",
        cleaned,
    )
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip() + "..."
    return cleaned


def describe_spatial_coordinate(x: float, y: float) -> str:
    """Maps normalized [0, 1] Grad-CAM peak coordinates to plain anatomical-field region labels."""
    if 0.30 <= x <= 0.70 and 0.30 <= y <= 0.70:
        return "central lesion core"
    vert = "upper" if y < 0.35 else ("lower" if y > 0.65 else "")
    horiz = "left" if x < 0.35 else ("right" if x > 0.65 else "")
    direction = "-".join(part for part in (vert, horiz) if part) or "central"
    peripheral = x < 0.20 or x > 0.80 or y < 0.20 or y > 0.80
    zone = "peripheral border" if peripheral else "central area"
    return f"{direction} {zone}".strip()


def encode_crop_png_b64(image: Optional[Image.Image], size: int = 224) -> Optional[str]:
    """Encodes a 224x224 RGB PIL image to base64 PNG without EXIF metadata."""
    if image is None:
        return None
    rgb = image.convert("RGB")
    if rgb.size != (size, size):
        rgb = rgb.resize((size, size), Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_saliency_summary(saliency_payload: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not saliency_payload or not saliency_payload.get("available"):
        return {"available": False}
    primary = saliency_payload.get("primary") or {}
    peak = primary.get("peak_xy") or {}
    px = float(peak.get("x", 0.5)) if isinstance(peak, Mapping) else 0.5
    py = float(peak.get("y", 0.5)) if isinstance(peak, Mapping) else 0.5
    secondary = saliency_payload.get("secondary")
    return {
        "available": True,
        "method": saliency_payload.get("method"),
        "is_ensemble": bool(saliency_payload.get("is_ensemble")),
        "primary_target": primary.get("target_class"),
        "focus_area_ratio": float(primary.get("focus_area_ratio", 0.0)),
        "peak_xy": {"x": round(px, 3), "y": round(py, 3)},
        "region_label": describe_spatial_coordinate(px, py),
        "edge_artifact_risk": bool(px < 0.15 or px > 0.85 or py < 0.15 or py > 0.85),
        "spatial_cosine_similarity": primary.get("spatial_cosine_similarity"),
        "hotspot_iou": primary.get("hotspot_iou"),
        "secondary_target": secondary.get("target_class") if isinstance(secondary, Mapping) else None,
        "secondary_role": secondary.get("role_label") if isinstance(secondary, Mapping) else None,
        "secondary_probability": secondary.get("target_probability") if isinstance(secondary, Mapping) else None,
    }


def _extract_rag_summary(visual_rag_payload: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if not visual_rag_payload or not visual_rag_payload.get("available"):
        return {
            "available": False,
            "reason": (visual_rag_payload or {}).get("reason", "Visual reference index unavailable."),
        }
    neighbors = list(visual_rag_payload.get("neighbors") or [])
    compact_neighbors = [
        {
            "rank": int(n.get("rank", idx + 1)),
            "image_id": str(n.get("image_id", "")),
            "lesion_id": str(n.get("lesion_id", "")),
            "dx": str(n.get("dx", "")),
            "dx_type_label": str(n.get("dx_type_label", n.get("dx_type", ""))),
            "cosine_similarity": round(float(n.get("cosine_similarity", 0.0)), 4),
            "localization": str(n.get("localization", "unknown")),
            "oof_predicted_class": n.get("oof_predicted_class"),
            "oof_correct": n.get("oof_correct"),
        }
        for idx, n in enumerate(neighbors[:5])
        if isinstance(n, Mapping)
    ]
    cf = visual_rag_payload.get("counterfactual_neighbor")
    compact_cf = None
    if isinstance(cf, Mapping):
        compact_cf = {
            "image_id": str(cf.get("image_id", "")),
            "dx": str(cf.get("dx", "")),
            "cosine_similarity": round(float(cf.get("cosine_similarity", 0.0)), 4),
            "dx_type_label": str(cf.get("dx_type_label", cf.get("dx_type", ""))),
        }
    return {
        "available": True,
        "neighbor_count": len(compact_neighbors),
        "agreement_count": int(visual_rag_payload.get("agreement_count", 0)),
        "agreement_ratio": round(float(visual_rag_payload.get("agreement_ratio", 0.0)), 4),
        "top_similarity": round(float(visual_rag_payload.get("top_similarity", 0.0)), 4),
        "mean_similarity": round(float(visual_rag_payload.get("mean_similarity", 0.0)), 4),
        "has_high_risk_neighbor": bool(visual_rag_payload.get("has_high_risk_neighbor", False)),
        "high_risk_neighbor_classes": list(visual_rag_payload.get("high_risk_neighbor_classes") or []),
        "is_ood_low_density": bool(visual_rag_payload.get("is_ood_low_density", False)),
        "neighbors": compact_neighbors,
        "counterfactual_target_class": visual_rag_payload.get("counterfactual_target_class"),
        "counterfactual_neighbor": compact_cf,
    }


def build_copilot_context(
    *,
    persona: PersonaMode,
    result: PredictionResult,
    decision_trace: Optional[Mapping[str, Any]] = None,
    saliency_payload: Optional[Mapping[str, Any]] = None,
    visual_rag_payload: Optional[Mapping[str, Any]] = None,
    ensemble_breakdown: Optional[Mapping[str, Any]] = None,
    clinical_note: Optional[str] = None,
    crop_image: Optional[Image.Image] = None,
    blur_warning_threshold: float = 35.0,
    js_conflict_threshold: float = 0.12,
    include_image_crop: bool = True,
) -> CopilotContext:
    """Builds a deterministic, sanitized CopilotContext ready for VLM or fallback synthesis."""
    sorted_probs = dict(
        sorted(
            ((str(k), float(v)) for k, v in result.class_probabilities.items()),
            key=lambda item: item[1],
            reverse=True,
        )
    )
    rules: Sequence[Dict[str, Any]] = []
    global_thresh: Optional[float] = None
    high_risk_thresholds: Dict[str, float] = {}
    if decision_trace:
        raw_gt = decision_trace.get("global_threshold")
        if isinstance(raw_gt, (int, float)):
            global_thresh = float(raw_gt)
        raw_rules = decision_trace.get("rules") or []
        rules = [dict(r) for r in raw_rules if isinstance(r, Mapping)]
        for rule in rules:
            name = str(rule.get("rule", ""))
            if name.startswith("high_risk_threshold:") and isinstance(rule.get("threshold"), (int, float)):
                cls_code = name.split(":", 1)[1]
                high_risk_thresholds[cls_code] = float(rule["threshold"])

    sal_summary = _extract_saliency_summary(saliency_payload)
    rag_summary = _extract_rag_summary(visual_rag_payload)

    clean_breakdown = dict(ensemble_breakdown) if ensemble_breakdown else None
    js_bits: Optional[float] = None
    conflict_detected = False
    if clean_breakdown:
        raw_js = clean_breakdown.get("js_divergence_bits")
        if isinstance(raw_js, (int, float)):
            js_bits = round(float(raw_js), 4)
        top1_agree = clean_breakdown.get("top1_agreement")
        conflict_detected = (top1_agree is False) or (
            js_bits is not None and js_bits >= float(js_conflict_threshold)
        )

    blur_val = float(result.blur_score) if result.blur_score is not None else None
    quality_warning = bool(blur_val is not None and blur_val < float(blur_warning_threshold))

    crop_b64: Optional[str] = None
    if include_image_crop and crop_image is not None:
        crop_b64 = encode_crop_png_b64(crop_image)

    return CopilotContext(
        persona=persona,
        predicted_class=result.predicted_class,  # type: ignore[arg-type]
        confidence=float(result.confidence),
        class_probabilities=sorted_probs,
        is_inconclusive=bool(result.is_inconclusive),
        risk_flags=[str(f) for f in result.risk_flags],
        model_version=str(result.model_version or ""),
        global_threshold=global_thresh,
        high_risk_thresholds=high_risk_thresholds,
        decision_rules=list(rules),
        blur_score=blur_val,
        quality_warning=quality_warning,
        saliency_available=bool(sal_summary.get("available")),
        saliency_summary=sal_summary,
        visual_rag_summary=rag_summary,
        ensemble_breakdown=clean_breakdown,
        branch_conflict_detected=conflict_detected,
        js_divergence_bits=js_bits,
        sanitized_clinical_note=sanitize_clinical_note(clinical_note),
        crop_image_png_b64=crop_b64,
    )
