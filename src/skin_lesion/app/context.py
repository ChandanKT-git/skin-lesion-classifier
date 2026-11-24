"""Session-local shared analysis context for uploads and selected saved cases."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

import streamlit as st


CONTEXT_KEY = "derma_analysis"


def current_context() -> dict[str, Any] | None:
    value = st.session_state.get(CONTEXT_KEY)
    return value if isinstance(value, dict) else None


def set_upload_context(
    result: Any,
    image: Any,
    elapsed: float,
    digest: str,
    case_id: str | None = None,
) -> dict[str, Any]:
    context = {
        "source": "upload",
        "digest": digest,
        "result": result,
        "image": image,
        "elapsed": float(elapsed),
        "case_id": case_id,
        "created_at": datetime.now(timezone.utc),
    }
    st.session_state[CONTEXT_KEY] = context
    return context


def set_history_context(record: Any, image: Any) -> dict[str, Any]:
    context = {
        "source": "history",
        "record": record,
        "image": image,
        "case_id": record.prediction_id,
        "created_at": record.created_at,
        "elapsed": None,
    }
    st.session_state[CONTEXT_KEY] = context
    return context


def clear_context_if_case(prediction_id: str) -> None:
    context = current_context()
    if context and context.get("case_id") == prediction_id:
        st.session_state.pop(CONTEXT_KEY, None)


def analysis_view(context: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Normalize PredictionResult and HistoryRecord into a read-only display shape."""
    context = context or current_context()
    if not context:
        return None
    if context.get("source") == "history":
        record = context["record"]
        return {
            "source": "Saved case",
            "predicted_class": record.predicted_class,
            "confidence": record.confidence,
            "inconclusive": record.inconclusive,
            "risk_flags": list(record.risk_flags),
            "probabilities": dict(record.probabilities),
            "model_version": record.model_version,
            "quality_gate_passed": record.quality_gate_passed,
            "blur_score": None,
            "elapsed": None,
            "image": context.get("image"),
            "case_id": record.prediction_id,
            "created_at": record.created_at,
            "config_hash": None,
        }
    result = context["result"]
    return {
        "source": "Current upload",
        "predicted_class": result.predicted_class,
        "confidence": result.confidence,
        "inconclusive": result.is_inconclusive,
        "risk_flags": list(result.risk_flags),
        "probabilities": dict(result.class_probabilities),
        "model_version": result.model_version,
        "quality_gate_passed": result.quality_gate_passed,
        "blur_score": result.blur_score,
        "elapsed": context.get("elapsed"),
        "image": context.get("image"),
        "case_id": context.get("case_id"),
        "created_at": context.get("created_at"),
        "config_hash": result.config_hash,
    }
