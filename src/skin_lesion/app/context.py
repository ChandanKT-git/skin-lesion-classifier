"""Session-local shared analysis context for uploads and selected saved cases."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Mapping

import streamlit as st

CONTEXT_KEY = "derma_analysis"
AUTH_USER_KEY = "derma_auth_user"


def _signed_in_user_id() -> str | None:
    user = st.session_state.get(AUTH_USER_KEY)
    if isinstance(user, dict):
        return user.get("user_id")
    return getattr(user, "user_id", None) if user is not None else None


def current_context() -> dict[str, Any] | None:
    value = st.session_state.get(CONTEXT_KEY)
    if not isinstance(value, dict):
        return None
    owner_id = value.get("owner_user_id")
    active_user_id = _signed_in_user_id()
    if owner_id is not None and active_user_id is not None and owner_id != active_user_id:
        return None
    return value


def set_upload_context(
    result: Any,
    image: Any,
    elapsed: float,
    digest: str,
    case_id: str | None = None,
    owner_user_id: str | None = None,
) -> dict[str, Any]:
    context = {
        "source": "upload",
        "digest": digest,
        "result": result,
        "image": image,
        "elapsed": float(elapsed),
        "case_id": case_id,
        "created_at": datetime.now(timezone.utc),
        "owner_user_id": owner_user_id if owner_user_id is not None else _signed_in_user_id(),
    }
    st.session_state[CONTEXT_KEY] = context
    return context


def set_history_context(
    record: Any,
    image: Any,
    owner_user_id: str | None = None,
) -> dict[str, Any]:
    elapsed_s = (float(record.latency_ms) / 1000.0) if getattr(record, "latency_ms", None) is not None else None
    context = {
        "source": "history",
        "record": record,
        "image": image,
        "case_id": record.prediction_id,
        "created_at": record.created_at,
        "elapsed": elapsed_s,
        "owner_user_id": owner_user_id if owner_user_id is not None else _signed_in_user_id(),
    }
    st.session_state[CONTEXT_KEY] = context
    return context


def clear_context_if_case(prediction_id: str) -> None:
    context = current_context()
    if context and context.get("case_id") == prediction_id:
        st.session_state.pop(CONTEXT_KEY, None)


def clear_analysis_state() -> None:
    """Clears transient prediction and analysis state keys from session_state."""
    for key in list(st.session_state.keys()):
        if (
            key in (CONTEXT_KEY, "derma_prediction", "last_saved_digest", "reviewer_preview_as_doctor")
            or str(key).startswith("case_consent_")
            or str(key).startswith("history_")
            or str(key).startswith("confirm_delete_")
        ):
            st.session_state.pop(key, None)


def analysis_view(context: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Normalize PredictionResult and HistoryRecord into a read-only display shape."""
    context = context or current_context()
    if not context:
        return None
    if context.get("source") == "history":
        record = context["record"]
        latency_ms = getattr(record, "latency_ms", None)
        elapsed_s = (float(latency_ms) / 1000.0) if latency_ms is not None else None
        return {
            "source": "Saved case",
            "predicted_class": record.predicted_class,
            "confidence": record.confidence,
            "inconclusive": record.inconclusive,
            "risk_flags": list(record.risk_flags),
            "probabilities": dict(record.probabilities),
            "model_version": record.model_version,
            "quality_gate_passed": record.quality_gate_passed,
            "blur_score": getattr(record, "blur_score", None),
            "elapsed": elapsed_s,
            "latency_ms": latency_ms,
            "image": context.get("image"),
            "case_id": record.prediction_id,
            "created_at": record.created_at,
            "config_hash": getattr(record, "config_hash", None),
            "owner_username": getattr(record, "owner_username", None),
            "review_status": getattr(record, "review_status", None),
            "reviewer_label": getattr(record, "reviewer_label", None),
        }
    result = context["result"]
    elapsed = context.get("elapsed")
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
        "elapsed": elapsed,
        "latency_ms": (float(elapsed) * 1000.0) if elapsed is not None else None,
        "image": context.get("image"),
        "case_id": context.get("case_id"),
        "created_at": context.get("created_at"),
        "config_hash": result.config_hash,
        "owner_username": None,
        "review_status": None,
        "reviewer_label": None,
    }
