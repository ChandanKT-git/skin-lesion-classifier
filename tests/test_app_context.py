from datetime import datetime, timezone
import sys
import types

from PIL import Image
import pytest

# Provide a minimal streamlit stub when running in an environment without streamlit installed
if "streamlit" not in sys.modules:
    st_stub = types.ModuleType("streamlit")
    st_stub.session_state = {}
    st_comp_stub = types.ModuleType("streamlit.components")
    st_comp_v1_stub = types.ModuleType("streamlit.components.v1")
    st_comp_v1_stub.html = lambda *a, **kw: None
    st_comp_stub.v1 = st_comp_v1_stub
    st_stub.components = st_comp_stub
    sys.modules["streamlit"] = st_stub
    sys.modules["streamlit.components"] = st_comp_stub
    sys.modules["streamlit.components.v1"] = st_comp_v1_stub

import streamlit as st

from skin_lesion.app.context import (
    AUTH_USER_KEY,
    CONTEXT_KEY,
    analysis_view,
    clear_analysis_state,
    current_context,
    set_history_context,
    set_upload_context,
)
from skin_lesion.dataclasses import HistoryRecord, PredictionResult


@pytest.fixture(autouse=True)
def _clean_session_state():
    st.session_state.clear()
    yield
    st.session_state.clear()


def test_upload_context_normalizes_real_prediction_without_global_metric_claims():
    result = PredictionResult(
        predicted_class="nv",
        confidence=0.62,
        class_probabilities={"akiec": 0.02, "bcc": 0.08, "bkl": 0.1, "df": 0.02, "mel": 0.12, "nv": 0.62, "vasc": 0.04},
        is_inconclusive=False,
        risk_flags=["mel"],
        model_version="test-v1",
        config_hash="hash",
        quality_gate_passed=True,
        blur_score=95.6,
    )
    view = analysis_view(
        {"source": "upload", "result": result, "image": Image.new("RGB", (16, 16)), "elapsed": 0.45, "case_id": None}
    )
    assert view["source"] == "Current upload"
    assert view["predicted_class"] == "nv" and view["confidence"] == 0.62
    assert view["risk_flags"] == ["mel"]
    assert view["probabilities"] == result.class_probabilities
    assert view["blur_score"] == 95.6 and view["elapsed"] == 0.45
    assert view["latency_ms"] == pytest.approx(450.0)


def test_saved_case_context_uses_persisted_probabilities_image_and_telemetry():
    now = datetime.now(timezone.utc)
    record = HistoryRecord(
        prediction_id="case-123",
        model_version="v1",
        created_at=now,
        predicted_class="mel",
        confidence=0.7,
        inconclusive=True,
        risk_flags=["mel"],
        quality_gate_passed=True,
        probabilities={"mel": 0.7, "nv": 0.3},
        user_id="u_doc1",
        owner_username="dr_smith",
        blur_score=29.4,
        config_hash="cfg_sha256",
        latency_ms=320.0,
        review_status="confirmed",
        reviewer_label="mel",
    )
    image = Image.new("RGB", (20, 20))
    ctx = set_history_context(record, image, owner_user_id="u_doc1")
    view = analysis_view(ctx)
    assert view["source"] == "Saved case"
    assert view["case_id"] == "case-123"
    assert view["probabilities"] == record.probabilities
    assert view["inconclusive"] is True
    assert view["blur_score"] == pytest.approx(29.4)
    assert view["config_hash"] == "cfg_sha256"
    assert view["latency_ms"] == pytest.approx(320.0)
    assert view["elapsed"] == pytest.approx(0.32)
    assert view["owner_username"] == "dr_smith"
    assert view["image"] is image


def test_context_owner_stamp_prevents_cross_user_leakage_and_clear_resets():
    result = PredictionResult(
        predicted_class="mel",
        confidence=0.81,
        class_probabilities={"mel": 0.81, "nv": 0.19},
        is_inconclusive=False,
    )
    st.session_state[AUTH_USER_KEY] = {"user_id": "user_a", "username": "doc_a", "role": "doctor"}
    set_upload_context(result, Image.new("RGB", (16, 16)), 0.25, "digest1")
    assert current_context() is not None

    # Switch active session user to user_b without clearing: current_context() must reject it
    st.session_state[AUTH_USER_KEY] = {"user_id": "user_b", "username": "doc_b", "role": "doctor"}
    assert current_context() is None

    st.session_state["derma_prediction"] = {"digest": "digest1"}
    st.session_state["case_consent_digest1"] = True
    clear_analysis_state()
    assert CONTEXT_KEY not in st.session_state
    assert "derma_prediction" not in st.session_state
    assert "case_consent_digest1" not in st.session_state
