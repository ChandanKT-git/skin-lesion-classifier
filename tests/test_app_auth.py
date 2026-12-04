"""Tests for authentication session lifecycle, cookie persistence, and role page registry."""

import pytest
import streamlit as st

from skin_lesion.app.auth import (
    AUTH_KEY,
    PENDING_COOKIE_SCRIPT_KEY,
    SESSION_TOKEN_KEY,
    cookie_store,
    current_user,
    require_role,
    sign_in,
    sign_out,
)
from skin_lesion.persistence.connection import SQLiteConnectionManager
from skin_lesion.persistence.users import UserRepository


class _StopCalled(Exception):
    pass


@pytest.fixture(autouse=True)
def _reset_session(monkeypatch):
    st.session_state.clear()
    errors = []
    monkeypatch.setattr(st, "rerun", lambda: None, raising=False)
    monkeypatch.setattr(st, "error", lambda msg: errors.append(msg), raising=False)
    monkeypatch.setattr(st, "stop", lambda: (_ for _ in ()).throw(_StopCalled()), raising=False)
    st._recorded_errors = errors
    yield
    st.session_state.clear()


@pytest.fixture
def users_repo(tmp_path):
    mgr = SQLiteConnectionManager(tmp_path / "app_auth.db")
    mgr.initialize_schema()
    repo = UserRepository(mgr, hash_iterations=2_000)
    yield repo
    mgr.close()


def test_sign_in_wipes_previous_session_keys_and_queues_session_cookie(users_repo):
    doc = users_repo.register("dr_maya", "ClinicalPass#1", role="doctor", display_name="Dr. Maya")
    st.session_state["derma_analysis"] = {"case_id": "stale_case"}
    st.session_state["derma_prediction"] = {"digest": "stale_digest"}
    st.session_state["history_page_doctor"] = 3

    auth_cfg = {"cookie_name": "derma_session", "cookie_ttl_days": 7}
    sign_in(doc, users_repo, auth_cfg, rerun=False)

    assert "derma_analysis" not in st.session_state
    assert "derma_prediction" not in st.session_state
    assert "history_page_doctor" not in st.session_state
    assert AUTH_KEY in st.session_state
    assert SESSION_TOKEN_KEY in st.session_state
    assert "derma_session=" in st.session_state.get(PENDING_COOKIE_SCRIPT_KEY, "")

    active = current_user(users_repo, auth_cfg)
    assert active is not None
    assert active.user_id == doc.user_id
    assert active.role == "doctor"


def test_cookie_auto_restores_user_after_page_refresh_and_sign_out_revokes_it(users_repo, monkeypatch):
    rev = users_repo.register("ml_reviewer_1", "ReviewerPass#1", role="ml_reviewer")
    auth_cfg = {"cookie_name": "derma_session", "cookie_ttl_days": 7}
    sign_in(rev, users_repo, auth_cfg, rerun=False)
    token = st.session_state[SESSION_TOKEN_KEY]

    # Simulate browser page refresh: session_state is empty, but browser sends the cookie
    st.session_state.clear()
    monkeypatch.setattr(cookie_store, "get", lambda name: token if name == "derma_session" else None)

    restored = current_user(users_repo, auth_cfg)
    assert restored is not None
    assert restored.user_id == rev.user_id
    assert restored.role == "ml_reviewer"
    assert st.session_state[AUTH_KEY]["username"] == "ml_reviewer_1"

    # Now sign out: session state is wiped, DB token is revoked, and cookie expiry script queued
    sign_out(users_repo, auth_cfg, rerun=False)
    assert AUTH_KEY not in st.session_state
    assert users_repo.resolve_session(token) is None
    assert "Max-Age=0" in st.session_state.get(PENDING_COOKIE_SCRIPT_KEY, "")

    # Even if browser still sent the old token, current_user() now returns None
    st.session_state.clear()
    assert current_user(users_repo, auth_cfg) is None


def test_current_user_revalidates_session_token_on_every_rerun(users_repo):
    doc = users_repo.register("dr_revalidate", "ClinicalPass#1", role="doctor")
    auth_cfg = {"cookie_name": "derma_session", "cookie_ttl_days": 7}
    sign_in(doc, users_repo, auth_cfg, rerun=False)
    token = st.session_state[SESSION_TOKEN_KEY]

    assert current_user(users_repo, auth_cfg).user_id == doc.user_id
    assert users_repo.revoke_session(token)

    # A cached user object must not keep a revoked session authenticated.
    assert current_user(users_repo, auth_cfg) is None
    assert AUTH_KEY not in st.session_state


def test_current_user_does_not_trust_forged_streamlit_identity(users_repo):
    doc = users_repo.register("dr_forged", "ClinicalPass#1", role="doctor")
    st.session_state[AUTH_KEY] = {
        "user_id": doc.user_id,
        "username": doc.username,
        "role": "doctor",
    }

    assert current_user(users_repo, {"cookie_name": "derma_session"}) is None
    assert AUTH_KEY not in st.session_state


def test_require_role_blocks_unauthenticated_and_wrong_persona(users_repo):
    doc = users_repo.register("dr_guard", "ClinicalPass#1", role="doctor")

    with pytest.raises(_StopCalled):
        require_role(None, "doctor")
    assert any("Authentication required" in msg for msg in st._recorded_errors)

    st._recorded_errors.clear()
    with pytest.raises(_StopCalled):
        require_role(doc, "ml_reviewer")
    assert any("Access denied" in msg for msg in st._recorded_errors)

    assert require_role(doc, "doctor") == doc
    assert require_role(doc, "doctor", "ml_reviewer") == doc


def test_persona_page_registry_tailors_labels_by_role():
    # Validate PAGE_REGISTRY definitions for doctor vs ml_reviewer
    from skin_lesion.app.auth import ROLE_DISPLAY_LABELS

    assert "Doctor" in ROLE_DISPLAY_LABELS["doctor"]
    assert "ML Reviewer" in ROLE_DISPLAY_LABELS["ml_reviewer"]


def test_decision_policy_explain_parity_with_apply_decision_logic():
    import numpy as np
    from skin_lesion.inference.decision_policy import DecisionPolicy

    policy = DecisionPolicy()
    classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    global_thresh = 0.40
    risk_thresh = {"mel": 0.18, "bcc": 0.22, "akiec": 0.25}

    rng = np.random.default_rng(42)
    for _ in range(25):
        raw = rng.dirichlet(np.ones(len(classes)))
        probs = {classes[i]: float(raw[i]) for i in range(len(classes))}
        res = policy.apply_decision_logic(probs, global_thresh, risk_thresh)
        trace = policy.explain(probs, global_thresh, risk_thresh)

        assert trace["predicted_class"] == res.predicted_class
        assert trace["confidence"] == pytest.approx(res.confidence)
        assert trace["is_inconclusive"] == res.is_inconclusive
        assert trace["risk_flags"] == res.risk_flags
        # First rule is global confidence gate
        assert trace["rules"][0]["triggered"] == res.is_inconclusive
        # Subsequent rules correspond to high-risk thresholds
        triggered_risk = [
            r["target"] for r in trace["rules"][1:] if r["triggered"]
        ]
        assert triggered_risk == res.risk_flags


def test_plain_language_takeaway_templates():
    from skin_lesion.app.components import plain_language_takeaway

    # 1. Confident benign without high-risk flags
    t1 = plain_language_takeaway({
        "predicted_class": "nv",
        "confidence": 0.87,
        "inconclusive": False,
        "risk_flags": [],
    })
    assert "Melanocytic nevus (nv)" in t1
    assert "87.0%" in t1
    assert "No independent high-risk threshold" in t1
    assert "not a certified diagnostic device" in t1.lower()

    # 2. Inconclusive with high-risk melanoma escalation
    t2 = plain_language_takeaway({
        "predicted_class": "nv",
        "confidence": 0.31,
        "inconclusive": True,
        "risk_flags": ["mel"],
    })
    assert "INCONCLUSIVE" in t2
    assert "Melanoma" in t2
    assert "not a certified diagnostic device" in t2.lower()


def test_review_queue_csv_export_serializes_telemetry_without_image_data():
    from datetime import datetime, timezone
    from skin_lesion.app.pages.history import records_to_csv
    from skin_lesion.dataclasses import HistoryRecord

    rec = HistoryRecord(
        prediction_id="pred_csv_1",
        model_version="1.2.0",
        created_at=datetime(2026, 5, 1, 12, 0, tzinfo=timezone.utc),
        predicted_class="mel",
        confidence=0.8123,
        inconclusive=False,
        risk_flags=["mel", "akiec"],
        quality_gate_passed=True,
        probabilities={"mel": 0.8123, "nv": 0.1877},
        image_storage_key="secret_key.png",
        user_id="u1",
        owner_username="dr_alice",
        blur_score=31.45,
        config_hash="sha256_cfg",
        latency_ms=412.8,
        review_status="confirmed",
        reviewer_label="mel",
    )
    csv_text = records_to_csv([rec])
    lines = [line for line in csv_text.strip().splitlines() if line]
    assert len(lines) == 2
    assert "prediction_id,created_at_utc,owner_username" in lines[0]
    assert "pred_csv_1" in lines[1]
    assert "dr_alice" in lines[1]
    assert "mel|akiec" in lines[1]
    assert "confirmed" in lines[1]
    assert "secret_key.png" not in csv_text


def test_model_track_catalog_and_ensemble_prediction_service():
    from types import SimpleNamespace
    from skin_lesion.app.services import (
        EnsembleBundleMetadata,
        EnsemblePredictionService,
        get_available_tracks,
        load_all_track_evaluations,
        load_evaluation_report,
    )
    from PIL import Image
    from skin_lesion.dataclasses import PredictionResult
    from skin_lesion.inference.prediction_service import PredictionEvidence
    from skin_lesion.inference.quality_gate import QualityGate

    # Doctor sees curated 2 tracks; ML Reviewer sees all 4 tracks
    doc_tracks = [t.track_id for t in get_available_tracks("doctor")]
    rev_tracks = [t.track_id for t in get_available_tracks("ml_reviewer")]
    assert doc_tracks == ["ensemble", "lora"]
    assert rev_tracks == ["ensemble", "lora", "convnext", "baseline"]

    # Track-specific OOF report loading
    all_evals = load_all_track_evaluations()
    assert {"baseline", "lora", "convnext", "ensemble"} <= set(all_evals)
    assert load_evaluation_report("ensemble")["macro_f1"] > load_evaluation_report("baseline")["macro_f1"]

    # EnsemblePredictionService soft-voting and Jensen-Shannon divergence breakdown
    classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    vit_probs = {"akiec": 0.02, "bcc": 0.04, "bkl": 0.04, "df": 0.02, "mel": 0.56, "nv": 0.30, "vasc": 0.02}
    cnn_probs = {"akiec": 0.02, "bcc": 0.04, "bkl": 0.04, "df": 0.02, "mel": 0.28, "nv": 0.58, "vasc": 0.02}

    vit_result = PredictionResult(
        predicted_class="mel",
        confidence=0.56,
        class_probabilities=vit_probs,
        is_inconclusive=False,
        risk_flags=["mel"],
        model_version="0.1.0-lora",
        config_hash="vit_hash",
        quality_gate_passed=True,
        blur_score=48.0,
    )
    cnn_result = PredictionResult(
        predicted_class="nv",
        confidence=0.58,
        class_probabilities=cnn_probs,
        is_inconclusive=False,
        risk_flags=["mel"],
        model_version="0.1.0-convnext",
        config_hash="cnn_hash",
        quality_gate_passed=True,
        blur_score=48.0,
    )

    def _evidence(result):
        return PredictionEvidence(
            result=result,
            sanitized_image=Image.new("RGB", (8, 8), "white"),
            model_image=None,
            embedding=None,
            frame_id="test-frame",
        )

    vit_service = SimpleNamespace(
        quality_gate=QualityGate(),
        device="cpu",
        predict=lambda img, bypass_quality_gate=False: vit_result,
        predict_with_evidence=lambda img, bypass_quality_gate=False: _evidence(vit_result),
    )
    cnn_service = SimpleNamespace(
        quality_gate=QualityGate(),
        device="cpu",
        predict=lambda img, bypass_quality_gate=False: cnn_result,
        predict_with_evidence=lambda img, bypass_quality_gate=False: _evidence(cnn_result),
    )
    ens_bundle = EnsembleBundleMetadata(
        model_version="0.1.0-ensemble",
        config_hash="ens_hash",
        backbone_name="dinov2_vits14_lora+convnext_tiny",
        input_size=224,
        class_order=classes,
        preprocessing_config={},
        temperature=1.2,
        global_confidence_threshold=0.35,
        high_risk_thresholds={"mel": 0.20, "bcc": 0.20, "akiec": 0.20},
        metadata={},
        vit_weight=0.50,
        cnn_weight=0.50,
    )
    ens_service = EnsemblePredictionService(vit_service, cnn_service, ens_bundle)
    res = ens_service.predict(b"fake_bytes")

    # 0.5 * 0.56 + 0.5 * 0.28 = 0.42 (mel), 0.5 * 0.30 + 0.5 * 0.58 = 0.44 (nv)
    assert res.predicted_class == "nv"
    assert res.confidence == pytest.approx(0.44)
    assert "mel" in res.risk_flags  # p(mel) = 0.42 >= 0.20 independent high-risk alert
    assert res.model_version == "0.1.0-ensemble"
    assert ens_service.last_member_breakdown is not None
    assert ens_service.last_member_breakdown["top1_agreement"] is False
    assert ens_service.last_member_breakdown["js_divergence_bits"] > 0.0


def test_full_streamlit_apptest_walkthrough_across_personas_pages_and_tracks(tmp_path, monkeypatch):
    """Drives the actual Streamlit UI end-to-end across every persona, page, and model track."""
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    # Restore real Streamlit rerun/stop/error for full AppTest execution
    monkeypatch.undo()
    monkeypatch.setenv("DERMAAI_DB_PATH", str(tmp_path / "apptest_e2e.db"))
    app_script = Path(__file__).resolve().parents[1] / "src" / "skin_lesion" / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_script), default_timeout=30)
    at.run()
    assert len(at.exception) == 0, [e.message for e in at.exception]

    # 1. Enter as Demo Doctor and walk every doctor page and clinical engine track
    doc_btn = next(b for b in at.button if "Demo Doctor" in b.label)
    doc_btn.click().run()
    assert len(at.exception) == 0, [e.message for e in at.exception]

    for track_id in ("ensemble", "lora"):
        at.sidebar.selectbox[0].select(track_id).run()
        assert len(at.exception) == 0, (track_id, [e.message for e in at.exception])
        for page_id in ("triage", "cases", "evidence", "model_card"):
            at.sidebar.radio[0].set_value(page_id).run()
            assert len(at.exception) == 0, ("doctor", track_id, page_id, [e.message for e in at.exception])

    # 2. Sign out and enter as Demo ML Reviewer
    sign_out_btn = next(b for b in at.button if "Sign out" in b.label)
    sign_out_btn.click().run()
    assert len(at.exception) == 0, [e.message for e in at.exception]

    rev_btn = next(b for b in at.button if "Demo ML Reviewer" in b.label)
    rev_btn.click().run()
    assert len(at.exception) == 0, [e.message for e in at.exception]

    # 3. Walk all 4 model tracks across all 4 ML Reviewer pages
    for track_id in ("ensemble", "lora", "convnext", "baseline"):
        at.sidebar.selectbox[0].select(track_id).run()
        assert len(at.exception) == 0, (track_id, [e.message for e in at.exception])
        for page_id in ("triage", "cases", "evidence", "model_card"):
            at.sidebar.radio[0].set_value(page_id).run()
            assert len(at.exception) == 0, ("ml_reviewer", track_id, page_id, [e.message for e in at.exception])
