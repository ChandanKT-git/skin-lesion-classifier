"""Tests for role-scoped HistoryManager, actor attribution, clinical notes, and ML reviews."""

import numpy as np
from PIL import Image
import pytest

from skin_lesion.dataclasses import PredictionResult
from skin_lesion.exceptions import AuthorizationError, PersistenceError
from skin_lesion.persistence.connection import SQLiteConnectionManager
from skin_lesion.persistence.history import HistoryManager
from skin_lesion.persistence.image_store import ImageStore
from skin_lesion.persistence.repository import PredictionRepository
from skin_lesion.persistence.users import UserRepository


def _make_result(
    predicted_class: str = "mel",
    confidence: float = 0.84,
    inconclusive: bool = False,
    risk_flags=None,
    model_version: str = "1.0.0",
    blur_score: float = 42.5,
) -> PredictionResult:
    probs = {c: 0.02 for c in ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")}
    probs[predicted_class] = confidence
    return PredictionResult(
        predicted_class=predicted_class,
        confidence=confidence,
        class_probabilities=probs,
        is_inconclusive=inconclusive,
        risk_flags=list(risk_flags or []),
        model_version=model_version,
        config_hash="cfg_hash_abc123",
        quality_gate_passed=True,
        blur_score=blur_score,
    )


def _sample_image() -> Image.Image:
    arr = np.full((64, 64, 3), 128, dtype=np.uint8)
    return Image.fromarray(arr, mode="RGB")


@pytest.fixture
def env(tmp_path):
    mgr = SQLiteConnectionManager(tmp_path / "role_scoped.db")
    mgr.initialize_schema()
    repo = PredictionRepository(mgr)
    repo.register_model_version({
        "model_version": "1.0.0",
        "backbone_id": "dinov2_vits14",
        "config_hash": "cfg_hash_abc123",
        "bundle_path": "bundle_v1.pth",
        "temperature": 1.15,
    })
    repo.register_model_version({
        "model_version": "2.0.0",
        "backbone_id": "dinov2_vits14_lora",
        "config_hash": "cfg_hash_def456",
        "bundle_path": "bundle_v2.pth",
        "temperature": 1.05,
    })
    users = UserRepository(mgr, hash_iterations=2_000)
    history = HistoryManager(repo, ImageStore(tmp_path / "imgs"), retention_days=90)
    doc_a = users.register("dr_alice", "DoctorPass#1", role="doctor", display_name="Dr. Alice")
    doc_b = users.register("dr_bob", "DoctorPass#2", role="doctor", display_name="Dr. Bob")
    rev = users.register("ml_carol", "ReviewerPass#1", role="ml_reviewer", display_name="Carol ML")
    yield {"mgr": mgr, "repo": repo, "users": users, "history": history, "doc_a": doc_a, "doc_b": doc_b, "rev": rev}
    mgr.close()


def test_doctor_isolation_and_scoped_summary_counts(env):
    history = env["history"]
    doc_a, doc_b, rev = env["doc_a"], env["doc_b"], env["rev"]

    rec_a1 = history.save_prediction(
        _make_result("mel", 0.88, risk_flags=["mel"]),
        _sample_image(),
        consent_given=True,
        actor=doc_a,
        latency_s=0.42,
        clinical_note="Asymmetric pigmented lesion on left forearm; refer for biopsy.",
    )
    rec_a2 = history.save_prediction(
        _make_result("nv", 0.31, inconclusive=True),
        _sample_image(),
        consent_given=True,
        actor=doc_a,
        latency_s=0.35,
    )
    rec_b1 = history.save_prediction(
        _make_result("bcc", 0.79, risk_flags=["bcc"], model_version="2.0.0"),
        _sample_image(),
        consent_given=True,
        actor=doc_b,
        latency_s=0.50,
    )
    assert rec_a1 is not None and rec_a2 is not None and rec_b1 is not None

    # Doctor A sees only their 2 cases
    list_a = history.list_history(actor=doc_a)
    assert {r.prediction_id for r in list_a} == {rec_a1.prediction_id, rec_a2.prediction_id}
    assert history.count_history(actor=doc_a) == 2
    counts_a = history.summary_counts(actor=doc_a)
    assert counts_a["total"] == 2
    assert counts_a["high_risk"] == 1
    assert counts_a["inconclusive"] == 1
    assert "by_review_status" not in counts_a

    # Doctor B sees only their 1 case and cannot access Doctor A's case
    list_b = history.list_history(actor=doc_b)
    assert [r.prediction_id for r in list_b] == [rec_b1.prediction_id]
    assert history.get_case(rec_a1.prediction_id, actor=doc_b) is None
    with pytest.raises(AuthorizationError):
        history.record_view(rec_a1.prediction_id, actor=doc_b)
    with pytest.raises(AuthorizationError):
        history.delete_record(rec_a1.prediction_id, actor=doc_b)
    with pytest.raises(AuthorizationError):
        history.add_clinical_note(doc_b, rec_a1.prediction_id, "Trying to edit A's case")
    with pytest.raises(AuthorizationError):
        history.list_history(actor=doc_b, owner_username="dr_alice")

    # ML Reviewer sees all 3 cases and full review counts
    list_rev = history.list_history(actor=rev)
    assert len(list_rev) == 3
    counts_rev = history.summary_counts(actor=rev)
    assert counts_rev["total"] == 3
    assert counts_rev["unreviewed"] == 3


def test_clinical_notes_and_ml_reviews_append_without_mutating_prediction_or_leaking_to_doctor(env):
    history = env["history"]
    doc_a, rev = env["doc_a"], env["rev"]

    rec = history.save_prediction(
        _make_result("mel", 0.81, risk_flags=["mel"], blur_score=28.0),
        _sample_image(),
        consent_given=True,
        actor=doc_a,
        latency_s=0.61,
        clinical_note="Initial intake note.",
    )
    assert rec is not None

    # Follow-up clinical note by owning doctor
    note2 = history.add_clinical_note(doc_a, rec.prediction_id, "Dermoscopy shows atypical network.")
    assert note2.review_kind == "clinical_note"
    assert note2.author_username == "dr_alice"

    # Doctor cannot submit ML review; Reviewer cannot add clinical note or delete doctor's case
    with pytest.raises(AuthorizationError):
        history.submit_review(doc_a, rec.prediction_id, review_status="confirmed")
    with pytest.raises(AuthorizationError):
        history.add_clinical_note(rev, rec.prediction_id, "Reviewer trying clinical note")
    with pytest.raises(AuthorizationError):
        history.delete_record(rec.prediction_id, actor=rev)

    # ML Reviewer submits two sequential reviews; latest review status wins
    r1 = history.submit_review(
        rev,
        rec.prediction_id,
        review_status="uncertain",
        reviewer_label="indeterminate",
        failure_mode_tags=["borderline_focus"],
        failure_mode_notes="Needs histopathology confirmation.",
    )
    assert r1.review_status == "uncertain"

    r2 = history.submit_review(
        rev,
        rec.prediction_id,
        review_status="disagree",
        reviewer_label="nv",
        failure_mode_tags=["mel_nv_confusion", "hair_occlusion"],
        failure_mode_notes="Benign dysplastic nevus with hair artifact.",
    )
    assert r2.review_status == "disagree"

    # Reviewer view reflects latest review status and original prediction remains untouched
    rev_case = history.get_case(rec.prediction_id, actor=rev)
    assert rev_case is not None
    assert rev_case.predicted_class == "mel"
    assert rev_case.review_status == "disagree"
    assert rev_case.reviewer_label == "nv"
    assert rev_case.clinical_note_preview == "Dermoscopy shows atypical network."
    assert rev_case.blur_score == pytest.approx(28.0)
    assert rev_case.latency_ms == pytest.approx(610.0)

    # Per D4: Doctor view strips ML review verdicts and hides review_submitted events
    doc_case = history.get_case(rec.prediction_id, actor=doc_a)
    assert doc_case is not None
    assert doc_case.review_status is None
    assert doc_case.reviewer_label is None
    doc_reviews = history.list_reviews(rec.prediction_id, actor=doc_a)
    assert all(rv.review_kind == "clinical_note" for rv in doc_reviews)
    assert len(doc_reviews) == 2

    doc_audits = history.list_audit_events(rec.prediction_id, actor=doc_a)
    assert all(e["event_type"] != "review_submitted" for e in doc_audits)

    rev_audits = history.list_audit_events(rec.prediction_id, actor=rev)
    event_types = [e["event_type"] for e in rev_audits]
    assert event_types == ["saved", "note_added", "note_added", "review_submitted", "review_submitted"]
    assert all(e["actor_user_id"] is not None and e["actor_role"] in ("doctor", "ml_reviewer") for e in rev_audits)


def test_reviewer_queue_filters_and_analytics(env):
    history = env["history"]
    doc_a, doc_b, rev = env["doc_a"], env["doc_b"], env["rev"]

    c1 = history.save_prediction(
        _make_result("mel", 0.85, risk_flags=["mel", "akiec"], model_version="1.0.0", blur_score=24.0),
        _sample_image(),
        consent_given=True,
        actor=doc_a,
    )
    c2 = history.save_prediction(
        _make_result("nv", 0.30, inconclusive=True, model_version="2.0.0", blur_score=55.0),
        _sample_image(),
        consent_given=True,
        actor=doc_b,
    )
    assert c1 is not None and c2 is not None
    history.submit_review(
        rev,
        c1.prediction_id,
        review_status="confirmed",
        reviewer_label="mel",
        failure_mode_tags=["borderline_focus"],
    )

    assert [r.prediction_id for r in history.list_history(actor=rev, review_status="unreviewed")] == [c2.prediction_id]
    assert [r.prediction_id for r in history.list_history(actor=rev, review_status="confirmed")] == [c1.prediction_id]
    assert [r.prediction_id for r in history.list_history(actor=rev, risk_flag="akiec")] == [c1.prediction_id]
    assert [r.prediction_id for r in history.list_history(actor=rev, model_version="2.0.0")] == [c2.prediction_id]
    assert [r.prediction_id for r in history.list_history(actor=rev, owner_username="dr_bob")] == [c2.prediction_id]
    assert [r.prediction_id for r in history.list_history(actor=rev, quality_warning=True)] == [c1.prediction_id]

    # Priority sort places unreviewed cases ahead of reviewed cases
    prioritized = history.list_history(actor=rev, priority_sort=True)
    assert [r.prediction_id for r in prioritized] == [c2.prediction_id, c1.prediction_id]

    analytics = history.repository.review_analytics()
    assert analytics["total_cases"] == 2
    assert analytics["by_review_status"] == {"confirmed": 1, "unreviewed": 1}
    assert analytics["label_agreement_rate"] == pytest.approx(1.0)
    assert analytics["failure_mode_tag_counts"] == {"borderline_focus": 1}


def test_atomic_save_with_invalid_note_cleans_up_image_and_leaves_no_prediction(env):
    history = env["history"]
    doc_a = env["doc_a"]
    too_long_note = "x" * 4005

    with pytest.raises(PersistenceError, match="4000"):
        history.save_prediction(
            _make_result("mel", 0.85),
            _sample_image(),
            consent_given=True,
            actor=doc_a,
            clinical_note=too_long_note,
        )

    assert history.count_history(actor=doc_a) == 0
    assert history.image_store.list_keys() == set()
