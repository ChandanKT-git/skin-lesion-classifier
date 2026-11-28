"""Service-level integration coverage for the dashboard's upload-to-history contract."""
import io

import numpy as np
import pytest
from PIL import Image

from skin_lesion.dataclasses import PredictionResult
from skin_lesion.exceptions import AuthorizationError, QualityGateError
from skin_lesion.inference.quality_gate import QualityGate
from skin_lesion.persistence.connection import SQLiteConnectionManager
from skin_lesion.persistence.history import HistoryManager
from skin_lesion.persistence.image_store import ImageStore
from skin_lesion.persistence.repository import PredictionRepository
from skin_lesion.persistence.users import UserRepository


def _image_bytes(size=(256,256)):
    rng=np.random.default_rng(8)
    pixels=rng.integers(0,256,(*size,3),dtype=np.uint8)
    image=Image.fromarray(pixels,"RGB")
    output=io.BytesIO(); image.save(output,format="PNG")
    return output.getvalue(),image


def _result(probs=None):
    probs=probs or {"akiec":.02,"bcc":.08,"bkl":.1,"df":.02,"mel":.12,"nv":.62,"vasc":.04}
    return PredictionResult(predicted_class=max(probs,key=probs.get),confidence=max(probs.values()),class_probabilities=probs,is_inconclusive=False,risk_flags=[c for c,t in {"mel":.1,"bcc":.05,"akiec":.6}.items() if probs[c]>=t],model_version="test-v1",config_hash="test-hash")


@pytest.fixture
def history(tmp_path):
    db=SQLiteConnectionManager(tmp_path/"history.db")
    db.initialize_schema()
    repository=PredictionRepository(db)
    repository.register_model_version({"model_version":"test-v1","backbone_id":"test","config_hash":"test-hash","bundle_path":"mock.bundle","temperature":1.0})
    manager=HistoryManager(repository,ImageStore(tmp_path/"images"),retention_days=90)
    yield manager
    db.close()


def test_upload_validation_and_probability_contract():
    payload,_=_image_bytes()
    gate=QualityGate(blur_threshold=1,min_width=224,min_height=224)
    passed, reason, sanitized, _ = gate.validate(payload)
    assert passed and reason is None and sanitized is not None
    assert set(_result().class_probabilities)=={"akiec","bcc","bkl","df","mel","nv","vasc"}
    rejected, _, _, _ = gate.validate(b"not an image")
    assert not rejected


def test_prediction_service_workflow_and_independent_risk_flags():
    """A lightweight model double exercises orchestration without pretrained weights."""
    torch = pytest.importorskip("torch")
    from skin_lesion.inference.prediction_service import PredictionService
    from skin_lesion.model.bundle import ModelBundle

    class Model(torch.nn.Module):
        def forward(self,x):
            return torch.tensor([[0.,0.,0.,0.,1.,3.,0.]],device=x.device)
    class FakeBundle(ModelBundle):
        def get_model(self,device="cpu",pretrained=False): return Model().to(device)
    payload,_=_image_bytes()
    bundle=FakeBundle(state_dict={},model_version="test",config_hash="hash",class_order=["akiec","bcc","bkl","df","mel","nv","vasc"],high_risk_thresholds={"mel":.01,"bcc":.99,"akiec":.99},global_confidence_threshold=.01)
    service=PredictionService(bundle,quality_gate=QualityGate(blur_threshold=1,min_width=224,min_height=224),device="cpu")
    result=service.predict(payload)
    assert result.predicted_class=="nv"
    assert "mel" in result.risk_flags
    assert len(result.class_probabilities)==7


def test_borderline_image_passes_gate_and_reaches_calibrated_prediction():
    """Exercise gate → preprocessing → mocked DINO head → calibration → risk policy."""
    cv2 = pytest.importorskip("cv2")
    torch = pytest.importorskip("torch")
    from skin_lesion.inference.prediction_service import PredictionService
    from skin_lesion.model.bundle import ModelBundle

    class Model(torch.nn.Module):
        def forward(self, image_tensor):
            assert tuple(image_tensor.shape) == (1, 3, 224, 224)
            return torch.tensor([[0., 0., 0., 0., 1., 3., 0.]], device=image_tensor.device)

    class FakeBundle(ModelBundle):
        def get_model(self, device="cpu", pretrained=False):
            return Model().to(device)

    rng = np.random.default_rng(42)
    source = rng.integers(0, 256, (450, 600, 3), dtype=np.uint8)
    borderline = cv2.GaussianBlur(source, (0, 0), 1.22)
    out = io.BytesIO(); Image.fromarray(borderline, "RGB").save(out, format="PNG")
    bundle = FakeBundle(
        state_dict={}, model_version="test", config_hash="hash",
        class_order=["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"],
        temperature=1.2, global_confidence_threshold=.99,
        high_risk_thresholds={"mel": .01, "bcc": .99, "akiec": .99},
    )
    service = PredictionService(bundle, quality_gate=QualityGate(), device="cpu")
    result = service.predict(out.getvalue())
    assert 20 <= result.blur_score < 100
    assert result.quality_gate_passed
    assert result.predicted_class == "nv"
    assert result.is_inconclusive
    assert "mel" in result.risk_flags
    assert len(result.class_probabilities) == 7
    assert sum(result.class_probabilities.values()) == pytest.approx(1.0)


def test_inconclusive_consent_persistence_retrieval_deletion_and_cleanup(history,tmp_path):
    payload,image=_image_bytes()
    assert QualityGate(blur_threshold=1).validate(payload)[0]
    inconclusive=_result()
    inconclusive.is_inconclusive=True
    assert history.save_prediction(inconclusive,image,consent_given=False) is None
    assert history.count_history()==0 and not list((tmp_path/"images").glob("*.png"))
    record=history.save_prediction(inconclusive,image,consent_given=True)
    assert record is not None and record.inconclusive
    assert history.count_history()==1
    assert history.list_history(class_filter=record.predicted_class,limit=1)[0].probabilities==inconclusive.class_probabilities
    assert history.count_history(max_confidence=.7)==1
    assert history.count_history(max_confidence=.5)==0
    assert history.count_history(risk_only=True)==1
    assert history.load_image(record).size==image.size
    key=record.image_storage_key
    assert history.delete_record(record.prediction_id)
    assert history.count_history()==0
    assert not history.image_store.exists(key)


def test_e2e_dual_persona_triage_clinical_note_ml_review_and_audit_trail(history):
    """End-to-end workflow across Doctor and ML Reviewer personas."""
    users = UserRepository(history.repository.db, hash_iterations=2_000)
    demos = users.ensure_demo_users()
    doctor = users.login_demo("doctor")
    reviewer = users.login_demo("ml_reviewer")
    assert doctor.user_id == demos["doctor"].user_id
    assert reviewer.user_id == demos["ml_reviewer"].user_id

    payload, image = _image_bytes()
    gate_res = QualityGate(blur_threshold=1.0).validate(payload)
    assert gate_res.passed

    pred = _result()
    pred.blur_score = float(gate_res.blur_score)

    # 1. Doctor saves case with consent and an initial clinical note
    saved = history.save_prediction(
        pred,
        image,
        consent_given=True,
        actor=doctor,
        latency_s=0.38,
        clinical_note="Pigmented lesion with asymmetric border; scheduling excisional biopsy.",
    )
    assert saved is not None
    assert saved.user_id == doctor.user_id
    assert saved.owner_username == "demo_doctor"

    # 2. Doctor appends follow-up note and views case
    history.record_view(saved.prediction_id, actor=doctor, surface="my_case_history")
    history.add_clinical_note(doctor, saved.prediction_id, "Patient consented to biopsy next Tuesday.")

    # 3. ML Reviewer inspects queue, filters for unreviewed, and submits adjudication review
    unreviewed = history.list_history(actor=reviewer, review_status="unreviewed")
    assert [r.prediction_id for r in unreviewed] == [saved.prediction_id]

    history.record_view(saved.prediction_id, actor=reviewer, surface="ml_review_queue")
    review = history.submit_review(
        actor=reviewer,
        prediction_id=saved.prediction_id,
        review_status="confirmed",
        reviewer_label="mel",
        failure_mode_tags=["mel_nv_confusion"],
        failure_mode_notes="Independent melanoma risk flag fired appropriately despite top-1 nv.",
    )
    assert review.review_status == "confirmed"
    assert review.reviewer_label == "mel"

    # 4. Verify role-scoped visibility and audit attribution
    doc_view = history.get_case(saved.prediction_id, actor=doctor)
    assert doc_view is not None
    assert doc_view.review_status is None  # D4: ML verdict hidden from doctor

    rev_view = history.get_case(saved.prediction_id, actor=reviewer)
    assert rev_view is not None
    assert rev_view.review_status == "confirmed"
    assert rev_view.reviewer_label == "mel"

    events = history.list_audit_events(saved.prediction_id, actor=reviewer)
    assert [e["event_type"] for e in events] == [
        "saved",
        "note_added",
        "viewed",
        "note_added",
        "viewed",
        "review_submitted",
    ]

    # 5. Reviewer cannot delete doctor's case; owning doctor can delete
    with pytest.raises(AuthorizationError):
        history.delete_record(saved.prediction_id, actor=reviewer)
    assert history.delete_record(saved.prediction_id, actor=doctor) is True
    assert history.count_history(actor=reviewer) == 0

