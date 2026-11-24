from datetime import datetime, timezone

from PIL import Image

from skin_lesion.app.context import analysis_view
from skin_lesion.dataclasses import HistoryRecord, PredictionResult


def test_upload_context_normalizes_real_prediction_without_global_metric_claims():
    result = PredictionResult(
        predicted_class="nv", confidence=.62,
        class_probabilities={"akiec": .02, "bcc": .08, "bkl": .1, "df": .02, "mel": .12, "nv": .62, "vasc": .04},
        is_inconclusive=False, risk_flags=["mel"], model_version="test-v1",
        config_hash="hash", quality_gate_passed=True, blur_score=95.6,
    )
    view = analysis_view({"source": "upload", "result": result, "image": Image.new("RGB", (16, 16)), "elapsed": .45, "case_id": None})
    assert view["source"] == "Current upload"
    assert view["predicted_class"] == "nv" and view["confidence"] == .62
    assert view["risk_flags"] == ["mel"]
    assert view["probabilities"] == result.class_probabilities
    assert view["blur_score"] == 95.6 and view["elapsed"] == .45


def test_saved_case_context_uses_persisted_probabilities_and_image_metadata():
    now = datetime.now(timezone.utc)
    record = HistoryRecord(
        prediction_id="case-123", model_version="v1", created_at=now,
        predicted_class="mel", confidence=.7, inconclusive=True, risk_flags=["mel"],
        quality_gate_passed=True, probabilities={"mel": .7, "nv": .3},
    )
    image = Image.new("RGB", (20, 20))
    view = analysis_view({"source": "history", "record": record, "image": image})
    assert view["source"] == "Saved case"
    assert view["case_id"] == "case-123"
    assert view["probabilities"] == record.probabilities
    assert view["inconclusive"] and view["elapsed"] is None
    assert view["image"] is image
