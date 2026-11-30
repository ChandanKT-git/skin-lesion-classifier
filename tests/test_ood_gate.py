"""Unit and API integration tests for the Out-of-Distribution (OOD) dermoscopy domain gate."""
from __future__ import annotations

import io

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image, ImageDraw

from skin_lesion.api.main import create_app
from skin_lesion.dataclasses import PredictionResult
from skin_lesion.inference.ood_gate import DEFAULT_OOD_SIMILARITY_THRESHOLD, check_dermoscopy_domain
from skin_lesion.inference.visual_rag import VisualRAGIndex, l2_normalize
from skin_lesion.persistence.history import build_persistence

ORIGIN = {"Origin": "http://localhost:3000"}


def _synthetic_rag_index(dim: int = 384) -> VisualRAGIndex:
    rng = np.random.default_rng(123)
    base = np.zeros((10, dim), dtype=np.float32)
    base[:, 0] = 1.0
    base += 0.08 * rng.standard_normal((10, dim)).astype(np.float32)
    return VisualRAGIndex(
        embeddings=l2_normalize(base),
        image_ids=[f"ISIC_{i:07d}" for i in range(10)],
        lesion_ids=[f"HAM_{i:07d}" for i in range(10)],
        dx=["nv", "mel", "bkl", "bcc", "akiec", "nv", "mel", "df", "vasc", "nv"],
    )


def _png_bytes(size: int = 256) -> bytes:
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    for x in range(0, size, 4):
        color = "black" if (x // 4) % 2 else "white"
        draw.rectangle((x, 0, min(x + 2, size), size), fill=color)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def test_ood_gate_rejects_orthogonal_embeddings_and_accepts_in_domain():
    rag = _synthetic_rag_index()

    # In-domain vector aligned with the dermoscopy manifold
    in_domain_vec = np.zeros(384, dtype=np.float32)
    in_domain_vec[0] = 1.0
    in_res = check_dermoscopy_domain(in_domain_vec, rag, threshold=DEFAULT_OOD_SIMILARITY_THRESHOLD)
    assert in_res is not None
    assert in_res.is_in_domain is True
    assert in_res.top_similarity >= DEFAULT_OOD_SIMILARITY_THRESHOLD
    assert in_res.reason is None

    # Out-of-distribution vector (e.g., cat/dog/landscape orthogonal to skin lesions)
    ood_vec = np.zeros(384, dtype=np.float32)
    ood_vec[1] = 1.0
    ood_res = check_dermoscopy_domain(ood_vec, rag, threshold=DEFAULT_OOD_SIMILARITY_THRESHOLD)
    assert ood_res is not None
    assert ood_res.is_in_domain is False
    assert ood_res.top_similarity < DEFAULT_OOD_SIMILARITY_THRESHOLD
    assert ood_res.reason is not None
    assert "Non-dermoscopic" in ood_res.reason

    # Fail-open when RAG index or embedding is absent
    assert check_dermoscopy_domain(None, rag) is None
    assert check_dermoscopy_domain(in_domain_vec, None) is None


def test_api_rejects_ood_image_with_422_and_does_not_save_to_db(tmp_path, monkeypatch):
    db_path = tmp_path / "ood-api.sqlite3"
    config = {
        "persistence": {
            "database_path": str(db_path),
            "image_storage_dir": str(tmp_path / "images"),
            "retention_days": 90,
        },
        "auth": {
            "demo_accounts_enabled": True,
            "self_registration_enabled": True,
            "self_registration_roles": ["doctor", "ml_reviewer"],
            "password_min_length": 8,
            "pbkdf2_iterations": 1000,
            "max_failed_attempts": 5,
            "lockout_window_seconds": 300,
            "cookie_name": "derma_session",
            "cookie_ttl_days": 7,
        },
        "quality_gate": {
            "blur_threshold": 20.0,
            "blur_warning_threshold": 35.0,
            "min_resolution": [224, 224],
            "supported_formats": ["JPEG", "PNG"],
            "ood_similarity_threshold": 0.45,
        },
    }
    services = build_persistence(config["persistence"], config["auth"], tmp_path)
    rag = _synthetic_rag_index()
    monkeypatch.setattr("skin_lesion.app.services.get_visual_rag_index", lambda: rag)

    ood_vec = np.zeros(384, dtype=np.float32)
    ood_vec[1] = 1.0  # orthogonal -> similarity ~ 0.0 < 0.45

    class FakeOODService:
        model_bundle = None
        last_member_breakdown = None
        last_embedding = ood_vec

        def predict(self, payload):
            return PredictionResult(
                predicted_class="mel",
                confidence=0.81,
                class_probabilities={"mel": 0.81, "nv": 0.19},
                is_inconclusive=False,
                risk_flags=["mel"],
                model_version="test-v1",
                config_hash="test-config",
                quality_gate_passed=True,
                blur_score=180.0,
            )

    app = create_app(
        persistence_services=services,
        prediction_service_factory=lambda **_: FakeOODService(),
        settings=config,
    )
    client = TestClient(app)
    doctor = services.users.register("doctor.ood", "secure-passphrase", "doctor")
    client.cookies.set("derma_session", services.users.create_session(doctor.user_id))

    resp = client.post(
        "/api/predictions/analyze",
        headers={
            **ORIGIN,
            "Content-Type": "image/png",
            "X-DermaAI-Track": "lora",
            "X-DermaAI-Save-Consent": "true",
        },
        content=_png_bytes(),
    )
    assert resp.status_code == 422
    detail = resp.json()["detail"]
    assert detail["ood_rejected"] is True
    assert "Non-dermoscopic" in detail["message"]
    # Ensure rejected OOD upload was NOT persisted even though consent header was true
    assert services.history.count_history(actor=doctor) == 0
