"""Integration tests for Copilot FastAPI endpoints, SSE streaming, RBAC, and consent persistence."""
from __future__ import annotations

import io
import json

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from skin_lesion.api.main import create_app
from skin_lesion.copilot.providers import NullFallbackProvider, VLMGenerationResult
from skin_lesion.copilot.service import CopilotService
from skin_lesion.dataclasses import PredictionResult
from skin_lesion.persistence.history import build_persistence

ORIGIN = {"Origin": "http://localhost:3000"}


def _png_bytes(size: int = 256) -> bytes:
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    for x in range(0, size, 4):
        color = "black" if (x // 4) % 2 else "white"
        draw.rectangle((x, 0, min(x + 2, size), size), fill=color)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


class _StubPredictionService:
    last_embedding = None
    last_member_breakdown = {
        "vit_track": "DINOv2-LoRA",
        "cnn_track": "ConvNeXt-Tiny",
        "vit_weight": 0.5,
        "cnn_weight": 0.5,
        "vit_predicted_class": "mel",
        "vit_confidence": 0.64,
        "vit_probabilities": {"mel": 0.64, "nv": 0.36},
        "cnn_predicted_class": "nv",
        "cnn_confidence": 0.70,
        "cnn_probabilities": {"nv": 0.70, "mel": 0.30},
        "top1_agreement": False,
        "js_divergence_bits": 0.21,
    }

    def predict(self, payload: bytes) -> PredictionResult:
        return PredictionResult(
            predicted_class="nv",
            confidence=0.53,
            class_probabilities={
                "nv": 0.53,
                "mel": 0.47,
                "bkl": 0.0,
                "bcc": 0.0,
                "akiec": 0.0,
                "df": 0.0,
                "vasc": 0.0,
            },
            is_inconclusive=False,
            risk_flags=["mel"],
            model_version="0.1.0-ensemble",
            config_hash="hash-ens",
            quality_gate_passed=True,
            blur_score=65.0,
        )


def _client(tmp_path, monkeypatch, *, copilot_factory=None):
    db_path = tmp_path / "copilot-api.sqlite3"
    monkeypatch.setenv("DERMAAI_DB_PATH", str(db_path))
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
        },
        "copilot": {
            "enabled": True,
            "auto_trigger": True,
            "provider": "fallback",
            "timeout_seconds": 5.0,
            "max_retries": 1,
            "stream_enabled": True,
            "include_image_crop": True,
            "js_conflict_threshold": 0.12,
        },
    }
    services = build_persistence(config["persistence"], config["auth"], tmp_path)
    services.history.repository.register_model_version(
        {
            "model_version": "0.1.0-ensemble",
            "backbone_id": "dinov2_vits14_lora+convnext_tiny",
            "config_hash": "hash-ens",
            "bundle_path": "stub.pth",
            "temperature": 1.0,
        }
    )
    app = create_app(
        persistence_services=services,
        prediction_service_factory=lambda track_id="ensemble": _StubPredictionService(),
        copilot_service_factory=copilot_factory or (lambda cfg: CopilotService(config=cfg, provider=NullFallbackProvider())),
        settings=config,
    )
    return TestClient(app), services


def test_copilot_analyze_stream_rbac_and_consent_persistence(tmp_path, monkeypatch):
    client, services = _client(tmp_path, monkeypatch)

    # Register doctor A
    reg = client.post(
        "/api/auth/register",
        headers=ORIGIN,
        json={"username": "doc.alpha", "password": "secure-passphrase", "role": "doctor"},
    )
    assert reg.status_code == 201

    # Analyze unconsented image
    analyze = client.post(
        "/api/predictions/analyze",
        headers={
            **ORIGIN,
            "Content-Type": "image/png",
            "x-dermaai-track": "ensemble",
            "x-dermaai-save-consent": "false",
            "x-dermaai-clinical-note": "Left forearm 6mm changing lesion",
        },
        content=_png_bytes(),
    )
    assert analyze.status_code == 200
    analysis_data = analyze.json()
    analysis_id = analysis_data["analysis_id"]
    assert analysis_id
    assert "copilot_meta" in analysis_data

    # Doctor cannot request ml_reviewer persona
    cop_resp = client.post(
        "/api/copilot/analyze",
        headers=ORIGIN,
        json={"analysis_id": analysis_id, "persona": "ml_reviewer"},
    )
    assert cop_resp.status_code == 200
    report = cop_resp.json()["report"]
    assert report["persona"] == "doctor"
    assert report["policy_verification"]["passed"] is True
    assert report["structured"]["urgency_tier"] == "urgent_dermatology_referral"

    # Stream endpoint works and returns SSE events
    stream_resp = client.post(
        "/api/copilot/stream",
        headers=ORIGIN,
        json={"analysis_id": analysis_id},
    )
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    assert "event: stage" in stream_resp.text
    assert "event: delta" in stream_resp.text
    assert "event: complete" in stream_resp.text

    # Before saving, DB has 0 copilot_reports
    conn = services.db.get_connection()
    assert conn.execute("SELECT COUNT(*) FROM copilot_reports").fetchone()[0] == 0

    # Save with explicit consent -> copilot report persists atomically
    save_resp = client.post(
        f"/api/predictions/{analysis_id}/save",
        headers=ORIGIN,
        json={"clinical_note": "Confirmed referral"},
    )
    assert save_resp.status_code == 200
    prediction_id = save_resp.json()["saved_case"]["prediction_id"]
    assert conn.execute("SELECT COUNT(*) FROM copilot_reports WHERE prediction_id = ?", (prediction_id,)).fetchone()[0] == 1

    # Fetch stored copilot report
    fetched = client.get(f"/api/cases/{prediction_id}/copilot")
    assert fetched.status_code == 200
    assert fetched.json()["report"]["report_id"] == report["report_id"] or fetched.json()["report"]["persona"] == "doctor"

    # Switch to doctor B -> cannot access doctor A's saved case or copilot
    client.post("/api/auth/logout", headers=ORIGIN)
    client.post(
        "/api/auth/register",
        headers=ORIGIN,
        json={"username": "doc.beta", "password": "secure-passphrase", "role": "doctor"},
    )
    forbidden_case = client.get(f"/api/cases/{prediction_id}/copilot")
    assert forbidden_case.status_code == 404
    forbidden_gen = client.post(
        "/api/copilot/analyze",
        headers=ORIGIN,
        json={"prediction_id": prediction_id},
    )
    assert forbidden_gen.status_code == 404


def test_copilot_stream_reviewer_mode_with_mocked_vlm(tmp_path, monkeypatch):
    valid_vlm_json = json.dumps(
        {
            "urgency_tier": "urgent_dermatology_referral",
            "headline": "Urgent referral: MEL high-risk alert at 47.0% with ViT-vs-CNN conflict.",
            "abcde_observations": {
                "asymmetry": "Asymmetric border pigmentation.",
                "border": "Irregular superior-left border.",
                "color": "Multi-shade brown and dark foci.",
                "diameter_or_structures": "Focal pigment streaks; caliper measurement required.",
                "evolution_context": "No prior longitudinal scan provided.",
            },
            "differential_synthesis": [
                {"class_code": "mel", "rationale": "ViT branch favors mel (64.0%) and threshold crossed at 47.0%.", "supporting_evidence": "Ensemble p(mel)=47.0%"},
                {"class_code": "nv", "rationale": "CNN branch favors nv (70.0%).", "supporting_evidence": "Ensemble p(nv)=53.0%"},
            ],
            "spatial_grounding_summary": "Model focus centers on lesion core.",
            "rag_evidence_summary": "Visual RAG index unavailable in isolated test.",
            "reviewer_conflict_brief": "DINOv2-LoRA predicted MEL (64.0%) vs ConvNeXt-Tiny NV (70.0%); JS divergence 0.21 bits.",
            "clinician_note_draft": None,
            "safety_caveats": ["Research prototype output only — not a certified diagnostic device."],
        }
    )

    class _MockVLM:
        provider_name = "gemini"
        model_name = "gemini-2.5-flash-lite"

        def generate(self, *, system_prompt, user_prompt, image_png_b64, timeout_s):
            return VLMGenerationResult(
                raw_text=valid_vlm_json,
                provider=self.provider_name,
                model_name=self.model_name,
                input_tokens=150,
                output_tokens=120,
            )

    client, _ = _client(
        tmp_path,
        monkeypatch,
        copilot_factory=lambda cfg: CopilotService(config=cfg, provider=_MockVLM()),
    )
    client.post("/api/auth/demo/ml_reviewer", headers=ORIGIN)
    analyze = client.post(
        "/api/predictions/analyze",
        headers={**ORIGIN, "Content-Type": "image/png", "x-dermaai-track": "ensemble"},
        content=_png_bytes(),
    )
    assert analyze.status_code == 200
    assert analyze.json()["copilot_meta"]["vlm_configured"] is True
    analysis_id = analyze.json()["analysis_id"]

    cop = client.post(
        "/api/copilot/analyze",
        headers=ORIGIN,
        json={"analysis_id": analysis_id, "persona": "ml_reviewer"},
    )
    assert cop.status_code == 200
    rep = cop.json()["report"]
    assert rep["telemetry"]["generation_mode"] == "vlm"
    assert rep["telemetry"]["provider"] == "gemini"
    assert rep["branch_conflict_detected"] is True
    assert "DINOv2-LoRA" in rep["structured"]["reviewer_conflict_brief"]

    models_resp = client.get("/api/copilot/models")
    assert models_resp.status_code == 200
    providers_payload = models_resp.json()["providers"]
    assert providers_payload["gemini"]["default_model"] == "gemini-3.5-flash-lite"
    assert providers_payload["groq"]["default_model"] == "qwen/qwen3.8-27b"
    assert providers_payload["openrouter"]["default_model"] == "google/gemma-4-26b-a4b-it:free"
    assert providers_payload["openai"]["default_model"] == "gpt-5-nano"
