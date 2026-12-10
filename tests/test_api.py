"""HTTP integration tests using isolated SQLite databases only."""
from __future__ import annotations

import io
import time

from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from skin_lesion.api.main import create_app
from skin_lesion.dataclasses import PredictionResult
from skin_lesion.persistence.history import build_persistence

ORIGIN = {"Origin": "http://localhost:3000"}


def _client(tmp_path, monkeypatch, *, prediction_service_factory=None):
    db_path = tmp_path / "isolated-api.sqlite3"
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
    }
    services = build_persistence(config["persistence"], config["auth"], tmp_path)
    app = create_app(
        persistence_services=services,
        prediction_service_factory=prediction_service_factory,
        settings=config,
    )
    client = TestClient(app)
    return client, services, db_path


def _png_bytes(size=256):
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    for x in range(0, size, 4):
        color = "black" if (x // 4) % 2 else "white"
        draw.rectangle((x, 0, min(x + 2, size), size), fill=color)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _register(client, *, username="doctor.one", role="doctor"):
    response = client.post(
        "/api/auth/register",
        headers=ORIGIN,
        json={"username": username, "password": "secure-passphrase", "role": role},
    )
    assert response.status_code == 201
    return response.json()["user"]


def test_signup_duplicate_login_bad_password_and_logout_use_repository(tmp_path, monkeypatch):
    client, services, db_path = _client(tmp_path, monkeypatch)
    created = _register(client)
    assert db_path.exists()
    assert created["role"] == "doctor"
    assert client.cookies.get("derma_session")
    assert any(cookie.name == "derma_session" and cookie.has_nonstandard_attr("HttpOnly") for cookie in client.cookies.jar)

    duplicate = client.post(
        "/api/auth/register", headers=ORIGIN,
        json={"username": "DOCTOR.ONE", "password": "another-passphrase", "role": "doctor"},
    )
    assert duplicate.status_code == 409
    assert services.users.get_by_username("doctor.one") is not None

    client.post("/api/auth/logout", headers=ORIGIN)
    bad_password = client.post(
        "/api/auth/login", headers=ORIGIN,
        json={"username": "doctor.one", "password": "incorrect-passphrase"},
    )
    assert bad_password.status_code == 401
    good_login = client.post(
        "/api/auth/login", headers=ORIGIN,
        json={"username": "doctor.one", "password": "secure-passphrase"},
    )
    assert good_login.status_code == 200
    assert good_login.json()["user"]["user_id"] == created["user_id"]
    assert client.get("/api/auth/me").json()["user"]["username"] == "doctor.one"

    logged_out = client.post("/api/auth/logout", headers=ORIGIN)
    assert logged_out.status_code == 200
    assert client.get("/api/auth/me").status_code == 401


def test_demo_logins_use_existing_demo_accounts_and_roles(tmp_path, monkeypatch):
    client, services, _ = _client(tmp_path, monkeypatch)
    doctor = client.post("/api/auth/demo/doctor", headers=ORIGIN)
    assert doctor.status_code == 200
    assert doctor.json()["user"]["is_demo"] is True
    assert doctor.json()["user"]["role"] == "doctor"

    client.post("/api/auth/logout", headers=ORIGIN)
    reviewer = client.post("/api/auth/demo/ml_reviewer", headers=ORIGIN)
    assert reviewer.status_code == 200
    assert reviewer.json()["user"]["role"] == "ml_reviewer"
    assert services.users.get_by_username("demo_reviewer").is_demo


def test_session_expiration_and_role_protection(tmp_path, monkeypatch):
    client, services, _ = _client(tmp_path, monkeypatch)
    doctor = services.users.register("doctor.session", "session-password", "doctor")
    token = services.users.create_session(doctor.user_id, ttl_days=0.00000001)
    client.cookies.set("derma_session", token)
    time.sleep(0.01)
    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/api/predictions/compare", headers=ORIGIN, content=_png_bytes()).status_code == 401
    client.cookies.set("derma_session", services.users.create_session(doctor.user_id))
    assert client.post("/api/predictions/compare", headers={**ORIGIN, "Content-Type": "image/png"}, content=_png_bytes()).status_code == 403


def test_csrf_origin_is_required_for_mutating_routes(tmp_path, monkeypatch):
    client, _, _ = _client(tmp_path, monkeypatch)
    denied = client.post("/api/auth/demo/doctor")
    assert denied.status_code == 403
    assert client.get("/api/auth/me").status_code == 401


def _save_case(services, actor, case_id="owned-case"):
    services.history.repository.register_model_version({
        "model_version": "test-v1",
        "backbone_id": "test-backbone",
        "config_hash": "test-config",
        "bundle_path": "test-only",
        "temperature": 1.0,
    })
    result = PredictionResult(
        predicted_class="nv", confidence=0.71,
        class_probabilities={"nv": 0.71, "mel": 0.08},
        is_inconclusive=False, model_version="test-v1", config_hash="test-config",
    )
    return services.history.save_prediction(result, None, True, actor=actor)


def test_case_isolation_details_and_delete_authorization(tmp_path, monkeypatch):
    client, services, _ = _client(tmp_path, monkeypatch)
    owner = services.users.register("doctor.owner", "owner-password", "doctor")
    other = services.users.register("doctor.other", "other-password", "doctor")
    reviewer = services.users.login_demo("ml_reviewer")
    case = _save_case(services, owner)

    owner_token = services.users.create_session(owner.user_id)
    client.cookies.set("derma_session", owner_token)
    assert client.get(f"/api/cases/{case.prediction_id}").status_code == 200

    client.cookies.set("derma_session", services.users.create_session(other.user_id))
    assert client.get(f"/api/cases/{case.prediction_id}").status_code == 404
    denied_delete = client.delete(f"/api/cases/{case.prediction_id}", headers=ORIGIN)
    assert denied_delete.status_code == 403

    client.cookies.set("derma_session", services.users.create_session(reviewer.user_id))
    assert client.get(f"/api/cases/{case.prediction_id}").status_code == 200
    reviewer_delete = client.delete(f"/api/cases/{case.prediction_id}", headers=ORIGIN)
    assert reviewer_delete.status_code == 403

    client.cookies.set("derma_session", owner_token)
    assert client.delete(f"/api/cases/{case.prediction_id}", headers=ORIGIN).status_code == 200
    assert services.history.get_case(case.prediction_id) is None


def test_analysis_executes_injected_prediction_service_and_saves_only_with_consent(tmp_path, monkeypatch):
    class FakeService:
        model_bundle = None
        last_member_breakdown = None

        def predict(self, payload):
            assert payload[:8] == b"\x89PNG\r\n\x1a\n"
            return PredictionResult(
                predicted_class="nv", confidence=0.71,
                class_probabilities={"akiec": 0.02, "bcc": 0.05, "bkl": 0.07, "df": 0.01, "mel": 0.08, "nv": 0.71, "vasc": 0.06},
                is_inconclusive=False, risk_flags=[], model_version="test-v1", config_hash="test-config",
                quality_gate_passed=True, blur_score=200.0,
            )

    client, services, _ = _client(tmp_path, monkeypatch, prediction_service_factory=lambda **_: FakeService())
    user = services.users.register("doctor.runner", "runner-password", "doctor")
    services.history.repository.register_model_version({
        "model_version": "test-v1", "backbone_id": "test", "config_hash": "test-config",
        "bundle_path": "test-only", "temperature": 1.0,
    })
    client.cookies.set("derma_session", services.users.create_session(user.user_id))

    result = client.post(
        "/api/predictions/analyze",
        headers={**ORIGIN, "Content-Type": "image/png", "X-DermaAI-Track": "lora", "X-DermaAI-Filename": "sample.png"},
        content=_png_bytes(),
    )
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["result"]["predicted_class"] == "nv"
    assert len(body["result"]["class_probabilities"]) == 7
    assert body["saved_case"] is None
    assert services.history.count_history(actor=user) == 0

    saved = client.post(
        "/api/predictions/analyze",
        headers={**ORIGIN, "Content-Type": "image/png", "X-DermaAI-Track": "lora", "X-DermaAI-Save-Consent": "true"},
        content=_png_bytes(),
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["saved_case"]["owner_username"] == "doctor.runner"
    assert services.history.count_history(actor=user) == 1


def test_pending_analysis_is_bound_to_user_and_can_only_be_saved_once(tmp_path, monkeypatch):
    class FakeService:
        model_bundle = None
        last_member_breakdown = None

        def predict(self, payload):
            return PredictionResult(
                predicted_class="nv", confidence=0.71,
                class_probabilities={"nv": 0.71, "mel": 0.08},
                is_inconclusive=False, model_version="test-v1", config_hash="test-config",
                quality_gate_passed=True, blur_score=200.0,
            )

    client, services, _ = _client(tmp_path, monkeypatch, prediction_service_factory=lambda **_: FakeService())
    owner = services.users.register("doctor.pending", "pending-password", "doctor")
    other = services.users.register("doctor.intruder", "intruder-password", "doctor")
    services.history.repository.register_model_version({
        "model_version": "test-v1", "backbone_id": "test", "config_hash": "test-config",
        "bundle_path": "test-only", "temperature": 1.0,
    })
    owner_token = services.users.create_session(owner.user_id)
    client.cookies.set("derma_session", owner_token)
    response = client.post("/api/predictions/analyze", headers={**ORIGIN, "Content-Type": "image/png", "X-DermaAI-Track": "lora"}, content=_png_bytes())
    analysis_id = response.json()["analysis_id"]
    client.cookies.set("derma_session", services.users.create_session(other.user_id))
    assert client.post(f"/api/predictions/{analysis_id}/save", headers={**ORIGIN, "Content-Type": "application/json"}, json={}).status_code == 404
    client.cookies.set("derma_session", owner_token)
    assert client.post(f"/api/predictions/{analysis_id}/save", headers={**ORIGIN, "Content-Type": "application/json"}, json={}).status_code == 200
    assert client.post(f"/api/predictions/{analysis_id}/save", headers={**ORIGIN, "Content-Type": "application/json"}, json={}).status_code == 404
    assert services.history.count_history(actor=owner) == 1


def test_analysis_rejects_invalid_and_low_resolution_images_before_inference(tmp_path, monkeypatch):
    called = False

    def factory(**_):
        nonlocal called
        called = True
        raise AssertionError("model must not be loaded for rejected input")

    client, services, _ = _client(tmp_path, monkeypatch, prediction_service_factory=factory)
    user = services.users.register("doctor.check", "checker-password", "doctor")
    client.cookies.set("derma_session", services.users.create_session(user.user_id))
    headers = {**ORIGIN, "Content-Type": "image/png", "X-DermaAI-Track": "lora"}
    invalid = client.post("/api/predictions/analyze", headers=headers, content=b"not an image")
    assert invalid.status_code == 422
    too_small = client.post("/api/predictions/analyze", headers=headers, content=_png_bytes(64))
    assert too_small.status_code == 422
    assert called is False


def test_authenticated_image_quality_check_returns_real_gate_decision(tmp_path, monkeypatch):
    client, _, _ = _client(tmp_path, monkeypatch)
    _register(client)

    passed = client.post(
        "/api/images/quality-check",
        headers={**ORIGIN, "Content-Type": "image/png"},
        content=_png_bytes(256),
    )
    assert passed.status_code == 200
    assert passed.json()["passed"] is True
    assert passed.json()["dimensions"] == {"width": 256, "height": 256}
    assert passed.json()["content_type"] == "image/png"
    assert passed.json()["file_size_bytes"] > 0

    rejected = client.post(
        "/api/images/quality-check",
        headers={**ORIGIN, "Content-Type": "image/png"},
        content=_png_bytes(128),
    )
    assert rejected.status_code == 200
    assert rejected.json()["passed"] is False
    assert rejected.json()["dimensions"] == {"width": 128, "height": 128}

    client.post("/api/auth/logout", headers=ORIGIN)
    denied = client.post(
        "/api/images/quality-check",
        headers={**ORIGIN, "Content-Type": "image/png"},
        content=_png_bytes(256),
    )
    assert denied.status_code == 401


def test_api_lazy_persistence_init_runs_retention_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("DERMAAI_ALLOWED_ORIGINS", "http://localhost:3000")
    calls = {"retention": 0, "sessions": 0}
    services = build_persistence(
        {"database_path": str(tmp_path / "derma.db"), "image_storage_dir": str(tmp_path / "images"), "retention_days": 90},
        {"demo_accounts_enabled": True},
        tmp_path,
    )
    orig_cleanup = services.history.run_retention_cleanup
    orig_purge = services.users.purge_expired_sessions

    def _cleanup():
        calls["retention"] += 1
        return orig_cleanup()

    def _purge():
        calls["sessions"] += 1
        return orig_purge()

    monkeypatch.setattr(services.history, "run_retention_cleanup", _cleanup)
    monkeypatch.setattr(services.users, "purge_expired_sessions", _purge)

    app = create_app(persistence_factory=lambda: services)
    client = TestClient(app)
    res = client.get("/api/auth/me")
    assert res.status_code == 401
    assert calls["retention"] == 1
    assert calls["sessions"] == 1
