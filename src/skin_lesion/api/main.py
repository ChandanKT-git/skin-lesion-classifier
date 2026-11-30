"""FastAPI adapter that exposes the existing Python application services to Next.js."""
from __future__ import annotations

import csv
from dataclasses import fields, is_dataclass
from datetime import date, datetime, time, timezone
import io
import json
import os
from pathlib import Path
import secrets
import threading
import time as time_module
from typing import Any, Callable, Literal, Optional
from urllib.parse import unquote

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from PIL import Image

from skin_lesion.config.manager import ConfigManager
from skin_lesion.dataclasses import UserRecord
from skin_lesion.exceptions import AuthenticationError, AuthorizationError, DuplicateUserError, PersistenceError, QualityGateError
from skin_lesion.inference.quality_gate import QualityGate
from skin_lesion.persistence.history import PersistenceServices, build_persistence
from skin_lesion.persistence.repository import VALID_REVIEWER_LABELS, VALID_REVIEW_STATUSES

ROOT = Path(__file__).resolve().parents[3]
CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
FAILURE_MODE_TAGS = (
    "mel_nv_confusion",
    "borderline_focus",
    "hair_occlusion",
    "ruler_or_ink_artifact",
    "vignette_border",
    "low_contrast_lesion",
    "rare_class_underconfidence",
    "out_of_distribution",
)


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=1024)


class Registration(Credentials):
    username: str = Field(min_length=3, max_length=32)
    password: str = Field(min_length=8, max_length=1024)
    role: Literal["doctor", "ml_reviewer"]
    display_name: Optional[str] = Field(default=None, max_length=120)


class ClinicalNote(BaseModel):
    clinical_notes: str = Field(min_length=1, max_length=4000)


class SaveAnalysis(BaseModel):
    clinical_note: Optional[str] = Field(default=None, max_length=4000)


class AuditReview(BaseModel):
    review_status: Literal["confirmed", "disagree", "uncertain", "excluded"]
    reviewer_label: Optional[Literal["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc", "indeterminate"]] = None
    failure_mode_tags: list[Literal[
        "mel_nv_confusion", "borderline_focus", "hair_occlusion", "ruler_or_ink_artifact",
        "vignette_border", "low_contrast_lesion", "rare_class_underconfidence", "out_of_distribution",
    ]] = Field(default_factory=list)
    failure_mode_notes: Optional[str] = Field(default=None, max_length=4000)


def _json_value(value: Any) -> Any:
    """Convert service/dataclass values into JSON-safe data without leaking file handles."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_value(item) for item in value]
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    if hasattr(value, "item"):
        return _json_value(value.item())
    return str(value)


def _safe_user(user: UserRecord) -> dict[str, Any]:
    return {
        "user_id": user.user_id,
        "username": user.username,
        "role": user.role,
        "display_name": user.display_name,
        "is_demo": user.is_demo,
        "created_at": _json_value(user.created_at),
        "last_login_at": _json_value(user.last_login_at),
    }


def _safe_case(record: Any) -> dict[str, Any]:
    result = _json_value(record)
    result.pop("image_storage_key", None)
    result.pop("user_id", None)
    return result


def _safe_review(review: Any) -> dict[str, Any]:
    result = _json_value(review)
    result.pop("author_user_id", None)
    return result


def _bundle_summary(bundle: Any) -> Optional[dict[str, Any]]:
    if bundle is None:
        return None
    return {
        "model_version": bundle.model_version,
        "config_hash": bundle.config_hash,
        "backbone_name": bundle.backbone_name,
        "input_size": bundle.input_size,
        "class_order": list(bundle.class_order),
        "temperature": float(bundle.temperature),
        "global_confidence_threshold": float(bundle.global_confidence_threshold),
        "high_risk_thresholds": dict(bundle.high_risk_thresholds),
        "metadata": _json_value(bundle.metadata),
        "use_lora": bool(bundle.use_lora),
        "lora_rank": int(bundle.lora_rank),
        "lora_alpha": float(bundle.lora_alpha),
    }


def _case_filters(
    *, class_filter: Optional[str], min_confidence: Optional[float], max_confidence: Optional[float],
    search: Optional[str], start_date: Optional[date], end_date: Optional[date],
    inconclusive: Optional[bool], risk_only: bool, model_version: Optional[str],
    risk_flag: Optional[str], review_status: Optional[str], owner_username: Optional[str],
    quality_warning: bool,
) -> dict[str, Any]:
    return {
        "class_filter": class_filter,
        "min_confidence": min_confidence,
        "max_confidence": max_confidence,
        "search": search.strip() if search and search.strip() else None,
        "start_date": datetime.combine(start_date, time.min, tzinfo=timezone.utc) if start_date else None,
        "end_date": datetime.combine(end_date, time.max, tzinfo=timezone.utc) if end_date else None,
        "inconclusive": inconclusive,
        "risk_only": risk_only,
        "model_version": model_version,
        "risk_flag": risk_flag,
        "review_status": review_status,
        "owner_username": owner_username.strip() if owner_username and owner_username.strip() else None,
        "quality_warning": quality_warning,
    }


def create_app(
    *,
    persistence_services: Optional[PersistenceServices] = None,
    persistence_factory: Optional[Callable[[], PersistenceServices]] = None,
    prediction_service_factory: Optional[Callable[..., Any]] = None,
    settings: Optional[dict[str, Any]] = None,
) -> FastAPI:
    """Create the API; injection points keep integration tests on an isolated database."""
    app = FastAPI(title="DermaAI Python Services", version="1.0.0", docs_url="/api/docs")
    app.state.persistence_services = persistence_services
    app.state.persistence_factory = persistence_factory
    app.state.prediction_service_factory = prediction_service_factory
    app.state.settings = settings
    app.state.services_lock = threading.Lock()
    app.state.pending_analyses = {}
    app.state.pending_lock = threading.Lock()

    def config_for(request: Request) -> dict[str, Any]:
        if request.app.state.settings is None:
            config_path = ROOT / "configs" / "config.yaml"
            request.app.state.settings = ConfigManager(config_path).load()
        return request.app.state.settings

    def services_for(request: Request) -> PersistenceServices:
        services = request.app.state.persistence_services
        if services is not None:
            return services
        with request.app.state.services_lock:
            services = request.app.state.persistence_services
            if services is None:
                factory = request.app.state.persistence_factory
                if factory is not None:
                    services = factory()
                else:
                    cfg = config_for(request)
                    services = build_persistence(cfg["persistence"], cfg.get("auth"), ROOT)
                request.app.state.persistence_services = services
        return services

    def prediction_factory(request: Request) -> Callable[..., Any]:
        factory = request.app.state.prediction_service_factory
        if factory is not None:
            return factory
        from skin_lesion.app.services import get_prediction_service
        return get_prediction_service

    def cookie_settings(request: Request) -> tuple[str, int, bool]:
        auth = config_for(request).get("auth", {})
        name = str(auth.get("cookie_name") or "derma_session")
        ttl = max(60, int(float(auth.get("cookie_ttl_days", 7)) * 86400))
        env_secure = os.getenv("DERMAAI_COOKIE_SECURE")
        secure = env_secure.lower() in ("1", "true", "yes") if env_secure is not None else os.getenv("DERMAAI_ENV", "development").lower() in ("production", "prod")
        return name, ttl, secure

    def current_user(request: Request) -> UserRecord:
        services = services_for(request)
        name, _, _ = cookie_settings(request)
        token = request.cookies.get(name)
        user = services.users.resolve_session(token)
        if user is None:
            raise HTTPException(status_code=401, detail="Authentication required.")
        return user

    def require_role(user: UserRecord, *roles: str) -> UserRecord:
        if roles and user.role not in roles:
            raise HTTPException(status_code=403, detail="This action is not permitted for your workspace role.")
        return user

    def issue_session(request: Request, response: Response, user: UserRecord) -> dict[str, Any]:
        services = services_for(request)
        name, ttl, secure = cookie_settings(request)
        token = services.users.create_session(user.user_id, ttl_days=ttl / 86400)
        response.set_cookie(
            name, token, max_age=ttl, path="/", secure=secure, httponly=True, samesite="lax"
        )
        return _safe_user(user)

    @app.middleware("http")
    async def check_browser_origin(request: Request, call_next):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"} and request.url.path.startswith("/api/"):
            origin = request.headers.get("origin")
            configured = os.getenv("DERMAAI_ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000")
            allowed = {entry.strip().rstrip("/") for entry in configured.split(",") if entry.strip()}
            if not origin or origin.rstrip("/") not in allowed:
                return Response("Origin not allowed", status_code=403)
        result = await call_next(request)
        if request.url.path.startswith("/api/") and request.url.path != "/api/health":
            result.headers["Cache-Control"] = "private, no-store"
            result.headers["Vary"] = "Cookie"
        return result

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.post("/api/auth/login")
    def login(payload: Credentials, request: Request, response: Response):
        services = services_for(request)
        try:
            user = services.users.authenticate(payload.username, payload.password)
        except AuthenticationError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        if user is None:
            raise HTTPException(status_code=401, detail="Invalid username or password.")
        return {"user": issue_session(request, response, user)}

    @app.post("/api/auth/register", status_code=201)
    def register(payload: Registration, request: Request, response: Response):
        services = services_for(request)
        cfg = config_for(request).get("auth", {})
        if not cfg.get("self_registration_enabled", True):
            raise HTTPException(status_code=403, detail="Self-registration is disabled.")
        allowed_roles = cfg.get("self_registration_roles", ["doctor", "ml_reviewer"])
        if payload.role not in allowed_roles:
            raise HTTPException(status_code=403, detail="This workspace role cannot be self-registered.")
        try:
            user = services.users.register(
                username=payload.username,
                password=payload.password,
                role=payload.role,
                display_name=payload.display_name,
            )
        except DuplicateUserError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"user": issue_session(request, response, user)}

    @app.post("/api/auth/demo/{role}")
    def demo_login(role: Literal["doctor", "ml_reviewer"], request: Request, response: Response):
        services = services_for(request)
        if not config_for(request).get("auth", {}).get("demo_accounts_enabled", True):
            raise HTTPException(status_code=403, detail="Demo access is disabled.")
        return {"user": issue_session(request, response, services.users.login_demo(role))}

    @app.get("/api/auth/me")
    def me(request: Request):
        return {"user": _safe_user(current_user(request))}

    @app.post("/api/auth/logout")
    def logout(request: Request, response: Response):
        services = services_for(request)
        name, _, secure = cookie_settings(request)
        token = request.cookies.get(name)
        user = services.users.resolve_session(token)
        if user is not None:
            try:
                services.users.record_auth_event(
                    "logout", user_id=user.user_id, username=user.username, details={"role": user.role}
                )
            except Exception:
                pass
        if token:
            try:
                services.users.revoke_session(token)
            except Exception:
                pass
        response.delete_cookie(name, path="/", secure=secure, httponly=True, samesite="lax")
        return {"ok": True}

    @app.get("/api/workspace")
    def workspace_info(request: Request):
        user = current_user(request)
        from skin_lesion.app.services import (
            DOCTOR_TRACK_IDS, REVIEWER_TRACK_IDS, MODEL_TRACKS, default_track_id_for_role,
            get_available_tracks, is_track_bundle_available,
        )
        allowed = DOCTOR_TRACK_IDS if user.role == "doctor" else REVIEWER_TRACK_IDS
        tracks = [
            {
                "id": track.track_id,
                "label": track.doctor_label if user.role == "doctor" else track.short_label,
                "architecture": track.architecture,
                "available": is_track_bundle_available(track.track_id),
            }
            for track in get_available_tracks(user.role)
            if track.track_id in allowed
        ]
        return {
            "user": _safe_user(user),
            "tracks": tracks,
            "default_track_id": default_track_id_for_role(user.role),
            "sections": ["analysis", "cases", "evidence", "model_card"],
            "role": user.role,
        }

    @app.post("/api/images/quality-check")
    async def image_quality_check(request: Request):
        current_user(request)
        cfg = config_for(request)
        gate = QualityGate.from_config(cfg.get("quality_gate", {}))
        content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
        if content_type not in {"image/jpeg", "image/png"}:
            raise HTTPException(status_code=415, detail="Only JPEG and PNG dermoscopic images are supported.")
        payload = await request.body()
        if not payload:
            raise HTTPException(status_code=400, detail="Choose an image to check.")
        if len(payload) > gate.max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"Image exceeds the {gate.max_upload_bytes // (1024 * 1024)} MB upload limit.")
        gate_result = gate.validate(payload)
        passed, reason, image, blur_score = gate_result
        return {
            "passed": bool(passed and image is not None),
            "reason": reason,
            "dimensions": (
                {"width": image.width, "height": image.height}
                if image is not None
                else (
                    {"width": gate_result.width, "height": gate_result.height}
                    if gate_result.width is not None and gate_result.height is not None
                    else None
                )
            ),
            "blur_score": float(blur_score) if blur_score is not None else None,
            "blur_threshold": gate.blur_threshold,
            "blur_warning_threshold": gate.blur_warning_threshold,
            "warning": bool(passed and blur_score is not None and blur_score < gate.blur_warning_threshold),
            "file_size_bytes": len(payload),
            "content_type": content_type,
        }

    @app.post("/api/predictions/analyze")
    async def analyze(request: Request, response: Response):
        user = current_user(request)
        services = services_for(request)
        cfg = config_for(request)
        track_id = request.headers.get("x-dermaai-track", "")
        consent = request.headers.get("x-dermaai-save-consent", "false").lower() == "true"
        clinical_note = unquote(request.headers.get("x-dermaai-clinical-note", ""))
        file_name = unquote(request.headers.get("x-dermaai-filename", "upload"))
        content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
        quality_gate = QualityGate.from_config(cfg.get("quality_gate", {}))
        if content_type not in {"image/jpeg", "image/png"}:
            raise HTTPException(status_code=415, detail="Only JPEG and PNG dermoscopic images are supported.")
        payload = await request.body()
        if not payload:
            raise HTTPException(status_code=400, detail="Choose an image to analyze.")
        if len(payload) > quality_gate.max_upload_bytes:
            raise HTTPException(status_code=413, detail=f"Image exceeds the {quality_gate.max_upload_bytes // (1024 * 1024)} MB upload limit.")
        passed, reason, sanitized_image, blur_score = quality_gate.validate(payload)
        if not passed or sanitized_image is None:
            raise HTTPException(status_code=422, detail={"message": reason or "Image failed quality checks.", "blur_score": blur_score})
        from skin_lesion.app.services import DOCTOR_TRACK_IDS, REVIEWER_TRACK_IDS
        allowed_tracks = DOCTOR_TRACK_IDS if user.role == "doctor" else REVIEWER_TRACK_IDS
        if track_id not in allowed_tracks:
            raise HTTPException(status_code=403, detail="This model track is not available for your role.")
        factory = prediction_factory(request)
        started = time_module.perf_counter()
        try:
            service = factory(track_id=track_id)
            result = service.predict(payload)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail="The selected model bundle is not installed.") from exc
        except QualityGateError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=503, detail="Inference could not be completed for the selected model.") from exc
        elapsed_s = time_module.perf_counter() - started
        bundle = getattr(service, "model_bundle", None)

        # Out-of-Distribution (OOD) Dermoscopy Domain Gate: reject non-dermoscopic uploads
        # (e.g. animals, objects, screenshots) before presenting predictions or saving cases.
        from skin_lesion.app.services import extract_dinov2_query_embedding, get_visual_rag_index
        from skin_lesion.inference.ood_gate import DEFAULT_OOD_SIMILARITY_THRESHOLD, check_dermoscopy_domain

        rag_index = get_visual_rag_index()
        query_embedding = getattr(service, "last_embedding", None)
        if query_embedding is None and request.app.state.prediction_service_factory is None:
            query_embedding = extract_dinov2_query_embedding(sanitized_image, active_service=service)
        ood_threshold = float(
            cfg.get("quality_gate", {}).get("ood_similarity_threshold", DEFAULT_OOD_SIMILARITY_THRESHOLD)
        )
        ood_check = check_dermoscopy_domain(query_embedding, rag_index, threshold=ood_threshold)
        if ood_check is not None and not ood_check.is_in_domain:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": ood_check.reason,
                    "ood_rejected": True,
                    "top_similarity": ood_check.top_similarity,
                    "threshold": ood_check.threshold,
                },
            )

        decision_trace = None
        if bundle is not None and hasattr(service, "decision_policy"):
            decision_trace = service.decision_policy.explain(
                probs=result.class_probabilities,
                global_thresh=bundle.global_confidence_threshold,
                risk_thresh=bundle.high_risk_thresholds,
            )
        dimensions = sanitized_image.size
        save_result = None
        analysis_id = None
        if consent:
            if user.role != "doctor" and clinical_note.strip():
                raise HTTPException(status_code=403, detail="Only doctors may attach clinical notes to a saved case.")
            if len(clinical_note) > 4000:
                raise HTTPException(status_code=422, detail="Clinical note must not exceed 4,000 characters.")
            try:
                if bundle is not None:
                    from skin_lesion.app.services import find_bundle
                    services.history.register_model_bundle(bundle, find_bundle(track_id) or track_id)
                record = services.history.save_prediction(
                    result,
                    sanitized_image,
                    consent_given=True,
                    actor=user,
                    latency_s=elapsed_s,
                    clinical_note=clinical_note if user.role == "doctor" else None,
                )
                save_result = _safe_case(record) if record else None
            except (PersistenceError, AuthorizationError) as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            # Keep only short-lived, server-side state so consent can be requested
            # after the user reviews the real result; clients cannot forge results.
            now = time_module.monotonic()
            analysis_id = secrets.token_urlsafe(32)
            pending = request.app.state.pending_analyses
            with request.app.state.pending_lock:
                expired = [key for key, value in pending.items() if now - value["created"] > 900]
                for key in expired:
                    pending.pop(key, None)
                if len(pending) >= 200:
                    oldest = min(pending, key=lambda key: pending[key]["created"])
                    pending.pop(oldest, None)
                pending[analysis_id] = {
                    "user_id": user.user_id,
                    "created": now,
                    "result": result,
                    "image": sanitized_image,
                    "latency_s": elapsed_s,
                    "track_id": track_id,
                }
        response.headers["Cache-Control"] = "no-store"
        from skin_lesion.app.components import plain_language_takeaway
        clinical_summary = plain_language_takeaway({
            "predicted_class": result.predicted_class,
            "confidence": result.confidence,
            "inconclusive": result.is_inconclusive,
            "risk_flags": list(result.risk_flags),
        })
        visual_rag: dict[str, Any] = {"available": False, "reason": "Visual reference search is unavailable."}
        try:
            if rag_index is None:
                visual_rag["reason"] = "The reference embedding index could not be loaded."
            else:
                if query_embedding is None:
                    visual_rag["reason"] = "A DINOv2 embedding could not be generated for this model track."
                else:
                    rag_result = rag_index.query(
                        query_embedding=query_embedding,
                        predicted_class=result.predicted_class,
                        class_probabilities=result.class_probabilities,
                        k=5 if user.role == "ml_reviewer" else 3,
                        deduplicate_lesions=True,
                        exclude_exact_self_match=True,
                    )
                    neighbors = [
                        {
                            **_json_value(neighbor),
                            "dx_type_label": neighbor.dx_type_label,
                            "similarity_tier": neighbor.similarity_tier,
                            "oof_correct": neighbor.oof_correct,
                            "image_available": rag_index.resolve_image_path(neighbor.image_id) is not None,
                        }
                        for neighbor in rag_result.neighbors
                    ]
                    cf = rag_result.counterfactual_neighbor
                    visual_rag = {
                        "available": True,
                        "backbone_id": rag_index.backbone_id,
                        "num_records": rag_index.num_records,
                        "top_similarity": rag_result.top_similarity,
                        "mean_similarity": rag_result.mean_similarity,
                        "agreement_count": rag_result.agreement_count,
                        "agreement_ratio": rag_result.agreement_ratio,
                        "weighted_class_votes": rag_result.weighted_class_votes,
                        "has_high_risk_neighbor": rag_result.has_high_risk_neighbor,
                        "high_risk_neighbor_classes": rag_result.high_risk_neighbor_classes,
                        "is_ood_low_density": rag_result.is_ood_low_density,
                        "neighbors": neighbors,
                        "counterfactual_target_class": rag_result.counterfactual_target_class,
                        "counterfactual_neighbor": ({
                            **_json_value(cf), "dx_type_label": cf.dx_type_label,
                            "similarity_tier": cf.similarity_tier,
                            "image_available": rag_index.resolve_image_path(cf.image_id) is not None,
                        } if cf else None),
                    }
        except Exception:
            visual_rag["reason"] = "Visual reference search failed for this image."
        from skin_lesion.inference.saliency import generate_saliency_report, serialize_saliency_report
        saliency_report = generate_saliency_report(
            service=service,
            sanitized_image=sanitized_image,
            predicted_class=result.predicted_class,
            class_probabilities=dict(result.class_probabilities),
            risk_flags=list(result.risk_flags),
        )
        return {
            "file_name": file_name,
            "dimensions": {"width": dimensions[0], "height": dimensions[1]},
            "quality": {
                "passed": result.quality_gate_passed,
                "blur_score": float(result.blur_score),
                "blur_threshold": quality_gate.blur_threshold,
                "blur_warning_threshold": quality_gate.blur_warning_threshold,
                "warning": result.blur_score < quality_gate.blur_warning_threshold,
            },
            "result": _json_value(result),
            "clinical_summary": clinical_summary,
            "saliency": serialize_saliency_report(saliency_report),
            "visual_rag": visual_rag,
            "decision_trace": _json_value(decision_trace),
            "latency_ms": elapsed_s * 1000,
            "model_track": track_id,
            "analysis_id": analysis_id,
            "ensemble_breakdown": _json_value(getattr(service, "last_member_breakdown", None)),
            "saved_case": save_result,
        }

    @app.post("/api/predictions/compare")
    async def compare_models(request: Request):
        user = require_role(current_user(request), "ml_reviewer")
        from skin_lesion.app.services import (
            MODEL_TRACKS, REVIEWER_TRACK_IDS, is_track_bundle_available,
        )
        cfg = config_for(request)
        gate = QualityGate.from_config(cfg.get("quality_gate", {}))
        content_type = request.headers.get("content-type", "").split(";", 1)[0].lower()
        if content_type not in {"image/jpeg", "image/png"}:
            raise HTTPException(status_code=415, detail="Only JPEG and PNG dermoscopic images are supported.")
        payload = await request.body()
        if not payload:
            raise HTTPException(status_code=400, detail="Choose an image to compare.")
        if len(payload) > gate.max_upload_bytes:
            raise HTTPException(status_code=413, detail="Image exceeds the configured upload limit.")
        passed, reason, _, _ = gate.validate(payload)
        if not passed:
            raise HTTPException(status_code=422, detail=reason or "Image failed quality checks.")
        factory = prediction_factory(request)
        rows = []
        for track_id in REVIEWER_TRACK_IDS:
            track = MODEL_TRACKS[track_id]
            if not is_track_bundle_available(track_id):
                continue
            started = time_module.perf_counter()
            try:
                result = factory(track_id=track_id).predict(payload)
                rows.append({
                    "track_id": track_id,
                    "label": track.display_name.split("·")[0].strip(),
                    "model_version": result.model_version,
                    "predicted_class": result.predicted_class,
                    "confidence": result.confidence,
                    "inconclusive": result.is_inconclusive,
                    "risk_flags": list(result.risk_flags),
                    "class_probabilities": _json_value(result.class_probabilities),
                    "latency_ms": (time_module.perf_counter() - started) * 1000,
                    "error": None,
                })
            except Exception:
                rows.append({
                    "track_id": track_id,
                    "label": track.display_name.split("·")[0].strip(),
                    "error": "Inference failed for this model track.",
                })
        return {"comparisons": rows}

    @app.post("/api/predictions/{analysis_id}/save")
    def save_analysis(analysis_id: str, payload: SaveAnalysis, request: Request):
        user = current_user(request)
        clinical_note = (payload.clinical_note or "").strip()
        if clinical_note and user.role != "doctor":
            raise HTTPException(status_code=403, detail="Only doctors may attach clinical notes to a saved case.")
        pending = request.app.state.pending_analyses
        with request.app.state.pending_lock:
            analysis = pending.get(analysis_id)
            if analysis is None or time_module.monotonic() - analysis["created"] > 900:
                pending.pop(analysis_id, None)
                raise HTTPException(status_code=404, detail="This analysis has expired. Please analyze the image again.")
            if analysis["user_id"] != user.user_id:
                raise HTTPException(status_code=404, detail="Analysis not found.")
            if analysis.get("saving"):
                raise HTTPException(status_code=409, detail="This analysis is already being saved.")
            analysis["saving"] = True
        try:
            record = services_for(request).history.save_prediction(
                analysis["result"],
                analysis["image"],
                consent_given=True,
                actor=user,
                latency_s=analysis["latency_s"],
                clinical_note=clinical_note if user.role == "doctor" else None,
            )
        except (PersistenceError, AuthorizationError) as exc:
            with request.app.state.pending_lock:
                if analysis_id in pending:
                    pending[analysis_id]["saving"] = False
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception:
            with request.app.state.pending_lock:
                if analysis_id in pending:
                    pending[analysis_id]["saving"] = False
            raise
        with request.app.state.pending_lock:
            request.app.state.pending_analyses.pop(analysis_id, None)
        return {"saved_case": _safe_case(record) if record else None}

    @app.get("/api/cases")
    def list_cases(
        request: Request,
        class_filter: Optional[str] = None,
        min_confidence: Optional[float] = Query(default=None, ge=0, le=1),
        max_confidence: Optional[float] = Query(default=None, ge=0, le=1),
        search: Optional[str] = None,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        inconclusive: Optional[bool] = None,
        risk_only: bool = False,
        model_version: Optional[str] = None,
        risk_flag: Optional[str] = None,
        review_status: Optional[str] = None,
        owner_username: Optional[str] = None,
        quality_warning: bool = False,
        priority_sort: bool = False,
        page: int = Query(default=1, ge=1),
        page_size: int = Query(default=25, ge=1, le=50),
    ):
        user = current_user(request)
        manager = services_for(request).history
        filters = _case_filters(
            class_filter=class_filter, min_confidence=min_confidence, max_confidence=max_confidence,
            search=search, start_date=start_date, end_date=end_date, inconclusive=inconclusive,
            risk_only=risk_only, model_version=model_version, risk_flag=risk_flag,
            review_status=review_status, owner_username=owner_username, quality_warning=quality_warning,
        )
        try:
            total = manager.count_history(**filters, actor=user)
            records = manager.list_history(
                **filters, actor=user, limit=page_size, offset=(page - 1) * page_size,
                priority_sort=priority_sort,
            )
        except AuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        return {
            "cases": [_safe_case(record) for record in records],
            "total": total,
            "page": page,
            "page_size": page_size,
            "pages": max(1, (total + page_size - 1) // page_size),
            "summary": manager.summary_counts(actor=user),
        }

    @app.get("/api/cases/export.csv")
    def export_cases(
        request: Request, class_filter: Optional[str] = None, min_confidence: Optional[float] = Query(default=None, ge=0, le=1),
        max_confidence: Optional[float] = Query(default=None, ge=0, le=1), search: Optional[str] = None,
        start_date: Optional[date] = None, end_date: Optional[date] = None, inconclusive: Optional[bool] = None,
        risk_only: bool = False, model_version: Optional[str] = None, risk_flag: Optional[str] = None,
        review_status: Optional[str] = None, owner_username: Optional[str] = None,
        quality_warning: bool = False, priority_sort: bool = True,
    ):
        user = current_user(request)
        if user.role != "ml_reviewer":
            raise HTTPException(status_code=403, detail="Only ML Reviewers may export the cross-case review queue.")
        manager = services_for(request).history
        filters = _case_filters(
            class_filter=class_filter, min_confidence=min_confidence, max_confidence=max_confidence,
            search=search, start_date=start_date, end_date=end_date, inconclusive=inconclusive,
            risk_only=risk_only, model_version=model_version, risk_flag=risk_flag,
            review_status=review_status, owner_username=owner_username, quality_warning=quality_warning,
        )
        count = manager.count_history(**filters, actor=user)
        records = manager.list_history(**filters, actor=user, limit=min(max(count, 1), 20000), priority_sort=priority_sort)
        buffer = io.StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(["prediction_id", "created_at_utc", "owner_username", "predicted_class", "confidence", "inconclusive", "risk_flags", "quality_gate_passed", "blur_score", "latency_ms", "model_version", "config_hash", "review_status", "reviewer_label"])
        for record in records:
            writer.writerow([
                record.prediction_id, _json_value(record.created_at), record.owner_username, record.predicted_class,
                record.confidence, record.inconclusive, ";".join(record.risk_flags), record.quality_gate_passed,
                record.blur_score, record.latency_ms, record.model_version, record.config_hash,
                record.review_status, record.reviewer_label,
            ])
        return StreamingResponse(
            iter([buffer.getvalue()]), media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=dermaai_review_queue.csv"},
        )

    @app.get("/api/cases/{prediction_id}")
    def case_details(prediction_id: str, request: Request):
        user = current_user(request)
        manager = services_for(request).history
        record = manager.get_case(prediction_id, actor=user)
        if record is None:
            raise HTTPException(status_code=404, detail="Case not found or not accessible.")
        manager.record_view(prediction_id, actor=user, surface="nextjs_case_history")
        reviews = manager.list_reviews(prediction_id, actor=user)
        events = manager.list_audit_events(prediction_id, actor=user)
        return {
            "case": _safe_case(record),
            "reviews": [_safe_review(review) for review in reviews],
            "audit_events": [
                {key: _json_value(value) for key, value in event.items() if key != "actor_user_id"}
                for event in events
            ],
            "image_url": f"/api/cases/{prediction_id}/image" if record.image_storage_key else None,
        }

    @app.get("/api/cases/{prediction_id}/image")
    def case_image(prediction_id: str, request: Request):
        user = current_user(request)
        manager = services_for(request).history
        record = manager.get_case(prediction_id, actor=user)
        if record is None:
            raise HTTPException(status_code=404, detail="Case not found or not accessible.")
        image = manager.load_image(record)
        if image is None:
            raise HTTPException(status_code=404, detail="Stored case image is unavailable.")
        output = io.BytesIO()
        image.save(output, format="PNG")
        return StreamingResponse(iter([output.getvalue()]), media_type="image/png", headers={"Cache-Control": "private, no-store"})

    @app.get("/api/cases/{prediction_id}/saliency")
    def case_saliency(prediction_id: str, request: Request):
        user = current_user(request)
        manager = services_for(request).history
        record = manager.get_case(prediction_id, actor=user)
        if record is None:
            raise HTTPException(status_code=404, detail="Case not found or not accessible.")
        image = manager.load_image(record)
        if image is None:
            return {"available": False, "reason": "Stored case image is unavailable."}
        from skin_lesion.app.services import compute_case_saliency_report, resolve_track_id_for_model_version
        from skin_lesion.dataclasses import PredictionResult
        from skin_lesion.inference.saliency import generate_saliency_report, serialize_saliency_report

        pseudo_res = PredictionResult(
            predicted_class=record.predicted_class,
            confidence=record.confidence,
            class_probabilities=dict(record.probabilities),
            is_inconclusive=record.inconclusive,
            risk_flags=list(record.risk_flags),
            model_version=record.model_version,
            config_hash=record.config_hash or "",
            quality_gate_passed=record.quality_gate_passed,
            blur_score=record.blur_score or 0.0,
        )
        if request.app.state.prediction_service_factory is not None:
            tid = resolve_track_id_for_model_version(record.model_version)
            try:
                srv = request.app.state.prediction_service_factory(track_id=tid)
                rep = generate_saliency_report(
                    service=srv,
                    sanitized_image=image,
                    predicted_class=pseudo_res.predicted_class,
                    class_probabilities=dict(pseudo_res.class_probabilities),
                    risk_flags=list(pseudo_res.risk_flags),
                )
            except Exception:
                rep = None
        else:
            rep = compute_case_saliency_report(image, pseudo_res, model_version=record.model_version)
        return serialize_saliency_report(rep)

    @app.get("/api/reference-atlas/{image_id}")
    def reference_atlas_image(image_id: str, request: Request):
        current_user(request)
        from skin_lesion.app.services import get_visual_rag_index
        index = get_visual_rag_index()
        if index is None or image_id not in set(index.image_ids.tolist()):
            raise HTTPException(status_code=404, detail="Reference image is unavailable.")
        image = index.load_neighbor_image(image_id)
        if image is None:
            raise HTTPException(status_code=404, detail="Reference image files are not installed.")
        output = io.BytesIO()
        image.save(output, format="PNG")
        return StreamingResponse(iter([output.getvalue()]), media_type="image/png", headers={"Cache-Control": "private, no-store"})

    @app.post("/api/cases/{prediction_id}/notes")
    def add_note(prediction_id: str, payload: ClinicalNote, request: Request):
        user = require_role(current_user(request), "doctor")
        try:
            review = services_for(request).history.add_clinical_note(user, prediction_id, payload.clinical_notes)
        except AuthorizationError as exc:
            raise HTTPException(status_code=404, detail="Case not found or not accessible.") from exc
        except PersistenceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {"review": _safe_review(review)}

    @app.post("/api/cases/{prediction_id}/reviews")
    def submit_review(prediction_id: str, payload: AuditReview, request: Request):
        user = require_role(current_user(request), "ml_reviewer")
        invalid_tags = set(payload.failure_mode_tags) - set(FAILURE_MODE_TAGS)
        if invalid_tags:
            raise HTTPException(status_code=422, detail="Invalid failure mode tag.")
        try:
            review = services_for(request).history.submit_review(
                actor=user,
                prediction_id=prediction_id,
                review_status=payload.review_status,
                reviewer_label=payload.reviewer_label,
                failure_mode_tags=payload.failure_mode_tags,
                failure_mode_notes=payload.failure_mode_notes,
            )
        except AuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except PersistenceError as exc:
            raise HTTPException(status_code=404, detail="Case not found or review was invalid.") from exc
        return {"review": _safe_review(review)}

    @app.delete("/api/cases/{prediction_id}")
    def delete_case(prediction_id: str, request: Request):
        user = current_user(request)
        try:
            deleted = services_for(request).history.delete_record(prediction_id, actor=user)
        except AuthorizationError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Case not found.")
        return {"deleted": True, "prediction_id": prediction_id}

    @app.get("/api/metrics")
    def metrics(request: Request, track_id: Optional[str] = None):
        user = current_user(request)
        from skin_lesion.app.services import (
            MODEL_TRACKS, default_track_id_for_role, get_available_tracks,
            load_all_track_evaluations, load_cv_summary, load_evaluation_report,
        )
        available = {track.track_id for track in get_available_tracks(user.role)}
        active_track = track_id or default_track_id_for_role(user.role)
        if active_track not in available:
            raise HTTPException(status_code=403, detail="This model track is not available for your role.")
        report = load_evaluation_report(active_track)
        summary = load_cv_summary(active_track)
        payload: dict[str, Any] = {
            "track_id": active_track,
            "track": _json_value(MODEL_TRACKS[active_track]),
            "report": _json_value(report),
            "cv_summary": _json_value(summary),
        }
        if user.role == "ml_reviewer":
            services = services_for(request)
            payload["cross_track_reports"] = _json_value(load_all_track_evaluations())
            payload["review_analytics"] = _json_value(services.history.repository.review_analytics())
            payload["auth_events"] = _json_value(
                services.users.list_auth_events(limit=50, user_id=user.user_id)
            )
        return payload

    @app.get("/api/model-card")
    def model_card(request: Request, track_id: Optional[str] = None):
        user = current_user(request)
        from skin_lesion.app.services import (
            MODEL_TRACKS, default_track_id_for_role, find_bundle, get_available_tracks,
            get_model_bundle, load_cv_summary, load_evaluation_report, load_model_card,
        )
        available = {track.track_id for track in get_available_tracks(user.role)}
        active_track = track_id or default_track_id_for_role(user.role)
        if active_track not in available:
            raise HTTPException(status_code=403, detail="This model track is not available for your role.")
        report = load_evaluation_report(active_track)
        summary = load_cv_summary(active_track)
        bundle_path = find_bundle(active_track)
        bundle = None
        if bundle_path is not None:
            try:
                bundle = get_model_bundle(str(bundle_path), track_id=active_track)
            except Exception:
                bundle = None
        card_path = ROOT / "artifacts" / MODEL_TRACKS[active_track].artifact_dir / "model_cards" / "model_card.md"
        return {
            "track_id": active_track,
            "track": _json_value(MODEL_TRACKS[active_track]),
            "markdown": load_model_card(active_track),
            "report": _json_value(report),
            "cv_summary": _json_value(summary),
            "bundle_artifact": bundle_path.name if bundle_path else None,
            "bundle_available": bundle is not None,
            "bundle": _bundle_summary(bundle),
            "card_artifact_exists": card_path.is_file(),
        }

    return app


app = create_app()
