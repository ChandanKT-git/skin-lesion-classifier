"""Opt-in case history: consent gating, role-scoped access control, retention cleanup, and fail-soft saving."""

import logging
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from PIL import Image

from skin_lesion.dataclasses import CaseReview, HistoryRecord, PredictionResult, UserRecord
from skin_lesion.exceptions import AuthorizationError, PersistenceError
from skin_lesion.persistence.connection import SQLiteConnectionManager
from skin_lesion.persistence.image_store import ImageStore
from skin_lesion.persistence.repository import PredictionRepository
from skin_lesion.persistence.security import DEFAULT_ITERATIONS, MIN_PASSWORD_LENGTH
from skin_lesion.persistence.users import UserRepository

logger = logging.getLogger(__name__)


@dataclass
class SaveOutcome:
    """Result of a fail-soft save attempt shown to the UI."""

    status: str  # "saved" | "skipped_no_consent" | "error"
    record: Optional[HistoryRecord] = None
    error: Optional[str] = None


@dataclass
class CleanupReport:
    expired_deleted: int = 0
    orphan_files_deleted: int = 0


@dataclass
class PersistenceServices:
    """Unified persistence bundle sharing one SQLiteConnectionManager across history and auth."""

    db: SQLiteConnectionManager
    history: "HistoryManager"
    users: UserRepository
    auth_config: Dict[str, Any]


class HistoryManager:
    def __init__(
        self,
        repository: PredictionRepository,
        image_store: ImageStore,
        retention_days: int = 90,
    ):
        if retention_days <= 0:
            raise ValueError("retention_days must be positive.")
        self.repository = repository
        self.image_store = image_store
        self.retention_days = int(retention_days)

    # ------------------------------------------------------------------ model versions
    def register_model_bundle(self, bundle: Any, bundle_path: Union[str, Path]) -> None:
        """Registers the served bundle so saved predictions satisfy the model_versions foreign key."""
        self.repository.register_model_version({
            "model_version": bundle.model_version,
            "backbone_id": bundle.backbone_name,
            "config_hash": bundle.config_hash,
            "bundle_path": str(bundle_path),
            "temperature": float(bundle.temperature),
        })

    # ------------------------------------------------------------------ saving
    def save_prediction(
        self,
        result: PredictionResult,
        image: Optional[Image.Image],
        consent_given: bool,
        actor: Optional[UserRecord] = None,
        latency_s: Optional[float] = None,
        clinical_note: Optional[str] = None,
    ) -> Optional[HistoryRecord]:
        """Persists a case only with explicit consent; otherwise touches neither disk nor DB.

        Raises PersistenceError on failure, after removing any image already written.
        """
        if consent_given is not True:
            return None

        clean_note = clinical_note.strip() if isinstance(clinical_note, str) and clinical_note.strip() else None
        if clean_note is not None and (actor is None or actor.role != "doctor"):
            raise AuthorizationError("Only authenticated doctors may attach a clinical note when saving a case.")

        storage_key: Optional[str] = None
        if image is not None:
            storage_key = self.image_store.save(image)

        now = datetime.now(timezone.utc).replace(microsecond=0)
        latency_ms = float(latency_s) * 1000.0 if latency_s is not None and latency_s >= 0 else None
        record = HistoryRecord(
            prediction_id=uuid.uuid4().hex,
            model_version=result.model_version,
            created_at=now,
            predicted_class=result.predicted_class,
            confidence=float(result.confidence),
            inconclusive=bool(result.is_inconclusive),
            risk_flags=list(result.risk_flags),
            quality_gate_passed=bool(result.quality_gate_passed),
            probabilities=dict(result.class_probabilities),
            image_storage_key=storage_key,
            retention_expires_at=now + timedelta(days=self.retention_days),
            user_id=actor.user_id if actor is not None else None,
            owner_username=actor.username if actor is not None else None,
            blur_score=float(result.blur_score) if result.blur_score is not None else None,
            config_hash=str(result.config_hash) if result.config_hash else None,
            latency_ms=latency_ms,
            clinical_note_preview=clean_note,
        )
        try:
            self.repository.insert_prediction(
                record,
                audit_details={
                    "consent_given": True,
                    "image_stored": storage_key is not None,
                    "config_hash": result.config_hash,
                    "retention_days": self.retention_days,
                    "has_clinical_note": clean_note is not None,
                },
                actor=actor,
                clinical_note=clean_note,
            )
        except Exception as exc:
            if storage_key is not None:
                self.image_store.delete(storage_key)
            if isinstance(exc, (PersistenceError, AuthorizationError)):
                raise
            raise PersistenceError(f"Failed to save prediction: {exc}") from exc
        logger.info("Saved case %s with user consent.", record.prediction_id)
        return record

    def save_prediction_fail_soft(
        self,
        result: PredictionResult,
        image: Optional[Image.Image],
        consent_given: bool,
        actor: Optional[UserRecord] = None,
        latency_s: Optional[float] = None,
        clinical_note: Optional[str] = None,
    ) -> SaveOutcome:
        """Like save_prediction, but never raises: persistence errors become an error status."""
        if consent_given is not True:
            return SaveOutcome(status="skipped_no_consent")
        try:
            return SaveOutcome(
                status="saved",
                record=self.save_prediction(
                    result,
                    image,
                    True,
                    actor=actor,
                    latency_s=latency_s,
                    clinical_note=clinical_note,
                ),
            )
        except Exception as exc:  # noqa: BLE001 - must not break the prediction view
            logger.error("Case history save failed: %s", exc)
            return SaveOutcome(status="error", error=str(exc))

    # ------------------------------------------------------------------ role-scoped reading
    def _scope_filters(self, actor: Optional[UserRecord], base_filters: Dict[str, Any]) -> Dict[str, Any]:
        scoped = dict(base_filters)
        if actor is None:
            return scoped
        if actor.role == "doctor":
            if scoped.get("owner_username") and scoped["owner_username"].lower() != actor.username.lower():
                raise AuthorizationError("Doctors cannot filter by another user's cases.")
            if scoped.get("user_id") and scoped["user_id"] != actor.user_id:
                raise AuthorizationError("Doctors cannot query another user's cases.")
            if scoped.get("review_status") is not None:
                raise AuthorizationError("Doctors cannot filter by ML review status.")
            scoped["user_id"] = actor.user_id
            scoped.pop("owner_username", None)
        return scoped

    def list_history(
        self,
        class_filter: Optional[str] = None,
        min_confidence: Optional[float] = None,
        limit: int = 50,
        offset: int = 0,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        inconclusive: Optional[bool] = None,
        max_confidence: Optional[float] = None,
        risk_only: bool = False,
        search: Optional[str] = None,
        *,
        actor: Optional[UserRecord] = None,
        model_version: Optional[str] = None,
        risk_flag: Optional[Union[str, Sequence[str]]] = None,
        review_status: Optional[str] = None,
        owner_username: Optional[str] = None,
        quality_warning: bool = False,
        priority_sort: bool = False,
    ) -> List[HistoryRecord]:
        filters = self._scope_filters(
            actor,
            self._filters(
                class_filter,
                min_confidence,
                start_date,
                end_date,
                inconclusive,
                max_confidence=max_confidence,
                risk_only=risk_only,
                search=search,
                model_version=model_version,
                risk_flag=risk_flag,
                review_status=review_status,
                owner_username=owner_username,
                quality_warning=quality_warning,
            ),
        )
        records = self.repository.list_predictions(filters, limit, offset, priority_sort=priority_sort)
        if actor is not None and actor.role == "doctor":
            # Strip ML review verdicts from doctor-facing records per D4
            for r in records:
                r.review_status = None
                r.reviewer_label = None
        return records

    def count_history(
        self,
        class_filter: Optional[str] = None,
        min_confidence: Optional[float] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        inconclusive: Optional[bool] = None,
        max_confidence: Optional[float] = None,
        risk_only: bool = False,
        search: Optional[str] = None,
        *,
        actor: Optional[UserRecord] = None,
        model_version: Optional[str] = None,
        risk_flag: Optional[Union[str, Sequence[str]]] = None,
        review_status: Optional[str] = None,
        owner_username: Optional[str] = None,
        quality_warning: bool = False,
    ) -> int:
        filters = self._scope_filters(
            actor,
            self._filters(
                class_filter,
                min_confidence,
                start_date,
                end_date,
                inconclusive,
                max_confidence=max_confidence,
                risk_only=risk_only,
                search=search,
                model_version=model_version,
                risk_flag=risk_flag,
                review_status=review_status,
                owner_username=owner_username,
                quality_warning=quality_warning,
            ),
        )
        return self.repository.count_predictions(filters)

    def summary_counts(self, actor: Optional[UserRecord] = None) -> Dict[str, Any]:
        filters = self._scope_filters(actor, {})
        summary = self.repository.summary_counts(filters)
        if actor is not None and actor.role == "doctor":
            summary.pop("by_review_status", None)
            summary.pop("unreviewed", None)
        return summary

    def get_case(self, prediction_id: str, actor: Optional[UserRecord] = None) -> Optional[HistoryRecord]:
        """Returns a case if it exists and ``actor`` is permitted to view it; otherwise ``None``."""
        record = self.repository.get_prediction(prediction_id)
        if record is None:
            return None
        if actor is not None and actor.role == "doctor":
            if record.user_id != actor.user_id:
                return None
            record.review_status = None
            record.reviewer_label = None
        return record

    def record_view(
        self,
        prediction_id: str,
        actor: Optional[UserRecord] = None,
        surface: str = "case_history",
    ) -> int:
        case = self.get_case(prediction_id, actor=actor)
        if case is None:
            raise AuthorizationError(f"Case {prediction_id!r} not found or not accessible.")
        return self.repository.record_audit_event(
            prediction_id,
            "viewed",
            {"surface": surface},
            actor_user_id=actor.user_id if actor else None,
            actor_role=actor.role if actor else None,
        )

    def add_clinical_note(self, actor: UserRecord, prediction_id: str, clinical_notes: str) -> CaseReview:
        if actor.role != "doctor":
            raise AuthorizationError("Only doctors may add clinical notes.")
        record = self.repository.get_prediction(prediction_id)
        if record is None or record.user_id != actor.user_id:
            raise AuthorizationError("Doctors can only add clinical notes to their own saved cases.")
        return self.repository.insert_review(
            prediction_id=prediction_id,
            author=actor,
            review_kind="clinical_note",
            clinical_notes=clinical_notes,
        )

    def submit_review(
        self,
        actor: UserRecord,
        prediction_id: str,
        review_status: str,
        reviewer_label: Optional[str] = None,
        failure_mode_tags: Optional[Sequence[str]] = None,
        failure_mode_notes: Optional[str] = None,
    ) -> CaseReview:
        if actor.role != "ml_reviewer":
            raise AuthorizationError("Only ML Reviewers may submit case audit reviews.")
        record = self.repository.get_prediction(prediction_id)
        if record is None:
            raise PersistenceError(f"Prediction {prediction_id!r} does not exist.")
        return self.repository.insert_review(
            prediction_id=prediction_id,
            author=actor,
            review_kind="ml_review",
            review_status=review_status,
            reviewer_label=reviewer_label,
            failure_mode_tags=failure_mode_tags,
            failure_mode_notes=failure_mode_notes,
        )

    def list_reviews(self, prediction_id: str, actor: Optional[UserRecord] = None) -> List[CaseReview]:
        case = self.get_case(prediction_id, actor=actor)
        if case is None:
            raise AuthorizationError(f"Case {prediction_id!r} not found or not accessible.")
        if actor is not None and actor.role == "doctor":
            # Per D4: doctors see only clinical notes on their own cases
            return self.repository.list_reviews(prediction_id, kind="clinical_note")
        return self.repository.list_reviews(prediction_id)

    def list_audit_events(self, prediction_id: str, actor: Optional[UserRecord] = None) -> List[Dict[str, Any]]:
        case = self.get_case(prediction_id, actor=actor)
        if case is None:
            raise AuthorizationError(f"Case {prediction_id!r} not found or not accessible.")
        events = self.repository.list_audit_events(prediction_id)
        if actor is not None and actor.role == "doctor":
            # Hide ML review_submitted events from doctor audit view per D4
            events = [e for e in events if e["event_type"] != "review_submitted"]
        return events

    @staticmethod
    def _filters(
        class_filter,
        min_confidence,
        start_date,
        end_date,
        inconclusive,
        max_confidence=None,
        risk_only=False,
        search=None,
        model_version=None,
        risk_flag=None,
        review_status=None,
        owner_username=None,
        quality_warning=False,
    ) -> Dict[str, Any]:
        return {
            "predicted_class": class_filter,
            "min_confidence": min_confidence,
            "start_date": start_date,
            "end_date": end_date,
            "inconclusive": inconclusive,
            "max_confidence": max_confidence,
            "risk_only": risk_only,
            "search": search,
            "model_version": model_version,
            "risk_flag": risk_flag,
            "review_status": review_status,
            "owner_username": owner_username,
            "quality_warning": quality_warning,
        }

    def load_image(self, record: HistoryRecord) -> Optional[Image.Image]:
        if not record.image_storage_key:
            return None
        try:
            return self.image_store.load(record.image_storage_key)
        except PersistenceError:
            return None

    # ------------------------------------------------------------------ deletion & retention
    def delete_record(self, prediction_id: str, actor: Optional[UserRecord] = None) -> bool:
        """Deletes a case's DB rows (cascading) and then its stored image.

        Per D3: when ``actor`` is provided, only the owning doctor may delete a case.
        """
        record = self.repository.get_prediction(prediction_id)
        if record is None:
            return False
        if actor is not None:
            if actor.role != "doctor" or record.user_id != actor.user_id:
                raise AuthorizationError("Only the owning doctor may delete a saved case.")
        deleted = self.repository.delete_prediction(prediction_id)
        if record.image_storage_key:
            # A failure here leaves an orphan file that cleanup_expired_records reconciles.
            try:
                self.image_store.delete(record.image_storage_key)
            except PersistenceError as exc:
                logger.warning("Could not delete image for %s: %s", prediction_id, exc)
        logger.info("Deleted case %s at user request.", prediction_id)
        return deleted

    def cleanup_expired_records(self) -> int:
        """Purges cases past retention plus orphaned image files. Returns expired cases deleted."""
        return self.run_retention_cleanup().expired_deleted

    # ------------------------------------------------------------------ copilot reports
    def save_copilot_report(
        self,
        prediction_id: str,
        report_dict: Mapping[str, Any],
        *,
        actor: Optional[UserRecord] = None,
    ) -> None:
        """Persists a verified copilot report only if ``actor`` may access the saved case."""
        if actor is not None:
            record = self.get_case(prediction_id, actor=actor)
            if record is None:
                raise AuthorizationError("Case not found or not accessible.")
        self.repository.save_copilot_report(prediction_id, report_dict)

    def get_copilot_report(
        self,
        prediction_id: str,
        *,
        actor: Optional[UserRecord] = None,
        persona: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Returns the latest stored copilot report if ``actor`` may access ``prediction_id``."""
        if actor is not None:
            record = self.get_case(prediction_id, actor=actor)
            if record is None:
                return None
            if actor.role == "doctor":
                persona = "doctor"
        return self.repository.get_latest_copilot_report(prediction_id, persona=persona)

    def run_retention_cleanup(self) -> CleanupReport:
        report = CleanupReport()
        for prediction_id, storage_key in self.repository.list_expired():
            if self.repository.delete_prediction(prediction_id):
                report.expired_deleted += 1
            if storage_key:
                try:
                    self.image_store.delete(storage_key)
                except PersistenceError as exc:
                    logger.warning("Could not delete expired image %s: %s", storage_key, exc)

        referenced = set(self.repository.list_image_keys())
        for orphan in sorted(self.image_store.list_keys() - referenced):
            if self.image_store.delete(orphan):
                report.orphan_files_deleted += 1

        logger.info(
            "Retention cleanup: %d expired case(s) purged, %d orphan image(s) removed.",
            report.expired_deleted,
            report.orphan_files_deleted,
        )
        return report


def build_persistence(
    persistence_config: Mapping[str, Any],
    auth_config: Optional[Mapping[str, Any]] = None,
    base_dir: Union[str, Path] = ".",
) -> PersistenceServices:
    """Wires a single shared SQLiteConnectionManager for HistoryManager and UserRepository."""
    base = Path(base_dir)
    env_db = os.environ.get("DERMAAI_DB_PATH")
    db_path = Path(env_db) if env_db else Path(persistence_config["database_path"])
    img_dir = Path(persistence_config["image_storage_dir"])
    manager = SQLiteConnectionManager(db_path if db_path.is_absolute() else base / db_path)
    manager.initialize_schema()

    auth_cfg = dict(auth_config or {})
    users_repo = UserRepository(
        manager,
        hash_iterations=int(auth_cfg.get("pbkdf2_iterations", DEFAULT_ITERATIONS)),
        password_min_length=int(auth_cfg.get("password_min_length", MIN_PASSWORD_LENGTH)),
        max_failed_attempts=int(auth_cfg.get("max_failed_attempts", 5)),
        lockout_window_seconds=int(auth_cfg.get("lockout_window_seconds", 300)),
    )
    if auth_cfg.get("demo_accounts_enabled", True):
        users_repo.ensure_demo_users()

    history_mgr = HistoryManager(
        repository=PredictionRepository(manager),
        image_store=ImageStore(img_dir if img_dir.is_absolute() else base / img_dir),
        retention_days=int(persistence_config.get("retention_days", 90)),
    )
    return PersistenceServices(
        db=manager,
        history=history_mgr,
        users=users_repo,
        auth_config=auth_cfg,
    )


def build_history_manager(
    persistence_config: Mapping[str, Any],
    base_dir: Union[str, Path] = ".",
) -> HistoryManager:
    """Wires connection, schema, repository, and image store from the config 'persistence' section."""
    return build_persistence(persistence_config, auth_config=None, base_dir=base_dir).history


def run_startup_retention_cleanup(
    persistence_config: Mapping[str, Any],
    base_dir: Union[str, Path] = ".",
) -> Optional[CleanupReport]:
    """Lifecycle hook for app launch / CLI invocation. Never raises."""
    try:
        return build_history_manager(persistence_config, base_dir).run_retention_cleanup()
    except Exception as exc:  # noqa: BLE001 - startup must not fail on persistence problems
        logger.error("Startup retention cleanup failed: %s", exc)
        return None
