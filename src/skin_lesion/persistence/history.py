"""Opt-in case history: consent gating, retention cleanup, and fail-soft saving."""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from PIL import Image

from skin_lesion.dataclasses import HistoryRecord, PredictionResult
from skin_lesion.exceptions import PersistenceError
from skin_lesion.persistence.connection import SQLiteConnectionManager
from skin_lesion.persistence.image_store import ImageStore
from skin_lesion.persistence.repository import PredictionRepository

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
        self, result: PredictionResult, image: Optional[Image.Image], consent_given: bool
    ) -> Optional[HistoryRecord]:
        """Persists a case only with explicit consent; otherwise touches neither disk nor DB.

        Raises PersistenceError on failure, after removing any image already written.
        """
        if consent_given is not True:
            return None

        storage_key: Optional[str] = None
        if image is not None:
            storage_key = self.image_store.save(image)

        now = datetime.now(timezone.utc).replace(microsecond=0)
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
        )
        try:
            self.repository.insert_prediction(
                record,
                audit_details={
                    "consent_given": True,
                    "image_stored": storage_key is not None,
                    "config_hash": result.config_hash,
                    "retention_days": self.retention_days,
                },
            )
        except Exception as exc:
            if storage_key is not None:
                self.image_store.delete(storage_key)
            if isinstance(exc, PersistenceError):
                raise
            raise PersistenceError(f"Failed to save prediction: {exc}") from exc
        logger.info("Saved case %s with user consent.", record.prediction_id)
        return record

    def save_prediction_fail_soft(
        self, result: PredictionResult, image: Optional[Image.Image], consent_given: bool
    ) -> SaveOutcome:
        """Like save_prediction, but never raises: persistence errors become an error status."""
        if consent_given is not True:
            return SaveOutcome(status="skipped_no_consent")
        try:
            return SaveOutcome(status="saved", record=self.save_prediction(result, image, True))
        except Exception as exc:  # noqa: BLE001 - must not break the prediction view
            logger.error("Case history save failed: %s", exc)
            return SaveOutcome(status="error", error=str(exc))

    # ------------------------------------------------------------------ reading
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
    ) -> List[HistoryRecord]:
        return self.repository.list_predictions(
            self._filters(class_filter, min_confidence, start_date, end_date, inconclusive, max_confidence, risk_only, search), limit, offset
        )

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
    ) -> int:
        return self.repository.count_predictions(
            self._filters(class_filter, min_confidence, start_date, end_date, inconclusive, max_confidence, risk_only, search)
        )

    @staticmethod
    def _filters(class_filter, min_confidence, start_date, end_date, inconclusive, max_confidence=None, risk_only=False, search=None) -> Dict[str, Any]:
        return {
            "predicted_class": class_filter,
            "min_confidence": min_confidence,
            "start_date": start_date,
            "end_date": end_date,
            "inconclusive": inconclusive,
            "max_confidence": max_confidence,
            "risk_only": risk_only,
            "search": search,
        }

    def load_image(self, record: HistoryRecord) -> Optional[Image.Image]:
        if not record.image_storage_key:
            return None
        try:
            return self.image_store.load(record.image_storage_key)
        except PersistenceError:
            return None

    # ------------------------------------------------------------------ deletion & retention
    def delete_record(self, prediction_id: str) -> bool:
        """Deletes a case's DB rows (cascading) and then its stored image."""
        record = self.repository.get_prediction(prediction_id)
        if record is None:
            return False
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


def build_history_manager(
    persistence_config: Mapping[str, Any],
    base_dir: Union[str, Path] = ".",
) -> HistoryManager:
    """Wires connection, schema, repository, and image store from the config 'persistence' section."""
    base = Path(base_dir)
    db_path = Path(persistence_config["database_path"])
    img_dir = Path(persistence_config["image_storage_dir"])
    manager = SQLiteConnectionManager(db_path if db_path.is_absolute() else base / db_path)
    manager.initialize_schema()
    return HistoryManager(
        repository=PredictionRepository(manager),
        image_store=ImageStore(img_dir if img_dir.is_absolute() else base / img_dir),
        retention_days=int(persistence_config.get("retention_days", 90)),
    )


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
