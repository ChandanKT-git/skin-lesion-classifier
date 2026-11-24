"""Data access for model versions, predictions, probabilities, and audit events."""

import json
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple

from skin_lesion.dataclasses import HistoryRecord
from skin_lesion.exceptions import PersistenceError
from skin_lesion.persistence.connection import SQLiteConnectionManager

# SQLite's datetime('now') format; stored timestamps use it so text comparison is chronological.
SQL_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
AUDIT_EVENT_TYPES = ("saved", "viewed", "deleted", "expired")


def to_sql_datetime(value: datetime) -> str:
    """Normalizes a datetime to a naive-UTC SQLite timestamp string."""
    if value.tzinfo is not None:
        value = value.astimezone(timezone.utc).replace(tzinfo=None)
    return value.strftime(SQL_DATETIME_FORMAT)


def from_sql_datetime(value: Optional[str]) -> Optional[datetime]:
    if value is None:
        return None
    return datetime.strptime(value, SQL_DATETIME_FORMAT).replace(tzinfo=timezone.utc)


class PredictionRepository:
    def __init__(self, connection_manager: SQLiteConnectionManager):
        self.db = connection_manager

    # ------------------------------------------------------------------ model versions
    def register_model_version(self, version_record: Mapping[str, Any]) -> None:
        """Inserts a model version row; existing versions are left untouched."""
        required = ("model_version", "backbone_id", "config_hash", "bundle_path", "temperature")
        missing = [k for k in required if k not in version_record]
        if missing:
            raise PersistenceError(f"Model version record missing fields: {missing}")
        created_at = version_record.get("created_at") or datetime.now(timezone.utc)
        if isinstance(created_at, datetime):
            created_at = to_sql_datetime(created_at)
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO model_versions "
                    "(model_version, backbone_id, config_hash, bundle_path, temperature, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        str(version_record["model_version"]),
                        str(version_record["backbone_id"]),
                        str(version_record["config_hash"]),
                        str(version_record["bundle_path"]),
                        float(version_record["temperature"]),
                        created_at,
                    ),
                )
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to register model version: {exc}") from exc

    # ------------------------------------------------------------------ predictions
    def insert_prediction(
        self,
        record: HistoryRecord,
        audit_details: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """Atomically inserts the prediction, its probabilities and (optionally) a 'saved' audit event."""
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO predictions (prediction_id, model_version, created_at, predicted_class, "
                    "confidence, inconclusive, risk_flags_json, quality_gate_passed, image_storage_key, "
                    "retention_expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        record.prediction_id,
                        record.model_version,
                        to_sql_datetime(record.created_at),
                        record.predicted_class,
                        float(record.confidence),
                        int(bool(record.inconclusive)),
                        json.dumps(list(record.risk_flags)),
                        int(bool(record.quality_gate_passed)),
                        record.image_storage_key,
                        to_sql_datetime(record.retention_expires_at) if record.retention_expires_at else None,
                    ),
                )
                self._insert_probabilities(conn, record.prediction_id, record.probabilities)
                if audit_details is not None:
                    self._insert_audit(conn, record.prediction_id, "saved", audit_details)
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to insert prediction {record.prediction_id}: {exc}") from exc
        return record.prediction_id

    def insert_probabilities(self, prediction_id: str, probs: Mapping[str, float]) -> None:
        try:
            with self.db.transaction() as conn:
                self._insert_probabilities(conn, prediction_id, probs)
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to insert probabilities: {exc}") from exc

    @staticmethod
    def _insert_probabilities(conn: sqlite3.Connection, prediction_id: str, probs: Mapping[str, float]) -> None:
        if not probs:
            raise PersistenceError("Probability map must not be empty.")
        conn.executemany(
            "INSERT INTO prediction_probabilities (prediction_id, class_label, probability) VALUES (?, ?, ?)",
            [(prediction_id, str(label), float(p)) for label, p in probs.items()],
        )

    # ------------------------------------------------------------------ audit
    def record_audit_event(
        self,
        prediction_id: str,
        event_type: str,
        details_json: Optional[Mapping[str, Any]] = None,
    ) -> int:
        try:
            with self.db.transaction() as conn:
                return self._insert_audit(conn, prediction_id, event_type, details_json or {})
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to record audit event: {exc}") from exc

    @staticmethod
    def _insert_audit(
        conn: sqlite3.Connection, prediction_id: str, event_type: str, details: Mapping[str, Any]
    ) -> int:
        if event_type not in AUDIT_EVENT_TYPES:
            raise PersistenceError(f"Invalid audit event type: {event_type!r}")
        cursor = conn.execute(
            "INSERT INTO audit_events (prediction_id, event_type, event_at, details_json) VALUES (?, ?, ?, ?)",
            (prediction_id, event_type, to_sql_datetime(datetime.now(timezone.utc)), json.dumps(dict(details))),
        )
        return int(cursor.lastrowid)

    def list_audit_events(self, prediction_id: str) -> List[Dict[str, Any]]:
        rows = self.db.get_connection().execute(
            "SELECT event_id, prediction_id, event_type, event_at, details_json FROM audit_events "
            "WHERE prediction_id = ? ORDER BY event_id",
            (prediction_id,),
        ).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "prediction_id": r["prediction_id"],
                "event_type": r["event_type"],
                "event_at": from_sql_datetime(r["event_at"]),
                "details": json.loads(r["details_json"]),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------ queries
    @staticmethod
    def _build_where(filters: Optional[Mapping[str, Any]]) -> Tuple[str, List[Any]]:
        filters = dict(filters or {})
        clauses: List[str] = []
        params: List[Any] = []
        if filters.get("start_date") is not None:
            clauses.append("created_at >= ?")
            params.append(to_sql_datetime(filters["start_date"]))
        if filters.get("end_date") is not None:
            clauses.append("created_at <= ?")
            params.append(to_sql_datetime(filters["end_date"]))
        if filters.get("predicted_class"):
            clauses.append("predicted_class = ?")
            params.append(str(filters["predicted_class"]))
        if filters.get("min_confidence") is not None:
            clauses.append("confidence >= ?")
            params.append(float(filters["min_confidence"]))
        if filters.get("max_confidence") is not None:
            clauses.append("confidence <= ?")
            params.append(float(filters["max_confidence"]))
        if filters.get("risk_only"):
            clauses.append("risk_flags_json != '[]'")
        if filters.get("search"):
            clauses.append("(instr(lower(prediction_id), lower(?)) > 0 OR instr(lower(model_version), lower(?)) > 0)")
            params.extend([str(filters["search"]), str(filters["search"])])
        if filters.get("max_confidence") is not None:
            clauses.append("confidence <= ?")
            params.append(float(filters["max_confidence"]))
        if filters.get("inconclusive") is not None:
            clauses.append("inconclusive = ?")
            params.append(int(bool(filters["inconclusive"])))
        unknown = set(filters) - {
            "start_date", "end_date", "predicted_class", "min_confidence", "max_confidence", "inconclusive", "risk_only", "search"
        }
        if unknown:
            raise PersistenceError(f"Unknown history filters: {sorted(unknown)}")
        return (" WHERE " + " AND ".join(clauses)) if clauses else "", params

    def _probabilities_for(self, prediction_ids: List[str]) -> Dict[str, Dict[str, float]]:
        if not prediction_ids:
            return {}
        placeholders = ",".join("?" for _ in prediction_ids)
        rows = self.db.get_connection().execute(
            f"SELECT prediction_id, class_label, probability FROM prediction_probabilities "
            f"WHERE prediction_id IN ({placeholders})",
            prediction_ids,
        ).fetchall()
        result: Dict[str, Dict[str, float]] = {pid: {} for pid in prediction_ids}
        for r in rows:
            result[r["prediction_id"]][r["class_label"]] = float(r["probability"])
        return result

    @staticmethod
    def _row_to_record(row: sqlite3.Row, probabilities: Dict[str, float]) -> HistoryRecord:
        return HistoryRecord(
            prediction_id=row["prediction_id"],
            model_version=row["model_version"],
            created_at=from_sql_datetime(row["created_at"]),
            predicted_class=row["predicted_class"],
            confidence=float(row["confidence"]),
            inconclusive=bool(row["inconclusive"]),
            risk_flags=list(json.loads(row["risk_flags_json"])),
            quality_gate_passed=bool(row["quality_gate_passed"]),
            probabilities=probabilities,
            image_storage_key=row["image_storage_key"],
            retention_expires_at=from_sql_datetime(row["retention_expires_at"]),
        )

    def get_prediction(self, prediction_id: str) -> Optional[HistoryRecord]:
        row = self.db.get_connection().execute(
            "SELECT * FROM predictions WHERE prediction_id = ?", (prediction_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row, self._probabilities_for([prediction_id])[prediction_id])

    def list_predictions(
        self, filters: Optional[Mapping[str, Any]] = None, limit: int = 50, offset: int = 0
    ) -> List[HistoryRecord]:
        """Newest-first paginated listing with optional date/class/confidence/inconclusive filters."""
        if limit <= 0 or offset < 0:
            raise PersistenceError("limit must be positive and offset non-negative.")
        where, params = self._build_where(filters)
        rows = self.db.get_connection().execute(
            f"SELECT * FROM predictions{where} ORDER BY created_at DESC, prediction_id LIMIT ? OFFSET ?",
            [*params, int(limit), int(offset)],
        ).fetchall()
        probs = self._probabilities_for([r["prediction_id"] for r in rows])
        return [self._row_to_record(r, probs[r["prediction_id"]]) for r in rows]

    def count_predictions(self, filters: Optional[Mapping[str, Any]] = None) -> int:
        where, params = self._build_where(filters)
        return int(self.db.get_connection().execute(f"SELECT COUNT(*) FROM predictions{where}", params).fetchone()[0])

    def list_expired(self) -> List[Tuple[str, Optional[str]]]:
        """(prediction_id, image_storage_key) for rows whose retention window has passed."""
        rows = self.db.get_connection().execute(
            "SELECT prediction_id, image_storage_key FROM predictions "
            "WHERE retention_expires_at IS NOT NULL AND datetime('now') >= retention_expires_at"
        ).fetchall()
        return [(r["prediction_id"], r["image_storage_key"]) for r in rows]

    def list_image_keys(self) -> List[str]:
        rows = self.db.get_connection().execute(
            "SELECT image_storage_key FROM predictions WHERE image_storage_key IS NOT NULL"
        ).fetchall()
        return [r["image_storage_key"] for r in rows]

    # ------------------------------------------------------------------ deletion
    def delete_prediction(self, prediction_id: str) -> bool:
        """Deletes a prediction; probabilities and audit events go with it via ON DELETE CASCADE."""
        try:
            with self.db.transaction() as conn:
                cursor = conn.execute("DELETE FROM predictions WHERE prediction_id = ?", (prediction_id,))
                return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to delete prediction {prediction_id}: {exc}") from exc
