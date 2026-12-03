"""Data access for model versions, predictions, probabilities, reviews, and audit events."""

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from skin_lesion.dataclasses import CaseReview, HistoryRecord, UserRecord
from skin_lesion.exceptions import PersistenceError
from skin_lesion.persistence.connection import SQLiteConnectionManager

# SQLite's datetime('now') format; stored timestamps use it so text comparison is chronological.
SQL_DATETIME_FORMAT = "%Y-%m-%d %H:%M:%S"
AUDIT_EVENT_TYPES = ("saved", "viewed", "deleted", "expired", "note_added", "review_submitted")
VALID_REVIEW_STATUSES = ("confirmed", "disagree", "uncertain", "excluded")
VALID_REVIEWER_LABELS = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc", "indeterminate")

_PREDICTION_SELECT_JOIN = """
SELECT
    p.*,
    u.username AS owner_username,
    mr.review_status AS review_status,
    mr.reviewer_label AS reviewer_label,
    cn.clinical_notes AS clinical_note_preview
FROM predictions p
LEFT JOIN users u ON u.user_id = p.user_id
LEFT JOIN case_reviews mr ON mr.review_id = (
    SELECT MAX(r2.review_id) FROM case_reviews r2
    WHERE r2.prediction_id = p.prediction_id AND r2.review_kind = 'ml_review'
)
LEFT JOIN case_reviews cn ON cn.review_id = (
    SELECT MAX(r3.review_id) FROM case_reviews r3
    WHERE r3.prediction_id = p.prediction_id AND r3.review_kind = 'clinical_note'
)
"""

_PREDICTION_FROM_JOIN = """
FROM predictions p
LEFT JOIN users u ON u.user_id = p.user_id
LEFT JOIN case_reviews mr ON mr.review_id = (
    SELECT MAX(r2.review_id) FROM case_reviews r2
    WHERE r2.prediction_id = p.prediction_id AND r2.review_kind = 'ml_review'
)
"""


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

    def distinct_model_versions(self) -> List[str]:
        rows = self.db.get_connection().execute(
            "SELECT DISTINCT model_version FROM predictions ORDER BY model_version DESC"
        ).fetchall()
        return [str(r["model_version"]) for r in rows if r["model_version"]]

    # ------------------------------------------------------------------ predictions
    def insert_prediction(
        self,
        record: HistoryRecord,
        audit_details: Optional[Mapping[str, Any]] = None,
        actor: Optional[UserRecord] = None,
        clinical_note: Optional[str] = None,
    ) -> str:
        """Atomically inserts the prediction, probabilities, 'saved' audit event, and optional clinical note."""
        actor_user_id = actor.user_id if actor is not None else record.user_id
        actor_role = actor.role if actor is not None else None
        clean_note = clinical_note.strip() if isinstance(clinical_note, str) and clinical_note.strip() else None
        if clean_note is not None:
            if actor is None or actor.role != "doctor":
                raise PersistenceError("Clinical notes require an authenticated doctor actor.")
            if len(clean_note) > 4000:
                raise PersistenceError("Clinical note must not exceed 4000 characters.")

        try:
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO predictions (prediction_id, model_version, created_at, predicted_class, "
                    "confidence, inconclusive, risk_flags_json, quality_gate_passed, image_storage_key, "
                    "retention_expires_at, user_id, blur_score, config_hash, latency_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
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
                        actor_user_id,
                        float(record.blur_score) if record.blur_score is not None else None,
                        str(record.config_hash) if record.config_hash else None,
                        float(record.latency_ms) if record.latency_ms is not None else None,
                    ),
                )
                self._insert_probabilities(conn, record.prediction_id, record.probabilities)
                if audit_details is not None:
                    self._insert_audit(
                        conn,
                        record.prediction_id,
                        "saved",
                        audit_details,
                        actor_user_id=actor_user_id,
                        actor_role=actor_role,
                    )
                if clean_note is not None and actor is not None:
                    review_id = self._insert_review_row(
                        conn,
                        prediction_id=record.prediction_id,
                        author_user_id=actor.user_id,
                        author_role="doctor",
                        review_kind="clinical_note",
                        clinical_notes=clean_note,
                    )
                    self._insert_audit(
                        conn,
                        record.prediction_id,
                        "note_added",
                        {"review_id": review_id, "length": len(clean_note)},
                        actor_user_id=actor.user_id,
                        actor_role=actor.role,
                    )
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
        actor_user_id: Optional[str] = None,
        actor_role: Optional[str] = None,
    ) -> int:
        try:
            with self.db.transaction() as conn:
                return self._insert_audit(
                    conn,
                    prediction_id,
                    event_type,
                    details_json or {},
                    actor_user_id=actor_user_id,
                    actor_role=actor_role,
                )
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to record audit event: {exc}") from exc

    @staticmethod
    def _insert_audit(
        conn: sqlite3.Connection,
        prediction_id: str,
        event_type: str,
        details: Mapping[str, Any],
        actor_user_id: Optional[str] = None,
        actor_role: Optional[str] = None,
    ) -> int:
        if event_type not in AUDIT_EVENT_TYPES:
            raise PersistenceError(f"Invalid audit event type: {event_type!r}")
        cursor = conn.execute(
            "INSERT INTO audit_events "
            "(prediction_id, event_type, event_at, actor_user_id, actor_role, details_json) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                prediction_id,
                event_type,
                to_sql_datetime(datetime.now(timezone.utc)),
                actor_user_id,
                actor_role,
                json.dumps(dict(details)),
            ),
        )
        return int(cursor.lastrowid)

    def list_audit_events(self, prediction_id: str) -> List[Dict[str, Any]]:
        rows = self.db.get_connection().execute(
            "SELECT a.event_id, a.prediction_id, a.event_type, a.event_at, "
            "a.actor_user_id, a.actor_role, a.details_json, u.username AS actor_username "
            "FROM audit_events a "
            "LEFT JOIN users u ON u.user_id = a.actor_user_id "
            "WHERE a.prediction_id = ? ORDER BY a.event_id",
            (prediction_id,),
        ).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "prediction_id": r["prediction_id"],
                "event_type": r["event_type"],
                "event_at": from_sql_datetime(r["event_at"]),
                "actor_user_id": r["actor_user_id"],
                "actor_role": r["actor_role"],
                "actor_username": r["actor_username"],
                "details": json.loads(r["details_json"]),
            }
            for r in rows
        ]

    # ------------------------------------------------------------------ case reviews & clinical notes
    def insert_review(
        self,
        prediction_id: str,
        author: UserRecord,
        review_kind: str,
        clinical_notes: Optional[str] = None,
        review_status: Optional[str] = None,
        reviewer_label: Optional[str] = None,
        failure_mode_tags: Optional[Sequence[str]] = None,
        failure_mode_notes: Optional[str] = None,
    ) -> CaseReview:
        """Atomically appends a clinical note or ML review row and its corresponding audit event."""
        if review_kind not in ("clinical_note", "ml_review"):
            raise PersistenceError(f"Invalid review_kind: {review_kind!r}")

        clean_clinical = clinical_notes.strip() if isinstance(clinical_notes, str) and clinical_notes.strip() else None
        clean_failure_notes = (
            failure_mode_notes.strip() if isinstance(failure_mode_notes, str) and failure_mode_notes.strip() else None
        )
        tags_list = [str(t).strip() for t in (failure_mode_tags or []) if str(t).strip()]

        if review_kind == "clinical_note":
            if author.role != "doctor":
                raise PersistenceError("Only doctors can add clinical_note reviews.")
            if not clean_clinical:
                raise PersistenceError("Clinical note text must not be empty.")
            if len(clean_clinical) > 4000:
                raise PersistenceError("Clinical note must not exceed 4000 characters.")
            review_status = None
            reviewer_label = None
            tags_list = []
            clean_failure_notes = None
            audit_type = "note_added"
            audit_meta: Dict[str, Any] = {"length": len(clean_clinical)}
        else:
            if author.role != "ml_reviewer":
                raise PersistenceError("Only ml_reviewer users can submit ml_review entries.")
            if review_status not in VALID_REVIEW_STATUSES:
                raise PersistenceError(f"Invalid review_status {review_status!r}; must be in {VALID_REVIEW_STATUSES}.")
            if reviewer_label is not None and reviewer_label != "":
                if reviewer_label not in VALID_REVIEWER_LABELS:
                    raise PersistenceError(
                        f"Invalid reviewer_label {reviewer_label!r}; must be in {VALID_REVIEWER_LABELS}."
                    )
            else:
                reviewer_label = None
            if clean_failure_notes and len(clean_failure_notes) > 4000:
                raise PersistenceError("failure_mode_notes must not exceed 4000 characters.")
            clean_clinical = None
            audit_type = "review_submitted"
            audit_meta = {
                "review_status": review_status,
                "reviewer_label": reviewer_label,
                "failure_mode_tags": tags_list,
            }

        try:
            with self.db.transaction() as conn:
                review_id = self._insert_review_row(
                    conn,
                    prediction_id=prediction_id,
                    author_user_id=author.user_id,
                    author_role=author.role,
                    review_kind=review_kind,
                    clinical_notes=clean_clinical,
                    review_status=review_status,
                    reviewer_label=reviewer_label,
                    failure_mode_tags=tags_list,
                    failure_mode_notes=clean_failure_notes,
                )
                audit_meta["review_id"] = review_id
                self._insert_audit(
                    conn,
                    prediction_id,
                    audit_type,
                    audit_meta,
                    actor_user_id=author.user_id,
                    actor_role=author.role,
                )
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to insert {review_kind} for {prediction_id}: {exc}") from exc

        reviews = [r for r in self.list_reviews(prediction_id, kind=review_kind) if r.review_id == review_id]
        if not reviews:
            raise PersistenceError("Inserted review could not be retrieved.")
        return reviews[0]

    @staticmethod
    def _insert_review_row(
        conn: sqlite3.Connection,
        prediction_id: str,
        author_user_id: str,
        author_role: str,
        review_kind: str,
        clinical_notes: Optional[str] = None,
        review_status: Optional[str] = None,
        reviewer_label: Optional[str] = None,
        failure_mode_tags: Optional[Sequence[str]] = None,
        failure_mode_notes: Optional[str] = None,
    ) -> int:
        cursor = conn.execute(
            "INSERT INTO case_reviews "
            "(prediction_id, author_user_id, author_role, review_kind, clinical_notes, "
            "review_status, reviewer_label, failure_mode_tags_json, failure_mode_notes, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                prediction_id,
                author_user_id,
                author_role,
                review_kind,
                clinical_notes,
                review_status,
                reviewer_label,
                json.dumps(list(failure_mode_tags or [])),
                failure_mode_notes,
                to_sql_datetime(datetime.now(timezone.utc)),
            ),
        )
        return int(cursor.lastrowid)

    def list_reviews(self, prediction_id: str, kind: Optional[str] = None) -> List[CaseReview]:
        params: List[Any] = [prediction_id]
        kind_clause = ""
        if kind is not None:
            if kind not in ("clinical_note", "ml_review"):
                raise PersistenceError(f"Invalid review kind filter: {kind!r}")
            kind_clause = " AND r.review_kind = ?"
            params.append(kind)
        rows = self.db.get_connection().execute(
            "SELECT r.*, u.username AS author_username "
            "FROM case_reviews r "
            "LEFT JOIN users u ON u.user_id = r.author_user_id "
            f"WHERE r.prediction_id = ?{kind_clause} "
            "ORDER BY r.review_id ASC",
            params,
        ).fetchall()
        return [
            CaseReview(
                review_id=int(r["review_id"]),
                prediction_id=r["prediction_id"],
                author_user_id=r["author_user_id"],
                author_role=r["author_role"],
                review_kind=r["review_kind"],
                created_at=from_sql_datetime(r["created_at"]),
                author_username=r["author_username"],
                clinical_notes=r["clinical_notes"],
                review_status=r["review_status"],
                reviewer_label=r["reviewer_label"],
                failure_mode_tags=list(json.loads(r["failure_mode_tags_json"] or "[]")),
                failure_mode_notes=r["failure_mode_notes"],
            )
            for r in rows
        ]

    # ------------------------------------------------------------------ queries
    @staticmethod
    def _build_where(filters: Optional[Mapping[str, Any]]) -> Tuple[str, List[Any]]:
        filters = dict(filters or {})
        clauses: List[str] = []
        params: List[Any] = []
        if filters.get("user_id") is not None:
            clauses.append("p.user_id = ?")
            params.append(str(filters["user_id"]))
        if filters.get("owner_username"):
            clauses.append("lower(u.username) = lower(?)")
            params.append(str(filters["owner_username"]).strip())
        if filters.get("model_version"):
            clauses.append("p.model_version = ?")
            params.append(str(filters["model_version"]))
        if filters.get("start_date") is not None:
            clauses.append("p.created_at >= ?")
            params.append(to_sql_datetime(filters["start_date"]))
        if filters.get("end_date") is not None:
            clauses.append("p.created_at <= ?")
            params.append(to_sql_datetime(filters["end_date"]))
        if filters.get("predicted_class"):
            clauses.append("p.predicted_class = ?")
            params.append(str(filters["predicted_class"]))
        if filters.get("min_confidence") is not None:
            clauses.append("p.confidence >= ?")
            params.append(float(filters["min_confidence"]))
        if filters.get("max_confidence") is not None:
            clauses.append("p.confidence <= ?")
            params.append(float(filters["max_confidence"]))
        if filters.get("risk_only"):
            clauses.append("p.risk_flags_json != '[]'")
        if filters.get("risk_flag"):
            rf = filters["risk_flag"]
            if isinstance(rf, (list, tuple, set)):
                rf_list = [str(x) for x in rf if str(x)]
                if rf_list:
                    placeholders = ",".join("?" for _ in rf_list)
                    clauses.append(
                        f"EXISTS (SELECT 1 FROM json_each(p.risk_flags_json) WHERE value IN ({placeholders}))"
                    )
                    params.extend(rf_list)
            else:
                clauses.append("EXISTS (SELECT 1 FROM json_each(p.risk_flags_json) WHERE value = ?)")
                params.append(str(rf))
        if filters.get("review_status"):
            rs = str(filters["review_status"])
            if rs == "unreviewed":
                clauses.append("mr.review_status IS NULL")
            else:
                clauses.append("mr.review_status = ?")
                params.append(rs)
        if filters.get("quality_warning"):
            clauses.append("(p.blur_score IS NOT NULL AND p.blur_score < 35.0)")
        if filters.get("search"):
            clauses.append(
                "(instr(lower(p.prediction_id), lower(?)) > 0 "
                "OR instr(lower(p.model_version), lower(?)) > 0 "
                "OR instr(lower(coalesce(u.username, '')), lower(?)) > 0)"
            )
            params.extend([str(filters["search"]), str(filters["search"]), str(filters["search"])])
        if filters.get("inconclusive") is not None:
            clauses.append("p.inconclusive = ?")
            params.append(int(bool(filters["inconclusive"])))

        allowed_keys = {
            "user_id",
            "owner_username",
            "model_version",
            "start_date",
            "end_date",
            "predicted_class",
            "min_confidence",
            "max_confidence",
            "inconclusive",
            "risk_only",
            "risk_flag",
            "review_status",
            "quality_warning",
            "search",
        }
        unknown = set(filters) - allowed_keys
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
        keys = row.keys()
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
            user_id=row["user_id"] if "user_id" in keys else None,
            owner_username=row["owner_username"] if "owner_username" in keys else None,
            blur_score=float(row["blur_score"]) if ("blur_score" in keys and row["blur_score"] is not None) else None,
            config_hash=row["config_hash"] if "config_hash" in keys else None,
            latency_ms=float(row["latency_ms"]) if ("latency_ms" in keys and row["latency_ms"] is not None) else None,
            review_status=row["review_status"] if "review_status" in keys else None,
            reviewer_label=row["reviewer_label"] if "reviewer_label" in keys else None,
            clinical_note_preview=row["clinical_note_preview"] if "clinical_note_preview" in keys else None,
        )

    def get_prediction(self, prediction_id: str) -> Optional[HistoryRecord]:
        row = self.db.get_connection().execute(
            f"{_PREDICTION_SELECT_JOIN} WHERE p.prediction_id = ?",
            (prediction_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_record(row, self._probabilities_for([prediction_id])[prediction_id])

    def list_predictions(
        self,
        filters: Optional[Mapping[str, Any]] = None,
        limit: int = 50,
        offset: int = 0,
        priority_sort: bool = False,
    ) -> List[HistoryRecord]:
        """Paginated listing with optional filters and 'needs attention' priority sorting."""
        if limit <= 0 or offset < 0:
            raise PersistenceError("limit must be positive and offset non-negative.")
        where, params = self._build_where(filters)
        if priority_sort:
            order_by = (
                "ORDER BY (CASE WHEN mr.review_status IS NULL THEN 0 ELSE 1 END) ASC, "
                "(CASE WHEN p.risk_flags_json != '[]' THEN 0 ELSE 1 END) ASC, "
                "p.created_at DESC, p.prediction_id"
            )
        else:
            order_by = "ORDER BY p.created_at DESC, p.prediction_id"
        rows = self.db.get_connection().execute(
            f"{_PREDICTION_SELECT_JOIN}{where} {order_by} LIMIT ? OFFSET ?",
            [*params, int(limit), int(offset)],
        ).fetchall()
        probs = self._probabilities_for([r["prediction_id"] for r in rows])
        return [self._row_to_record(r, probs[r["prediction_id"]]) for r in rows]

    def count_predictions(self, filters: Optional[Mapping[str, Any]] = None) -> int:
        where, params = self._build_where(filters)
        return int(
            self.db.get_connection()
            .execute(f"SELECT COUNT(*) {_PREDICTION_FROM_JOIN}{where}", params)
            .fetchone()[0]
        )

    def summary_counts(self, filters: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Returns role-scoped summary counts (total, high_risk, inconclusive, unreviewed, expiring_soon, by_class)."""
        where, params = self._build_where(filters)
        conn = self.db.get_connection()
        soon_cutoff = to_sql_datetime(datetime.now(timezone.utc) + timedelta(days=14))
        row = conn.execute(
            f"""
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN p.risk_flags_json != '[]' THEN 1 ELSE 0 END), 0) AS high_risk,
                COALESCE(SUM(CASE WHEN p.inconclusive = 1 THEN 1 ELSE 0 END), 0) AS inconclusive,
                COALESCE(SUM(CASE WHEN mr.review_status IS NULL THEN 1 ELSE 0 END), 0) AS unreviewed,
                COALESCE(SUM(CASE WHEN p.retention_expires_at IS NOT NULL AND p.retention_expires_at <= ? THEN 1 ELSE 0 END), 0) AS expiring_soon
            {_PREDICTION_FROM_JOIN}{where}
            """,
            [soon_cutoff, *params],
        ).fetchone()
        class_rows = conn.execute(
            f"SELECT p.predicted_class, COUNT(*) AS n {_PREDICTION_FROM_JOIN}{where} "
            "GROUP BY p.predicted_class ORDER BY p.predicted_class",
            params,
        ).fetchall()
        status_rows = conn.execute(
            f"SELECT COALESCE(mr.review_status, 'unreviewed') AS status, COUNT(*) AS n "
            f"{_PREDICTION_FROM_JOIN}{where} GROUP BY COALESCE(mr.review_status, 'unreviewed')",
            params,
        ).fetchall()
        return {
            "total": int(row["total"] or 0),
            "high_risk": int(row["high_risk"] or 0),
            "inconclusive": int(row["inconclusive"] or 0),
            "unreviewed": int(row["unreviewed"] or 0),
            "expiring_soon": int(row["expiring_soon"] or 0),
            "by_class": {r["predicted_class"]: int(r["n"]) for r in class_rows},
            "by_review_status": {r["status"]: int(r["n"]) for r in status_rows},
        }

    def review_analytics(self) -> Dict[str, Any]:
        """Aggregates ML Reviewer adjudication telemetry across all saved cases."""
        conn = self.db.get_connection()
        counts = self.summary_counts()
        agreement_rows = conn.execute(
            f"""
            SELECT p.predicted_class, mr.reviewer_label, mr.review_status, mr.failure_mode_tags_json
            {_PREDICTION_FROM_JOIN}
            WHERE mr.review_status IS NOT NULL
            """
        ).fetchall()
        label_matches = 0
        label_compared = 0
        tag_counts: Dict[str, int] = {}
        for r in agreement_rows:
            if r["reviewer_label"] and r["reviewer_label"] != "indeterminate":
                label_compared += 1
                if r["reviewer_label"] == r["predicted_class"]:
                    label_matches += 1
            for tag in json.loads(r["failure_mode_tags_json"] or "[]"):
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        version_rows = conn.execute(
            "SELECT model_version, COUNT(*) AS n FROM predictions GROUP BY model_version ORDER BY model_version DESC"
        ).fetchall()
        return {
            "total_cases": counts["total"],
            "by_review_status": counts["by_review_status"],
            "label_compared": label_compared,
            "label_matches": label_matches,
            "label_agreement_rate": (label_matches / label_compared) if label_compared > 0 else None,
            "failure_mode_tag_counts": dict(sorted(tag_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "by_model_version": {r["model_version"]: int(r["n"]) for r in version_rows},
        }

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

    # ------------------------------------------------------------------ copilot reports
    def save_copilot_report(self, prediction_id: str, report_dict: Mapping[str, Any]) -> None:
        """Persists a verified CopilotReport tied to a consent-saved prediction."""
        telemetry = report_dict.get("telemetry") or {}
        verification = report_dict.get("policy_verification") or {}
        created_at = report_dict.get("created_at") or datetime.now(timezone.utc)
        if isinstance(created_at, datetime):
            created_at_str = to_sql_datetime(created_at)
        else:
            created_at_str = str(created_at)
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO copilot_reports "
                    "(report_id, prediction_id, persona, generation_mode, provider, model_name, "
                    "prompt_version, verifier_passed, report_json, latency_ms, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        str(report_dict["report_id"]),
                        prediction_id,
                        str(report_dict["persona"]),
                        str(telemetry.get("generation_mode", "deterministic_fallback")),
                        str(telemetry.get("provider", "fallback")),
                        str(telemetry.get("model_name", "deterministic-policy-v1")),
                        str(telemetry.get("prompt_version", "copilot-v1.0")),
                        1 if verification.get("passed", True) else 0,
                        json.dumps(dict(report_dict)),
                        float(telemetry["latency_ms"]) if telemetry.get("latency_ms") is not None else None,
                        created_at_str,
                    ),
                )
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to save copilot report for {prediction_id}: {exc}") from exc

    def get_latest_copilot_report(
        self, prediction_id: str, persona: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Returns the most recent saved CopilotReport JSON dict for ``prediction_id``."""
        conn = self.db.get_connection()
        if persona is not None:
            row = conn.execute(
                "SELECT report_json FROM copilot_reports "
                "WHERE prediction_id = ? AND persona = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (prediction_id, persona),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT report_json FROM copilot_reports "
                "WHERE prediction_id = ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (prediction_id,),
            ).fetchone()
        if row is None:
            return None
        try:
            parsed = json.loads(row["report_json"])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None

    # ------------------------------------------------------------------ deletion
    def delete_prediction(self, prediction_id: str) -> bool:
        """Deletes a prediction; probabilities, reviews, and audit events go with it via ON DELETE CASCADE."""
        try:
            with self.db.transaction() as conn:
                cursor = conn.execute("DELETE FROM predictions WHERE prediction_id = ?", (prediction_id,))
                return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to delete prediction {prediction_id}: {exc}") from exc
