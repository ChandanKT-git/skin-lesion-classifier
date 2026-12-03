"""Idempotent, versioned SQLite schema migration (v1 -> v2 -> v3)."""

import logging
import sqlite3
from typing import Set

from skin_lesion.exceptions import PersistenceError

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 3

_USERS_DDL = """
CREATE TABLE IF NOT EXISTS users (
    user_id TEXT PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE
        CHECK (length(username) BETWEEN 3 AND 32),
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('doctor','ml_reviewer')),
    display_name TEXT,
    is_demo INTEGER NOT NULL DEFAULT 0 CHECK (is_demo IN (0,1)),
    created_at TEXT NOT NULL,
    last_login_at TEXT
)
"""

_USER_SESSIONS_DDL = """
CREATE TABLE IF NOT EXISTS user_sessions (
    session_token_hash TEXT PRIMARY KEY,
    user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    revoked_at TEXT
)
"""

_CASE_REVIEWS_DDL = """
CREATE TABLE IF NOT EXISTS case_reviews (
    review_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL,
    author_user_id TEXT NOT NULL,
    author_role TEXT NOT NULL CHECK (author_role IN ('doctor','ml_reviewer')),
    review_kind TEXT NOT NULL CHECK (review_kind IN ('clinical_note','ml_review')),
    clinical_notes TEXT CHECK (clinical_notes IS NULL OR length(clinical_notes) <= 4000),
    review_status TEXT CHECK (review_status IS NULL OR review_status IN
        ('confirmed','disagree','uncertain','excluded')),
    reviewer_label TEXT CHECK (reviewer_label IS NULL OR reviewer_label IN
        ('akiec','bcc','bkl','df','mel','nv','vasc','indeterminate')),
    failure_mode_tags_json TEXT NOT NULL DEFAULT '[]',
    failure_mode_notes TEXT CHECK (failure_mode_notes IS NULL OR length(failure_mode_notes) <= 4000),
    created_at TEXT NOT NULL,
    CHECK (
        (review_kind = 'clinical_note' AND author_role = 'doctor'
            AND clinical_notes IS NOT NULL AND review_status IS NULL AND reviewer_label IS NULL)
     OR (review_kind = 'ml_review' AND author_role = 'ml_reviewer'
            AND review_status IS NOT NULL AND clinical_notes IS NULL)
    ),
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE,
    FOREIGN KEY (author_user_id) REFERENCES users(user_id)
)
"""

_AUTH_EVENTS_DDL = """
CREATE TABLE IF NOT EXISTS auth_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT REFERENCES users(user_id),
    username TEXT,
    event_type TEXT NOT NULL CHECK (event_type IN
        ('registered','login','demo_login','login_failed','logout')),
    event_at TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}'
)
"""

_COPILOT_REPORTS_DDL = """
CREATE TABLE IF NOT EXISTS copilot_reports (
    report_id TEXT PRIMARY KEY,
    prediction_id TEXT NOT NULL,
    persona TEXT NOT NULL CHECK (persona IN ('doctor','ml_reviewer')),
    generation_mode TEXT NOT NULL CHECK (generation_mode IN ('vlm','deterministic_fallback')),
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    verifier_passed INTEGER NOT NULL CHECK (verifier_passed IN (0,1)),
    report_json TEXT NOT NULL,
    latency_ms REAL CHECK (latency_ms IS NULL OR latency_ms >= 0),
    created_at TEXT NOT NULL,
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE
)
"""

_AUDIT_EVENTS_V2_DDL = """
CREATE TABLE audit_events_v2 (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL,
    event_type TEXT NOT NULL CHECK (event_type IN
        ('saved','viewed','deleted','expired','note_added','review_submitted')),
    event_at TEXT NOT NULL,
    actor_user_id TEXT,
    actor_role TEXT CHECK (actor_role IS NULL OR actor_role IN ('doctor','ml_reviewer','system')),
    details_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (prediction_id) REFERENCES predictions(prediction_id) ON DELETE CASCADE,
    FOREIGN KEY (actor_user_id) REFERENCES users(user_id)
)
"""


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _table_columns(conn: sqlite3.Connection, table_name: str) -> Set[str]:
    rows = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    return {r[1] for r in rows}


def _audit_needs_rebuild(conn: sqlite3.Connection) -> bool:
    if not _table_exists(conn, "audit_events"):
        return False
    cols = _table_columns(conn, "audit_events")
    if "actor_user_id" not in cols or "actor_role" not in cols:
        return True
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'audit_events'"
    ).fetchone()
    ddl = (row[0] if row else "") or ""
    return "note_added" not in ddl or "review_submitted" not in ddl


def migrate_if_needed(conn: sqlite3.Connection) -> bool:
    """Upgrades a pre-v3 SQLite database in place before schema.sql is replayed.

    Returns True if a migration was executed, False if the database was
    already at >= v3 or was completely empty (fresh).
    """
    current_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
    if current_version >= SCHEMA_VERSION:
        return False

    if not _table_exists(conn, "predictions"):
        # Fresh database; initialize_schema() will run docs/schema.sql and set user_version.
        return False

    if conn.in_transaction:
        raise PersistenceError("Cannot run schema migration inside an active transaction.")

    try:
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute("BEGIN IMMEDIATE;")
        try:
            # Re-check version under the write lock in case another process migrated first.
            locked_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
            if locked_version >= SCHEMA_VERSION:
                conn.execute("COMMIT;")
                return False

            if locked_version < 2:
                conn.execute(_USERS_DDL)
                conn.execute(_USER_SESSIONS_DDL)

                pred_cols = _table_columns(conn, "predictions")
                # Per D2: purge any unattributed pre-v2 prediction rows while preserving model_versions.
                if "user_id" not in pred_cols:
                    if _table_exists(conn, "audit_events"):
                        conn.execute("DELETE FROM audit_events;")
                    if _table_exists(conn, "prediction_probabilities"):
                        conn.execute("DELETE FROM prediction_probabilities;")
                    conn.execute("DELETE FROM predictions;")
                else:
                    if _table_exists(conn, "audit_events"):
                        conn.execute(
                            "DELETE FROM audit_events WHERE prediction_id IN "
                            "(SELECT prediction_id FROM predictions WHERE user_id IS NULL);"
                        )
                    if _table_exists(conn, "prediction_probabilities"):
                        conn.execute(
                            "DELETE FROM prediction_probabilities WHERE prediction_id IN "
                            "(SELECT prediction_id FROM predictions WHERE user_id IS NULL);"
                        )
                    conn.execute("DELETE FROM predictions WHERE user_id IS NULL;")

                alter_specs = [
                    ("user_id", "ALTER TABLE predictions ADD COLUMN user_id TEXT REFERENCES users(user_id)"),
                    ("blur_score", "ALTER TABLE predictions ADD COLUMN blur_score REAL"),
                    ("config_hash", "ALTER TABLE predictions ADD COLUMN config_hash TEXT"),
                    (
                        "latency_ms",
                        "ALTER TABLE predictions ADD COLUMN latency_ms REAL "
                        "CHECK (latency_ms IS NULL OR latency_ms >= 0)",
                    ),
                ]
                for col_name, alter_sql in alter_specs:
                    if col_name not in pred_cols:
                        conn.execute(alter_sql)

                if _audit_needs_rebuild(conn):
                    audit_cols = _table_columns(conn, "audit_events")
                    conn.execute("DROP TABLE IF EXISTS audit_events_v2;")
                    conn.execute(_AUDIT_EVENTS_V2_DDL)
                    if {"actor_user_id", "actor_role"} <= audit_cols:
                        conn.execute(
                            "INSERT INTO audit_events_v2 "
                            "(event_id, prediction_id, event_type, event_at, actor_user_id, actor_role, details_json) "
                            "SELECT event_id, prediction_id, event_type, event_at, actor_user_id, actor_role, details_json "
                            "FROM audit_events;"
                        )
                    else:
                        conn.execute(
                            "INSERT INTO audit_events_v2 "
                            "(event_id, prediction_id, event_type, event_at, actor_user_id, actor_role, details_json) "
                            "SELECT event_id, prediction_id, event_type, event_at, NULL, NULL, details_json "
                            "FROM audit_events;"
                        )
                    conn.execute("DROP TABLE audit_events;")
                    conn.execute("ALTER TABLE audit_events_v2 RENAME TO audit_events;")

                conn.execute(_CASE_REVIEWS_DDL)
                conn.execute(_AUTH_EVENTS_DDL)

            # v2 -> v3: add consent-scoped copilot_reports table
            conn.execute(_COPILOT_REPORTS_DDL)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_copilot_reports_case ON "
                "copilot_reports(prediction_id, persona, created_at);"
            )

            violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
            if violations:
                raise PersistenceError(f"Foreign key check failed during v{SCHEMA_VERSION} migration: {violations}")

            conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
            conn.execute("COMMIT;")
            logger.info("Migrated SQLite schema to v%d.", SCHEMA_VERSION)
            return True
        except BaseException as exc:
            conn.execute("ROLLBACK;")
            if isinstance(exc, PersistenceError):
                raise
            raise PersistenceError(f"Schema migration to v{SCHEMA_VERSION} failed: {exc}") from exc
    finally:
        conn.execute("PRAGMA foreign_keys = ON;")
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        if fk_enabled != 1:
            raise PersistenceError("Could not re-enable SQLite foreign keys after migration.")
