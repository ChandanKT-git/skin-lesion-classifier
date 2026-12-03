"""Tests for v1 -> v2 schema migration and idempotency."""

from pathlib import Path
import sqlite3

import pytest

from skin_lesion.exceptions import PersistenceError
from skin_lesion.persistence.connection import SQLiteConnectionManager
from skin_lesion.persistence.migrations import SCHEMA_VERSION, migrate_if_needed

SCHEMA_V1_PATH = Path(__file__).resolve().parent / "fixtures" / "schema_v1.sql"


def _create_v1_db(db_path: Path, with_legacy_rows: bool = True) -> None:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA_V1_PATH.read_text(encoding="utf-8"))
    if with_legacy_rows:
        conn.execute(
            "INSERT INTO model_versions (model_version, backbone_id, config_hash, bundle_path, temperature, created_at) "
            "VALUES ('1.0.0', 'dinov2_vits14', 'hash123', 'bundle.pth', 1.25, '2026-01-01 00:00:00')"
        )
        conn.execute(
            "INSERT INTO predictions (prediction_id, model_version, created_at, predicted_class, confidence, "
            "inconclusive, risk_flags_json, quality_gate_passed, image_storage_key, retention_expires_at) "
            "VALUES ('legacy_p1', '1.0.0', '2026-01-02 00:00:00', 'mel', 0.82, 0, '[\"mel\"]', 1, NULL, '2026-04-02 00:00:00')"
        )
        conn.execute(
            "INSERT INTO prediction_probabilities (prediction_id, class_label, probability) "
            "VALUES ('legacy_p1', 'mel', 0.82)"
        )
        conn.execute(
            "INSERT INTO audit_events (prediction_id, event_type, event_at, details_json) "
            "VALUES ('legacy_p1', 'saved', '2026-01-02 00:00:00', '{\"consent_given\":true}')"
        )
    conn.commit()
    conn.close()


def _column_map(conn: sqlite3.Connection, table_name: str):
    rows = conn.execute(f"PRAGMA table_info({table_name});").fetchall()
    return {r[1]: (r[2], r[3], r[5]) for r in rows}


def test_v1_database_migrates_to_v2_purges_unowned_predictions_and_preserves_models(tmp_path):
    db_path = tmp_path / "legacy.db"
    _create_v1_db(db_path, with_legacy_rows=True)

    mgr = SQLiteConnectionManager(db_path)
    mgr.initialize_schema()
    conn = mgr.get_connection()

    assert conn.execute("PRAGMA user_version;").fetchone()[0] == SCHEMA_VERSION
    assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
    assert conn.execute("PRAGMA foreign_key_check;").fetchall() == []

    # Model version preserved; unowned pre-v2 predictions purged per D2
    assert conn.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM prediction_probabilities").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0] == 0

    pred_cols = set(_column_map(conn, "predictions"))
    assert {"user_id", "blur_score", "config_hash", "latency_ms"} <= pred_cols

    audit_cols = set(_column_map(conn, "audit_events"))
    assert {"actor_user_id", "actor_role"} <= audit_cols

    # Re-running initialize_schema and migrate_if_needed is a no-op
    assert migrate_if_needed(conn) is False
    mgr.initialize_schema()
    assert conn.execute("PRAGMA user_version;").fetchone()[0] == SCHEMA_VERSION
    mgr.close()


def test_migrated_v1_and_fresh_v2_schemas_are_equivalent(tmp_path):
    migrated_path = tmp_path / "migrated.db"
    fresh_path = tmp_path / "fresh.db"
    _create_v1_db(migrated_path, with_legacy_rows=False)

    mgr_mig = SQLiteConnectionManager(migrated_path)
    mgr_mig.initialize_schema()

    mgr_fresh = SQLiteConnectionManager(fresh_path)
    mgr_fresh.initialize_schema()

    expected_tables = [
        "model_versions",
        "users",
        "user_sessions",
        "predictions",
        "prediction_probabilities",
        "audit_events",
        "case_reviews",
        "auth_events",
        "copilot_reports",
    ]
    for tbl in expected_tables:
        assert _column_map(mgr_mig.get_connection(), tbl) == _column_map(mgr_fresh.get_connection(), tbl)

    mgr_mig.close()
    mgr_fresh.close()


def test_migration_handles_new_audit_event_types_after_rebuild(tmp_path):
    db_path = tmp_path / "legacy_audit.db"
    _create_v1_db(db_path, with_legacy_rows=True)

    mgr = SQLiteConnectionManager(db_path)
    mgr.initialize_schema()
    conn = mgr.get_connection()

    with mgr.transaction():
        conn.execute(
            "INSERT INTO users (user_id, username, password_hash, role, is_demo, created_at) "
            "VALUES ('u1', 'doc1', '!', 'doctor', 0, '2026-01-01 00:00:00')"
        )
        conn.execute(
            "INSERT INTO predictions (prediction_id, model_version, created_at, predicted_class, confidence, "
            "inconclusive, risk_flags_json, quality_gate_passed, user_id) "
            "VALUES ('p_new', '1.0.0', '2026-01-03 00:00:00', 'nv', 0.90, 0, '[]', 1, 'u1')"
        )
        conn.execute(
            "INSERT INTO audit_events (prediction_id, event_type, event_at, actor_user_id, actor_role, details_json) "
            "VALUES ('p_new', 'note_added', '2026-01-03 00:01:00', 'u1', 'doctor', '{}')"
        )
        conn.execute(
            "INSERT INTO audit_events (prediction_id, event_type, event_at, actor_user_id, actor_role, details_json) "
            "VALUES ('p_new', 'review_submitted', '2026-01-03 00:02:00', 'u1', 'ml_reviewer', '{}')"
        )
    assert conn.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0] == 2
    mgr.close()


def test_migration_rolls_back_and_restores_foreign_keys_on_error(tmp_path, monkeypatch):
    db_path = tmp_path / "fail_mig.db"
    _create_v1_db(db_path, with_legacy_rows=True)

    import skin_lesion.persistence.migrations as mig_mod

    monkeypatch.setattr(mig_mod, "_AUTH_EVENTS_DDL", "CREATE TABLE broken_syntax (")

    mgr = SQLiteConnectionManager(db_path)
    with pytest.raises(PersistenceError):
        mgr.initialize_schema()

    conn = mgr.get_connection()
    assert conn.execute("PRAGMA foreign_keys;").fetchone()[0] == 1
    assert conn.execute("PRAGMA user_version;").fetchone()[0] == 0
    # Legacy row still intact after rollback
    assert conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0] == 1
    mgr.close()


def test_v2_database_migrates_to_v3_preserving_cases(tmp_path):
    db_path = tmp_path / "v2_upgrade.db"
    _create_v1_db(db_path, with_legacy_rows=False)
    mgr = SQLiteConnectionManager(db_path)
    mgr.initialize_schema()
    conn = mgr.get_connection()

    with mgr.transaction():
        conn.execute(
            "INSERT INTO model_versions VALUES ('1.0.0', 'dinov2_vits14', 'h', 'b.pth', 1.0, '2026-01-01 00:00:00')"
        )
        conn.execute(
            "INSERT INTO users (user_id, username, password_hash, role, is_demo, created_at) "
            "VALUES ('u1', 'doc1', '!', 'doctor', 0, '2026-01-01 00:00:00')"
        )
        conn.execute(
            "INSERT INTO predictions (prediction_id, model_version, created_at, predicted_class, confidence, "
            "inconclusive, risk_flags_json, quality_gate_passed, user_id) "
            "VALUES ('p_v2', '1.0.0', '2026-01-03 00:00:00', 'nv', 0.90, 0, '[]', 1, 'u1')"
        )
        conn.execute("DROP TABLE copilot_reports")
        conn.execute("PRAGMA user_version = 2")

    assert migrate_if_needed(conn) is True
    assert conn.execute("PRAGMA user_version;").fetchone()[0] == SCHEMA_VERSION
    assert conn.execute("SELECT COUNT(*) FROM predictions WHERE prediction_id = 'p_v2'").fetchone()[0] == 1
    assert "copilot_reports" in {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    mgr.close()
