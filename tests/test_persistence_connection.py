import sqlite3
import threading

import pytest

from skin_lesion.exceptions import PersistenceError
from skin_lesion.persistence.connection import SQLiteConnectionManager


@pytest.fixture
def manager(tmp_path):
    mgr = SQLiteConnectionManager(tmp_path / "db" / "test.db")
    mgr.initialize_schema()
    yield mgr
    mgr.close()


def test_foreign_keys_enabled_on_every_connection(manager):
    assert manager.get_connection().execute("PRAGMA foreign_keys;").fetchone()[0] == 1
    results = []

    def other_thread():
        conn = manager.get_connection()
        results.append(conn.execute("PRAGMA foreign_keys;").fetchone()[0])

    t = threading.Thread(target=other_thread)
    t.start()
    t.join()
    assert results == [1]


def test_wal_mode_enabled(manager):
    assert manager.get_connection().execute("PRAGMA journal_mode;").fetchone()[0].lower() == "wal"


def test_schema_creates_all_tables_and_is_idempotent(manager):
    manager.initialize_schema()
    tables = {
        r[0]
        for r in manager.get_connection().execute("SELECT name FROM sqlite_master WHERE type='table'")
    }
    assert {"model_versions", "predictions", "prediction_probabilities", "audit_events"} <= tables
    indexes = {
        r[0]
        for r in manager.get_connection().execute("SELECT name FROM sqlite_master WHERE type='index'")
    }
    assert "idx_predictions_created_at" in indexes


def test_foreign_key_violation_rejected(manager):
    with pytest.raises(sqlite3.IntegrityError):
        with manager.transaction() as conn:
            conn.execute(
                "INSERT INTO predictions (prediction_id, model_version, created_at, predicted_class, "
                "confidence, inconclusive, quality_gate_passed) VALUES ('p1', 'missing', '2026-01-01 00:00:00', "
                "'mel', 0.5, 0, 1)"
            )


def test_transaction_rolls_back_on_error(manager):
    with pytest.raises(RuntimeError):
        with manager.transaction() as conn:
            conn.execute(
                "INSERT INTO model_versions VALUES ('v1', 'dinov2_vits14', 'h', 'b.pth', 1.0, '2026-01-01 00:00:00')"
            )
            raise RuntimeError("boom")
    count = manager.get_connection().execute("SELECT COUNT(*) FROM model_versions").fetchone()[0]
    assert count == 0
    assert not manager.get_connection().in_transaction


def test_transaction_commits(manager):
    with manager.transaction() as conn:
        conn.execute(
            "INSERT INTO model_versions VALUES ('v1', 'dinov2_vits14', 'h', 'b.pth', 1.0, '2026-01-01 00:00:00')"
        )
    other = sqlite3.connect(str(manager.database_path))
    assert other.execute("SELECT COUNT(*) FROM model_versions").fetchone()[0] == 1
    other.close()


def test_nested_transaction_rejected(manager):
    with manager.transaction():
        with pytest.raises(PersistenceError):
            with manager.transaction():
                pass


def test_missing_schema_file_raises(tmp_path):
    mgr = SQLiteConnectionManager(tmp_path / "x.db", schema_path=tmp_path / "nope.sql")
    with pytest.raises(PersistenceError):
        mgr.initialize_schema()
    mgr.close()
