"""Foreign key and CHECK constraint tests for Schema v2 entities."""

import sqlite3

import pytest

from skin_lesion.persistence.connection import SQLiteConnectionManager


@pytest.fixture
def manager(tmp_path):
    mgr = SQLiteConnectionManager(tmp_path / "fk_v2.db")
    mgr.initialize_schema()
    with mgr.transaction() as conn:
        conn.execute(
            "INSERT INTO model_versions (model_version, backbone_id, config_hash, bundle_path, temperature, created_at) "
            "VALUES ('1.0.0', 'dinov2_vits14', 'hash123', 'bundle.pth', 1.0, '2026-01-01 00:00:00')"
        )
        conn.execute(
            "INSERT INTO users (user_id, username, password_hash, role, is_demo, created_at) "
            "VALUES ('doc1', 'dr_smith', '!', 'doctor', 0, '2026-01-01 00:00:00')"
        )
        conn.execute(
            "INSERT INTO users (user_id, username, password_hash, role, is_demo, created_at) "
            "VALUES ('rev1', 'ml_alice', '!', 'ml_reviewer', 0, '2026-01-01 00:00:00')"
        )
        conn.execute(
            "INSERT INTO predictions (prediction_id, model_version, created_at, predicted_class, confidence, "
            "inconclusive, risk_flags_json, quality_gate_passed, user_id) "
            "VALUES ('p1', '1.0.0', '2026-01-02 00:00:00', 'mel', 0.85, 0, '[\"mel\"]', 1, 'doc1')"
        )
    yield mgr
    mgr.close()


def test_prediction_rejects_unknown_user_id(manager):
    with pytest.raises(sqlite3.IntegrityError):
        with manager.transaction() as conn:
            conn.execute(
                "INSERT INTO predictions (prediction_id, model_version, created_at, predicted_class, confidence, "
                "inconclusive, quality_gate_passed, user_id) "
                "VALUES ('p_bad', '1.0.0', '2026-01-02 00:00:00', 'nv', 0.8, 0, 1, 'unknown_user')"
            )


def test_case_reviews_rejects_unknown_prediction_or_author(manager):
    with pytest.raises(sqlite3.IntegrityError):
        with manager.transaction() as conn:
            conn.execute(
                "INSERT INTO case_reviews (prediction_id, author_user_id, author_role, review_kind, "
                "clinical_notes, created_at) "
                "VALUES ('missing_pred', 'doc1', 'doctor', 'clinical_note', 'Border irregularity', '2026-01-02 00:00:00')"
            )
    with pytest.raises(sqlite3.IntegrityError):
        with manager.transaction() as conn:
            conn.execute(
                "INSERT INTO case_reviews (prediction_id, author_user_id, author_role, review_kind, "
                "clinical_notes, created_at) "
                "VALUES ('p1', 'missing_user', 'doctor', 'clinical_note', 'Border irregularity', '2026-01-02 00:00:00')"
            )


def test_case_reviews_enforces_role_and_kind_check_constraint(manager):
    # Doctor trying to insert ml_review kind
    with pytest.raises(sqlite3.IntegrityError):
        with manager.transaction() as conn:
            conn.execute(
                "INSERT INTO case_reviews (prediction_id, author_user_id, author_role, review_kind, "
                "review_status, created_at) "
                "VALUES ('p1', 'doc1', 'doctor', 'ml_review', 'confirmed', '2026-01-02 00:00:00')"
            )
    # Reviewer trying to insert clinical_note kind
    with pytest.raises(sqlite3.IntegrityError):
        with manager.transaction() as conn:
            conn.execute(
                "INSERT INTO case_reviews (prediction_id, author_user_id, author_role, review_kind, "
                "clinical_notes, created_at) "
                "VALUES ('p1', 'rev1', 'ml_reviewer', 'clinical_note', 'Note', '2026-01-02 00:00:00')"
            )


def test_deleting_prediction_cascades_reviews_and_audit_events(manager):
    with manager.transaction() as conn:
        conn.execute(
            "INSERT INTO case_reviews (prediction_id, author_user_id, author_role, review_kind, "
            "clinical_notes, created_at) "
            "VALUES ('p1', 'doc1', 'doctor', 'clinical_note', 'Biopsy scheduled', '2026-01-02 01:00:00')"
        )
        conn.execute(
            "INSERT INTO case_reviews (prediction_id, author_user_id, author_role, review_kind, "
            "review_status, reviewer_label, created_at) "
            "VALUES ('p1', 'rev1', 'ml_reviewer', 'ml_review', 'confirmed', 'mel', '2026-01-02 02:00:00')"
        )
        conn.execute(
            "INSERT INTO audit_events (prediction_id, event_type, event_at, actor_user_id, actor_role) "
            "VALUES ('p1', 'review_submitted', '2026-01-02 02:00:00', 'rev1', 'ml_reviewer')"
        )
        conn.execute("DELETE FROM predictions WHERE prediction_id = 'p1'")

    conn = manager.get_connection()
    assert conn.execute("SELECT COUNT(*) FROM case_reviews WHERE prediction_id = 'p1'").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM audit_events WHERE prediction_id = 'p1'").fetchone()[0] == 0


def test_deleting_user_cascades_user_sessions(manager):
    with manager.transaction() as conn:
        conn.execute(
            "INSERT INTO user_sessions (session_token_hash, user_id, created_at, expires_at) "
            "VALUES ('tok_hash_1', 'doc1', '2026-01-01 00:00:00', '2026-01-08 00:00:00')"
        )
        conn.execute("DELETE FROM predictions WHERE user_id = 'doc1'")
        conn.execute("DELETE FROM users WHERE user_id = 'doc1'")

    conn = manager.get_connection()
    assert conn.execute("SELECT COUNT(*) FROM user_sessions WHERE user_id = 'doc1'").fetchone()[0] == 0
