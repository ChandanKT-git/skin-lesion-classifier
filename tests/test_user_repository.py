"""Tests for UserRepository: registration, authentication, demo users, lockout, and cookie sessions."""

from datetime import datetime, timedelta, timezone
import sqlite3

import pytest

from skin_lesion.exceptions import AuthenticationError, DuplicateUserError
from skin_lesion.persistence.connection import SQLiteConnectionManager
from skin_lesion.persistence.repository import to_sql_datetime
from skin_lesion.persistence.users import UserRepository


@pytest.fixture
def users_repo(tmp_path):
    mgr = SQLiteConnectionManager(tmp_path / "users.db")
    mgr.initialize_schema()
    repo = UserRepository(
        mgr,
        hash_iterations=2_000,
        password_min_length=8,
        max_failed_attempts=3,
        lockout_window_seconds=300,
    )
    yield repo
    mgr.close()


def test_register_and_lookup_user_without_exposing_password_hash(users_repo):
    user = users_repo.register("Dr.Jane_Doe", "ClinicalPass#1", role="doctor", display_name="Dr. Jane Doe")
    assert user.username == "dr.jane_doe"
    assert user.role == "doctor"
    assert user.display_name == "Dr. Jane Doe"
    assert user.is_demo is False
    assert not hasattr(user, "password_hash")

    assert users_repo.get_by_id(user.user_id) == user
    assert users_repo.get_by_username("DR.JANE_DOE") == user


def test_case_insensitive_duplicate_username_rejected(users_repo):
    users_repo.register("clinician_one", "ClinicalPass#1", role="doctor")
    with pytest.raises(DuplicateUserError):
        users_repo.register("Clinician_One", "AnotherPass#2", role="ml_reviewer")


def test_invalid_role_rejected_by_repository_and_database_check(users_repo):
    with pytest.raises(ValueError, match="Invalid role"):
        users_repo.register("bad_role_user", "ClinicalPass#1", role="admin")  # type: ignore[arg-type]

    with pytest.raises(sqlite3.IntegrityError):
        with users_repo.db.transaction() as conn:
            conn.execute(
                "INSERT INTO users (user_id, username, password_hash, role, is_demo, created_at) "
                "VALUES ('u_bad', 'badrole', '!', 'superuser', 0, '2026-01-01 00:00:00')"
            )


def test_authenticate_success_failure_unknown_and_opportunistic_rehash(users_repo):
    created = users_repo.register("reviewer_sam", "ReviewerPass#9", role="ml_reviewer")
    assert created.last_login_at is None

    assert users_repo.authenticate("reviewer_sam", "WrongPassword#0") is None
    assert users_repo.authenticate("unknown_person", "ReviewerPass#9") is None

    authed = users_repo.authenticate("REVIEWER_SAM", "ReviewerPass#9")
    assert authed is not None
    assert authed.user_id == created.user_id
    assert authed.last_login_at is not None

    # Bump target iterations and verify hash upgrades on next login
    users_repo.hash_iterations = 3_000
    authed2 = users_repo.authenticate("reviewer_sam", "ReviewerPass#9")
    assert authed2 is not None
    stored_hash = users_repo.db.get_connection().execute(
        "SELECT password_hash FROM users WHERE user_id = ?", (created.user_id,)
    ).fetchone()[0]
    assert stored_hash.startswith("pbkdf2_sha256$3000$")


def test_demo_users_idempotent_and_cannot_authenticate_via_password_form(users_repo):
    demos_first = users_repo.ensure_demo_users()
    demos_second = users_repo.ensure_demo_users()
    assert demos_first["doctor"].user_id == demos_second["doctor"].user_id
    assert demos_first["ml_reviewer"].user_id == demos_second["ml_reviewer"].user_id
    assert demos_first["doctor"].is_demo is True
    assert demos_first["ml_reviewer"].is_demo is True

    # Password login must never succeed for demo users
    assert users_repo.authenticate("demo_doctor", "!") is None
    assert users_repo.authenticate("demo_doctor", "demo_doctor") is None

    # 1-click demo login succeeds and records demo_login event
    logged = users_repo.login_demo("doctor")
    assert logged.username == "demo_doctor"
    assert logged.last_login_at is not None
    events = users_repo.list_auth_events(limit=10)
    assert any(e["event_type"] == "demo_login" and e["username"] == "demo_doctor" for e in events)


def test_failed_login_lockout_window(users_repo):
    users_repo.register("locked_doc", "DoctorPass#123", role="doctor")
    for _ in range(3):
        assert users_repo.authenticate("locked_doc", "WrongPass#000") is None

    assert users_repo.is_locked_out("locked_doc") is True
    with pytest.raises(AuthenticationError, match="Too many failed"):
        users_repo.authenticate("locked_doc", "DoctorPass#123")


def test_cookie_session_token_create_resolve_expire_and_revoke(users_repo):
    user = users_repo.register("cookie_doc", "DoctorPass#123", role="doctor")
    raw_token = users_repo.create_session(user.user_id, ttl_days=7.0)
    assert isinstance(raw_token, str) and len(raw_token) >= 32

    # Raw token is never stored in SQLite; only its hash is
    row = users_repo.db.get_connection().execute(
        "SELECT session_token_hash FROM user_sessions WHERE user_id = ?",
        (user.user_id,),
    ).fetchone()
    assert row is not None
    assert row["session_token_hash"] != raw_token

    resolved = users_repo.resolve_session(raw_token)
    assert resolved is not None and resolved.user_id == user.user_id
    assert users_repo.resolve_session("bogus_token") is None

    # Revoking invalidates the token immediately
    assert users_repo.revoke_session(raw_token) is True
    assert users_repo.resolve_session(raw_token) is None
    assert users_repo.revoke_session(raw_token) is False

    # Expired token does not resolve and is purged by purge_expired_sessions
    token2 = users_repo.create_session(user.user_id, ttl_days=1.0)
    past = to_sql_datetime(datetime.now(timezone.utc) - timedelta(hours=1))
    with users_repo.db.transaction() as conn:
        conn.execute("UPDATE user_sessions SET expires_at = ?", (past,))
    assert users_repo.resolve_session(token2) is None
    purged = users_repo.purge_expired_sessions()
    assert purged >= 2


def test_config_manager_loads_all_configs_and_validates_optional_auth_section(tmp_path):
    from copy import deepcopy
    from pathlib import Path
    import yaml

    from skin_lesion.config.manager import ConfigManager
    from skin_lesion.exceptions import ConfigError

    for cfg_name in ("config.yaml", "config_lora.yaml", "config_convnext.yaml"):
        cfg_path = Path("configs") / cfg_name
        if cfg_path.is_file():
            loaded = ConfigManager(cfg_path).load()
            assert "persistence" in loaded

    base_cfg = ConfigManager(Path("configs/config.yaml")).load()
    assert "auth" in base_cfg
    assert base_cfg["auth"]["cookie_name"] == "derma_session"

    # Invalid auth role should raise ConfigError
    bad_cfg = deepcopy(base_cfg)
    bad_cfg["auth"]["self_registration_roles"] = ["doctor", "root_admin"]
    bad_path = tmp_path / "bad_auth.yaml"
    bad_path.write_text(yaml.dump(bad_cfg), encoding="utf-8")
    with pytest.raises(ConfigError, match="self_registration_roles"):
        ConfigManager(bad_path).load()
