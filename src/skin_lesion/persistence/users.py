"""User account management, authentication, lockout checks, and cookie session tokens."""

import hashlib
import json
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Mapping, Optional

from skin_lesion.dataclasses import VALID_ROLES, Role, UserRecord
from skin_lesion.exceptions import (
    AuthenticationError,
    DuplicateUserError,
    PersistenceError,
)
from skin_lesion.persistence.connection import SQLiteConnectionManager
from skin_lesion.persistence.repository import from_sql_datetime, to_sql_datetime
from skin_lesion.persistence.security import (
    DEFAULT_ITERATIONS,
    MIN_PASSWORD_LENGTH,
    UNUSABLE_PASSWORD_PREFIX,
    hash_password,
    needs_rehash,
    validate_password,
    validate_username,
    verify_password,
)

AUTH_EVENT_TYPES = ("registered", "login", "demo_login", "login_failed", "logout")

DEMO_USERS: Dict[Role, Dict[str, str]] = {
    "doctor": {
        "username": "demo_doctor",
        "display_name": "Dr. Maya Lin (Demo Doctor)",
    },
    "ml_reviewer": {
        "username": "demo_reviewer",
        "display_name": "Alex Chen (Demo ML Reviewer)",
    },
}


def _hash_session_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


class UserRepository:
    """Data access layer for ``users``, ``user_sessions``, and ``auth_events``."""

    def __init__(
        self,
        connection_manager: SQLiteConnectionManager,
        hash_iterations: int = DEFAULT_ITERATIONS,
        password_min_length: int = MIN_PASSWORD_LENGTH,
        max_failed_attempts: int = 5,
        lockout_window_seconds: int = 300,
    ):
        self.db = connection_manager
        self.hash_iterations = int(hash_iterations)
        self.password_min_length = int(password_min_length)
        self.max_failed_attempts = int(max_failed_attempts)
        self.lockout_window_seconds = int(lockout_window_seconds)
        self._dummy_hash = hash_password("dummy_timing_equalizer_password", iterations=self.hash_iterations)

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> UserRecord:
        return UserRecord(
            user_id=row["user_id"],
            username=row["username"],
            role=row["role"],
            display_name=row["display_name"],
            is_demo=bool(row["is_demo"]),
            created_at=from_sql_datetime(row["created_at"]),
            last_login_at=from_sql_datetime(row["last_login_at"]),
        )

    # ------------------------------------------------------------------ registration & lookup
    def register(
        self,
        username: str,
        password: str,
        role: Role,
        display_name: Optional[str] = None,
    ) -> UserRecord:
        """Creates a new standard user account with a salted PBKDF2-SHA256 hash."""
        normalized_username = validate_username(username)
        validate_password(password, min_length=self.password_min_length)
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role {role!r}; must be one of {VALID_ROLES}.")
        pw_hash = hash_password(password, iterations=self.hash_iterations)
        user_id = uuid.uuid4().hex
        now_sql = to_sql_datetime(datetime.now(timezone.utc))
        clean_display = display_name.strip() if isinstance(display_name, str) and display_name.strip() else None

        try:
            with self.db.transaction() as conn:
                existing = conn.execute(
                    "SELECT 1 FROM users WHERE username = ? COLLATE NOCASE",
                    (normalized_username,),
                ).fetchone()
                if existing is not None:
                    raise DuplicateUserError(f"Username {normalized_username!r} is already registered.")
                conn.execute(
                    "INSERT INTO users (user_id, username, password_hash, role, display_name, is_demo, created_at) "
                    "VALUES (?, ?, ?, ?, ?, 0, ?)",
                    (user_id, normalized_username, pw_hash, role, clean_display, now_sql),
                )
                self._insert_auth_event(
                    conn,
                    user_id=user_id,
                    username=normalized_username,
                    event_type="registered",
                    details={"role": role},
                )
        except DuplicateUserError:
            raise
        except sqlite3.IntegrityError as exc:
            if "UNIQUE" in str(exc).upper():
                raise DuplicateUserError(f"Username {normalized_username!r} is already registered.") from exc
            raise PersistenceError(f"Failed to register user {normalized_username!r}: {exc}") from exc
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to register user {normalized_username!r}: {exc}") from exc

        user = self.get_by_id(user_id)
        if user is None:
            raise PersistenceError("Registered user could not be retrieved.")
        return user

    def get_by_id(self, user_id: str) -> Optional[UserRecord]:
        if not user_id:
            return None
        row = self.db.get_connection().execute(
            "SELECT user_id, username, role, display_name, is_demo, created_at, last_login_at "
            "FROM users WHERE user_id = ?",
            (str(user_id),),
        ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def get_by_username(self, username: str) -> Optional[UserRecord]:
        if not isinstance(username, str) or not username.strip():
            return None
        row = self.db.get_connection().execute(
            "SELECT user_id, username, role, display_name, is_demo, created_at, last_login_at "
            "FROM users WHERE username = ? COLLATE NOCASE",
            (username.strip().lower(),),
        ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def ensure_demo_users(self) -> Dict[Role, UserRecord]:
        """Idempotently creates the Demo Doctor and Demo ML Reviewer accounts with unusable password hashes."""
        now_sql = to_sql_datetime(datetime.now(timezone.utc))
        try:
            with self.db.transaction() as conn:
                for role, spec in DEMO_USERS.items():
                    conn.execute(
                        "INSERT OR IGNORE INTO users "
                        "(user_id, username, password_hash, role, display_name, is_demo, created_at) "
                        "VALUES (?, ?, ?, ?, ?, 1, ?)",
                        (
                            uuid.uuid4().hex,
                            spec["username"],
                            UNUSABLE_PASSWORD_PREFIX,
                            role,
                            spec["display_name"],
                            now_sql,
                        ),
                    )
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to initialize demo users: {exc}") from exc

        out: Dict[Role, UserRecord] = {}
        for role, spec in DEMO_USERS.items():
            record = self.get_by_username(spec["username"])
            if record is None:
                raise PersistenceError(f"Demo user {spec['username']!r} missing after initialization.")
            out[role] = record
        return out

    # ------------------------------------------------------------------ authentication & lockout
    def is_locked_out(
        self,
        username: str,
        max_failed: Optional[int] = None,
        window_seconds: Optional[int] = None,
    ) -> bool:
        """Checks whether ``username`` exceeded the failed-login threshold in the recent time window."""
        if not isinstance(username, str) or not username.strip():
            return False
        limit = self.max_failed_attempts if max_failed is None else int(max_failed)
        window = self.lockout_window_seconds if window_seconds is None else int(window_seconds)
        if limit <= 0 or window <= 0:
            return False
        norm = username.strip().lower()
        cutoff = to_sql_datetime(datetime.now(timezone.utc) - timedelta(seconds=window))
        row = self.db.get_connection().execute(
            "SELECT COUNT(*) FROM auth_events "
            "WHERE username = ? AND event_type = 'login_failed' AND event_at >= ?",
            (norm, cutoff),
        ).fetchone()
        return int(row[0]) >= limit

    def authenticate(
        self,
        username: str,
        password: str,
        enforce_lockout: bool = True,
    ) -> Optional[UserRecord]:
        """Verifies credentials, logs login/failure in ``auth_events``, and updates ``last_login_at``.

        Raises ``AuthenticationError`` when the account is locked out due to repeated failures.
        Returns ``None`` on invalid username/password (including demo accounts).
        """
        if not isinstance(username, str) or not isinstance(password, str):
            return None
        norm = username.strip().lower()
        if not norm:
            return None

        if enforce_lockout and self.is_locked_out(norm):
            raise AuthenticationError(
                "Too many failed sign-in attempts. Please wait a few minutes and try again."
            )

        row = self.db.get_connection().execute(
            "SELECT user_id, username, password_hash, role, display_name, is_demo, created_at, last_login_at "
            "FROM users WHERE username = ? COLLATE NOCASE",
            (norm,),
        ).fetchone()

        if row is None:
            # Equalize timing for unknown usernames
            verify_password(password, self._dummy_hash)
            self.record_auth_event("login_failed", username=norm, details={"reason": "unknown_user"})
            return None

        if bool(row["is_demo"]) or str(row["password_hash"]).startswith(UNUSABLE_PASSWORD_PREFIX):
            verify_password(password, self._dummy_hash)
            self.record_auth_event(
                "login_failed",
                user_id=row["user_id"],
                username=row["username"],
                details={"reason": "demo_account_password_disabled"},
            )
            return None

        if not verify_password(password, row["password_hash"]):
            self.record_auth_event(
                "login_failed",
                user_id=row["user_id"],
                username=row["username"],
                details={"reason": "bad_password"},
            )
            return None

        now_sql = to_sql_datetime(datetime.now(timezone.utc))
        new_hash: Optional[str] = None
        if needs_rehash(row["password_hash"], self.hash_iterations):
            new_hash = hash_password(password, iterations=self.hash_iterations)

        try:
            with self.db.transaction() as conn:
                if new_hash is not None:
                    conn.execute(
                        "UPDATE users SET last_login_at = ?, password_hash = ? WHERE user_id = ?",
                        (now_sql, new_hash, row["user_id"]),
                    )
                else:
                    conn.execute(
                        "UPDATE users SET last_login_at = ? WHERE user_id = ?",
                        (now_sql, row["user_id"]),
                    )
                self._insert_auth_event(
                    conn,
                    user_id=row["user_id"],
                    username=row["username"],
                    event_type="login",
                    details={"role": row["role"], "rehashed": new_hash is not None},
                )
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to finalize login for {row['username']!r}: {exc}") from exc

        return self.get_by_id(row["user_id"])

    def login_demo(self, role: Role) -> UserRecord:
        """Signs into the requested demo persona and records a ``demo_login`` auth event."""
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid demo role: {role!r}")
        demos = self.ensure_demo_users()
        user = demos[role]
        now_sql = to_sql_datetime(datetime.now(timezone.utc))
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    "UPDATE users SET last_login_at = ? WHERE user_id = ?",
                    (now_sql, user.user_id),
                )
                self._insert_auth_event(
                    conn,
                    user_id=user.user_id,
                    username=user.username,
                    event_type="demo_login",
                    details={"role": user.role},
                )
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to record demo login: {exc}") from exc
        refreshed = self.get_by_id(user.user_id)
        return refreshed or user

    # ------------------------------------------------------------------ cookie session tokens
    def create_session(self, user_id: str, ttl_days: float = 7.0) -> str:
        """Creates an opaque browser session token, storing only its SHA-256 hash in SQLite."""
        if ttl_days <= 0:
            raise ValueError("ttl_days must be positive.")
        raw_token = secrets.token_urlsafe(32)
        token_hash = _hash_session_token(raw_token)
        now = datetime.now(timezone.utc)
        expires = now + timedelta(days=float(ttl_days))
        try:
            with self.db.transaction() as conn:
                conn.execute(
                    "INSERT INTO user_sessions (session_token_hash, user_id, created_at, expires_at) "
                    "VALUES (?, ?, ?, ?)",
                    (token_hash, user_id, to_sql_datetime(now), to_sql_datetime(expires)),
                )
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to create session for user {user_id!r}: {exc}") from exc
        return raw_token

    def resolve_session(self, raw_token: Optional[str]) -> Optional[UserRecord]:
        """Looks up an unrevoked, non-expired session token and returns its ``UserRecord``."""
        if not isinstance(raw_token, str) or not raw_token.strip():
            return None
        token_hash = _hash_session_token(raw_token.strip())
        now_sql = to_sql_datetime(datetime.now(timezone.utc))
        row = self.db.get_connection().execute(
            "SELECT u.user_id, u.username, u.role, u.display_name, u.is_demo, u.created_at, u.last_login_at "
            "FROM user_sessions s "
            "JOIN users u ON u.user_id = s.user_id "
            "WHERE s.session_token_hash = ? AND s.revoked_at IS NULL AND s.expires_at > ?",
            (token_hash, now_sql),
        ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def revoke_session(self, raw_token: Optional[str]) -> bool:
        """Marks a browser session token as revoked."""
        if not isinstance(raw_token, str) or not raw_token.strip():
            return False
        token_hash = _hash_session_token(raw_token.strip())
        now_sql = to_sql_datetime(datetime.now(timezone.utc))
        try:
            with self.db.transaction() as conn:
                cursor = conn.execute(
                    "UPDATE user_sessions SET revoked_at = ? WHERE session_token_hash = ? AND revoked_at IS NULL",
                    (now_sql, token_hash),
                )
                return cursor.rowcount > 0
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to revoke session: {exc}") from exc

    def purge_expired_sessions(self) -> int:
        """Deletes expired or revoked session rows."""
        now_sql = to_sql_datetime(datetime.now(timezone.utc))
        try:
            with self.db.transaction() as conn:
                cursor = conn.execute(
                    "DELETE FROM user_sessions WHERE revoked_at IS NOT NULL OR expires_at <= ?",
                    (now_sql,),
                )
                return int(cursor.rowcount)
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to purge expired sessions: {exc}") from exc

    # ------------------------------------------------------------------ auth audit events
    def record_auth_event(
        self,
        event_type: str,
        user_id: Optional[str] = None,
        username: Optional[str] = None,
        details: Optional[Mapping[str, Any]] = None,
    ) -> int:
        try:
            with self.db.transaction() as conn:
                return self._insert_auth_event(conn, event_type, user_id, username, details or {})
        except sqlite3.Error as exc:
            raise PersistenceError(f"Failed to record auth event: {exc}") from exc

    @staticmethod
    def _insert_auth_event(
        conn: sqlite3.Connection,
        event_type: str,
        user_id: Optional[str] = None,
        username: Optional[str] = None,
        details: Optional[Mapping[str, Any]] = None,
    ) -> int:
        if event_type not in AUTH_EVENT_TYPES:
            raise PersistenceError(f"Invalid auth event type: {event_type!r}")
        cursor = conn.execute(
            "INSERT INTO auth_events (user_id, username, event_type, event_at, details_json) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                user_id,
                username.strip().lower() if isinstance(username, str) and username.strip() else None,
                event_type,
                to_sql_datetime(datetime.now(timezone.utc)),
                json.dumps(dict(details or {})),
            ),
        )
        return int(cursor.lastrowid)

    def list_auth_events(
        self,
        limit: int = 200,
        user_id: Optional[str] = None,
        username: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if limit <= 0:
            raise PersistenceError("limit must be positive.")
        clauses: List[str] = []
        params: List[Any] = []
        if user_id:
            clauses.append("user_id = ?")
            params.append(user_id)
        if username:
            clauses.append("username = ?")
            params.append(username.strip().lower())
        where_sql = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        params.append(int(limit))
        rows = self.db.get_connection().execute(
            "SELECT event_id, user_id, username, event_type, event_at, details_json "
            f"FROM auth_events {where_sql}ORDER BY event_id DESC LIMIT ?",
            tuple(params),
        ).fetchall()
        return [
            {
                "event_id": r["event_id"],
                "user_id": r["user_id"],
                "username": r["username"],
                "event_type": r["event_type"],
                "event_at": from_sql_datetime(r["event_at"]),
                "details": json.loads(r["details_json"]),
            }
            for r in rows
        ]
