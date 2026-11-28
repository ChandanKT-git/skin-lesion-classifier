"""SQLite connection management with WAL journaling and strict foreign keys."""

import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional, Union

from skin_lesion.exceptions import PersistenceError
from skin_lesion.persistence.migrations import SCHEMA_VERSION, migrate_if_needed

logger = logging.getLogger(__name__)

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[3] / "docs" / "schema.sql"


class SQLiteConnectionManager:
    """Hands out per-thread SQLite connections.

    Every new connection runs ``PRAGMA foreign_keys = ON`` (SQLite defaults it to
    OFF per connection) and ``PRAGMA journal_mode = WAL`` for file databases.
    """

    def __init__(
        self,
        database_path: Union[str, Path],
        schema_path: Optional[Union[str, Path]] = None,
        timeout: float = 10.0,
    ):
        self.database_path = Path(database_path)
        self.schema_path = Path(schema_path) if schema_path else DEFAULT_SCHEMA_PATH
        self.timeout = float(timeout)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._connections = []

    def _create_connection(self) -> sqlite3.Connection:
        try:
            if str(self.database_path) != ":memory:":
                self.database_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                str(self.database_path),
                timeout=self.timeout,
                isolation_level=None,  # autocommit; transactions are explicit
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            if str(self.database_path) != ":memory:":
                conn.execute("PRAGMA journal_mode = WAL;")
            fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
            if fk_enabled != 1:
                conn.close()
                raise PersistenceError("SQLite foreign key enforcement could not be enabled.")
        except sqlite3.Error as exc:
            raise PersistenceError(f"Could not open SQLite database {self.database_path}: {exc}") from exc
        with self._lock:
            self._connections.append(conn)
        return conn

    def get_connection(self) -> sqlite3.Connection:
        """Returns this thread's connection, creating it (with pragmas) on first use."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._create_connection()
            self._local.conn = conn
        return conn

    def initialize_schema(self) -> None:
        """Creates or migrates tables, constraints, and indexes from ``docs/schema.sql`` (idempotent)."""
        if not self.schema_path.is_file():
            raise PersistenceError(f"Schema file not found: {self.schema_path}")
        ddl = self.schema_path.read_text(encoding="utf-8")
        conn = self.get_connection()
        try:
            migrate_if_needed(conn)
            conn.executescript(ddl)
            conn.execute("PRAGMA foreign_keys = ON;")
            current_version = int(conn.execute("PRAGMA user_version;").fetchone()[0])
            if current_version < SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION};")
        except sqlite3.Error as exc:
            raise PersistenceError(f"Schema initialization failed: {exc}") from exc

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Atomic block: commits on success, rolls back on any exception."""
        conn = self.get_connection()
        if conn.in_transaction:
            raise PersistenceError("Nested transactions are not supported.")
        try:
            conn.execute("BEGIN IMMEDIATE;")
        except sqlite3.Error as exc:
            raise PersistenceError(f"Could not begin transaction: {exc}") from exc
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK;")
            raise
        else:
            try:
                conn.execute("COMMIT;")
            except sqlite3.Error as exc:
                conn.execute("ROLLBACK;")
                raise PersistenceError(f"Commit failed: {exc}") from exc

    def close(self) -> None:
        """Closes every connection opened by this manager."""
        with self._lock:
            for conn in self._connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    logger.warning("Failed to close SQLite connection cleanly.")
            self._connections.clear()
        self._local = threading.local()
