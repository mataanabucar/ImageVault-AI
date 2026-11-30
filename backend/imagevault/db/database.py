"""SQLite access layer (lead-owned).

- WAL mode, foreign keys on, busy timeout.
- One connection per thread (``connect()`` returns a new connection; callers close it).
- ``transaction(conn)`` context manager for atomic multi-statement writes.
- Writes from worker threads should be batched (executemany inside a transaction).
"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 2   # 2: intelligent file naming (export naming columns, content_descriptions)
_SCHEMA_FILE = Path(__file__).with_name("schema.sql")
_init_lock = threading.Lock()


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(db_path: Path | str, *, readonly: bool = False) -> sqlite3.Connection:
    if readonly:
        uri = Path(db_path).resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=30, check_same_thread=False)
    else:
        conn = sqlite3.connect(str(db_path), timeout=30, check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    conn.execute("PRAGMA busy_timeout=30000")
    if not readonly:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA temp_store=MEMORY")
    conn.execute("PRAGMA cache_size=-65536")  # 64 MB page cache per connection
    return conn


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """Explicit BEGIN IMMEDIATE ... COMMIT (connections use autocommit mode)."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    else:
        conn.execute("COMMIT")


def init_db(db_path: Path | str) -> None:
    """Create schema / run migrations. Idempotent and safe to call at every startup."""
    with _init_lock:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        conn = connect(db_path)
        try:
            conn.executescript(_SCHEMA_FILE.read_text(encoding="utf-8"))
            _add_missing_columns(conn)
            cur = conn.execute("PRAGMA user_version").fetchone()[0]
            if cur < SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        finally:
            conn.close()


# Columns added after v1. CREATE TABLE IF NOT EXISTS leaves them absent in older libraries.
_ADDED_COLUMNS = {
    "export_items": (("base_name", "TEXT"), ("desired_name", "TEXT"),
                     ("name_mode", "TEXT NOT NULL DEFAULT 'auto'"), ("name_override", "TEXT"),
                     ("name_source", "TEXT")),
    "exports": (("naming_json", "TEXT"), ("naming_stats_json", "TEXT")),
}


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    for table, columns in _ADDED_COLUMNS.items():
        present = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, kind in columns:
            if name not in present:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")


def log_activity(conn: sqlite3.Connection, level: str, component: str, message: str, data_json: str | None = None) -> None:
    conn.execute(
        "INSERT INTO activity_log(ts, level, component, message, data_json) VALUES (?,?,?,?,?)",
        (utcnow(), level, component, message, data_json),
    )


def to_signed64(v: int) -> int:
    """Store unsigned 64-bit hashes in SQLite INTEGER."""
    return v - (1 << 64) if v >= (1 << 63) else v


def to_unsigned64(v: int) -> int:
    return v + (1 << 64) if v < 0 else v
