"""SQLite access layer (lead-owned).

- WAL mode, foreign keys on, busy timeout.
- One connection per thread (``connect()`` returns a new connection; callers close it).
- ``transaction(conn)`` context manager for atomic multi-statement writes.
- Writes from worker threads should be batched (executemany inside a transaction).
"""
from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

SCHEMA_VERSION = 14  # 14: v0.5.0 external vision intelligence (external_analyses, external_assignments); 13: v0.5.0 hybrid vision intelligence (visual_observations, hybrid_runs, hybrid_proposals); 2: intelligent file naming; 3: v0.3.0 (content_text, search_fts, saved searches,
                     #    archive verification, category negative prompts, face ignore/scale);
                     # 4: v0.3.1 (structured category rules, category_evidence, decision_plans); 5: v0.4.0 managed archives;
                     # 6: v0.4.0 organization model (primary category overrides, tags, destination mappings);
                     # 7: v0.4.0 guided organization projects, review dismissals; 8: hierarchy_results, calibration_items;
                     # 9: garment_types, content_garment_types; 10: photo_attributes (+ values, per-image rows);
                     # 11: layout_evidence (panel seams from thumbnails); 12: v0.5.0 learning_runs, teacher_labels,
                     #     learning_labels, learning_models (experimental autonomous calibration)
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


def init_db(db_path: Path | str, *, backup: bool = True) -> None:
    """Create schema / run migrations. Idempotent and safe to call at every startup.
    backup=False only for throw-away staging copies (restore), whose source file is itself a backup."""
    with _init_lock:
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        existed = Path(db_path).exists() and Path(db_path).stat().st_size > 0
        if existed and backup:
            _backup_before_migration(Path(db_path))
        conn = connect(db_path)
        try:
            conn.executescript(_SCHEMA_FILE.read_text(encoding="utf-8"))
            _add_missing_columns(conn)
            cur = conn.execute("PRAGMA user_version").fetchone()[0]
            if cur < SCHEMA_VERSION:
                conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        finally:
            conn.close()


def _backup_before_migration(db_path: Path) -> Path | None:
    """Consistent copy (SQLite online backup API) of an existing database whose user_version is older than
    SCHEMA_VERSION, written to <library>/backups/pre-migration-v<old>-<ts>.db before any schema change.
    Never overwrites an existing file. Raises (aborting startup) if the backup cannot be made."""
    src = sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        old = src.execute("PRAGMA user_version").fetchone()[0]
        if old >= SCHEMA_VERSION:
            return None
        bdir = Path(db_path).parent / "backups"
        bdir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        target = bdir / f"pre-migration-v{old}-{stamp}.db"
        if target.exists():
            raise FileExistsError(target)
        # Copy into an exclusively created partial file and publish it under the final name only when complete,
        # so an interrupted backup never looks like a usable snapshot.
        partial = target.with_name(target.name + ".partial")
        with open(partial, "xb"):
            pass
        try:
            dst = sqlite3.connect(str(partial))
            try:
                src.backup(dst)
            finally:
                dst.close()
            os.rename(partial, target)        # never overwrites: fails if the name appeared meanwhile
        except BaseException:
            try:
                partial.unlink()
            except OSError:
                pass
            raise
        return target
    finally:
        src.close()


# Columns added after v1. CREATE TABLE IF NOT EXISTS leaves them absent in older libraries.
_ADDED_COLUMNS = {
    "export_items": (("base_name", "TEXT"), ("desired_name", "TEXT"),
                     ("name_mode", "TEXT NOT NULL DEFAULT 'auto'"), ("name_override", "TEXT"),
                     ("name_source", "TEXT")),
    "exports": (("naming_json", "TEXT"), ("naming_stats_json", "TEXT")),
    "categories": (("negative_prompts_json", "TEXT NOT NULL DEFAULT '[]'"),             # v3
                   ("rules_json", "TEXT"), ("description", "TEXT"), ("parent_id", "INTEGER"),  # v4
                   ("priority", "INTEGER NOT NULL DEFAULT 0"), ("rules_digest", "TEXT"),
                   ("organizational", "INTEGER NOT NULL DEFAULT 1")),                        # v6
    "faces": (("ignored", "INTEGER NOT NULL DEFAULT 0"),   # v3 user: not a face / not a person to group
              ("det_scale", "REAL")),                       # detection pass scale (1.0 = base pass)
    "contents": (("detector_version", "INTEGER"),),        # v4: NULL = person-only boxes >= 0.6
    "archive_entries": (("mtime_ns", "INTEGER"),),          # v5 (added during v0.4.0 dev)
    "managed_archives": (("uuid", "TEXT"),),
    "archive_sync_ops": (("name_digest", "TEXT"), ("result_json", "TEXT")),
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
