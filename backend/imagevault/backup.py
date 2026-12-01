"""Per-library SQLite snapshots and restore."""
from __future__ import annotations

import json
import re
import sqlite3
import stat
from contextlib import closing
from datetime import datetime, timezone
from uuid import uuid4

from .config import set_settings
from .db.database import SCHEMA_VERSION, connect, init_db, transaction, utcnow
from .events import library_switched
from .export.paths import guarded_directory
from .jobs.runner import idle_runner
from .libraries import db_file, prepare, registry
from .safety import SafetyError, assert_app_owned, is_reparse, is_within, reserved_export_roots
from .scanner.identity import pin_chain, pin_file

_BACKUP = re.compile(
    r"(manual|auto|pre-restore)-\d{8}T\d{12}Z-[a-f0-9]{32}(?:-[a-zA-Z0-9_-]{1,40})?\.db"
    r"|(?P<migration>pre-migration)-v\d+-\d{8}T\d{6}Z\.db"
    r"|(?P<reset>imagevault-before-reset)-\d{8}-\d{6}\.db"
)


def _kind(name):
    match = _BACKUP.fullmatch(name)
    if match:
        return match[1] or match["migration"] or "manual"
    raise ValueError("Unknown backup name")


def _checked(settings, name):
    kind = _kind(name)
    path = settings.backups_dir / name
    assert_app_owned(path, settings.data_dir)
    info = path.lstat()
    if is_reparse(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise SafetyError(f"Unsafe backup file: {name}")
    return path, kind, info


def _describe(settings, name):
    path, kind, info = _checked(settings, name)
    with pin_file(str(path)), closing(connect(path, readonly=True)) as conn:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
    return dict(name=name, kind=kind, size_bytes=info.st_size, schema_version=version,
                created_at=datetime.fromtimestamp(info.st_mtime, timezone.utc).isoformat())


def _names(settings, kind=None):
    return sorted((entry.name for entry in settings.backups_dir.iterdir()
                   if _BACKUP.fullmatch(entry.name) and (kind is None or _kind(entry.name) == kind)),
                  reverse=True)


def list_backups(settings):
    backups = []
    try:
        with pin_chain(settings.backups_dir):
            for name in _names(settings):
                try:
                    backups.append(_describe(settings, name))
                except (SafetyError, OSError, sqlite3.DatabaseError):
                    continue
    except FileNotFoundError:
        pass
    return sorted(backups, key=lambda entry: entry["created_at"], reverse=True)


def _create(settings, source, kind, label=None):
    if is_within(settings.backups_dir, settings.models_dir) or is_within(settings.models_dir, settings.backups_dir):
        raise SafetyError("Backups overlap shared models")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    slug = re.sub(r"[^-a-zA-Z0-9_]+", "-", label or "").strip("-")[:40]
    stem = f"{kind}-{timestamp}-{uuid4().hex}"
    name = f"{stem}{'-' + slug if slug else ''}.db"
    path = settings.backups_dir / name
    temporary = path.with_suffix(".tmp")
    assert_app_owned(temporary, settings.data_dir)
    with temporary.open("xb"):
        pass
    try:
        with closing(sqlite3.connect(temporary)) as target:
            source.backup(target, pages=128)
        temporary.rename(path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return _describe(settings, name)


def create_backup(settings, source, kind="manual", label=None):
    with guarded_directory(settings.backups_dir, create=True):
        return _create(settings, source, kind, label)


def _prune_auto(settings, keep):
    freed = 0
    for name in _names(settings, "auto")[keep:]:
        try:
            path, _, info = _checked(settings, name)
            path.unlink()
            freed += info.st_size
        except (OSError, SafetyError):
            continue
    return freed


def prune_auto(settings, *, clear=False):
    try:
        with pin_chain(settings.backups_dir):
            return _prune_auto(settings, 0 if clear else max(0, settings.prefs.backup_keep))
    except FileNotFoundError:
        return 0


def daily_backup(settings, source):
    today = datetime.now(timezone.utc).strftime("%Y%m%d")
    with guarded_directory(settings.backups_dir, create=True):
        if not any(name.startswith(f"auto-{today}") for name in _names(settings, "auto")):
            _create(settings, source, "auto")
        _prune_auto(settings, max(0, settings.prefs.backup_keep))


def _validate(conn):
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if not 0 <= version <= SCHEMA_VERSION:
        raise ValueError(f"Unsupported backup schema version {version}")
    check = conn.execute("PRAGMA integrity_check")
    if check.fetchone()[0] != "ok" or check.fetchone() is not None:
        raise ValueError("Backup failed SQLite integrity check")
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"settings", "sources", "contents", "files", "jobs", "dup_groups"}.issubset(tables):
        raise ValueError("Backup is missing required ImageVault tables")


def restore_backup(settings, name, confirm):
    if name != confirm:
        raise ValueError("Confirmation must match the exact backup name")
    library_id = registry(settings)["active"]
    with idle_runner(), guarded_directory(settings.backups_dir):
        path, _, _ = _checked(settings, name)
        active_db = db_file(settings, library_id)
        # The snapshot is copied into a staging file, migrated and sanitized there, and only then copied into
        # the live DB in one step (safety review): a crash can never leave a live DB with historical queued
        # jobs (which startup would requeue) or without the current reserved export roots.
        staging = settings.backups_dir / f"restore-staging-{uuid4().hex}.tmp"
        assert_app_owned(staging, settings.data_dir)
        with staging.open("xb"):
            pass
        try:
            with pin_file(str(path)), closing(connect(path, readonly=True)) as source:
                source.execute("BEGIN")
                _validate(source)
                with closing(sqlite3.connect(staging)) as stage:
                    source.backup(stage, pages=128)
            init_db(staging, backup=False)
            with closing(connect(active_db)) as target:
                former_roots = reserved_export_roots(target)
            with closing(connect(staging)) as stage:
                with transaction(stage):
                    # Historical suspended jobs must never run as a side effect of restore.
                    stage.execute("""UPDATE jobs SET state='interrupted',finished_at=?
                                     WHERE state IN ('queued','running','paused','cancelling')""", (utcnow(),))
                    stage.execute("UPDATE sources SET status='idle' WHERE status='scanning'")
                    stage.execute("""UPDATE archive_verifications SET state='failed',finished_at=?
                                     WHERE state='running'""", (utcnow(),))
                    new_roots = reserved_export_roots(stage)
                    if any(root not in new_roots for root in former_roots):
                        stage.execute("""INSERT INTO settings(key,value_json) VALUES ('reserved_export_roots',?)
                                         ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json""",
                                      (json.dumps(sorted(set(former_roots + new_roots))),))
                stage.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                _validate(stage)
            with closing(connect(active_db)) as target:
                pre = _create(settings, target, "pre-restore")
                try:
                    with closing(connect(staging, readonly=True)) as stage:
                        stage.backup(target, pages=128)
                except Exception:
                    with closing(connect(settings.backups_dir / pre["name"], readonly=True)) as previous:
                        previous.backup(target, pages=128)
                    raise
        finally:
            for leftover in (staging, staging.with_name(staging.name + "-wal"), staging.with_name(staging.name + "-shm")):
                try:
                    assert_app_owned(leftover, settings.data_dir)
                    leftover.unlink()
                except (OSError, SafetyError):
                    pass
        updated = prepare(settings, library_id, fresh_settings=True)
        set_settings(updated)
        library_switched()
    return {"restored": name, "pre_restore_backup": pre["name"]}
