"""Registry and initialization for named libraries."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import tempfile
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Lock
from uuid import uuid4

from .config import ProcessingPrefs, ResourceLimits, set_settings
from .db.database import connect, init_db, transaction, utcnow
from .export.paths import guarded_directory
from .safety import SafetyError, assert_app_owned, is_reparse, is_within, reserved_export_roots
from .scanner.identity import pin_chain, pin_file

_registry_lock = Lock()


def library_path(settings, library_id):
    if library_id == "default":
        return settings.app_dir
    if not re.fullmatch(r"[a-f0-9]{32}", library_id):
        raise ValueError("Invalid library ID")
    return settings.app_dir / "libraries" / library_id


def registry(settings):
    path = settings.app_dir / "libraries.json"
    with _registry_lock:
        try:
            info = path.lstat()
        except FileNotFoundError:
            return {"active": "default", "libraries": [
                {"id": "default", "name": "Default", "created_at": utcnow()},
            ]}
        if is_reparse(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise SafetyError("Unsafe library registry")
        with pin_file(str(path)), path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    ids = [entry["id"] for entry in data["libraries"]]
    if len(ids) != len(set(ids)) or "default" not in ids or data["active"] not in ids:
        raise ValueError("Invalid library registry")
    for library_id in ids:
        library_path(settings, library_id)
    return data


def _save(settings, data):
    with _registry_lock, guarded_directory(settings.app_dir, create=True):
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=settings.app_dir,
                                         prefix=".libraries-", suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            try:
                json.dump(data, stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(temp, settings.app_dir / "libraries.json")
            finally:
                stream.close()
                temp.unlink(missing_ok=True)


def find(data, library_id):
    return next((entry for entry in data["libraries"] if entry["id"] == library_id), None)


def db_file(settings, library_id):
    directory = library_path(settings, library_id)
    path = directory / "imagevault.db"
    assert_app_owned(path, settings.app_dir)
    for part in (path, Path(str(path) + "-wal"), Path(str(path) + "-shm")):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if is_reparse(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise SafetyError(f"Unsafe library database file: {part}")
    return path


@contextmanager
def inactive_connection(settings, library_id):
    """An inactive library is checkpointed before switching away from it."""
    directory = library_path(settings, library_id)
    with pin_chain(directory):
        path = db_file(settings, library_id)
        try:
            wal_bytes = Path(str(path) + "-wal").stat().st_size
        except FileNotFoundError:
            wal_bytes = 0
        if wal_bytes:
            raise SafetyError(f"Activate and close library {library_id} to checkpoint its database first")
        # Immutable mode leaves no WAL/SHM files in the other library.
        with pin_file(str(path)), closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            yield conn


def describe(settings, entry):
    count, size = None, 0
    try:
        path = db_file(settings, entry["id"])
        with guarded_directory(path.parent):
            size = path.stat().st_size
            reader = (closing(connect(path, readonly=True)) if path == settings.db_path
                      else inactive_connection(settings, entry["id"]))
            with reader as conn:
                count = conn.execute("SELECT count(*) FROM contents").fetchone()[0]
    except (OSError, ValueError, SafetyError, sqlite3.Error):
        pass
    return {**entry, "legacy": entry["id"] == "default",
            "path": str(library_path(settings, entry["id"])), "images": count, "db_bytes": size}


def prepare(settings, library_id, *, fresh_settings=False):
    from .api.routes.system import restore_settings
    from .scanner.rules import seed_rules

    data_dir = library_path(settings, library_id)
    updated = replace(settings, data_dir=data_dir)
    if fresh_settings:
        updated.limits, updated.prefs, updated.theme = ResourceLimits(), ProcessingPrefs(), "dark"
    # Validate the lexical path before Settings' canonicalization can hide an alias.
    with guarded_directory(data_dir, create=True):
        path = db_file(settings, library_id)
        folders = (updated.thumbs_dir, updated.manifests_dir, updated.logs_dir, updated.backups_dir)
        if any(is_within(os.path.realpath(p), updated.models_dir) or
               is_within(updated.models_dir, os.path.realpath(p)) for p in (path, *folders)):
            raise SafetyError("Shared models overlap writable library storage")
        for folder in folders:
            with guarded_directory(folder, create=True):
                pass
        if not updated.models_shared_readonly:
            with guarded_directory(updated.models_dir, create=True):
                pass
        with guarded_directory(updated.backups_dir):   # same pinning as backup._create (allows publish rename)
            init_db(path)
        with closing(connect(path)) as conn, transaction(conn):
            source_columns = {row["name"] for row in conn.execute("PRAGMA table_info(sources)")}
            for column in ("drive_letter", "volume_label"):
                if column not in source_columns:
                    conn.execute(f"ALTER TABLE sources ADD COLUMN {column} TEXT")
            restore_settings(conn, updated)
            seed_rules(conn)
    return updated


def start(settings):
    with guarded_directory(settings.app_dir, create=True):
        data = registry(settings)
        updated = prepare(settings, data["active"], fresh_settings=settings.data_dir != library_path(settings, data["active"]))
        if not (settings.app_dir / "libraries.json").exists():
            _save(settings, data)
        set_settings(updated)


def create(settings, name):
    data = registry(settings)
    entry = {"id": uuid4().hex, "name": name, "created_at": utcnow()}
    prepare(settings, entry["id"], fresh_settings=True)
    data["libraries"].append(entry)
    _save(settings, data)
    return entry


def rename(settings, data, entry, name):
    entry["name"] = name
    _save(settings, data)
    return entry


def unregister(settings, data, entry):
    try:
        with inactive_connection(settings, entry["id"]) as conn:
            destinations = reserved_export_roots(conn)
        if destinations:
            data["reserved_export_roots"] = sorted(set(data.get("reserved_export_roots", []) + destinations))
    except FileNotFoundError:
        pass
    data["libraries"].remove(entry)
    _save(settings, data)


def activate(settings, data, library_id):
    from .events import library_switched
    from .jobs.runner import get_runner, idle_runner

    with idle_runner():
        if library_id == data["active"]:
            return
        updated = prepare(settings, library_id, fresh_settings=True)
        with closing(connect(settings.db_path)) as conn:
            busy, *_ = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if busy:
                raise SafetyError("The active library database cannot be checkpointed")
        data["active"] = library_id
        _save(settings, data)
        set_settings(updated)
        library_switched()
    get_runner()
