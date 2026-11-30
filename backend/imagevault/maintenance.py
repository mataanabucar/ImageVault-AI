"""Full library reset (lead-owned).

Clears the application's own data so the user can start from scratch: the index database and the
thumbnail cache, optionally the export manifests. It never touches source images, export
destinations, or the downloaded AI models, and it deletes files only inside the data directory,
never through links or junctions (S-*).
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .db.database import log_activity, transaction, utcnow
from .safety import SafetyError, assert_app_owned, is_reparse, is_within

ACTIVE_JOB_STATES = ("queued", "running", "paused", "cancelling")
RESERVED_ROOTS_KEY = "reserved_export_roots"
# Only files with the names the app itself generates are ever deleted.
THUMB_NAME = re.compile(r"(?:[0-9a-f]{64}\.webp|tmp[\w-]*\.tmp)", re.I)       # thumbnails + interrupted writes
MANIFEST_NAME = re.compile(r"(?:export-\d+-[0-9a-f]{32}\.jsonl|quarantine-[0-9a-f]{32}\.json)", re.I)
# Settings-table rows that are model caches, not library data (text embeddings, logit parameters).
_MODEL_CACHE_PREFIXES = ("textemb:", "logit:", "conceptemb:")


class ResetRefused(RuntimeError):
    pass


@dataclass
class ResetOptions:
    keep_settings: bool = True          # resource limits and preferences
    keep_manifests: bool = True         # logs of copies already made
    keep_export_folders: bool = True    # past export destinations stay excluded from scans
    backup: bool = True                 # copy the database to data\backups first


@dataclass
class ResetResult:
    rows_deleted: dict = field(default_factory=dict)
    thumbnails_deleted: int = 0
    manifests_deleted: int = 0
    skipped: list = field(default_factory=list)
    backup_path: str | None = None
    reserved_export_roots: list = field(default_factory=list)


def _tables(conn) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]


def preview(conn, settings) -> dict:
    """What a reset would remove (counts only; nothing changes)."""
    count = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    thumbs = _app_files(Path(settings.thumbs_dir), Path(settings.data_dir), names=THUMB_NAME, subdirs=True)
    manifests = _app_files(Path(settings.manifests_dir), Path(settings.data_dir), names=MANIFEST_NAME)
    from .safety import reserved_export_roots
    return {
        "sources": count("SELECT count(*) FROM sources"),
        "files": count("SELECT count(*) FROM files"),
        "images": count("SELECT count(*) FROM contents"),
        "duplicate_groups": count("SELECT count(*) FROM dup_groups"),
        "reviewed_groups": count("SELECT count(*) FROM dup_groups WHERE status IN ('reviewed','dismissed')"),
        "categories_custom": count("SELECT count(*) FROM categories WHERE kind='custom'"),
        "people_named": count("SELECT count(*) FROM face_clusters WHERE length(trim(coalesce(name,'')))>0"),
        "exports": count("SELECT count(*) FROM exports"),
        "jobs": count("SELECT count(*) FROM jobs"),
        "thumbnails": len(thumbs[0]), "thumbnail_bytes": thumbs[1],
        "manifests": len(manifests[0]), "manifest_bytes": manifests[1],
        "export_folders": reserved_export_roots(conn),
        "active_jobs": count(f"SELECT count(*) FROM jobs WHERE state IN {ACTIVE_JOB_STATES}"),
        "database_bytes": _db_size(settings),
    }


def _db_size(settings) -> int:
    total = 0
    for suffix in ("", "-wal", "-shm"):
        try:
            total += os.path.getsize(str(settings.db_path) + suffix)
        except OSError:
            pass
    return total


def _safe_dir(path: Path, data_dir: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and not is_reparse(info) and is_within(path, data_dir)


def _app_files(folder: Path, data_dir: Path, *, names, subdirs=False):
    """App-generated regular files directly in folder (or, with subdirs, in its two-hex-digit shard
    folders): (paths, bytes). Links, junctions and files with other names are never listed."""
    found, size = [], 0
    if not _safe_dir(folder, data_dir):
        return found, size
    dirs = [folder]
    if subdirs:
        with os.scandir(folder) as entries:
            dirs = [Path(e.path) for e in entries
                    if re.fullmatch(r"[0-9a-f]{2}", e.name, re.I) and _safe_dir(Path(e.path), data_dir)]
    for current in dirs:
        with os.scandir(current) as entries:
            for entry in entries:
                st = entry.stat(follow_symlinks=False)
                if stat.S_ISREG(st.st_mode) and not is_reparse(st) and names.fullmatch(entry.name):
                    found.append(Path(entry.path))
                    size += st.st_size
    return found, size


def _delete_files(paths, folder: Path, data_dir: Path, result: ResetResult) -> int:
    deleted = 0
    for path in paths:
        try:
            assert_app_owned(path, folder)
            assert_app_owned(path, data_dir)
            # Re-check the containing folders right before unlinking (no swapped-in links).
            if not (_safe_dir(folder, data_dir) and _safe_dir(path.parent, data_dir)):
                result.skipped.append(str(path))
                continue
            info = path.lstat()
            if is_reparse(info) or not stat.S_ISREG(info.st_mode):
                result.skipped.append(str(path))
                continue
            path.unlink()
            deleted += 1
        except (OSError, SafetyError) as exc:
            result.skipped.append(f"{path}: {exc}")
    # Remove now-empty shard folders (never the folder itself, never through a link).
    if _safe_dir(folder, data_dir):
        with os.scandir(folder) as entries:
            for entry in entries:
                sub = Path(entry.path)
                if re.fullmatch(r"[0-9a-f]{2}", entry.name, re.I) and _safe_dir(sub, data_dir):
                    try:
                        if not any(sub.iterdir()):
                            sub.rmdir()
                    except OSError:
                        pass
    return deleted


def _backup(conn, settings) -> str:
    folder = Path(settings.data_dir) / "backups"
    folder.mkdir(parents=True, exist_ok=True)
    assert_app_owned(folder, settings.data_dir)
    target = folder / f"imagevault-before-reset-{datetime.now():%Y%m%d-%H%M%S}.db"
    if target.exists():
        raise ResetRefused(f"Backup file already exists: {target}")
    with sqlite3.connect(target) as out:
        conn.backup(out)
    out.close()
    return str(target)


def reset_library(conn, settings, options: ResetOptions, *, lock=None) -> ResetResult:
    """Clear all library data. ``lock`` (the job runner's) is held so no job can start meanwhile."""
    from contextlib import nullcontext
    from .safety import reserved_export_roots

    result = ResetResult()
    data_dir = Path(settings.data_dir)
    with lock or nullcontext():
        active = conn.execute(f"SELECT id,kind,state FROM jobs WHERE state IN {ACTIVE_JOB_STATES}").fetchall()
        if active:
            jobs = ", ".join(f"#{r['id']} {r['kind']} ({r['state']})" for r in active)
            raise ResetRefused(f"Cancel or finish running jobs first: {jobs}")
        roots = reserved_export_roots(conn) if options.keep_export_folders else []
        if options.backup:
            result.backup_path = _backup(conn, settings)
        keep_keys = {"preferences"} if options.keep_settings else set()
        with transaction(conn):
            conn.execute("PRAGMA defer_foreign_keys=ON")
            for table in _tables(conn):
                if table == "settings":
                    rows = [r[0] for r in conn.execute("SELECT key FROM settings")]
                    doomed = [k for k in rows if k not in keep_keys and not k.startswith(_MODEL_CACHE_PREFIXES)]
                    conn.executemany("DELETE FROM settings WHERE key=?", ((k,) for k in doomed))
                    result.rows_deleted[table] = len(doomed)
                else:
                    result.rows_deleted[table] = conn.execute(f'DELETE FROM "{table}"').rowcount
            if roots:
                conn.execute("INSERT INTO settings(key,value_json) VALUES (?,?) ON CONFLICT(key) DO UPDATE "
                             "SET value_json=excluded.value_json", (RESERVED_ROOTS_KEY, json.dumps(sorted(set(roots)))))
            result.reserved_export_roots = sorted(set(roots))
        conn.execute("VACUUM")

        thumbs, _ = _app_files(Path(settings.thumbs_dir), data_dir, names=THUMB_NAME, subdirs=True)
        result.thumbnails_deleted = _delete_files(thumbs, Path(settings.thumbs_dir), data_dir, result)
        if not options.keep_manifests:
            manifests, _ = _app_files(Path(settings.manifests_dir), data_dir, names=MANIFEST_NAME)
            result.manifests_deleted = _delete_files(manifests, Path(settings.manifests_dir), data_dir, result)

        from .scanner.rules import seed_rules
        from .ai.categories import seed_categories
        with transaction(conn):
            seed_rules(conn)
            seed_categories(conn)
            log_activity(conn, "info", "maintenance", "Library reset: started from scratch",
                         json.dumps({"thumbnails": result.thumbnails_deleted, "manifests": result.manifests_deleted,
                                     "backup": result.backup_path, "at": utcnow()}))
    _forget_memory_caches()
    return result


def _forget_memory_caches() -> None:
    import sys
    service = sys.modules.get("imagevault.ai.service")
    if service is not None:
        with service._index_lock:
            service._index_cache.update(count=-1, ids=None, mat=None)
    models = sys.modules.get("imagevault.ai.models")
    manager = getattr(models, "_manager", None) if models else None
    if manager is not None:
        manager.unload_all()
