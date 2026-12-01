"""Storage accounting, report-only recommendations, and app-cache cleanup."""
from __future__ import annotations

import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path

from .api.schemas import ImageQuery
from .backup import prune_auto
from .db.database import transaction
from .export.selection import apply_groups, check_indexed_file, matching_files, selection_rows
from .jobs.runner import idle_runner
from .quality.context import _dir_marker, protection
from .safety import SafetyError, assert_app_owned, is_reparse, is_within
from .scanner.identity import pin_chain

_WEBP = re.compile(r"([a-f0-9]{64})\.webp", re.I)
_THUMB_NAME = re.compile(r"(?:[a-f0-9]{64}\.webp|tmp[0-9a-z_]{8}\.tmp)", re.I)
_SHARD = re.compile(r"[a-f0-9]{2}", re.I)


def _size(path):
    try:
        info = path.lstat()
        return info.st_size if stat.S_ISREG(info.st_mode) and not is_reparse(info) else 0
    except OSError:
        return 0


def _tree_size(root):
    total = 0
    try:
        for folder, dirs, files in os.walk(root):
            if is_reparse(Path(folder).lstat()):
                dirs.clear()
                continue
            dirs[:] = [name for name in dirs if not is_reparse((Path(folder) / name).lstat())]
            total += sum(_size(Path(folder) / name) for name in files)
    except OSError:
        pass
    return total


@contextmanager
def _selection(conn):
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("BEGIN")
    try:
        matching_files(conn, ImageQuery())
        apply_groups(conn)
        _dir_marker.cache_clear()
        yield
    finally:
        conn.rollback()


def _visual_keeper(conn, content_id):
    return conn.execute("""
        SELECT f.path,src.path,f.size,f.mtime_ns,kc.blake3 FROM dup_members m
        JOIN dup_groups g ON g.id=m.group_id
        JOIN dup_members other ON other.group_id=m.group_id AND other.content_id<>m.content_id
        JOIN ws_b_export_selection s ON s.content_id=other.content_id AND s.copy_rank=1
        JOIN files f ON f.id=s.file_id
        JOIN contents kc ON kc.id=f.content_id
        JOIN sources src ON src.id=f.source_id
        WHERE m.content_id=? AND g.kind='visual' AND g.status='reviewed'
          AND (s.keep=1 OR s.suppress=0)
          AND (g.user_keep_json IS NULL OR s.content_id IN (SELECT value FROM json_each(g.user_keep_json)))
          AND (g.user_keep_json IS NOT NULL OR other.role<>'variant')
        ORDER BY (s.content_id=g.recommended_content_id) DESC,s.content_id LIMIT 1
    """, (content_id,)).fetchone()


def _recommendations(conn):
    for row in selection_rows(conn):
        if not (row["visual_omit"] or row["exact_omit"]) or protection(row["path"], row["source_root"])[0]:
            continue
        if row["visual_omit"]:
            keeper = _visual_keeper(conn, row["content_id"])
            reason = "reviewed_visual_duplicate"
        else:
            keeper = conn.execute("""SELECT f.path,src.path,f.size,f.mtime_ns,kc.blake3 FROM ws_b_export_selection s
                                     JOIN files f ON f.id=s.file_id JOIN contents kc ON kc.id=f.content_id
                                     JOIN sources src ON src.id=f.source_id
                                     WHERE s.content_id=? AND s.copy_rank=1""", (row["content_id"],)).fetchone()
            reason = "exact_duplicate"
        if keeper and not protection(keeper[0], keeper[1])[0]:
            yield dict(file_id=row["id"], path=row["path"], size=row["size"], reason=reason,
                       keep_path=keeper[0], protected=False,
                       _candidate=dict(path=row["path"], size=row["size"], mtime_ns=row["mtime_ns"],
                                       source_root=row["source_root"], blake3=row["blake3"]),
                       _keeper=dict(path=keeper[0], source_root=keeper[1], size=keeper[2], mtime_ns=keeper[3],
                                    blake3=keeper[4]))


def _confirmed(item):
    """Re-hash both files before a recommendation is shown or exported (safety review): never suggest
    removing a copy whose keeper has since disappeared or changed, or a candidate that is no longer identical."""
    candidate, keeper = item.pop("_candidate"), item.pop("_keeper")
    return check_indexed_file(keeper, full_hash=True) and check_indexed_file(candidate, full_hash=True)


def _public(item):
    item.pop("_candidate", None)
    item.pop("_keeper", None)
    return item


def recommendations(conn, offset, limit):
    items, total, recoverable = [], 0, 0
    with _selection(conn):
        for item in _recommendations(conn):
            if offset <= total < offset + limit:
                if _confirmed(item):
                    items.append(item)
            else:
                _public(item)
            total += 1
            recoverable += item["size"]
    # total / recoverable_bytes are index-based estimates; listed items were re-verified on disk.
    return {"items": items, "total": total, "recoverable_bytes": recoverable}


def recommendation_rows(conn):
    with _selection(conn):
        for item in _recommendations(conn):
            if _confirmed(item):
                yield item


def summary(conn, settings):
    library = {
        "db": _size(settings.db_path),
        "wal": _size(Path(str(settings.db_path) + "-wal")),
        "thumbs": _tree_size(settings.thumbs_dir),
        "manifests": _tree_size(settings.manifests_dir),
        "logs": _tree_size(settings.logs_dir),
        "backups": _tree_size(settings.backups_dir),
    }
    sources = [dict(row) for row in conn.execute("""
        SELECT s.id,s.path,coalesce(sum(f.size), 0) AS bytes,count(f.id) AS files FROM sources s
        LEFT JOIN files f ON f.source_id=s.id AND f.status<>'missing' GROUP BY s.id ORDER BY s.id
    """)]
    estimates = recommendations(conn, 0, 0)
    protected = sum(protection(row["path"], row["root"])[0] for row in conn.execute("""
        SELECT f.path,s.path AS root FROM files f JOIN sources s ON s.id=f.source_id WHERE f.status<>'missing'
    """))
    return dict(library=library, models_bytes=_tree_size(settings.models_dir), sources=sources,
                duplicates=dict(redundant_files=estimates["total"], recoverable_bytes=estimates["recoverable_bytes"]),
                protected_assets=protected)


def _remove_cache_files(folder, settings, pattern, *, should_keep=None):
    freed = 0
    try:
        with pin_chain(folder), os.scandir(folder) as entries:
            for entry in entries:
                if not pattern.fullmatch(entry.name) or (should_keep and should_keep(entry)):
                    continue
                try:
                    path = Path(entry.path)
                    assert_app_owned(path, folder)
                    assert_app_owned(path, settings.data_dir)
                    info = path.lstat()
                    if not is_reparse(info) and stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                        path.unlink()
                        freed += info.st_size
                except (OSError, SafetyError):
                    continue
    except OSError:
        pass
    return freed


def _clear_thumbnails(conn, settings, *, orphans):
    def keep(entry):
        match = _WEBP.fullmatch(entry.name)
        if match is None:
            return False
        digest = match.group(1).lower()
        return (digest[:2] != Path(entry.path).parent.name.lower()
                or (orphans and conn.execute("SELECT 1 FROM contents WHERE blake3=?", (digest,)).fetchone() is not None))

    removed = 0
    try:
        with pin_chain(settings.thumbs_dir), os.scandir(settings.thumbs_dir) as folders:
            for folder in folders:
                if _SHARD.fullmatch(folder.name):
                    removed += _remove_cache_files(Path(folder.path), settings, _THUMB_NAME, should_keep=keep)
    except OSError:
        pass
    return removed


def _clear_database_cache(conn, settings, target):
    assert_app_owned(settings.db_path, settings.data_dir)
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    before = _size(settings.db_path)
    with transaction(conn):
        if target == "search_index":
            conn.execute("DELETE FROM search_fts")
        else:
            conn.execute("DELETE FROM content_text WHERE kind='caption'")
            conn.execute("UPDATE search_fts SET caption='' WHERE caption<>''")
    conn.execute("VACUUM")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    return max(0, before - _size(settings.db_path))


def clear(conn, settings, target):
    with idle_runner():
        # No "logs" target: the app writes no log files itself, so anything in logs/ may belong to another
        # program (safety review). Its size is still reported in summary().
        folder = {"auto_backups": settings.backups_dir,
                  "thumbs": settings.thumbs_dir, "orphan_thumbs": settings.thumbs_dir}.get(target, settings.db_path)
        if is_within(folder, settings.models_dir) or is_within(settings.models_dir, folder):
            raise SafetyError("Cache location overlaps shared models")
        if target == "auto_backups":
            return prune_auto(settings, clear=True)
        if target in ("thumbs", "orphan_thumbs"):
            return _clear_thumbnails(conn, settings, orphans=target == "orphan_thumbs")
        return _clear_database_cache(conn, settings, target)
