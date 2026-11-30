"""Source registration and read-only filesystem browsing."""
from __future__ import annotations

import os
import shutil
import sqlite3
import stat
from pathlib import Path

import psutil
from fastapi import APIRouter, Depends, HTTPException

from ... import safety
from ...db.database import transaction, utcnow
from ...scanner.discovery import UnsafePath, canonical_path, checked_stat, is_reparse
from ...scanner.rules import normalize_path
from ...scanner.volumes import volume_info
from ..deps import get_conn, settings_dep
from ..schemas import FsBrowse, FsEntry, Source, SourceBatchIn, SourceBatchOut, SourceIn, SourcePatch

router = APIRouter()


def _online(path):
    try:
        return stat.S_ISDIR(checked_stat(path).st_mode)
    except OSError:
        return False


def _source(row):
    return Source(**dict(row), online=_online(row["path"]))


def _get(conn, source_id):
    row = conn.execute("SELECT * FROM sources WHERE id=?", (source_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Source not found")
    return row


def _validate_directory(path):
    if not path.strip() or not os.path.isabs(path) or "\0" in path:
        raise HTTPException(422, "An absolute directory path is required")
    path = normalize_path(path)
    try:
        if not stat.S_ISDIR(checked_stat(path).st_mode):
            raise HTTPException(404, "Directory not found")
    except UnsafePath as exc:
        raise safety.SafetyError(str(exc)) from exc
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise HTTPException(404, "Directory not found") from exc
    except OSError as exc:
        raise HTTPException(403, str(exc)) from exc
    return canonical_path(path)


def _register_source(conn, path, label, confirm_drive, data_dir, destinations):
    path = _validate_directory(path)
    folder = Path(path)
    is_root = folder.parent == folder
    if is_root and not confirm_drive:
        raise HTTPException(409, "drive root requires confirmation")
    safety.validate_source_root(path, data_dir=data_dir, destinations=destinations)

    children = []
    for existing in conn.execute("SELECT id,path,status FROM sources ORDER BY id"):
        if safety.is_within(path, existing["path"]):
            raise HTTPException(409, f'already covered by {existing["path"]}')
        if safety.is_within(existing["path"], path):
            if existing["status"] == "scanning":
                raise HTTPException(409, f'Source is scanning: {existing["path"]}')
            children.append(existing)

    volume = volume_info(path)
    source_id = conn.execute(
        """INSERT INTO sources(path,label,kind,drive_type,drive_letter,volume_label,volume_serial,created_at)
           VALUES (?,?,?,?,?,?,?,?)""",
        (path, label if label is not None else folder.name or volume.drive_letter or path,
         "drive" if is_root else "folder", volume.drive_type, volume.drive_letter,
         volume.label, volume.serial, utcnow()),
    ).lastrowid
    for child in children:
        child_id = child["id"]
        prefix = os.path.relpath(child["path"], path) + os.sep
        conn.execute("UPDATE files SET source_id=?,rel_path=? || rel_path WHERE source_id=?",
                     (source_id, prefix, child_id))
        conn.execute("UPDATE excluded_dirs SET source_id=? WHERE source_id=?", (source_id, child_id))
        # Folder overrides are keyed by absolute path and survive source removal.
        conn.execute("DELETE FROM sources WHERE id=?", (child_id,))
    if children:
        conn.execute(
            """UPDATE sources SET file_count=(SELECT count(*) FROM files WHERE source_id=? AND status<>'missing'),
               total_bytes=(SELECT coalesce(sum(size),0) FROM files WHERE source_id=? AND status<>'missing')
               WHERE id=?""",
            (source_id, source_id, source_id),
        )
    return _get(conn, source_id), [{"child_id": child["id"], "into_id": source_id} for child in children]


def _source_boundaries(conn, settings):
    destinations = [canonical_path(row[0]) for row in conn.execute("SELECT DISTINCT dest_root FROM exports")]
    return canonical_path(settings.data_dir), destinations


@router.get("/sources", response_model=list[Source])
def list_sources(conn=Depends(get_conn)):
    return [_source(row) for row in conn.execute("SELECT * FROM sources ORDER BY id")]


@router.post("/sources", response_model=Source)
def add_source(body: SourceIn, confirm_drive: bool = False, conn=Depends(get_conn), settings=Depends(settings_dep)):
    with transaction(conn):
        row, _ = _register_source(conn, body.path, body.label, confirm_drive, *_source_boundaries(conn, settings))
    return _source(row)


@router.post("/sources/batch", response_model=SourceBatchOut)
def add_sources(body: SourceBatchIn, conn=Depends(get_conn), settings=Depends(settings_dep)):
    added, rejected, absorbed = {}, [], []
    with transaction(conn):
        boundaries = _source_boundaries(conn, settings)
        for path in body.paths:
            try:
                row, moved = _register_source(conn, path, None, body.confirm_drive, *boundaries)
            except (HTTPException, safety.SafetyError) as exc:
                reason = exc.detail if isinstance(exc, HTTPException) else f"SAFETY: {exc}"
                rejected.append({"path": path, "reason": reason})
                continue
            added[row["id"]] = row
            absorbed.extend(moved)
            for entry in moved:
                added.pop(entry["child_id"], None)
    return SourceBatchOut(added=[_source(row) for row in added.values()], rejected=rejected, absorbed=absorbed)


@router.patch("/sources/{source_id}", response_model=Source)
def patch_source(source_id: int, body: SourcePatch, conn=Depends(get_conn)):
    changes = {key: value for key, value in body.model_dump(exclude_unset=True).items()
               if value is not None or key == "label"}
    with transaction(conn):
        _get(conn, source_id)
        if changes:
            columns = ", ".join(f"{field}=?" for field in changes)
            conn.execute(f"UPDATE sources SET {columns} WHERE id=?", (*changes.values(), source_id))
        row = _get(conn, source_id)
    return _source(row)


@router.delete("/sources/{source_id}", response_model=Source)
def delete_source(source_id: int, conn=Depends(get_conn)):
    try:
        with transaction(conn):
            row = _get(conn, source_id)
            if row["status"] == "scanning":
                raise HTTPException(409, "Source is scanning")
            conn.execute(
                """UPDATE dup_groups SET recommended_file_id=NULL WHERE recommended_file_id IN
                   (SELECT id FROM files WHERE source_id=?)""", (source_id,)
            )
            conn.execute("DELETE FROM sources WHERE id=?", (source_id,))
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, "Source is referenced by an export plan") from exc
    return _source(row)


@router.get("/fs/browse", response_model=FsBrowse)
def browse(path: str | None = None):
    if not path:
        drives = os.listdrives() if hasattr(os, "listdrives") else [
            partition.mountpoint for partition in psutil.disk_partitions()
        ]
        if not drives and os.name != "nt":
            drives = [os.path.abspath(os.sep)]
        entries = []
        for drive in sorted(set(drives)):
            try:
                total, _, free = shutil.disk_usage(drive)
            except OSError:
                total = free = None
            entries.append(FsEntry(name=drive, path=drive, kind="drive", total_bytes=total, free_bytes=free))
        return FsBrowse(path=None, parent=None, entries=entries)

    directory = _validate_directory(path)
    entries = []
    try:
        with os.scandir(directory) as iterator:
            for entry in iterator:
                try:
                    if entry.is_symlink():
                        continue
                    info = entry.stat(follow_symlinks=False)
                    if stat.S_ISDIR(info.st_mode) and not is_reparse(info):
                        entries.append(FsEntry(name=entry.name, path=entry.path, kind="dir"))
                except OSError:
                    continue
    except OSError as exc:
        raise HTTPException(403, str(exc)) from exc
    parent = str(Path(directory).parent)
    return FsBrowse(path=directory, parent=parent if parent != directory else None,
                    entries=sorted(entries, key=lambda entry: entry.name.casefold()))
