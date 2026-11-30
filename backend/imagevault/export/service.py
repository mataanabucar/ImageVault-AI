"""Plan and execute exclusive, checksum-verified copies with a durable journal."""
from __future__ import annotations

from itertools import chain
import json
import os
from pathlib import Path
import stat
from uuid import uuid4

from blake3 import blake3

from ..api.schemas import ImageQuery, QuarantinePlan
from ..db.database import transaction, utcnow
from ..jobs.context import JobCancelled
from ..safety import SafetyError, create_new_file, is_within, open_source_readonly
from .paths import check_parents, numbered, relative_destination, validate_root, validate_template
from .selection import apply_groups, categories, matching_files, person

_COLLISION = "Collision with filename: "
_ACTIVE_JOBS = {"queued", "running", "paused", "cancelling", "interrupted"}


def _case_key(path):
    return os.path.normcase(str(path)).casefold()


def _new_name(path, occupied):
    for number in range(10_000):
        candidate = numbered(path, number)
        if not occupied(candidate):
            return candidate, number
    raise FileExistsError(f"No available filename for {path}")


def plan_export(conn, req, settings) -> int:
    validate_template(req)
    if conn.execute("PRAGMA temp_store").fetchone()[0] != 1:
        conn.execute("PRAGMA temp_store=FILE")
    with transaction(conn):
        root = validate_root(conn, Path(req.dest_root), settings)
        matching_files(conn, req.filter)
        apply_groups(conn, req.include_uncertain_duplicates)
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS ws_b_export_names(path TEXT PRIMARY KEY) WITHOUT ROWID")
        conn.execute("DELETE FROM ws_b_export_names")
        export_id = conn.execute("""
            INSERT INTO exports(dest_root,layout,template,filter_json,dry_run,state,created_at)
            VALUES(?,?,?,?,?,'planned',?)
        """, (str(root), req.layout, req.template, req.model_dump_json(), req.dry_run, utcnow())).lastrowid

        def occupied(path):
            return os.path.lexists(path) or conn.execute(
                "SELECT 1 FROM ws_b_export_names WHERE path=?", (_case_key(path),)).fetchone()

        rows = conn.execute("""
            SELECT f.*,c.blake3,c.capture_time,c.format,c.size AS byte_size FROM ws_b_export_selection sel
            JOIN files f ON f.id=sel.file_id JOIN contents c ON c.id=sel.content_id
            WHERE sel.keep=1 OR sel.suppress=0 ORDER BY c.id
        """)
        count = total = conflicts = 0
        for row in rows:
            key = row["content_id"]
            labels = categories(conn, key) if req.layout in {"category", "custom"} else []
            primary = labels[0] if labels else "Uncategorized"
            who = person(conn, key) if req.layout in {"person", "custom"} else "Unknown person"
            desired = root / relative_destination(req, row, primary, who)
            check_parents(desired.parent)
            dest, collision = _new_name(desired, occupied)
            conn.execute("INSERT INTO ws_b_export_names VALUES (?)", (_case_key(dest),))
            conn.execute("""
                INSERT INTO export_items(export_id,content_id,file_id,src_path,dest_path,blake3,size,status,note)
                VALUES(?,?,?,?,?,?,?,'planned',?)
            """, (export_id, key, row["id"], row["path"], str(dest), row["blake3"], row["byte_size"],
                  _COLLISION + desired.name if collision else None))
            count += 1
            total += row["byte_size"]
            conflicts += int(bool(collision))
        conn.execute("UPDATE exports SET files_planned=?,bytes_planned=?,conflicts=? WHERE id=?",
                     (count, total, conflicts, export_id))
    return export_id


def _journal(handle, event):
    handle.write(json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n")
    handle.flush()
    os.fsync(handle.fileno())


def _open_manifest(path, *, allow_append):
    try:
        return create_new_file(path)
    except FileExistsError:
        if not allow_append:
            raise
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink > 1
            or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
        raise SafetyError("Export manifest is not an application-owned regular file")
    return path.open("ab")


def _mtime_owned(handle, metadata):
    if os.utime in os.supports_fd:
        os.utime(handle.fileno(), ns=(os.fstat(handle.fileno()).st_atime_ns, metadata.st_mtime_ns))
        return
    # Windows os.utime takes a path. SetFileTime targets the exclusive-create
    # handle, so a replaced pathname cannot change an unrelated file's metadata.
    import ctypes as ct
    from ctypes import wintypes as win
    import msvcrt

    value = metadata.st_mtime_ns // 100 + 116444736000000000
    timestamp = win.FILETIME(value & 0xFFFFFFFF, value >> 32)
    set_file_time = ct.WinDLL("kernel32", use_last_error=True).SetFileTime
    set_file_time.argtypes = [win.HANDLE, ct.POINTER(win.FILETIME),
                            ct.POINTER(win.FILETIME), ct.POINTER(win.FILETIME)]
    set_file_time.restype = win.BOOL
    if not set_file_time(msvcrt.get_osfhandle(handle.fileno()), None, None, ct.byref(timestamp)):
        raise ct.WinError(ct.get_last_error())


def _mark(conn, key, status, dest, note, error=None):
    with transaction(conn):
        conn.execute("UPDATE export_items SET status=?,dest_path=?,note=?,error=? WHERE id=?",
                     (status, str(dest), note, error, key))


def _claim_name(conn, root, wanted, item, handle, event):
    base = wanted
    prior_note = item["note"] or ""
    if prior_note.startswith(_COLLISION):
        base = wanted.with_name(prior_note.removeprefix(_COLLISION))
    alternatives = (numbered(base, index) for index in range(1, 10_000))
    for candidate in chain((wanted,), (path for path in alternatives if path != wanted)):
        if candidate != wanted and (os.path.lexists(candidate) or conn.execute("""
            SELECT 1 FROM export_items WHERE export_id=? AND id<>? AND dest_path=? COLLATE NOCASE LIMIT 1
        """, (item["export_id"], item["id"], str(candidate))).fetchone()):
            continue
        if not is_within(candidate, root) or candidate == root:
            raise SafetyError("Planned destination is outside the export directory")
        check_parents(candidate.parent)
        _journal(handle, event | {"event": "intent", "dest_path": str(candidate)})
        try:
            if os.path.lexists(candidate):
                raise FileExistsError(candidate)
            dst = create_new_file(candidate)
        except FileExistsError:
            note = _COLLISION + base.name
            _journal(handle, event | {"event": "conflict", "dest_path": str(candidate)})
            with transaction(conn):
                conn.execute("UPDATE export_items SET status='conflict',dest_path=?,note=? WHERE id=?",
                             (str(candidate), note, item["id"]))
                conn.execute("UPDATE exports SET conflicts=conflicts+1 WHERE id=?", (item["export_id"],))
        else:
            return candidate, dst, (_COLLISION + base.name if candidate != wanted else item["note"])
    raise FileExistsError(f"No available filename for {base}")


def _verify_file(ctx, dest, size, checksum, chunk, created_info=None):
    digest = blake3()
    remaining = size
    with open_source_readonly(dest) as reread:
        info = os.fstat(reread.fileno())
        if created_info is not None and not os.path.samestat(info, created_info):
            raise OSError("Destination file changed before verification")
        while remaining:
            ctx.check()
            data = reread.read(min(remaining, chunk))
            if not data:
                raise OSError("Destination ended sooner than expected")
            digest.update(data)
            remaining -= len(data)
        if reread.read(1) or digest.hexdigest() != checksum:
            raise OSError("Destination checksum verification failed")
    return info


def _recover_verified(conn, export_id, ctx, root, manifest):
    # A crash can happen between the journal fsync and the SQLite update.
    terminated = True
    with open_source_readonly(manifest) as records:
        for line in records:
            terminated = line.endswith(b"\n")
            ctx.check()
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(event, dict) or event.get("event") != "verified":
                continue
            item = conn.execute("""
                SELECT dest_path,blake3,size,note FROM export_items
                WHERE id=? AND export_id=? AND status IN ('planned','copied','conflict')
            """, (event.get("item_id"), export_id)).fetchone()
            if item is None or any(event.get(key) != item[key] for key in ("dest_path", "size", "blake3")):
                continue
            path = Path(item["dest_path"])
            if not is_within(path, root):
                continue
            try:
                check_parents(path.parent)
                if not is_within(path.resolve(), root):
                    continue
                info = _verify_file(ctx, path, item["size"], item["blake3"], 1024 * 1024)
            except (OSError, RuntimeError):
                continue
            if abs(info.st_mtime_ns - event.get("mtime_ns", -1)) < 1000:
                _mark(conn, event["item_id"], "verified", path, item["note"])
    return terminated


def _copy_item(conn, ctx, settings, root, item, journal):
    src_path = Path(item["src_path"])
    dest = Path(item["dest_path"])
    note = item["note"]
    event = {"item_id": item["id"], "src_path": str(src_path), "blake3": item["blake3"],
             "size": item["size"], "capture_time": item["capture_time"],
             "categories": categories(conn, item["content_id"])}
    chunk = max(64 * 1024, min(8 * 1024 * 1024, settings.prefs.hash_chunk_bytes))
    created = copied = False
    try:
        if not item["source_root"] or item["current_content"] != item["content_id"] or item["current_path"] != str(src_path):
            raise OSError("Source is no longer indexed at its planned path")
        actual_src = src_path.resolve(strict=True)
        if not is_within(actual_src, Path(item["source_root"]).resolve()) or is_within(actual_src, root):
            raise SafetyError("Source file resolves outside its registered source or into the destination")
        with open_source_readonly(actual_src) as src:
            source_info = os.fstat(src.fileno())
            if source_info.st_size != item["size"] or source_info.st_mtime_ns != item["mtime_ns"]:
                raise OSError("Source size or modification time changed since indexing")
            ctx.check()
            dest, dst, note = _claim_name(conn, root, dest, item, journal, event)
            created = True
            with dst:
                created_info = os.fstat(dst.fileno())
                _journal(journal, event | {"event": "created", "dest_path": str(dest)})
                _mark(conn, item["id"], "planned", dest, note)
                digest = blake3()
                remaining = item["size"]
                while remaining:
                    ctx.check()
                    data = src.read(min(remaining, chunk))
                    if not data:
                        raise OSError("Source ended sooner than expected")
                    digest.update(data)
                    dst.write(data)
                    remaining -= len(data)
                if src.read(1) or digest.hexdigest() != item["blake3"]:
                    raise OSError("Source bytes differ from the planned checksum")
                dst.flush()
                os.fsync(dst.fileno())
                copied = True
                _journal(journal, event | {"event": "copied", "dest_path": str(dest)})
                _mark(conn, item["id"], "copied", dest, note)
                _verify_file(ctx, dest, item["size"], item["blake3"], chunk, created_info)
                _mtime_owned(dst, source_info)
                os.fsync(dst.fileno())
        _journal(journal, event | {"event": "verified", "dest_path": str(dest), "mtime_ns": source_info.st_mtime_ns})
        _mark(conn, item["id"], "verified", dest, note)
        return item["size"]
    except (OSError, SafetyError, JobCancelled) as exc:
        message = str(exc) or "Export cancelled"
        _journal(journal, event | {"event": "cancelled" if isinstance(exc, JobCancelled) else "error",
                                   "dest_path": str(dest), "created": created, "copied": copied, "error": message})
        if not isinstance(exc, JobCancelled) or created:
            _mark(conn, item["id"], "error", dest, note, message)
        if isinstance(exc, JobCancelled):
            raise
        ctx.error(str(src_path), "copy", message)
        return 0


def executable_export(conn, export_id):
    export = conn.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone()
    if export is None:
        raise KeyError(export_id)
    if export["state"] == "completed":
        raise ValueError("Export has already completed")
    if export["job_id"]:
        job = conn.execute("SELECT state FROM jobs WHERE id=?", (export["job_id"],)).fetchone()
        if job and job["state"] in _ACTIVE_JOBS:
            raise ValueError("Export already has a job. Resume the existing job if interrupted.")
    return export


def _finish(conn, export_id, state):
    with transaction(conn):
        totals = conn.execute("""
            SELECT sum(status IN ('verified','copied')),sum(status='verified'),sum(status='error')
            FROM export_items WHERE export_id=?
        """, (export_id,)).fetchone()
        conn.execute("""
            UPDATE exports SET state=?,finished_at=?,files_copied=?,files_verified=?,errors=? WHERE id=?
        """, (state, utcnow(), *(value or 0 for value in totals), export_id))


def execute_export(conn, export_id, ctx, settings) -> dict:
    with transaction(conn):
        export = conn.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone()
        if export is None:
            raise KeyError(export_id)
        if export["dry_run"]:
            raise SafetyError("A dry-run export must be explicitly confirmed")
        if export["state"] == "completed":
            return dict(export)
        if export["job_id"] != ctx.job_id:
            executable_export(conn, export_id)
        elif export["state"] == "running" and not ctx.job_id:
            raise ValueError("Export already running")
        root = validate_root(conn, Path(export["dest_root"]), settings)
        stored_path = export["manifest_path"]
        directory = settings.manifests_dir.resolve()
        manifest = Path(stored_path) if stored_path else directory / f"export-{export_id}-{uuid4().hex}.jsonl"
        if manifest.parent != directory or manifest.suffix != ".jsonl":
            raise SafetyError("Unexpected stored export manifest path")
        conn.execute("UPDATE exports SET state='running',job_id=?,manifest_path=?,finished_at=NULL WHERE id=?",
                     (ctx.job_id or None, str(manifest), export_id))

    state = "failed"
    try:
        check_parents(settings.manifests_dir.absolute())
        pending = ("planned", "conflict", "copied")
        with _open_manifest(manifest, allow_append=bool(stored_path)) as journal:
            if stored_path and not _recover_verified(conn, export_id, ctx, root, manifest):
                # A torn last line stays in the journal for inspection.
                journal.write(b"\n")
            done = conn.execute("SELECT count(*) FROM export_items WHERE export_id=? AND status IN ('verified','error')",
                                (export_id,)).fetchone()[0]
            ctx.progress(done=done, total=export["files_planned"], stage="copy")
            _journal(journal, {"event": "run", "export_id": export_id, "dest_root": str(root),
                               "job_id": ctx.job_id or None, "at": utcnow()})
            last = 0
            while True:
                rows = conn.execute("""
                    SELECT i.*,c.capture_time,f.mtime_ns,f.path AS current_path,
                           f.content_id AS current_content,s.path AS source_root
                    FROM export_items i JOIN contents c ON c.id=i.content_id
                    LEFT JOIN files f ON f.id=i.file_id LEFT JOIN sources s ON s.id=f.source_id
                    WHERE i.export_id=? AND i.id>? AND i.status IN (?,?,?) ORDER BY i.id LIMIT 32
                """, (export_id, last, *pending)).fetchall()
                if not rows:
                    break
                for item in rows:
                    ctx.check()
                    size = _copy_item(conn, ctx, settings, root, item, journal)
                    last = item["id"]
                    ctx.progress(add_done=1, add_bytes=size, stage="copy")
                ctx.checkpoint({"export_id": export_id, "through_item_id": last})
            _journal(journal, {"event": "complete", "export_id": export_id, "at": utcnow()})
        state = "completed"
    except JobCancelled:
        state = "cancelled"
        raise
    finally:
        _finish(conn, export_id, state)
    return dict(conn.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone())


def plan_quarantine(conn, settings) -> QuarantinePlan:
    generated = utcnow()
    check_parents(settings.manifests_dir.absolute())
    manifest = settings.manifests_dir / f"quarantine-{uuid4().hex}.json"
    if conn.execute("PRAGMA temp_store").fetchone()[0] != 1:
        conn.execute("PRAGMA temp_store=FILE")
    # A read snapshot keeps the list consistent with the same recommendation and source state.
    conn.execute("BEGIN")
    try:
        matching_files(conn, ImageQuery())
        apply_groups(conn, include_uncertain=True)
        rows = conn.execute("""
            WITH eligible AS (
                SELECT f.id,f.content_id,f.path,f.size,s.file_id,s.keep,s.suppress
                FROM files f JOIN ws_b_export_selection s ON s.content_id=f.content_id
                WHERE f.excluded=0 AND f.origin<>'system' AND f.status NOT IN ('missing','error')
            ), proposed AS (
                SELECT f.path,f.size,f.content_id,
                      CASE WHEN keep=0 AND suppress=1 THEN
                        (SELECT min(g.id) FROM dup_groups g JOIN dup_members m ON m.group_id=g.id
                         WHERE g.kind='visual' AND g.status<>'dismissed' AND m.content_id=f.content_id
                         AND (m.role='duplicate' OR g.user_keep_json IS NOT NULL))
                      WHEN f.id<>f.file_id THEN
                        (SELECT min(g.id) FROM dup_groups g WHERE g.kind='exact'
                         AND g.status<>'dismissed' AND g.anchor_content_id=f.content_id)
                      END AS group_id
                FROM eligible f
            ) SELECT * FROM proposed WHERE group_id IS NOT NULL ORDER BY group_id,path
        """)
        groups = files = bytes_total = 0
        last_group = None
        with create_new_file(manifest) as out:
            out.write(b'{"dry_run":true,"generated_at":' + json.dumps(generated).encode() + b',"files":[')
            for row in rows:
                group = row["group_id"]
                if group != last_group:
                    groups += 1
                    last_group = group
                if files:
                    out.write(b",\n")
                out.write(json.dumps(dict(row), ensure_ascii=False).encode("utf-8"))
                files += 1
                bytes_total += row["size"]
            out.write(b"]}\n")
            out.flush()
            os.fsync(out.fileno())
    finally:
        conn.rollback()
    return QuarantinePlan(generated_at=generated, groups=groups, files=files, bytes=bytes_total,
                          manifest_path=str(manifest))
