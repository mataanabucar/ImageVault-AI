"""Plan and execute exclusive, checksum-verified copies with a durable journal."""
from __future__ import annotations

from functools import lru_cache
from itertools import chain
import json
import os
from pathlib import Path
import stat
from uuid import UUID, uuid4

from blake3 import blake3

from .. import perf
from ..quality.context import protection

from ..api.schemas import ExportRequest, ImageQuery, QuarantinePlan
from ..db.database import transaction, utcnow
from ..jobs.context import JobCancelled
from ..safety import (SafetyError, create_new_file, file_final_path, file_identity, is_reparse, is_within,
                      open_export_stage, open_manifest_file, open_source_readonly, publish_export_stage,
                      remove_export_stage)
from .paths import (_component, check_alias_overlap, check_parents, guarded_directory, numbered, relative_destination,
                    validate_root, validate_template)
from .selection import (apply_groups, categories, check_indexed_file, group_policy, matching_files,
                        person, restrict_selection, selection_rows)

_COLLISION = "Collision with filename: "
_CHANGED = "changed since scan"
_PENDING = ("planned", "conflict", "copied", "copying", "error")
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
    if req.naming is not None and req.naming.enabled:
        from ..naming.service import check_options
        check_options(req.naming)          # reject a bad filename template before planning anything
    if conn.execute("PRAGMA temp_store").fetchone()[0] != 1:
        conn.execute("PRAGMA temp_store=FILE")
    with transaction(conn):
        root = validate_root(conn, Path(req.dest_root), settings)
        matching_files(conn, req.filter)
        restrict_selection(conn, getattr(req, "scope", None))   # v0.3.1 scope (empty = whole library)
        apply_groups(conn)
        conn.execute("CREATE TEMP TABLE IF NOT EXISTS ws_b_export_names(path TEXT PRIMARY KEY) WITHOUT ROWID")
        conn.execute("DELETE FROM ws_b_export_names")
        export_id = conn.execute("""
            INSERT INTO exports(dest_root,layout,template,filter_json,dry_run,state,created_at)
            VALUES(?,?,?,?,?,'planned',?)
        """, (str(root), req.layout, req.template, req.model_dump_json(), req.dry_run, utcnow())).lastrowid

        def occupied(path):
            return os.path.lexists(path) or conn.execute(
                "SELECT 1 FROM ws_b_export_names WHERE path=?", (_case_key(path),)).fetchone()

        for row in selection_rows(conn):
            omitted = bool(row["exact_omit"] or row["visual_omit"])
            dest = _plan_item(conn, req, export_id, root, row, occupied, omitted=omitted)
            if not omitted:
                conn.execute("INSERT INTO ws_b_export_names VALUES (?)", (_case_key(dest),))
        conn.execute("UPDATE exports SET filter_json=json_set(filter_json,'$.tracks_omissions',1) WHERE id=?",
                     (export_id,))
        if req.naming is not None:
            conn.execute("UPDATE exports SET naming_json=? WHERE id=?", (req.naming.model_dump_json(), export_id))
        _refresh_plan_totals(conn, export_id)
    if req.naming is not None and req.naming.enabled:
        from ..naming.service import apply_names
        try:
            apply_names(conn, export_id)   # uses cached descriptions; the naming job fills the rest
        except Exception as exc:
            # v0.3.1: the plan exists, so leave a detectable error state instead of a bare 500
            # (exports.naming_stats_json.state='failed' -> Export.plan_error in the API).
            with transaction(conn):
                conn.execute("UPDATE exports SET naming_stats_json=? WHERE id=?", (json.dumps(
                    {"state": "failed", "error": f"Filename planning failed: {type(exc).__name__}: {exc}"}),
                    export_id))
    return export_id


def _plan_item(conn, req, export_id, root, row, occupied, *, omitted=False, changed=False):
    key = row["content_id"]
    labels = categories(conn, key) if req.layout in {"category", "custom"} else []
    primary = labels[0] if labels else "Uncategorized"
    who = person(conn, key) if req.layout in {"person", "custom"} else "Unknown person"
    if req.layout == "organized":      # v0.4.0 M3: primary category / subcategory / destination mappings
        from .. import organization
        info = organization.resolve(conn, [key], file_ids={key: row["id"]})[key]
        desired = root.joinpath(*info["rel_dir"].split("/"), organization.safe_component(_component(row["name"])))
    elif req.layout == "ai_organized":   # v0.5.0 Phase 1: external AI folder proposal + descriptive name
        from .. import organization
        from ..ai import external
        folder, stem = external.destination(conn, key, req.template or None)
        name = _component(stem + Path(row["name"]).suffix.lower()) if stem else _component(row["name"])
        desired = root.joinpath(*(organization.safe_component(_component(p)) for p in folder.split("/")),
                                organization.safe_component(name))
    else:
        desired = root / relative_destination(req, row, primary, who)
    if not (omitted or changed):
        check_parents(desired.parent)
    dest, collision = (desired, 0) if omitted else _new_name(desired, occupied)
    note = _COLLISION + desired.name if collision else None
    if changed:
        note = f"{_CHANGED} | {note}" if note else _CHANGED
    conn.execute("""
        INSERT INTO export_items(export_id,content_id,file_id,src_path,dest_path,blake3,size,status,note,
                                 base_name,desired_name,name_source)
        VALUES(?,?,?,?,?,?,?,?,?,?,?,'original')
    """, (export_id, key, row["id"], row["path"], str(dest), row["blake3"], row["byte_size"],
          "omitted" if omitted else "planned", note, desired.name, desired.name))
    if req.layout == "ai_organized" and desired.name != _component(row["name"]):
        conn.execute("UPDATE export_items SET name_source='generated' WHERE export_id=? AND file_id=?",
                     (export_id, row["id"]))
    if collision:
        conn.execute("UPDATE exports SET conflicts=conflicts+1 WHERE id=?", (export_id,))
    return dest


def _refresh_plan_totals(conn, export_id):
    conn.execute("""
        UPDATE exports SET (files_planned,bytes_planned)=(
            SELECT count(*),coalesce(sum(size),0) FROM export_items WHERE export_id=?
            AND status NOT IN ('omitted','skipped_duplicate')
        ) WHERE id=?
    """, (export_id, export_id))


def _recheck_omissions(conn, ctx, export, root):
    if conn.execute("PRAGMA temp_store").fetchone()[0] != 1:
        conn.execute("PRAGMA temp_store=FILE")
    try:
        req = ExportRequest.model_validate_json(export["filter_json"])
    except ValueError:
        # Older records can contain just the filter or the default empty object.
        options = json.loads(export["filter_json"])
        req = ExportRequest(dest_root=str(root), layout=export["layout"], template=export["template"],
                            filter=options.get("filter", options))
    matching_files(conn, req.filter)
    restrict_selection(conn, json.loads(export["filter_json"]).get("scope"))   # same scope as the preview
    apply_groups(conn)

    conn.execute("CREATE TEMP TABLE IF NOT EXISTS ws_b_export_names(path TEXT PRIMARY KEY) WITHOUT ROWID")
    conn.execute("DELETE FROM ws_b_export_names")
    conn.executemany("INSERT OR IGNORE INTO ws_b_export_names VALUES (?)",
                     ((_case_key(row[0]),) for row in conn.execute(
                         """SELECT dest_path FROM export_items WHERE export_id=?
                         AND status NOT IN ('omitted','skipped_duplicate')""", (export["id"],))))

    def occupied(path):
        return os.path.lexists(path) or conn.execute(
            "SELECT 1 FROM ws_b_export_names WHERE path=?", (_case_key(path),)).fetchone()

    if json.loads(export["filter_json"]).get("tracks_omissions"):
        _promote_omissions(conn, ctx, export["id"], occupied)
    else:
        # Old previews stored only selected paths. Rebuild their omitted set
        # from the current index, using the current confirmation policy.
        conn.execute("""
            DELETE FROM ws_b_export_selection WHERE file_id IN (
                SELECT file_id FROM export_items WHERE export_id=?
            )
        """, (export["id"],))
        for row in selection_rows(conn):
            ctx.check()
            suppressed = row["exact_omit"] or row["visual_omit"]
            changed = not check_indexed_file(row, full_hash=bool(suppressed))
            if changed or not suppressed:
                with transaction(conn):
                    dest = _plan_item(conn, req, export["id"], root, row, occupied, changed=changed)
                    conn.execute("INSERT INTO ws_b_export_names VALUES (?)", (_case_key(dest),))
    with transaction(conn):
        _refresh_plan_totals(conn, export["id"])



def _promote_omissions(conn, ctx, export_id, occupied):
    conn.execute("DROP TABLE IF EXISTS ws_b_recheck_policy")
    conn.execute("CREATE TEMP TABLE ws_b_recheck_policy(id INTEGER PRIMARY KEY, suppressed INTEGER)")
    conn.executemany("INSERT INTO ws_b_recheck_policy VALUES (?,?)",
                     ((row["id"], row["exact_omit"] or row["visual_omit"]) for row in selection_rows(conn)))
    last = 0
    while True:
        rows = conn.execute("""
            SELECT i.*,f.path,f.mtime_ns,f.status AS file_status,f.content_id AS current_content,
                   s.path AS source_root,policy.suppressed
            FROM export_items i JOIN files f ON f.id=i.file_id JOIN sources s ON s.id=f.source_id
            LEFT JOIN ws_b_recheck_policy policy ON policy.id=f.id
            WHERE i.export_id=? AND i.id>? AND i.status IN ('omitted','skipped_duplicate')
            ORDER BY i.id LIMIT 64
        """, (export_id, last)).fetchall()
        if not rows:
            return
        checked = []
        for row in rows:
            ctx.check()
            changed = (row["path"] != row["src_path"] or row["current_content"] != row["content_id"]
                       or row["file_status"] in {"missing", "error"}
                       or not check_indexed_file(row, full_hash=True))  # omitted copy: verify bytes (C3)
            checked.append((row, changed))
        with transaction(conn):
            for row, changed in checked:
                last = row["id"]
                if not changed and row["suppressed"] != 0:
                    conn.execute("UPDATE export_items SET status='skipped_duplicate' WHERE id=?", (last,))
                    continue
                wanted = Path(row["dest_path"])
                dest, collision = _new_name(wanted, occupied)
                note = _COLLISION + wanted.name if collision else None
                if changed:
                    note = f"{_CHANGED} | {note}" if note else _CHANGED
                conn.execute("""
                    UPDATE export_items SET status='planned',dest_path=?,note=?,content_id=? WHERE id=?
                """, (str(dest), note, row["current_content"] or row["content_id"], last))
                if collision:
                    conn.execute("UPDATE exports SET conflicts=conflicts+1 WHERE id=?", (export_id,))
                conn.execute("INSERT INTO ws_b_export_names VALUES (?)", (_case_key(dest),))


def _journal(handle, event):
    record = json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n"
    if handle.write(record) != len(record):
        raise OSError("Incomplete write to export manifest")
    handle.flush()
    os.fsync(handle.fileno())


def _open_manifest(path, directory, *, allow_append):
    try:
        handle = open_manifest_file(path, append=False)
    except FileExistsError:
        if not allow_append:
            raise
        handle = open_manifest_file(path, append=True)
    try:
        info = os.fstat(handle.fileno())
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or is_reparse(info)
                or not is_within(file_final_path(handle), directory)):
            raise SafetyError("Export manifest is not an application-owned regular file")
        return handle
    except BaseException:
        handle.close()
        raise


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


def _safe_destination(path, root, sources):
    if path == root or not is_within(path, root) or any(is_within(path, source) for source in sources):
        raise SafetyError("Destination resolves outside the export directory or into a source")


def _publish(conn, root, sources, wanted, item, journal, event, dst, stage, note):
    base = wanted
    prior_note = (note or "").removeprefix(_CHANGED + " | ")
    if prior_note.startswith(_COLLISION):
        base = wanted.with_name(prior_note.removeprefix(_COLLISION))
    alternatives = (numbered(base, index) for index in range(1, 10_000))
    for candidate in chain((wanted,), (path for path in alternatives if path != wanted)):
        if candidate != wanted and conn.execute("""
            SELECT 1 FROM export_items WHERE export_id=? AND id<>? AND dest_path=? COLLATE NOCASE
            AND status NOT IN ('omitted','skipped_duplicate') LIMIT 1
        """, (item["export_id"], item["id"], str(candidate))).fetchone():
            continue
        if candidate.parent != stage.parent:
            raise SafetyError("Published file must be in the staging directory")
        _safe_destination(candidate, root, sources)
        if candidate != wanted:
            note = _COLLISION + base.name
            if (item["note"] or "").startswith(_CHANGED):
                note = _CHANGED + " | " + note
        _mark(conn, item["id"], "copying", candidate, note)
        _journal(journal, event | {"event": "publish", "dest_path": str(candidate)})
        try:
            check_parents(candidate.parent)
            publish_export_stage(dst, stage, candidate)
        except FileExistsError:
            _journal(journal, event | {"event": "conflict", "dest_path": str(candidate)})
            with transaction(conn):
                conn.execute("UPDATE exports SET conflicts=conflicts+1 WHERE id=?", (item["export_id"],))
        else:
            return candidate, note
    raise FileExistsError(f"No available filename for {base}")


def _verify_file(ctx, handle, size, checksum, chunk):
    digest = blake3()
    remaining = size
    handle.seek(0)
    while remaining:
        ctx.check()
        data = handle.read(min(remaining, chunk))
        if not data:
            raise OSError("Destination ended sooner than expected")
        digest.update(data)
        remaining -= len(data)
    if handle.read(1) or digest.hexdigest() != checksum:
        raise OSError("Destination checksum verification failed")


def _records(journal, ctx):
    journal.seek(0)
    for line in journal:
        ctx.check()
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            event = None
        yield line, event if isinstance(event, dict) else {}


def _recover(conn, export_id, ctx, root, sources, journal):
    terminated = True
    for line, event in _records(journal, ctx):
        terminated = line.endswith(b"\n")
        if (event.get("event") not in ("publish", "verified")
                or not isinstance(event.get("item_id"), int) or not isinstance(event.get("mtime_ns"), int)):
            continue
        item = conn.execute("""
            SELECT * FROM export_items WHERE id=? AND export_id=? AND status IN (?,?,?,?,?)
        """, (event.get("item_id"), export_id, *_PENDING)).fetchone()
        if item is None or any(event.get(key) != item[key] for key in ("dest_path", "size", "blake3")):
            continue
        path = Path(item["dest_path"])
        try:
            _safe_destination(path, root, sources)
            with guarded_directory(path.parent), open_source_readonly(path) as handle:
                info = os.fstat(handle.fileno())
                if file_final_path(handle) != path or not stat.S_ISREG(info.st_mode) or is_reparse(info):
                    continue
                if event["event"] == "publish" and list(file_identity(handle)) != event.get("identity"):
                    continue
                if abs(info.st_mtime_ns - event["mtime_ns"]) >= 1000:
                    continue
                _verify_file(ctx, handle, item["size"], item["blake3"], 1024 * 1024)
        except (OSError, SafetyError):
            continue
        _mark(conn, item["id"], "verified", path, item["note"])

    for _, event in _records(journal, ctx):
        if (event.get("event") != "staged" or not isinstance(event.get("item_id"), int)
                or not isinstance(event.get("stage_path"), str)):
            continue
        item = conn.execute("SELECT * FROM export_items WHERE export_id=? AND id=?",
                            (export_id, event.get("item_id"))).fetchone()
        if item is None:
            continue
        stage = Path(event["stage_path"])
        try:
            identifier = UUID(hex=stage.name.removeprefix(".ivpart-"))
        except ValueError:
            continue
        if stage.name != f".ivpart-{identifier.hex}" or stage.parent != Path(item["dest_path"]).parent:
            continue
        _safe_destination(stage, root, sources)
        try:
            with guarded_directory(stage.parent), open_export_stage(stage) as handle:
                if list(file_identity(handle)) != event.get("identity"):
                    continue
                published_link = False
                if os.name != "nt" and os.fstat(handle.fileno()).st_nlink == 2 and item["status"] == "verified":
                    with open_source_readonly(item["dest_path"]) as final:
                        published_link = (file_final_path(final) == Path(item["dest_path"])
                                          and file_identity(final) == file_identity(handle))
                remove_export_stage(handle, stage, published_link=published_link)
        except FileNotFoundError:
            continue
    journal.seek(0, os.SEEK_END)
    if not terminated:
        # Keep a torn final line available for inspection.
        journal.write(b"\n")


def _stage_bytes(conn, ctx, item, src, dst, source_info, chunk, changed):
    checksum = blake3()
    remaining = source_info.st_size
    while remaining:
        ctx.check()
        data = src.read(min(remaining, chunk))
        if not data:
            raise OSError("Source ended sooner than expected")
        checksum.update(data)
        if dst.write(data) != len(data):
            raise OSError("Incomplete write to export staging file")
        remaining -= len(data)
    after = os.fstat(src.fileno())
    if src.read(1) or (after.st_size, after.st_mtime_ns) != (source_info.st_size, source_info.st_mtime_ns):
        raise OSError("Source changed during the copy")
    digest = checksum.hexdigest()
    if not changed and digest != item["blake3"]:
        raise OSError("Source bytes differ from the planned checksum")
    dst.flush()
    os.fsync(dst.fileno())
    _verify_file(ctx, dst, source_info.st_size, digest, chunk)
    _mtime_owned(dst, source_info)
    os.fsync(dst.fileno())
    if changed:
        with transaction(conn):
            conn.execute("UPDATE export_items SET size=?,blake3=? WHERE id=?",
                         (source_info.st_size, digest, item["id"]))
    return digest


def _copy_item(conn, ctx, settings, root, sources, item, journal):
    src_path = Path(item["src_path"])
    dest = Path(item["dest_path"])
    note = item["note"]
    changed = (note or "").startswith(_CHANGED)
    renamed = item["name_source"] in ("generated", "fallback", "manual")
    event = {"item_id": item["id"], "src_path": str(src_path), "blake3": item["blake3"],
             "size": item["size"], "capture_time": item["capture_time"],
             "categories": categories(conn, item["content_id"]), "note": note,
             # Naming audit: the source keeps its name; only the destination copy is named.
             "original_name": src_path.name, "planned_name": item["base_name"],
             "generated_name": item["desired_name"] if renamed else None,
             "name_source": item["name_source"] or "original"}
    chunk = max(64 * 1024, min(8 * 1024 * 1024, settings.prefs.hash_chunk_bytes))
    try:
        if not item["source_root"] or item["current_content"] != item["content_id"] or item["current_path"] != str(src_path):
            raise OSError("Source is no longer indexed at its planned path")
        with open_source_readonly(src_path) as src:
            actual_src = file_final_path(src)
            if (actual_src != src_path or not is_within(actual_src, Path(item["source_root"]).absolute())
                    or is_within(actual_src, root)):
                raise SafetyError("Source file resolves outside its registered path or into the destination")
            source_info = os.fstat(src.fileno())
            if not stat.S_ISREG(source_info.st_mode):
                raise SafetyError("Source is not a regular file")
            if not changed and (source_info.st_size, source_info.st_mtime_ns) != (item["size"], item["mtime_ns"]):
                raise OSError("Source size or modification time changed since indexing")
            ctx.check()
            _safe_destination(dest, root, sources)
            with guarded_directory(dest.parent, create=True):
                check_alias_overlap(dest.parent, sources)
                stage = dest.with_name(f".ivpart-{uuid4().hex}")
                _mark(conn, item["id"], "copying", dest, note)
                _journal(journal, event | {"event": "intent", "dest_path": str(dest), "stage_path": str(stage)})
                check_parents(stage.parent)
                with create_new_file(stage, staged=True) as dst:
                    actual_stage = file_final_path(dst)
                    try:
                        _safe_destination(actual_stage, root, sources)
                        if actual_stage != stage:
                            raise SafetyError("Export staging file resolved to an unexpected location")
                    except SafetyError:
                        if os.fstat(dst.fileno()).st_size == 0:
                            remove_export_stage(dst, actual_stage)
                        raise
                    try:
                        event["identity"] = list(file_identity(dst))
                        _journal(journal, event | {"event": "staged", "stage_path": str(stage)})
                    except (OSError, SafetyError):
                        remove_export_stage(dst, stage)
                        raise
                    with perf.stage("export.copy_verify", 1, source_info.st_size):
                        digest = _stage_bytes(conn, ctx, item, src, dst, source_info, chunk, changed)
                    event |= {"size": source_info.st_size, "blake3": digest, "mtime_ns": source_info.st_mtime_ns}
                    dest, note = _publish(conn, root, sources, dest, item, journal, event, dst, stage, note)
        _journal(journal, event | {"event": "verified", "dest_path": str(dest)})
        _mark(conn, item["id"], "verified", dest, note)
        return event["size"]
    except (OSError, SafetyError, JobCancelled) as exc:
        message = str(exc) or "Export cancelled"
        stored = conn.execute("SELECT dest_path,note FROM export_items WHERE id=?", (item["id"],)).fetchone()
        _journal(journal, event | {"event": "cancelled" if isinstance(exc, JobCancelled) else "error",
                                   "dest_path": stored["dest_path"], "error": message})
        _mark(conn, item["id"], "error", stored["dest_path"], stored["note"], message)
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
    if export["state"] == "superseded":
        raise ValueError("This plan was superseded by a newer plan; execute the newest one")
    if export["job_id"]:
        job = conn.execute("SELECT state FROM jobs WHERE id=?", (export["job_id"],)).fetchone()
        if job and job["state"] in _ACTIVE_JOBS:
            raise ValueError("Export already has a job. Resume the existing job if interrupted.")
    naming = json.loads(export["naming_stats_json"] or "{}").get("job_id")
    if naming:
        job = conn.execute("SELECT state FROM jobs WHERE id=?", (naming,)).fetchone()
        if job and job["state"] in _ACTIVE_JOBS:
            raise ValueError("Filename generation is still running for this plan")
    return export


def _finish(conn, export_id, state):
    with transaction(conn):
        _refresh_plan_totals(conn, export_id)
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
        if export["state"] == "running" and not ctx.job_id:
            raise ValueError("Export already running")
        if export["job_id"] != ctx.job_id:
            executable_export(conn, export_id)
        root = validate_root(conn, Path(export["dest_root"]), settings)
        stored_path = export["manifest_path"]
        directory = settings.manifests_dir.absolute()
        manifest = Path(stored_path) if stored_path else directory / f"export-{export_id}-{uuid4().hex}.jsonl"
        if manifest.parent != directory or manifest.suffix != ".jsonl":
            raise SafetyError("Unexpected stored export manifest path")
        conn.execute("UPDATE exports SET state='running',job_id=?,manifest_path=?,finished_at=NULL WHERE id=?",
                     (ctx.job_id or None, str(manifest), export_id))
        sources = [Path(row[0]).resolve() for row in conn.execute("SELECT path FROM sources")]

    state = "failed"
    try:
        with guarded_directory(directory), _open_manifest(manifest, directory, allow_append=bool(stored_path)) as journal:
            if stored_path:
                _recover(conn, export_id, ctx, root, sources, journal)
            _recheck_omissions(conn, ctx, export, root)
            done, total = conn.execute("""
                SELECT coalesce(sum(status IN ('verified','skipped_exists')),0),count(*)
                FROM export_items WHERE export_id=? AND status NOT IN ('omitted','skipped_duplicate')
            """, (export_id,)).fetchone()
            ctx.progress(done=done, total=total, stage="copy")
            _journal(journal, {"event": "run", "export_id": export_id, "dest_root": str(root),
                               "job_id": ctx.job_id or None, "at": utcnow(),
                               "naming": json.loads(export["naming_json"]) if export["naming_json"] else None})
            last = 0
            while True:
                rows = conn.execute("""
                    SELECT i.*,c.capture_time,f.mtime_ns,f.path AS current_path,
                           f.content_id AS current_content,s.path AS source_root
                    FROM export_items i JOIN contents c ON c.id=i.content_id
                    LEFT JOIN files f ON f.id=i.file_id LEFT JOIN sources s ON s.id=f.source_id
                    WHERE i.export_id=? AND i.id>? AND i.status IN (?,?,?,?,?) ORDER BY i.id LIMIT 32
                """, (export_id, last, *_PENDING)).fetchall()
                if not rows:
                    break
                for item in rows:
                    ctx.check()
                    size = _copy_item(conn, ctx, settings, root, sources, item, journal)
                    last = item["id"]
                    ctx.progress(add_done=1, add_bytes=size, stage="copy")
                ctx.checkpoint({"export_id": export_id, "through_item_id": last})
            unfinished = conn.execute("""
                SELECT 1 FROM export_items WHERE export_id=? AND status NOT IN ('verified','skipped_exists','skipped_duplicate') LIMIT 1
            """, (export_id,)).fetchone()
            if not unfinished:
                _journal(journal, {"event": "complete", "export_id": export_id, "at": utcnow()})
                state = "completed"
    except JobCancelled:
        state = "cancelled"
        raise
    finally:
        _finish(conn, export_id, state)
    return dict(conn.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone())



def _quarantine_checks(conn):
    @lru_cache(maxsize=64)
    def kept_copy_is_current(content_id):
        row = conn.execute("""
            SELECT f.path,f.size,f.mtime_ns,src.path AS source_root
            FROM ws_b_export_selection sel JOIN files f ON f.id=sel.file_id
            JOIN sources src ON src.id=f.source_id
            WHERE sel.content_id=? AND sel.copy_rank=1
        """, (content_id,)).fetchone()
        return row is not None and check_indexed_file(row)

    @lru_cache(maxsize=32)
    def has_current_keeper(group_id):
        group = conn.execute("SELECT * FROM dup_groups WHERE id=?", (group_id,)).fetchone()
        if group["kind"] == "exact":
            return kept_copy_is_current(group["anchor_content_id"])
        members = conn.execute("""
            SELECT m.content_id,m.role FROM dup_members m JOIN ws_b_export_selection sel
            ON sel.content_id=m.content_id AND sel.copy_rank=1 WHERE m.group_id=?
        """, (group_id,)).fetchall()
        kept, _ = group_policy(group, members)
        if group["user_keep_json"] is None:
            kept.difference_update(row["content_id"] for row in members if row["role"] == "variant")
        return any(kept_copy_is_current(key) for key in kept)

    return has_current_keeper


def plan_quarantine(conn, settings) -> QuarantinePlan:
    generated = utcnow()
    directory = settings.manifests_dir.absolute()
    manifest = directory / f"quarantine-{uuid4().hex}.json"
    if conn.execute("PRAGMA temp_store").fetchone()[0] != 1:
        conn.execute("PRAGMA temp_store=FILE")
    # A read snapshot keeps the list consistent with the same recommendation and source state.
    conn.execute("BEGIN")
    try:
        matching_files(conn, ImageQuery())
        apply_groups(conn)
        has_current_keeper = _quarantine_checks(conn)
        groups = files = bytes_total = protected_skipped = 0
        last_group = None
        conn.execute("DROP TABLE IF EXISTS ws_b_quarantine")
        conn.execute("CREATE TEMP TABLE ws_b_quarantine(group_id INTEGER,path TEXT,size INTEGER,content_id INTEGER)")
        for row in selection_rows(conn):
            if not (row["visual_omit"] or row["exact_omit"]):
                continue
            # Active website/project assets are never planned for removal (archive exclusion only).
            if protection(row["path"], row["source_root"])[0]:
                protected_skipped += 1
                continue
            if not check_indexed_file(row, full_hash=True):
                continue
            if row["visual_omit"]:
                group = conn.execute("""
                    SELECT min(g.id) FROM dup_groups g JOIN dup_members m ON m.group_id=g.id
                    WHERE g.kind='visual' AND g.status IN ('reviewed','confirmed') AND m.content_id=?
                    AND (m.role='duplicate' OR g.user_keep_json IS NOT NULL)
                """, (row["content_id"],)).fetchone()[0]
            else:
                group = conn.execute("""
                    SELECT min(id) FROM dup_groups WHERE kind='exact' AND status IN ('reviewed','confirmed')
                    AND anchor_content_id=?
                """, (row["content_id"],)).fetchone()[0]
            if group is not None and has_current_keeper(group):
                conn.execute("INSERT INTO ws_b_quarantine VALUES (?,?,?,?)",
                             (group, row["path"], row["size"], row["content_id"]))
        rows = conn.execute("SELECT * FROM ws_b_quarantine ORDER BY group_id,path")
        with guarded_directory(directory), _open_manifest(manifest, directory, allow_append=False) as out:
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
                          manifest_path=str(manifest), protected_skipped=protected_skipped)
