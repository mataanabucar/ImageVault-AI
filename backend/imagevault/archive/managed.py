"""Managed archive registry: create / patch / unregister, online + status, lazy dirty digest (v0.4.0 M2).

A managed archive is a registered destination root linked to the active library. It is never a source and
never indexed; ``safety.reserved_export_roots`` includes its root, so the scanner prunes it. Registry
operations only touch the database: unregistering never touches files.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from uuid import uuid4

from ..db.database import transaction, utcnow
from ..export.paths import check_alias_overlap, validate_root
from .. import safety
from ..safety import SafetyError, directory_identity, is_reparse, is_within, norm
from .. import organization as org

ARCHIVE_JOB_KINDS = ("archive_adopt_scan", "archive_plan", "archive_sync", "archive_undo")
ACTIVE_JOB_STATES = ("queued", "running", "paused", "cancelling")
STATUSES = ("up_to_date", "out_of_sync", "awaiting_review", "processing", "conflicts", "offline")
_UNSET = object()


class ArchiveError(ValueError):
    """Invalid request (HTTP 422)."""


class ArchiveConflict(RuntimeError):
    """The archive state does not allow the operation (HTTP 409)."""


# ----------------------------------------------------------------------------- validation
def _other_library_roots(settings) -> list[str]:
    """Export + managed-archive roots reserved by the other libraries (cross-library isolation)."""
    from ..safety import _other_library_boundaries
    try:
        roots, _ = _other_library_boundaries(settings.data_dir)
    except (OSError, ValueError):
        roots = []
    return list(roots)


def validate_archive_root(conn, root, settings, *, ignore_id: int | None = None) -> tuple[Path, list[int]]:
    """Validate an archive root like an export destination (D-5: no overlap with any source of any library or
    with app storage, no links in the chain) and additionally refuse overlap with another managed archive of
    this library or any root reserved by another library. The folder must exist (its identity is recorded).
    Returns (canonical root, [volume, file id])."""
    if not isinstance(root, (str, os.PathLike)) or not str(root).strip():
        raise ArchiveError("An archive folder is required")
    path = Path(str(root).strip())
    canonical = validate_root(conn, path, settings)          # absolute, namespace, links, D-5, app storage
    try:
        info = canonical.lstat()
    except FileNotFoundError:
        raise ArchiveError(f"Archive folder does not exist: {canonical}") from None
    if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise SafetyError(f"Archive folder is a link or is not a directory: {canonical}")
    if canonical == Path(canonical.anchor):
        raise SafetyError("A drive root cannot be a managed archive")
    # Explicit boundary re-check (validate_root covers these too): no overlap in either direction with any
    # source of this library, the app storage, or any library's managed archive.
    for row in conn.execute("SELECT path FROM sources"):
        for source in {row[0], os.path.realpath(row[0])}:
            if is_within(canonical, source) or is_within(source, canonical):
                raise SafetyError(f"Archive folder overlaps source {source}")
    data_dir = Path(settings.data_dir)
    for app_root in {str(data_dir), os.path.realpath(data_dir)}:
        if is_within(canonical, app_root) or is_within(app_root, canonical):
            raise SafetyError(f"Archive folder overlaps application storage {app_root}")
    safety.refuse_managed_archive_overlap(canonical, conn, settings.data_dir, allow_root=None)
    others = []
    for row in conn.execute("SELECT id,root FROM managed_archives"):
        if row["id"] == ignore_id:
            continue
        if is_within(canonical, row["root"]) or is_within(row["root"], canonical):
            raise SafetyError(f"Archive folder overlaps managed archive #{row['id']} ({row['root']})")
        others.append(row["root"])
    for other in _other_library_roots(settings):
        if is_within(canonical, other) or is_within(other, canonical):
            raise SafetyError(f"Archive folder overlaps a folder reserved by another library: {other}")
        others.append(other)
    check_alias_overlap(canonical, [Path(p) for p in others if Path(p).exists()])
    return canonical, list(directory_identity(canonical))


def _naming_json(naming) -> str | None:
    if naming is None:
        return None
    from ..api.schemas import NamingOptions
    options = naming if isinstance(naming, NamingOptions) else NamingOptions.model_validate(naming)
    if options.enabled:
        from ..naming.service import check_options
        check_options(options)
    return options.model_dump_json()


def _scope_json(scope) -> str:
    if scope is None:
        return "{}"
    from ..api.routes.images import Scope
    model = scope if isinstance(scope, Scope) else Scope.model_validate(scope)
    return json.dumps(model.model_dump(mode="json", exclude_none=True), sort_keys=True)


# ----------------------------------------------------------------------------- registry
def prepare_options(*, name: str, organization=None, naming=None, scope=None) -> tuple[str, dict, str | None, str]:
    """Validate the non-filesystem registration options (raises ArchiveError)."""
    name = (name or "").strip()
    if not name or len(name) > 200:
        raise ArchiveError("Archive name must be 1-200 characters")
    try:
        return name, org.check(organization), _naming_json(naming), _scope_json(scope)
    except ValueError as exc:
        raise ArchiveError(str(exc)) from exc


def insert_archive(conn, settings, *, name: str, root, layout: dict, naming_json, scope_json,
                   adopted_from_export_id: int | None = None, identity: list[int] | None = None) -> int:
    """Validate the root and INSERT the registry row. The caller MUST hold ``safety.boundary_lock`` and an
    open ``transaction(conn)`` so the boundary check and the registration are one atomic step (a source or
    another archive registered concurrently cannot slip in between)."""
    canonical, current = validate_archive_root(conn, root, settings)
    if identity is not None and list(identity) != current:
        raise SafetyError("Archive folder identity changed since the adoption scan")
    if conn.execute("SELECT 1 FROM managed_archives WHERE root=? COLLATE NOCASE", (str(canonical),)).fetchone():
        raise ArchiveConflict("This folder is already a managed archive")
    # S2: an export that is queued or running writes into its destination right now (a queued export is still
    # 'planned' in exports.state; its export job is queued). Never register an archive overlapping it.
    marks = ",".join("?" * len(ACTIVE_JOB_STATES))
    for export_id, dest in conn.execute(f"""
        SELECT e.id,e.dest_root FROM exports e
        WHERE e.state IN ('queued','running')
           OR EXISTS (SELECT 1 FROM jobs j WHERE j.kind='export' AND j.state IN ({marks})
                      AND (j.id=e.job_id OR json_extract(j.params_json,'$.export_id')=e.id))
    """, ACTIVE_JOB_STATES).fetchall():
        try:
            path = Path(os.path.realpath(dest))
            if not path.is_absolute():
                raise SafetyError("the export destination is unavailable")
            # A queued export may not have created its destination yet. For a running
            # export, an absent destination also makes its previously resolved identity unknown.
            if not path.exists() and conn.execute("SELECT state FROM exports WHERE id=?", (export_id,)).fetchone()[0] == "running":
                raise SafetyError("the running export destination is unavailable")
            if is_within(canonical, path) or is_within(path, canonical):
                raise SafetyError("the folders overlap")
            check_alias_overlap(canonical, [path])
        except (OSError, SafetyError, ValueError) as exc:
            raise SafetyError(f"Cannot register while export #{export_id} ({dest}) is queued or running: {exc}") from exc
    safety.require_local_archive_volume(canonical)
    return conn.execute("""
        INSERT INTO managed_archives(name,root,uuid,root_identity_json,organization_json,naming_json,scope_json,
                                     status,dirty,adopted_from_export_id,created_at)
        VALUES (?,?,?,?,?,?,?,'out_of_sync',1,?,?)
    """, (name, str(canonical), str(uuid4()), json.dumps(current), json.dumps(layout, sort_keys=True), naming_json,
          scope_json, adopted_from_export_id, utcnow())).lastrowid


def create_archive(conn, settings, *, name: str, root, organization=None, naming=None, scope=None,
                   adopted_from_export_id: int | None = None, identity: list[int] | None = None) -> int:
    name, layout, naming_json, scope_json = prepare_options(name=name, organization=organization, naming=naming,
                                                            scope=scope)
    with safety.boundary_lock, transaction(conn):     # serialized with source registration (B6)
        return insert_archive(conn, settings, name=name, root=root, layout=layout, naming_json=naming_json,
                              scope_json=scope_json, adopted_from_export_id=adopted_from_export_id,
                              identity=identity)


def ensure_uuids(conn) -> int:
    """Backfill the immutable registration uuid of archives registered before it existed."""
    rows = conn.execute("SELECT id FROM managed_archives WHERE uuid IS NULL OR uuid=''").fetchall()
    if rows:
        with transaction(conn):
            for row in rows:
                conn.execute("UPDATE managed_archives SET uuid=? WHERE id=? AND (uuid IS NULL OR uuid='')",
                             (str(uuid4()), row[0]))
    return len(rows)


def get_archive(conn, archive_id: int):
    row = conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()
    if row is None:
        raise KeyError(archive_id)
    return row


def patch_archive(conn, archive_id: int, *, name=_UNSET, organization=_UNSET, naming=_UNSET, scope=_UNSET):
    get_archive(conn, archive_id)
    updates: dict[str, object] = {}
    try:
        if name is not _UNSET:
            name = (name or "").strip()
            if not name or len(name) > 200:
                raise ArchiveError("Archive name must be 1-200 characters")
            updates["name"] = name
        if organization is not _UNSET:
            updates["organization_json"] = json.dumps(org.check(organization), sort_keys=True)
        if naming is not _UNSET:
            updates["naming_json"] = _naming_json(naming)
        if scope is not _UNSET:
            updates["scope_json"] = _scope_json(scope)
    except ArchiveError:
        raise
    except ValueError as exc:
        raise ArchiveError(str(exc)) from exc
    if not updates:
        return
    if active_job(conn, archive_id, kinds=("archive_sync", "archive_undo")):
        raise ArchiveConflict("Wait for the running archive job to finish")
    sets = ",".join(f"{column}=?" for column in updates)
    with transaction(conn):
        conn.execute(f"UPDATE managed_archives SET {sets},dirty=1,status=CASE WHEN status='offline' "
                     f"THEN status ELSE 'out_of_sync' END WHERE id=?", (*updates.values(), archive_id))


def unregister(conn, archive_id: int, settings=None) -> None:
    """Forget the archive (DB only). Files in the folder, including the quarantine, are never touched.
    Refused (409) while the executor's journal has unresolved intents or staging files (M2): forgetting the
    archive then would lose the record of which files the app owns."""
    from . import sync

    try:
        with sync._archive_lock(archive_id):
            _unregister_locked(conn, archive_id, settings)
    except sync.SyncRefused as exc:
        raise ArchiveConflict(str(exc)) from exc


def _unregister_locked(conn, archive_id, settings):
    from . import sync

    row = get_archive(conn, archive_id)
    if active_job(conn, archive_id):
        raise ArchiveConflict("Wait for the running archive job to finish")
    from ..config import Settings, get_settings
    db_file = next((row[2] for row in conn.execute("PRAGMA database_list") if row[1] == "main"), "") or ""
    if settings is None:
        settings = get_settings()
    if db_file and os.path.normcase(os.path.realpath(db_file)) != os.path.normcase(
            os.path.realpath(settings.db_path)):
        settings = Settings(data_dir=Path(db_file).parent)   # the library this connection belongs to
    try:
        pending = sync.pending_journal_changes(row, settings)
    except (OSError, SafetyError, ValueError) as exc:
        raise ArchiveConflict(f"Cannot check interrupted archive changes: {exc}") from exc
    if pending:
        raise ArchiveConflict(f"{pending} interrupted archive change(s) are not resolved yet. "
                              "Reconnect the archive or release locked files, then run Verify before unregistering.")
    with transaction(conn):
        if active_job(conn, archive_id):
            raise ArchiveConflict("Wait for the queued archive job to finish")
        plans = "SELECT id FROM archive_sync_plans WHERE archive_id=?"
        conn.execute(f"DELETE FROM archive_sync_ops WHERE plan_id IN ({plans})", (archive_id,))
        conn.execute("DELETE FROM archive_sync_plans WHERE archive_id=?", (archive_id,))
        conn.execute("DELETE FROM archive_untracked WHERE archive_id=?", (archive_id,))
        conn.execute("DELETE FROM archive_entries WHERE archive_id=?", (archive_id,))
        conn.execute("DELETE FROM settings WHERE key IN (?,?)",
                     (_recovery_key(archive_id), _quarantine_health_key(archive_id)))
        conn.execute("DELETE FROM settings WHERE key GLOB ?", (_filename_prefix(archive_id) + "*",))
        conn.execute("DELETE FROM managed_archives WHERE id=?", (archive_id,))


# ----------------------------------------------------------------------------- recovery (S1)
def _filename_prefix(archive_id):
    return f"archive_filename:{archive_id}:"


def filename_overrides(conn, archive_id, content_ids) -> dict[int, str]:
    prefix = _filename_prefix(archive_id)
    keys = [prefix + str(content_id) for content_id in content_ids]
    return {int(key.removeprefix(prefix)): json.loads(value) for key, value in conn.execute(
        "SELECT key,value_json FROM settings WHERE key IN (SELECT value FROM json_each(?))",
        (json.dumps(keys),),
    )}


def save_filename_override(conn, archive_id, content_id, name):
    if name is not None:
        problem = org.reserved_component(name)
        if problem:
            raise ArchiveError(problem)
    if not conn.execute("SELECT 1 FROM contents WHERE id=?", (content_id,)).fetchone():
        raise KeyError(content_id)
    key = _filename_prefix(archive_id) + str(content_id)
    with transaction(conn):
        if name is None:
            conn.execute("DELETE FROM settings WHERE key=?", (key,))
        else:
            conn.execute("INSERT OR REPLACE INTO settings(key,value_json) VALUES (?,?)", (key, json.dumps(name)))
        conn.execute("UPDATE managed_archives SET dirty=1 WHERE id=?", (archive_id,))


def _quarantine_health_key(archive_id: int) -> str:
    return f"archive_quarantine_health_{archive_id}"


def _recovery_key(archive_id: int) -> str:
    return f"archive_recovery_unresolved:{int(archive_id)}"


def unresolved_recovery(conn, archive_id: int) -> int:
    """Journal intents that the last recovery could not reconcile (0 = clean)."""
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (_recovery_key(archive_id),)).fetchone()
    try:
        return int(json.loads(row[0])) if row else 0
    except (TypeError, ValueError):
        return 1


def _record_unresolved(conn, archive_id: int, count: int) -> None:
    with transaction(conn):
        if count:
            conn.execute("INSERT OR REPLACE INTO settings(key,value_json) VALUES (?,?)",
                         (_recovery_key(archive_id), json.dumps(int(count))))
            conn.execute("UPDATE managed_archives SET status='conflicts' WHERE id=? AND status<>'offline'",
                         (archive_id,))
        else:
            conn.execute("DELETE FROM settings WHERE key=?", (_recovery_key(archive_id),))


def recover_archive(conn, archive_id: int, settings) -> dict:
    """Run the executor's journal recovery for one archive (``archive.sync.recover``) and record how many
    intents stay unresolved. Never raises for an offline archive (recovery reports it)."""
    try:
        from . import sync
    except ImportError:                                   # pragma: no cover - partial build
        return {"archive_id": archive_id, "unresolved": 0, "skipped": "sync engine unavailable"}
    report = dict(sync.recover(conn, archive_id, settings) or {})
    unresolved = report.get("unresolved")
    if unresolved is None:                                # older executor: uncertain steps are unresolved
        unresolved = len(report.get("uncertain") or [])
    report["unresolved"] = int(unresolved)
    if not report.get("offline"):
        _record_unresolved(conn, archive_id, report["unresolved"])
    return report


def require_recovered(conn, archive_id: int, settings) -> dict:
    """Recovery before planning / verifying: refuse (ArchiveConflict -> 409) while intents are unresolved."""
    report = recover_archive(conn, archive_id, settings)
    if report["unresolved"]:
        raise ArchiveConflict(
            f"{report['unresolved']} interrupted archive change(s) could not be reconciled with the files on "
            "disk. Nothing was planned; review the archive's conflicts (the journal keeps every detail) before "
            "planning again.")
    return report


def recover_all(conn, settings) -> list[dict]:
    """Startup hook (wired by the app lifespan): backfill uuids, then recover every registered archive.
    Errors are reported per archive and never raised."""
    try:
        ensure_uuids(conn)
    except Exception:                                     # a busy database must not block startup
        pass
    reports = []
    for (archive_id,) in conn.execute("SELECT id FROM managed_archives ORDER BY id").fetchall():
        try:
            reports.append(recover_archive(conn, archive_id, settings))
        except Exception as exc:                          # noqa: BLE001 - reported, startup continues
            reports.append({"archive_id": archive_id, "error": str(exc), "unresolved": None})
    return reports


# ----------------------------------------------------------------------------- state
def is_online(archive) -> bool:
    """Root reachable, a plain directory, and the same directory (identity) that was registered."""
    try:
        root = Path(archive["root"])
        info = root.lstat()
        if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
            return False
        return list(directory_identity(root)) == list(json.loads(archive["root_identity_json"]))
    except (OSError, ValueError, SafetyError):
        return False


def require_online(archive) -> None:
    if not is_online(archive):
        raise ArchiveConflict("The archive folder is offline or is no longer the registered folder")


def active_job(conn, archive_id: int | None = None, kinds=ARCHIVE_JOB_KINDS):
    marks = ",".join("?" * len(kinds))
    sql = (f"SELECT * FROM jobs WHERE kind IN ({marks}) AND state IN ({','.join('?' * len(ACTIVE_JOB_STATES))})")
    args: list = [*kinds, *ACTIVE_JOB_STATES]
    if archive_id is not None:
        sql += " AND json_extract(params_json,'$.archive_id')=?"
        args.append(archive_id)
    return conn.execute(sql + " ORDER BY id LIMIT 1", args).fetchone()


def library_digest(conn, archive) -> str:
    """Hash exact, ordered desired-state inputs without loading the library into memory."""
    h = hashlib.sha256()
    queries = (
        "SELECT content_id,category_id,score,source,state FROM content_categories ORDER BY content_id,category_id",
        "SELECT id,name,enabled,kind FROM categories ORDER BY id",
        """SELECT id,kind,status,recommended_content_id,recommended_file_id,user_keep_json
           FROM dup_groups ORDER BY id""",
        "SELECT group_id,content_id,role,relation FROM dup_members ORDER BY group_id,content_id",
        """SELECT id,source_id,path,rel_path,name,content_id,size,mtime_ns,status,origin,origin_score,path_lc,excluded,detected_format
           FROM files ORDER BY id""",
        """SELECT id,blake3,size,capture_time,decode_status,quality_score,width,height,format,people_count
           FROM contents ORDER BY id""",
        "SELECT id,path FROM sources ORDER BY id",
        "SELECT id,name FROM face_clusters WHERE length(trim(coalesce(name,'')))>0 ORDER BY id",
        "SELECT id,content_id,cluster_id,user_assigned,ignored,score FROM faces ORDER BY id",
    )
    for sql in queries:
        _digest_rows(h, conn, sql)
    _organization_digest(conn, archive, h)
    _digest_rows(h, conn, "SELECT key,value_json FROM settings WHERE key GLOB ? ORDER BY key",
                 (_filename_prefix(archive["id"]) + "*",))
    if archive["naming_json"]:
        from ..naming.describe import detailed_generator

        h.update(detailed_generator(conn).encode())
        for sql in (
            """SELECT content_id,generator,status,description,raw_caption,ocr_text,created_at
               FROM content_descriptions ORDER BY content_id,generator""",
            "SELECT content_id,kind,model,text,created_at FROM content_text ORDER BY content_id,kind,model",
        ):
            _digest_rows(h, conn, sql)
    for column in ("organization_json", "naming_json", "scope_json"):
        h.update(str(archive[column]).encode())
        h.update(b"\x00")
    return h.hexdigest()


def _digest_rows(h, conn, sql, params=()):
    for row in conn.execute(sql, params):
        h.update(repr(tuple(row)).encode())
        h.update(b"\x00")
    h.update(b"\x01")


def _organization_digest(conn, archive, h) -> None:
    """v0.4.0 M3: inputs of the ``organized`` layout (manual primary/subcategory overrides, tags, destination
    mappings for this archive or the library default, category priority/organizational/parent, evidence tiers).
    Only archives using that layout depend on them, so only they become dirty."""
    try:
        layout = org.options(archive)["layout"]
    except (ValueError, KeyError, TypeError):
        layout = None
    if layout == "ai_organized":            # v0.5.0 Phase 1: active AI assignment + owner edits
        from ..ai import external
        for row in external.digest_rows(conn):
            h.update(repr(tuple(row)).encode())
            h.update(bytes(1))
        h.update(bytes([1]))
        return
    if layout != "organized":
        return
    queries = (
        ("SELECT content_id,primary_category_id,subcategory_id FROM content_organization ORDER BY content_id", ()),
        ("SELECT content_id,tag_key,tag,source FROM content_tags ORDER BY content_id,tag_key", ()),
        ("""SELECT coalesce(archive_id,0),category_id,template FROM destination_mappings
            WHERE archive_id IS NULL OR archive_id=? ORDER BY 1,2""", (archive["id"],)),
        ("SELECT id,priority,organizational,parent_id FROM categories ORDER BY id", ()),
        ("""SELECT content_id,category_id,decision,score FROM category_evidence
            ORDER BY content_id,category_id""", ()),
    )
    for sql, args in queries:
        _digest_rows(h, conn, sql, args)
    # Hierarchy basis: human decisions (Needs review, fixed / inferable broad folders) decide folders beyond the
    # assignment rows above, and an archive without its own basis follows the library setting.
    data = org.options(archive)
    basis = data.get("basis") if data.get("basis") in org.BASES else None
    setting = conn.execute("SELECT value_json FROM settings WHERE key='organization_basis'").fetchone()
    if basis is None and setting is not None:
        h.update(b"basis:" + str(setting[0]).encode() + b"\x00")
    if (basis or org.library_basis(conn)) == "hierarchy":
        from ..ai.manual_decisions import digest_rows
        for row in digest_rows(conn):
            h.update(repr(tuple(row)).encode())
            h.update(b"\x00")
        h.update(b"\x01")


def counts(conn, archive_id: int) -> dict:
    row = conn.execute("""
        SELECT count(*),coalesce(sum(state='active'),0),coalesce(sum(state='quarantined'),0),
               coalesce(sum(state IN ('conflict','modified')),0),coalesce(sum(state='missing'),0)
        FROM archive_entries WHERE archive_id=?
    """, (archive_id,)).fetchone()
    untracked = conn.execute("SELECT count(*) FROM archive_untracked WHERE archive_id=? AND status='untracked'",
                             (archive_id,)).fetchone()[0]
    health = conn.execute("SELECT value_json FROM settings WHERE key=?", (_quarantine_health_key(archive_id),)).fetchone()
    return {"entries": row[0], "active": row[1], "quarantined": row[2],
            "conflicts": row[3] + (int(health[0]) if health else 0), "missing": row[4],
            "untracked": untracked}


def latest_plan(conn, archive_id: int):
    return conn.execute("""SELECT * FROM archive_sync_plans WHERE archive_id=? AND state<>'superseded'
                           ORDER BY id DESC LIMIT 1""", (archive_id,)).fetchone()


def pending_actions(conn, plan_id: int) -> int:
    return conn.execute("""SELECT count(*) FROM archive_sync_ops WHERE plan_id=? AND op<>'conflict'
                           AND status IN ('pending','postponed','failed')""", (plan_id,)).fetchone()[0]


def evaluate(conn, archive, *, write: bool = True) -> dict:
    """Online flag, lazy dirty flag and status. Persists ``status``/``dirty`` when they changed."""
    online = is_online(archive)
    plan = latest_plan(conn, archive["id"])
    digest = library_digest(conn, archive)
    c = counts(conn, archive["id"])
    stale = plan is None or plan["state_digest"] != digest
    dirty = stale or bool(c["missing"] or c["conflicts"]) or plan["state"] in ("failed", "interrupted")
    if not online:
        status = "offline"
    elif active_job(conn, archive["id"]) or (plan is not None and plan["state"] in ("queued", "running")):
        status = "processing"
    elif c["conflicts"] or unresolved_recovery(conn, archive["id"]):
        status = "conflicts"
    elif stale or plan["state"] in ("failed", "interrupted"):
        status = "out_of_sync"
    elif pending_actions(conn, plan["id"]):
        status = "awaiting_review" if plan["state"] == "previewed" else "out_of_sync"
    elif c["missing"]:
        status = "out_of_sync"
    elif json.loads(plan["summary_json"] or "{}").get("conflict"):
        status = "conflicts"
    else:
        status = "up_to_date"
    if write and (archive["status"] != status or bool(archive["dirty"]) != dirty):
        try:
            with transaction(conn):
                conn.execute("UPDATE managed_archives SET status=?,dirty=? WHERE id=?",
                             (status, int(dirty), archive["id"]))
        except Exception:   # a busy database must not fail a read
            pass
    return {"online": online, "dirty": dirty, "status": status, "counts": c, "digest": digest,
            "latest_plan": ({"id": plan["id"], "state": plan["state"]} if plan is not None else None)}


def view(conn, archive, *, write: bool = True) -> dict:
    state = evaluate(conn, archive, write=write)
    return {
        "id": archive["id"], "name": archive["name"], "root": archive["root"], "status": state["status"],
        "dirty": state["dirty"], "online": state["online"], "counts": state["counts"],
        "latest_plan_id": state["latest_plan"]["id"] if state["latest_plan"] else None,
        "latest_plan_state": state["latest_plan"]["state"] if state["latest_plan"] else None,
        "organization": json.loads(archive["organization_json"] or "{}"),
        "naming": json.loads(archive["naming_json"]) if archive["naming_json"] else None,
        "scope": json.loads(archive["scope_json"] or "{}") or None,
        "adopted_from_export_id": archive["adopted_from_export_id"], "created_at": archive["created_at"],
        "last_sync_at": archive["last_sync_at"], "last_verified_at": archive["last_verified_at"],
    }


def listing(conn) -> list[dict]:
    return [view(conn, row) for row in conn.execute("SELECT * FROM managed_archives ORDER BY id").fetchall()]


def rel_key(rel_path: str) -> str:
    """Case-insensitive key of a root-relative path (same rule as archive.sync)."""
    return os.path.normcase(rel_path).casefold()


def to_rel(root, path) -> str:
    """POSIX path of ``path`` relative to ``root`` (raises ValueError when outside)."""
    if not is_within(path, root) or norm(path) == norm(root):
        raise ValueError(f"{path} is not inside {root}")
    base = os.path.abspath(root).rstrip("\\/")
    return os.path.abspath(path)[len(base):].lstrip("\\/").replace("\\", "/")
