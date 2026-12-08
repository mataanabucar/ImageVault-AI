"""Managed archives (v0.4.0 M2): registry, adoption, sync plans, execution / undo / restore hand-off."""
from __future__ import annotations

import hmac
import json
import secrets
from threading import Lock
from typing import Any, Literal, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from ...archive import adopt as adoption
from ...archive import managed
from ...archive import planner  # noqa: F401  (registers the archive_plan job)

try:  # registers the archive_sync / archive_undo jobs (Agent X)
    from ...archive import sync as _sync  # noqa: F401
    _SyncRefused = _sync.SyncRefused
except ImportError:  # pragma: no cover - sync engine absent in a partial build
    _sync = None
    _SyncRefused = None
from ...db.database import transaction
from ...safety import SafetyError
from ..deps import get_conn, origin_allowed, settings_dep
from ..schemas import NamingOptions
from .images import Scope

router = APIRouter()
_submit_lock = Lock()
OpKind = Literal["copy", "move", "rename", "replace", "quarantine", "restore", "conflict"]
OpStatus = Literal["pending", "done", "skipped", "failed", "postponed", "rolled_back"]


def _guard(request: Request, settings=Depends(settings_dep)):
    """Mutating archive routes: loopback client + loopback Host + allowed Origin (same as export execution)."""
    if (request.client is None or request.client.host not in {"127.0.0.1", "::1"}
            or request.url.hostname not in {"localhost", "127.0.0.1", "::1"}):
        raise HTTPException(403, "Loopback clients only")
    if not origin_allowed(request, settings):
        raise HTTPException(403, "Origin is not allowed")


class Organization(BaseModel):
    layout: Literal["category", "date", "person", "original", "custom", "organized", "ai_organized"] = "date"
    template: Optional[str] = Field(None, max_length=512)
    fallback: Optional[str] = Field(None, max_length=512)
    basis: Optional[Literal["categories", "hierarchy"]] = None


class ArchiveCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    root: str = Field(..., min_length=1, max_length=4096)
    organization: Optional[Organization] = None
    naming: Optional[NamingOptions] = None
    scope: Optional[Scope] = None


class ArchivePatch(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=200)
    organization: Optional[Organization] = None
    naming: Optional[NamingOptions] = None
    scope: Optional[Scope] = None


class AdoptPreview(BaseModel):
    root: str = Field(..., min_length=1, max_length=4096)
    name: Optional[str] = Field(None, max_length=200)
    export_ids: Optional[list[int]] = Field(None, max_length=1000)
    manifest_paths: Optional[list[str]] = Field(None, max_length=100)


class AdoptApply(BaseModel):
    name: Optional[str] = Field(None, max_length=200)
    # B3: nothing is claimed implicitly. claim_rel_paths may name verified, matched_untracked and missing
    # rows; claim_all_verified=true additionally claims every verified (and adoptable missing) row.
    claim_rel_paths: list[str] = Field(default_factory=list, max_length=100_000)
    claim_all_verified: bool = False
    confirm: bool = False
    organization: Optional[Organization] = None
    naming: Optional[NamingOptions] = None
    scope: Optional[Scope] = None


class FilenameOverride(BaseModel):
    name: Optional[str] = Field(..., min_length=1, max_length=120)


class PlanRequest(BaseModel):
    verify: bool = False


class OpsPatch(BaseModel):
    op_ids: list[int] = Field(..., min_length=1, max_length=100_000)
    selected: Optional[bool] = None
    postponed: Optional[bool] = None


class Execute(BaseModel):
    token: str = Field(..., min_length=1, max_length=200)
    confirm: bool = False


class Confirm(BaseModel):
    confirm: bool = False


# ----------------------------------------------------------------------------- helpers
def _archive(conn, archive_id):
    try:
        return managed.get_archive(conn, archive_id)
    except KeyError:
        raise HTTPException(404, "Archive not found") from None


def _plan(conn, archive_id, plan_id):
    row = conn.execute("SELECT * FROM archive_sync_plans WHERE id=? AND archive_id=?", (plan_id, archive_id)).fetchone()
    if row is None:
        raise HTTPException(404, "Plan not found")
    return row


def _errors(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except SafetyError as exc:
        raise HTTPException(409, f"SAFETY: {exc}") from exc
    except managed.ArchiveConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        if _SyncRefused is not None and isinstance(exc, _SyncRefused):
            raise HTTPException(409, str(exc)) from exc
        raise HTTPException(422, str(exc)) from exc
    except (managed.ArchiveError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc
    except KeyError:
        raise HTTPException(404, "Not found") from None
    except OSError as exc:
        raise HTTPException(409, str(exc)) from exc


def _submit(kind, params):
    from ...jobs.runner import InvalidJobState, get_runner
    runner = get_runner()
    try:
        return runner.get_job(runner.submit(kind, params))
    except InvalidJobState as exc:
        raise HTTPException(409, str(exc)) from exc
    except KeyError:
        raise HTTPException(503, f"The '{kind}' job is not available in this build") from None


def _sync_module():
    try:
        from ...archive import sync
    except ImportError as exc:
        raise HTTPException(503, f"The archive sync engine is not available: {exc}") from exc
    return sync


def _require_idle(conn, archive_id):
    busy = managed.active_job(conn, archive_id)
    if busy is not None:
        raise HTTPException(409, f"Archive job #{busy['id']} ({busy['kind']}) is still running")


def _require_online(archive):
    if not managed.is_online(archive):
        raise HTTPException(409, "The archive folder is offline or is no longer the registered folder")


def _dump(model):
    return model.model_dump(mode="json", exclude_none=True) if model is not None else None


# ----------------------------------------------------------------------------- registry
@router.get("/archives")
def list_archives(conn=Depends(get_conn)):
    return managed.listing(conn)


@router.post("/archives", dependencies=[Depends(_guard)])
def create(body: ArchiveCreate, conn=Depends(get_conn), settings=Depends(settings_dep)):
    archive_id = _errors(managed.create_archive, conn, settings, name=body.name, root=body.root,
                         organization=_dump(body.organization), naming=body.naming, scope=_dump(body.scope))
    return managed.view(conn, managed.get_archive(conn, archive_id))


# ----------------------------------------------------------------------------- adoption
@router.post("/archives/adopt/preview", dependencies=[Depends(_guard)])
def adopt_preview(body: AdoptPreview, conn=Depends(get_conn), settings=Depends(settings_dep)):
    from ...archive.jobs import absolute_path
    try:
        root = absolute_path(body.root, directory=True)
        for path in body.manifest_paths or []:
            absolute_path(path)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    canonical, _ = _errors(managed.validate_archive_root, conn, root, settings)     # fail fast; the job re-checks
    for export_id in body.export_ids or []:
        if conn.execute("SELECT 1 FROM exports WHERE id=?", (export_id,)).fetchone() is None:
            raise HTTPException(404, f"Export #{export_id} not found")
    return _submit("archive_adopt_scan", {"root": str(canonical), "name": body.name, "export_ids": body.export_ids,
                                          "manifest_paths": body.manifest_paths})


@router.get("/archives/adopt/{job_id:int}")
def adopt_result(job_id: int, cls: Optional[Literal["verified", "missing", "changed", "untracked",
                                                     "matched_untracked", "conflicts"]] = Query(None, alias="class"),
                 limit: int = Query(1000, ge=1, le=100_000), offset: int = Query(0, ge=0),
                 conn=Depends(get_conn), settings=Depends(settings_dep)):
    path = _errors(adoption.result_path, conn, job_id, settings)
    return {"job_id": job_id, **adoption.summarize(path, limit=limit, offset=offset, only=cls)}


@router.post("/archives/adopt/{job_id:int}/apply", dependencies=[Depends(_guard)])
def adopt_apply(job_id: int, body: AdoptApply, conn=Depends(get_conn), settings=Depends(settings_dep)):
    if not body.confirm:
        raise HTTPException(422, "Confirm the adoption (confirm: true)")
    archive_id, report = _errors(adoption.apply, conn, job_id, settings, name=body.name,
                                 claim_rel_paths=body.claim_rel_paths, claim_all_verified=body.claim_all_verified,
                                 organization=_dump(body.organization), naming=body.naming,
                                 scope=_dump(body.scope))
    return managed.view(conn, managed.get_archive(conn, archive_id)) | {"adoption": report}


# ----------------------------------------------------------------------------- single archive
@router.get("/archives/{archive_id:int}")
def get_one(archive_id: int, conn=Depends(get_conn)):
    return managed.view(conn, _archive(conn, archive_id))


@router.patch("/archives/{archive_id:int}", dependencies=[Depends(_guard)])
def patch(archive_id: int, body: ArchivePatch, conn=Depends(get_conn)):
    _archive(conn, archive_id)
    given = body.model_fields_set
    kwargs: dict[str, Any] = {}
    if "name" in given:
        kwargs["name"] = body.name
    if "organization" in given:
        kwargs["organization"] = _dump(body.organization)
    if "naming" in given:
        kwargs["naming"] = body.naming
    if "scope" in given:
        kwargs["scope"] = _dump(body.scope)
    _errors(managed.patch_archive, conn, archive_id, **kwargs)
    return managed.view(conn, managed.get_archive(conn, archive_id))


@router.put("/archives/{archive_id:int}/filenames/{content_id:int}", dependencies=[Depends(_guard)])
def set_filename(archive_id: int, content_id: int, body: FilenameOverride, conn=Depends(get_conn)):
    with _submit_lock:
        _archive(conn, archive_id)
        _require_idle(conn, archive_id)
        if not conn.execute("SELECT 1 FROM contents WHERE id=?", (content_id,)).fetchone():
            raise HTTPException(404, "Image not found")
        _errors(managed.save_filename_override, conn, archive_id, content_id, body.name)
    return body.model_dump()


@router.delete("/archives/{archive_id:int}", dependencies=[Depends(_guard)])
def unregister(archive_id: int, conn=Depends(get_conn)):
    with _submit_lock:
        _archive(conn, archive_id)
        _errors(managed.unregister, conn, archive_id)
    return {"id": archive_id, "unregistered": True, "files_touched": 0}


def _require_no_queued_plan(conn, archive_id):
    if conn.execute("SELECT 1 FROM archive_sync_plans WHERE archive_id=? AND state IN ('queued','running')",
                    (archive_id,)).fetchone():
        raise HTTPException(409, "A sync of this archive is queued or running")


def _submit_plan(conn, settings, archive_id, verify):
    with _submit_lock:
        archive = _archive(conn, archive_id)
        _require_online(archive)
        _require_idle(conn, archive_id)
        # S1: reconcile interrupted executor steps first; unresolved intents refuse planning (409).
        _errors(managed.require_recovered, conn, archive_id, settings)
        _require_no_queued_plan(conn, archive_id)
        return _submit("archive_plan", {"archive_id": archive_id, "verify": bool(verify)})


@router.post("/archives/{archive_id:int}/plan", dependencies=[Depends(_guard)])
def make_plan(archive_id: int, body: Optional[PlanRequest] = Body(None), conn=Depends(get_conn),
              settings=Depends(settings_dep)):
    return _submit_plan(conn, settings, archive_id, bool(body and body.verify))


@router.post("/archives/{archive_id:int}/verify", dependencies=[Depends(_guard)])
def verify(archive_id: int, conn=Depends(get_conn), settings=Depends(settings_dep)):
    """Full BLAKE3 verification of every entry (updates entry states, last_verified_at) + a fresh plan."""
    return _submit_plan(conn, settings, archive_id, True)


def _op(row):
    return {"id": row["id"], "seq": row["seq"], "op": row["op"], "content_id": row["content_id"],
            "entry_id": row["entry_id"], "file_id": row["file_id"], "from_rel": row["from_rel"],
            "to_rel": row["to_rel"], "reason": row["reason"], "blake3": row["blake3"], "size": row["size"],
            "selected": bool(row["selected"]), "status": row["status"], "error": row["error"],
            "name_digest": row["name_digest"]}


@router.get("/archives/{archive_id:int}/plans/{plan_id:int}")
def get_plan(archive_id: int, plan_id: int, op: Optional[OpKind] = None, status: Optional[OpStatus] = None,
             limit: int = Query(200, ge=1, le=5000), offset: int = Query(0, ge=0), conn=Depends(get_conn)):
    archive = _archive(conn, archive_id)
    plan = _plan(conn, archive_id, plan_id)
    where, args = "plan_id=?", [plan_id]
    if op:
        where += " AND op=?"
        args.append(op)
    if status:
        where += " AND status=?"
        args.append(status)
    total = conn.execute(f"SELECT count(*) FROM archive_sync_ops WHERE {where}", args).fetchone()[0]
    rows = conn.execute(f"SELECT * FROM archive_sync_ops WHERE {where} ORDER BY seq LIMIT ? OFFSET ?",
                        (*args, limit, offset)).fetchall()
    selected = {r[0]: r[1] for r in conn.execute("""SELECT op,count(*) FROM archive_sync_ops WHERE plan_id=?
                                                    AND selected=1 AND status='pending' GROUP BY op""", (plan_id,))}
    statuses = {r[0]: r[1] for r in conn.execute("""SELECT status,count(*) FROM archive_sync_ops WHERE plan_id=?
                                                    GROUP BY status""", (plan_id,))}
    latest = managed.latest_plan(conn, archive_id)
    return {"id": plan_id, "plan_id": plan_id, "archive_id": archive_id, "state": plan["state"],
            "token": plan["token"] if plan["state"] == "previewed" else None, "state_digest": plan["state_digest"],
            "stale": plan["state_digest"] != managed.library_digest(conn, archive),
            "latest": latest is not None and latest["id"] == plan_id,
            "created_at": plan["created_at"], "executed_at": plan["executed_at"], "job_id": plan["job_id"],
            "summary": json.loads(plan["summary_json"] or "{}"), "selected": selected, "status_counts": statuses,
            "ops": [_op(r) for r in rows], "total": total, "limit": limit, "offset": offset}


@router.patch("/archives/{archive_id:int}/plans/{plan_id:int}/ops", dependencies=[Depends(_guard)])
def patch_ops(archive_id: int, plan_id: int, body: OpsPatch, conn=Depends(get_conn)):
    """Edit the selection of a previewed plan. Every edit rotates the plan token (B4): an execute request
    must carry the token returned by the latest edit (or the preview), so an approval always covers exactly
    the selection the user last saw."""
    _archive(conn, archive_id)
    _plan(conn, archive_id, plan_id)
    if body.selected is None and body.postponed is None:
        raise HTTPException(422, "Provide selected and/or postponed")
    ids = json.dumps(sorted(set(body.op_ids)))
    scope = "plan_id=? AND id IN (SELECT value FROM json_each(?))"
    token = secrets.token_urlsafe(24)
    with _submit_lock, transaction(conn):      # serialized with execute's freeze + enqueue
        plan = conn.execute("SELECT state FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
        if plan["state"] != "previewed":
            raise HTTPException(409, {"code": "plan_frozen",
                                      "message": f"The plan is {plan['state']}; only a previewed plan can be edited"})
        busy = managed.active_job(conn, archive_id)
        if busy is not None:
            raise HTTPException(409, {"code": "plan_frozen",
                                      "message": f"Archive job #{busy['id']} ({busy['kind']}) is queued or running; "
                                                 "the approved selection can no longer be edited"})
        found = conn.execute(f"SELECT count(*) FROM archive_sync_ops WHERE {scope}", (plan_id, ids)).fetchone()[0]
        if found != len(set(body.op_ids)):
            raise HTTPException(404, "Some operations are not part of this plan")
        if body.postponed is True:
            conn.execute(f"""UPDATE archive_sync_ops SET status='postponed',selected=0,updated_at=datetime('now')
                             WHERE {scope} AND status IN ('pending','postponed')""", (plan_id, ids))
        elif body.postponed is False:
            conn.execute(f"""UPDATE archive_sync_ops SET status='pending',selected=(op<>'conflict'),
                             updated_at=datetime('now') WHERE {scope} AND status='postponed'""", (plan_id, ids))
        if body.selected is not None:
            # Conflicts have no action and can never be selected; postponed ops stay postponed.
            conn.execute(f"""UPDATE archive_sync_ops SET selected=?,updated_at=datetime('now')
                             WHERE {scope} AND status='pending' AND op<>'conflict'""",
                         (int(body.selected), plan_id, ids))
        conn.execute("UPDATE archive_sync_plans SET token=? WHERE id=? AND state='previewed'", (token, plan_id))
    counts = {r[0]: r[1] for r in conn.execute("""SELECT op,count(*) FROM archive_sync_ops WHERE plan_id=?
                                                  AND selected=1 AND status='pending' GROUP BY op""", (plan_id,))}
    return {"plan_id": plan_id, "updated": found, "selected": counts, "token": token}


@router.post("/archives/{archive_id:int}/plans/{plan_id:int}/execute", dependencies=[Depends(_guard)])
def execute(archive_id: int, plan_id: int, body: Execute, conn=Depends(get_conn), settings=Depends(settings_dep)):
    """Approve and enqueue a previewed plan (B4). In ONE write transaction: the token must be current, the
    plan must be the latest previewed plan and not stale (library/archive digest recomputed now), and the
    selected op ids + state digest are frozen. Under ``_submit_lock`` (shared with PATCH .../ops) the job is
    enqueued with exactly {plan_id, archive_id, token, op_ids, state_digest}; later edits get 409."""
    if not body.confirm:
        raise HTTPException(422, "Confirm the sync (confirm: true)")
    with _submit_lock:
        archive = _archive(conn, archive_id)
        _plan(conn, archive_id, plan_id)
        _require_online(archive)
        _require_idle(conn, archive_id)
        busy = managed.active_job(conn, None, kinds=("archive_sync", "archive_undo"))
        if busy is not None:
            raise HTTPException(409, f"Archive job #{busy['id']} ({busy['kind']}) is still running")
        sync = _sync_module()
        _errors(managed.require_recovered, conn, archive_id, settings)
        with transaction(conn):
            plan = conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
            if not hmac.compare_digest(plan["token"].encode(), body.token.encode()):
                raise HTTPException(409, {"code": "plan_token",
                                          "message": "The plan token does not match (the selection changed); "
                                                     "reload the plan"})
            latest = managed.latest_plan(conn, archive_id)
            if plan["state"] != "previewed" or latest is None or latest["id"] != plan_id:
                raise HTTPException(409, {"code": "plan_superseded",
                                          "message": f"The plan is {plan['state']}; create a new preview"})
            fresh = managed.get_archive(conn, archive_id)
            if managed.library_digest(conn, fresh) != plan["state_digest"]:
                raise HTTPException(409, {"code": "plan_stale",
                                          "message": "The library or the archive settings changed since this "
                                                     "preview; create a new preview"})
            frozen = sync.freeze_approval(conn, plan_id)     # same transaction: nothing can change in between
            if not frozen["op_ids"]:
                raise HTTPException(422, "No operations are selected")
        params = {"archive_id": archive_id, **frozen}
        # The plan stays 'previewed' until the executor marks it 'running' (it refuses any other state); while
        # the job is queued, PATCH .../ops is refused with 409 (it takes _submit_lock and sees the active job),
        # and the executor re-checks token + state digest + op ids against the plan before touching anything.
        return _submit("archive_sync", params)


@router.post("/archives/{archive_id:int}/plans/{plan_id:int}/undo", dependencies=[Depends(_guard)])
def undo(archive_id: int, plan_id: int, body: Confirm, conn=Depends(get_conn)):
    if not body.confirm:
        raise HTTPException(422, "Confirm the undo (confirm: true)")
    with _submit_lock:
        archive = _archive(conn, archive_id)
        plan = _plan(conn, archive_id, plan_id)
        if plan["state"] not in ("completed", "failed", "interrupted"):
            raise HTTPException(409, f"A {plan['state']} plan cannot be undone")
        _require_online(archive)
        _require_idle(conn, archive_id)
        _sync_module()
        return _submit("archive_undo", {"plan_id": plan_id, "archive_id": archive_id})


@router.get("/archives/{archive_id:int}/history")
def history(archive_id: int, limit: int = Query(100, ge=1, le=1000), conn=Depends(get_conn)):
    _archive(conn, archive_id)
    plans = []
    for row in conn.execute("""SELECT * FROM archive_sync_plans WHERE archive_id=? AND state<>'superseded'
                               ORDER BY id DESC LIMIT ?""", (archive_id, limit)).fetchall():
        statuses = {r[0]: r[1] for r in conn.execute(
            "SELECT status,count(*) FROM archive_sync_ops WHERE plan_id=? GROUP BY status", (row["id"],))}
        reversible = conn.execute("""SELECT count(*) FROM archive_sync_ops WHERE plan_id=? AND status='done'
                                     AND op IN ('move','rename','quarantine','restore','copy','replace')""",
                                  (row["id"],)).fetchone()[0]
        plans.append({"id": row["id"], "state": row["state"], "created_at": row["created_at"],
                      "executed_at": row["executed_at"], "job_id": row["job_id"],
                      "summary": json.loads(row["summary_json"] or "{}"), "status_counts": statuses,
                      "undoable": row["state"] in ("completed", "failed", "interrupted") and reversible > 0})
    quarantine = [dict(r) for r in conn.execute("""
        SELECT e.id,e.id AS entry_id,e.content_id,e.rel_path,e.size,e.updated_at AS quarantined_at,
               (SELECT o.plan_id FROM archive_sync_ops o WHERE o.entry_id=e.id AND o.status='done'
                AND o.op IN ('quarantine','replace') ORDER BY o.id DESC LIMIT 1) AS plan_id
        FROM archive_entries e WHERE e.archive_id=? AND e.state='quarantined' ORDER BY e.updated_at DESC,e.id DESC
        LIMIT ?""", (archive_id, limit))]
    return {"plans": plans, "quarantine": quarantine}


@router.post("/archives/{archive_id:int}/quarantine/{entry_id:int}/restore", dependencies=[Depends(_guard)])
def restore(archive_id: int, entry_id: int, body: Confirm, conn=Depends(get_conn), settings=Depends(settings_dep)):
    if not body.confirm:
        raise HTTPException(422, "Confirm the restore (confirm: true)")
    with _submit_lock:
        archive = _archive(conn, archive_id)
        entry = conn.execute("SELECT * FROM archive_entries WHERE id=? AND archive_id=?", (entry_id, archive_id)).fetchone()
        if entry is None:
            raise HTTPException(404, "Entry not found")
        if entry["state"] != "quarantined":
            raise HTTPException(409, "Only quarantined entries can be restored")
        _require_online(archive)
        _require_idle(conn, archive_id)
        sync = _sync_module()
        result = _errors(sync.restore_entry, conn, entry_id, settings)
    row = conn.execute("SELECT * FROM archive_entries WHERE id=?", (entry_id,)).fetchone()
    return {"entry_id": entry_id, "state": row["state"] if row else None, "rel_path": row["rel_path"] if row else None,
            "result": result}
