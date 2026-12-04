"""HTTP endpoints for copy plans, execution and quarantine previews."""
from __future__ import annotations

from collections import defaultdict
import hmac
import json
from pathlib import Path
from secrets import token_bytes, token_urlsafe
from shutil import disk_usage
from threading import Lock
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from ...db.database import transaction
from ...export.service import executable_export, plan_export, plan_quarantine
from ...safety import SafetyError
from ..deps import origin_allowed, get_conn, settings_dep
from ..schemas import Export, ExportItem, ExportRequest, Job, QuarantinePlan
from .images import Scope

router = APIRouter()


class ExportPlanRequest(ExportRequest):
    """v0.3.1: ExportRequest + scope (local extension; lead may fold ``scope`` into api/schemas)."""
    scope: Optional[Scope] = None


class ExportOut(Export):
    """v0.3.1: ``plan_error`` is non-null when the plan cannot be used as previewed, e.g.
    {"stage": "naming", "message": "..."} after a filename-planning failure. The UI chain stops on it."""
    scope: Optional[dict[str, Any]] = None
    plan_error: Optional[dict[str, Any]] = None
_submit_lock = Lock()
_SESSION_COOKIE = "imagevault_export_session"
_SESSION_KEY = token_bytes(32)


def _require_local(request):
    if (request.client is None or request.client.host not in {"127.0.0.1", "::1"}
            or request.url.hostname not in {"localhost", "127.0.0.1", "::1"}):
        raise HTTPException(403, "Loopback clients only")


def _signed_nonce(nonce):
    signature = hmac.digest(_SESSION_KEY, nonce.encode("utf-8"), "sha256").hex()
    return f"{nonce}.{signature}"


def _valid_session(request):
    token = request.cookies.get(_SESSION_COOKIE, "")
    nonce, separator, signature = token.partition(".")
    return bool(separator and len(nonce) == 43 and len(signature) == 64 and signature.isascii()
                and hmac.compare_digest(signature, _signed_nonce(nonce).partition(".")[2]))


def _export_session(request: Request, response: Response):
    _require_local(request)
    if not _valid_session(request):
        response.set_cookie(_SESSION_COOKIE, _signed_nonce(token_urlsafe(32)), httponly=True,
                            samesite="strict", path="/api/exports", secure=request.url.scheme == "https")


def _authorize_execute(request: Request, settings=Depends(settings_dep)):
    _require_local(request)
    if not origin_allowed(request, settings):
        raise HTTPException(403, "Origin is not allowed")
    if not _valid_session(request):
        raise HTTPException(403, "Open the export preview to start an export session")


def _row(conn, export_id):
    row = conn.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Export not found")
    return row


def _details(conn, row, preview=True):
    root = Path(row["dest_root"])
    folder = next((p for p in (root, *root.parents) if p.is_dir()), None)
    try:
        free = disk_usage(folder).free if folder is not None else None
    except OSError:
        free = None
    tree = defaultdict(lambda: {"count": 0, "bytes": 0})
    if preview:
        for dest, size in conn.execute("""
            SELECT dest_path,size FROM export_items WHERE export_id=?
            AND status NOT IN ('omitted','skipped_duplicate')
        """, (row["id"],)):
            relative = Path(dest).relative_to(root)
            top = relative.parts[0] if len(relative.parts) > 1 else ""
            if len(tree) >= 32 and top not in tree:
                top = "(other folders)"
            tree[top]["count"] += 1
            tree[top]["bytes"] += size
    keys = row.keys()
    naming = json.loads(row["naming_json"]) if "naming_json" in keys and row["naming_json"] else None
    stats = json.loads(row["naming_stats_json"]) if "naming_stats_json" in keys and row["naming_stats_json"] else None
    try:
        scope = json.loads(row["filter_json"] or "{}").get("scope")
        scope = {key: value for key, value in scope.items() if value is not None} if scope else None
    except (TypeError, ValueError, AttributeError):
        scope = None
    plan_error = None
    if stats and stats.get("state") == "failed":
        plan_error = {"stage": "naming", "message": stats.get("error") or "Filename generation failed"}
    elif row["state"] == "failed":
        plan_error = {"stage": "export", "message": "The export job failed; see the job errors"}
    return dict(row) | {"dest_free_bytes": free, "naming": naming, "naming_stats": stats, "scope": scope,
                        "plan_error": plan_error,
                        "tree_preview": [{"path": path, **values} for path, values in sorted(tree.items())]}


def _safety(exc):
    return HTTPException(409, f"SAFETY: {exc}")


@router.post("/exports/plan", response_model=ExportOut, dependencies=[Depends(_export_session)])
def make_plan(req: ExportPlanRequest, conn=Depends(get_conn), settings=Depends(settings_dep)):
    try:
        key = plan_export(conn, req, settings)
    except SafetyError as exc:
        raise _safety(exc) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(409, str(exc)) from exc
    return _details(conn, _row(conn, key))


@router.get("/exports", response_model=list[ExportOut], dependencies=[Depends(_export_session)])
def list_exports(conn=Depends(get_conn)):
    return [_details(conn, row, preview=False) for row in conn.execute("SELECT * FROM exports ORDER BY id DESC")]


@router.post("/exports/quarantine-plan", response_model=QuarantinePlan)
def make_quarantine_plan(conn=Depends(get_conn), settings=Depends(settings_dep)):
    try:
        return plan_quarantine(conn, settings)
    except SafetyError as exc:
        raise _safety(exc) from exc
    except OSError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/exports/{export_id}", response_model=ExportOut, dependencies=[Depends(_export_session)])
def get_export(export_id: int, conn=Depends(get_conn)):
    return _details(conn, _row(conn, export_id))


@router.get("/exports/{export_id}/items")
def list_items(export_id: int, status: str | None = None,
               offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000), conn=Depends(get_conn)):
    _row(conn, export_id)
    where, params = "export_id=? AND status NOT IN ('omitted','skipped_duplicate')", (export_id,)
    if status is not None:
        where += " AND status=?"
        params += (status,)
    total = conn.execute(f"SELECT count(*) FROM export_items WHERE {where}", params).fetchone()[0]
    items = conn.execute(f"""
        SELECT * FROM export_items WHERE {where} ORDER BY id LIMIT ? OFFSET ?
    """, (*params, limit, offset))
    return {"items": [ExportItem(**dict(row)) for row in items], "total": total}


@router.post("/exports/{export_id}/execute", response_model=Job, dependencies=[Depends(_authorize_execute)])
def submit_export(export_id: int, confirm: bool = False, conn=Depends(get_conn)):
    from ...jobs.runner import InvalidJobState, get_runner
    from .jobs import job_from_row

    with _submit_lock:
        _row(conn, export_id)
        try:
            export = executable_export(conn, export_id)
            if export["dry_run"] and not confirm:
                raise SafetyError("Confirm the dry-run plan before executing")
            if export["dry_run"]:
                with transaction(conn):
                    conn.execute("UPDATE exports SET dry_run=0 WHERE id=?", (export_id,))
            job_id = get_runner().submit("export", {"export_id": export_id})
            with transaction(conn):
                conn.execute("UPDATE exports SET job_id=? WHERE id=?", (job_id, export_id))
        except SafetyError as exc:
            raise _safety(exc) from exc
        except (ValueError, InvalidJobState) as exc:
            raise HTTPException(409, str(exc)) from exc
    return job_from_row(conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
