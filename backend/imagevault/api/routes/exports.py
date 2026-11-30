"""HTTP endpoints for copy plans, execution and quarantine previews."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from shutil import disk_usage
from threading import Lock

from fastapi import APIRouter, Depends, HTTPException, Query

from ...db.database import transaction
from ...export.service import executable_export, plan_export, plan_quarantine
from ...safety import SafetyError
from ..deps import get_conn, settings_dep
from ..schemas import Export, ExportItem, ExportRequest, Job, QuarantinePlan

router = APIRouter()
_submit_lock = Lock()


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
        for dest, size in conn.execute("SELECT dest_path,size FROM export_items WHERE export_id=?", (row["id"],)):
            relative = Path(dest).relative_to(root)
            top = relative.parts[0] if len(relative.parts) > 1 else ""
            if len(tree) >= 32 and top not in tree:
                top = "(other folders)"
            tree[top]["count"] += 1
            tree[top]["bytes"] += size
    return dict(row) | {"dest_free_bytes": free,
                        "tree_preview": [{"path": path, **values} for path, values in sorted(tree.items())]}


def _safety(exc):
    return HTTPException(409, f"SAFETY: {exc}")


@router.post("/exports/plan", response_model=Export)
def make_plan(req: ExportRequest, conn=Depends(get_conn), settings=Depends(settings_dep)):
    try:
        key = plan_export(conn, req, settings)
    except SafetyError as exc:
        raise _safety(exc) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(409, str(exc)) from exc
    return _details(conn, _row(conn, key))


@router.get("/exports", response_model=list[Export])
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


@router.get("/exports/{export_id}", response_model=Export)
def get_export(export_id: int, conn=Depends(get_conn)):
    return _details(conn, _row(conn, export_id))


@router.get("/exports/{export_id}/items")
def list_items(export_id: int, status: str | None = None,
               offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000), conn=Depends(get_conn)):
    _row(conn, export_id)
    where, params = "export_id=?", (export_id,)
    if status is not None:
        where += " AND status=?"
        params += (status,)
    total = conn.execute(f"SELECT count(*) FROM export_items WHERE {where}", params).fetchone()[0]
    items = conn.execute(f"""
        SELECT * FROM export_items WHERE {where} ORDER BY id LIMIT ? OFFSET ?
    """, (*params, limit, offset))
    return {"items": [ExportItem(**dict(row)) for row in items], "total": total}


@router.post("/exports/{export_id}/execute", response_model=Job)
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
