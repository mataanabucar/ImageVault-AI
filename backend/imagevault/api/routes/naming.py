"""Intelligent file naming for consolidation plans (destination copies only)."""
from __future__ import annotations

import json

from fastapi import APIRouter, Depends, HTTPException, Query

from ...db.database import transaction
from ...naming import service
from ..deps import get_conn
from ..schemas import Job, NamingGenerate, NamingItem, NamingItemPatch, NamingOptions, NamingSummary

router = APIRouter()


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(404, "Export plan or item not found") from exc
    except service.NamingBusy as exc:
        raise HTTPException(409, str(exc)) from exc
    except service.NamingError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/exports/{export_id}/naming", response_model=NamingSummary)
def get_naming(export_id: int, conn=Depends(get_conn)):
    return _guard(service.summary, conn, export_id)


@router.put("/exports/{export_id}/naming", response_model=NamingSummary)
def put_naming(export_id: int, options: NamingOptions, conn=Depends(get_conn)):
    return _guard(service.save_options, conn, export_id, options)


@router.get("/exports/{export_id}/naming/items")
def naming_items(export_id: int, filter: str = "all", offset: int = Query(0, ge=0),
                 limit: int = Query(100, ge=1, le=500), conn=Depends(get_conn)):
    return _guard(service.list_items, conn, export_id, filter, offset, limit)


@router.patch("/exports/{export_id}/naming/items/{item_id}", response_model=NamingItem)
def patch_item(export_id: int, item_id: int, body: NamingItemPatch, conn=Depends(get_conn)):
    return _guard(service.set_item_name, conn, export_id, item_id, body)


@router.post("/exports/{export_id}/naming/restore", response_model=NamingSummary)
def restore(export_id: int, conn=Depends(get_conn)):
    return _guard(service.restore_originals, conn, export_id)


@router.post("/exports/{export_id}/naming/generate", response_model=Job)
def generate(export_id: int, body: NamingGenerate, conn=Depends(get_conn)):
    from ...jobs.runner import InvalidJobState, get_runner
    from .jobs import job_from_row

    export = _guard(service._export, conn, export_id)
    _guard(service.require_editable, conn, export)
    options = service.options_of(export)
    if not options.enabled:
        raise HTTPException(409, "Enable AI filename generation first")
    _guard(service.check_options, options)
    try:
        job_id = get_runner().submit("naming", {"export_id": export_id, "force": body.force,
                                                "item_ids": body.item_ids})
    except InvalidJobState as exc:
        raise HTTPException(409, str(exc)) from exc
    with transaction(conn):
        conn.execute("UPDATE exports SET naming_stats_json=? WHERE id=?",
                     (json.dumps({"job_id": job_id, "state": "queued", "mode": options.mode}), export_id))
    return job_from_row(conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
