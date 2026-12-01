"""Start and inspect archive integrity verification runs."""
import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ...archive.csv_report import csv_report
from ...archive.jobs import absolute_path
from ...jobs.runner import get_runner
from ..deps import get_conn

router = APIRouter(prefix="/archive")
Status = Literal["ok", "missing", "changed", "unreadable", "not_consolidated"]


class VerifyRequest(BaseModel):
    export_id: int | None = Field(None, ge=1)
    dest_root: str | None = None
    manifest_path: str | None = None


def _summary(row):
    data = dict(row)
    data["totals"] = json.loads(data.pop("totals_json"))
    data["created_at"] = data["started_at"]
    return data


def _get(conn, verification_id):
    row = conn.execute("SELECT * FROM archive_verifications WHERE id=?", (verification_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Verification not found")
    return _summary(row)


@router.post("/verify")
def start(body: VerifyRequest, conn=Depends(get_conn)):
    if not (body.export_id or body.dest_root or body.manifest_path):
        raise HTTPException(422, "Provide an export ID, destination, or manifest")
    try:
        if body.dest_root is not None:
            absolute_path(body.dest_root, directory=True)
        if body.manifest_path is not None:
            absolute_path(body.manifest_path)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if body.export_id:
        export = conn.execute("SELECT state,dry_run,dest_root FROM exports WHERE id=?", (body.export_id,)).fetchone()
        if export is None:
            raise HTTPException(404, "Export not found")
        if export["state"] in ("planned", "running") or export["dry_run"]:
            raise HTTPException(409, "Finish the export before verifying it")
        if body.dest_root and absolute_path(body.dest_root, directory=True) != absolute_path(
            export["dest_root"], directory=True
        ):
            raise HTTPException(422, "Destination does not match the export")
    runner = get_runner()
    return runner.get_job(runner.submit("archive_verify", body.model_dump()))


@router.get("/verifications")
def listing(conn=Depends(get_conn)):
    return [_summary(row) for row in conn.execute("SELECT * FROM archive_verifications ORDER BY id DESC")]


@router.get("/verifications/{verification_id}")
def details(verification_id: int, conn=Depends(get_conn)):
    return _get(conn, verification_id)


def _items(conn, verification_id, status=None):
    query = "FROM archive_verification_items WHERE verification_id=?"
    params = (verification_id,)
    if status:
        query += " AND status=?"
        params += (status,)
    return query, params


def _item(row):
    return {"id": row["rowid"], "export_item_id": row["export_item_id"], "content_id": row["content_id"],
            "path": row["dest_path"] or row["detail"], "status": row["status"],
            "expected": row["expected_blake3"], "actual": row["actual_blake3"],
            "note": row["detail"] if row["dest_path"] else None}


@router.get("/verifications/{verification_id}/items")
def items(verification_id: int, status: Status | None = None, limit: int = Query(200, ge=1, le=1000),
          offset: int = Query(0, ge=0), conn=Depends(get_conn)):
    _get(conn, verification_id)
    query, params = _items(conn, verification_id, status)
    total = conn.execute(f"SELECT count(*) {query}", params).fetchone()[0]
    rows = conn.execute(f"SELECT rowid,* {query} ORDER BY rowid LIMIT ? OFFSET ?", (*params, limit, offset))
    return {"items": [_item(row) for row in rows], "total": total}


@router.get("/verifications/{verification_id}/report.csv")
def report(verification_id: int, conn=Depends(get_conn)):
    _get(conn, verification_id)
    query, params = _items(conn, verification_id)
    rows = conn.execute(f"SELECT rowid,* {query} ORDER BY rowid", params)
    return csv_report(f"archive-verification-{verification_id}.csv",
                      ("id", "export_item_id", "content_id", "path", "status", "expected", "actual", "note"),
                      (_item(row) for row in rows))
