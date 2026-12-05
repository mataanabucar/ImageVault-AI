"""Hierarchical classification + calibration workflow (v0.4.0 classification refinement). Lead-owned.

Reads cached evidence only; writes hierarchy results, calibration labels and the manual taxonomy decisions those
labels imply. Never touches files, archives or plans (archive previews are requested separately)."""
from __future__ import annotations

import json
import sqlite3
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ... import organization as org
from ...ai import hierarchy as H
from ...db.database import transaction, utcnow
from ..deps import get_conn

router = APIRouter()


class LabelIn(BaseModel):
    label: dict = Field(default_factory=dict)
    status: Literal["confirmed", "skipped", "pending"] = "confirmed"
    merge: bool = False


class BulkLabelIn(LabelIn):
    content_ids: list[int] = Field(..., min_length=1, max_length=5000)


class SeedIn(BaseModel):
    random_size: int = Field(60, ge=0, le=1000)
    challenge: Optional[list[int]] = None


class BasisIn(BaseModel):
    basis: Literal["categories", "hierarchy"]


def _archive(conn, archive_id: Optional[int], basis: Optional[str] = None):
    if archive_id is None:
        return None if basis is None else {"organization": {"layout": "organized", "basis": basis}, "id": None,
                                           "scope_json": "{}"}
    row = conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "archive not found")
    data = dict(row)
    if basis is not None:
        organization = json.loads(data.get("organization_json") or "{}")
        organization["basis"] = basis
        data["organization_json"] = json.dumps(organization)
    return data


@router.get("/hierarchy/taxonomy")
def taxonomy(conn: sqlite3.Connection = Depends(get_conn)):
    ids = H.node_ids(conn)
    return {"nodes": [{"key": n.key, "name": n.name, "parent": n.parent, "folder": n.folder,
                       "category_id": ids.get(n.key)} for n in H.TAXONOMY],
            "labels": {a: [{"value": v, "label": H.VALUE_LABELS.get(a, {}).get(v, v)} for v in vals]
                       for a, vals in H.LABEL_VALUES.items()},
            "thresholds": {"sub_min": H.SUB_MIN, "root_min": H.ROOT_MIN, "root_margin": H.ROOT_MARGIN},
            "basis": org.library_basis(conn)}


@router.get("/hierarchy/state")
def hierarchy_state(conn: sqlite3.Connection = Depends(get_conn)):
    return {"state": H.state(conn), "basis": org.library_basis(conn), "coverage": H.metrics(conn)["coverage"]}


@router.post("/hierarchy/evaluate")
def evaluate(conn: sqlite3.Connection = Depends(get_conn)):
    """Job 'hierarchy_evaluate': re-evaluates every image from cached evidence (no rescan)."""
    from ...jobs.runner import get_runner
    runner = get_runner()
    return runner.get_job(runner.submit("hierarchy_evaluate", {}))


@router.put("/hierarchy/basis")
def put_basis(body: BasisIn, conn: sqlite3.Connection = Depends(get_conn)):
    """Library default organization basis (archives may override it with organization.basis)."""
    with transaction(conn):
        conn.execute("INSERT INTO settings(key,value_json) VALUES ('organization_basis',?) "
                     "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json", (json.dumps(body.basis),))
    return {"basis": body.basis}


@router.get("/hierarchy/preview")
def preview(archive_id: Optional[int] = None, limit: int = Query(200, ge=1, le=5000),
            conn: sqlite3.Connection = Depends(get_conn)):
    """Archive destination counts under both bases (nothing is planned or copied)."""
    return {"hierarchy": org.preview(conn, _archive(conn, archive_id, "hierarchy"), limit=limit),
            "categories": org.preview(conn, _archive(conn, archive_id, "categories"), limit=limit),
            "generated_at": utcnow()}


@router.get("/hierarchy/content/{content_id}")
def content(content_id: int, archive_id: Optional[int] = None, conn: sqlite3.Connection = Depends(get_conn)):
    row = conn.execute("SELECT result_json FROM hierarchy_results WHERE content_id=?", (content_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "not evaluated")
    result = json.loads(row[0])
    dest = {b: org.resolve(conn, [content_id], _archive(conn, archive_id, b)).get(content_id, {})
            for b in ("hierarchy", "categories")}
    return {"content_id": content_id, "prediction": result, "decided": H.decided_attributes(result["attributes"]),
            "destinations": {b: {"rel_dir": d.get("rel_dir"), "reason": d.get("reason")} for b, d in dest.items()}}


@router.get("/hierarchy/queue")
def queue(status: Literal["ambiguous", "broad", "specific"], node: Optional[str] = None,
          limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
          conn: sqlite3.Connection = Depends(get_conn)):
    return H.review_queue(conn, status, limit, offset, node)


# ----------------------------------------------------------------------------- calibration
@router.post("/calibration/seed")
def seed(body: SeedIn, conn: sqlite3.Connection = Depends(get_conn)):
    return H.seed_calibration(conn, body.challenge, body.random_size)


@router.get("/calibration/items")
def items(sample: Optional[str] = None, split: Optional[str] = None, status: Optional[str] = None,
          archive_id: Optional[int] = None, limit: int = Query(200, ge=1, le=1000), offset: int = Query(0, ge=0),
          conn: sqlite3.Connection = Depends(get_conn)):
    return H.calibration_items(conn, sample=sample, split=split, status=status,
                               archive=_archive(conn, archive_id, "hierarchy"), limit=limit, offset=offset)


@router.put("/calibration/items/{content_id}")
def label(content_id: int, body: LabelIn, conn: sqlite3.Connection = Depends(get_conn)):
    try:
        H.save_label(conn, [content_id], body.label, status=body.status, merge=body.merge)
    except KeyError:
        raise HTTPException(404, "content not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"content_id": content_id, "status": body.status}


@router.post("/calibration/bulk")
def bulk(body: BulkLabelIn, conn: sqlite3.Connection = Depends(get_conn)):
    try:
        n = H.save_label(conn, body.content_ids, body.label, status=body.status, merge=body.merge)
    except KeyError as exc:
        raise HTTPException(404, f"content {exc.args[0]} not found") from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    return {"updated": n}


@router.get("/calibration/metrics")
def calibration_metrics(conn: sqlite3.Connection = Depends(get_conn)):
    return H.metrics(conn)
