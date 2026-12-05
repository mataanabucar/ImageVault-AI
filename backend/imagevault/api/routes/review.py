"""Unified review center (v0.4.0 M4). Read-only listings + dismiss/snooze (loopback + Origin protected by the
app middleware). Actions on items use the existing endpoints (duplicates, categories, organization, exclusions,
archives)."""
from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from ... import review
from ..deps import get_conn

router = APIRouter()


class Dismiss(BaseModel):
    kind: str
    key: str
    state: Literal["dismissed", "snoozed"] = "dismissed"
    until: Optional[str] = None


def _source_ids(values: Optional[list[str]]) -> Optional[list[int]]:
    """Accepts ``source_ids=1&source_ids=2`` and ``source_ids=1,2``; omitted = whole library."""
    if values is None:
        return None
    try:
        return sorted({int(part) for value in values for part in value.split(",") if part.strip()})
    except ValueError:
        raise HTTPException(422, "source_ids must be integers") from None


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except review.ReviewError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/review/summary")
def summary(source_ids: Optional[list[str]] = Query(None), conn=Depends(get_conn)):
    return review.summary(conn, _source_ids(source_ids))


@router.get("/review/items")
def items(kind: str, sort: Optional[str] = None, order: Optional[Literal["asc", "desc"]] = None,
          source_ids: Optional[list[str]] = Query(None), limit: int = Query(50, ge=1, le=500),
          offset: int = Query(0, ge=0), category_id: Optional[int] = None, conn=Depends(get_conn)):
    return _call(review.items, conn, kind, sort=sort, order=order, source_ids=_source_ids(source_ids),
                 limit=limit, offset=offset, category_id=category_id)


@router.get("/review/queues")
def queues(kind: str, conn=Depends(get_conn)):
    """Category-specific review queues: per-category counts for a category kind."""
    return {"kind": kind, "queues": _call(review.category_queues, conn, kind)}


@router.get("/review/dismissals")
def dismissals(kind: Optional[str] = None, limit: int = Query(200, ge=1, le=1000), offset: int = Query(0, ge=0),
               conn=Depends(get_conn)):
    return _call(review.dismissals, conn, kind, limit=limit, offset=offset)


@router.post("/review/dismiss")
def dismiss(body: Dismiss, conn=Depends(get_conn)):
    return _call(review.dismiss, conn, body.kind, body.key, body.state, body.until)


@router.delete("/review/dismiss/{kind}/{key:path}")
def undismiss(kind: str, key: str, conn=Depends(get_conn)):
    if not _call(review.undismiss, conn, kind, key):
        raise HTTPException(404, "No dismissal for this item")
    return {"kind": kind, "key": key, "restored": True}
