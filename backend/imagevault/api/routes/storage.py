"""Library storage metrics and cache operations."""
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from ... import storage
from ...archive.csv_report import csv_report
from ...jobs.runner import InvalidJobState
from ..deps import get_conn, settings_dep

router = APIRouter(prefix="/storage")


class CacheTarget(BaseModel):
    target: Literal["thumbs", "auto_backups", "orphan_thumbs", "search_index", "captions"]


@router.get("/summary")
def summary(conn=Depends(get_conn), settings=Depends(settings_dep)):
    return storage.summary(conn, settings)


@router.get("/recommendations")
def recommendations(limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0), conn=Depends(get_conn)):
    return storage.recommendations(conn, offset, limit)


@router.get("/recommendations.csv")
def report(conn=Depends(get_conn)):
    columns = ("file_id", "path", "size", "reason", "keep_path", "protected")
    return csv_report("storage-recommendations.csv", columns, storage.recommendation_rows(conn))


@router.post("/clear")
def clear(body: CacheTarget, conn=Depends(get_conn), settings=Depends(settings_dep)):
    try:
        return {"freed_bytes": storage.clear(conn, settings, body.target)}
    except InvalidJobState as exc:
        raise HTTPException(409, str(exc)) from exc
