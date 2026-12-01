"""Per-library saved gallery filters and searches."""
import json
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from ...db.database import transaction, utcnow
from ..deps import get_conn

router = APIRouter(prefix="/saved-searches")


class SavedSearch(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    kind: Literal["gallery", "search"] = "gallery"
    query: dict
    pinned: bool = False


class SavedSearchPatch(BaseModel):
    name: str = Field(default="", min_length=1, max_length=120)
    kind: Literal["gallery", "search"] = "gallery"
    query: dict = Field(default_factory=dict)
    pinned: bool = False


def _item(row):
    return dict(id=row["id"], name=row["name"], kind=row["kind"],
                query=json.loads(row["query_json"]), pinned=bool(row["pinned"]))


def _get(conn, item_id):
    row = conn.execute("SELECT * FROM saved_searches WHERE id=?", (item_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Saved search not found")
    return _item(row)


@router.get("")
def listing(conn=Depends(get_conn)):
    return [_item(row) for row in conn.execute("SELECT * FROM saved_searches ORDER BY pinned DESC,name COLLATE NOCASE,id")]


@router.post("")
def create(body: SavedSearch, conn=Depends(get_conn)):
    stamp = utcnow()
    item_id = conn.execute("""
        INSERT INTO saved_searches(name,kind,query_json,pinned,created_at,updated_at) VALUES (?,?,?,?,?,?)
    """, (body.name, body.kind, json.dumps(body.query), body.pinned, stamp, stamp)).lastrowid
    return _get(conn, item_id)


@router.patch("/{item_id}")
def update(item_id: int, body: SavedSearchPatch, conn=Depends(get_conn)):
    with transaction(conn):
        item = _get(conn, item_id) | body.model_dump(exclude_unset=True)
        conn.execute("UPDATE saved_searches SET name=?,kind=?,query_json=?,pinned=?,updated_at=? WHERE id=?",
                     (item["name"], item["kind"], json.dumps(item["query"]), item["pinned"], utcnow(), item_id))
    return item


@router.delete("/{item_id}")
def delete(item_id: int, conn=Depends(get_conn)):
    if not conn.execute("DELETE FROM saved_searches WHERE id=?", (item_id,)).rowcount:
        raise HTTPException(404, "Saved search not found")
    return {"removed": item_id}
