"""Category CRUD + bulk assignment (lead-owned). Assignments are virtual (R-G5)."""
from __future__ import annotations

import json
import sqlite3

from fastapi import APIRouter, Depends, HTTPException
from pydantic import Field

from ...ai.categories import seed_categories
from ...db.database import transaction, utcnow
from ..deps import get_conn
from ..schemas import BulkCategoryRequest, Category as BaseCategory, CategoryIn as BaseCategoryIn, CategoryPatch as BaseCategoryPatch

router = APIRouter()


class Category(BaseCategory):
    negative_prompts: list[str]


class CategoryIn(BaseCategoryIn):
    negative_prompts: list[str] = Field(default_factory=list)


class CategoryPatch(BaseCategoryPatch):
    negative_prompts: list[str] | None = None


def _row(r: sqlite3.Row) -> Category:
    return Category(id=r["id"], name=r["name"], kind=r["kind"], prompts=json.loads(r["prompts_json"] or "[]"),
                    threshold=r["threshold"], color=r["color"], enabled=bool(r["enabled"]),
                    image_count=r["image_count"] or 0, negative_prompts=json.loads(r["negative_prompts_json"] or "[]"))


_SELECT = """SELECT c.*, (SELECT COUNT(*) FROM content_categories cc
              WHERE cc.category_id=c.id AND cc.state!='rejected') AS image_count FROM categories c"""


@router.get("/categories", response_model=list[Category])
def list_categories(conn: sqlite3.Connection = Depends(get_conn)):
    seed_categories(conn)
    return [_row(r) for r in conn.execute(_SELECT + " ORDER BY c.kind='custom', c.id")]


@router.post("/categories", response_model=Category)
def create_category(body: CategoryIn, conn: sqlite3.Connection = Depends(get_conn)):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "name required")
    try:
        cur = conn.execute(
            """INSERT INTO categories(name,kind,prompts_json,negative_prompts_json,threshold,color,created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (name, "custom", json.dumps(body.prompts or [f"a photo of {name}"]), json.dumps(body.negative_prompts),
             body.threshold, body.color, utcnow()))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "category exists")
    return _row(conn.execute(_SELECT + " WHERE c.id=?", (cur.lastrowid,)).fetchone())


@router.patch("/categories/{cid}", response_model=Category)
def patch_category(cid: int, body: CategoryPatch, conn: sqlite3.Connection = Depends(get_conn)):
    r = conn.execute("SELECT * FROM categories WHERE id=?", (cid,)).fetchone()
    if not r:
        raise HTTPException(404, "not found")
    sets, args = [], []
    if body.name is not None and r["kind"] == "custom":
        sets.append("name=?"); args.append(body.name.strip())
    if body.prompts is not None:
        sets.append("prompts_json=?"); args.append(json.dumps(body.prompts))
    if body.negative_prompts is not None:
        sets.append("negative_prompts_json=?")
        args.append(json.dumps(body.negative_prompts))
    if body.threshold is not None:
        sets.append("threshold=?"); args.append(float(body.threshold))
    if body.color is not None:
        sets.append("color=?"); args.append(body.color)
    if body.enabled is not None:
        sets.append("enabled=?"); args.append(int(body.enabled))
    if sets:
        conn.execute(f"UPDATE categories SET {', '.join(sets)} WHERE id=?", (*args, cid))
        if body.threshold is not None:
            # Re-threshold existing automatic AI assignments without re-running the model.
            from ...ai.service import rethreshold_category  # lazy: torch-free helper
            rethreshold_category(conn, cid)
    return _row(conn.execute(_SELECT + " WHERE c.id=?", (cid,)).fetchone())


@router.delete("/categories/{cid}")
def delete_category(cid: int, conn: sqlite3.Connection = Depends(get_conn)):
    r = conn.execute("SELECT kind FROM categories WHERE id=?", (cid,)).fetchone()
    if not r:
        raise HTTPException(404, "not found")
    if r["kind"] != "custom":
        raise HTTPException(400, "built-in categories can be disabled, not deleted")
    conn.execute("DELETE FROM categories WHERE id=?", (cid,))  # only DB rows; no files touched
    return {"deleted": cid}


@router.post("/categories/bulk")
def bulk_assign(body: BulkCategoryRequest, conn: sqlite3.Connection = Depends(get_conn)):
    if not conn.execute("SELECT 1 FROM categories WHERE id=?", (body.category_id,)).fetchone():
        raise HTTPException(404, "category not found")
    now = utcnow()
    with transaction(conn):
        for content_id in body.content_ids:
            if body.action == "remove":
                conn.execute("DELETE FROM content_categories WHERE content_id=? AND category_id=? AND source='user'",
                             (content_id, body.category_id))
                conn.execute("UPDATE content_categories SET state='rejected', updated_at=? "
                             "WHERE content_id=? AND category_id=?", (now, content_id, body.category_id))
            else:
                state = {"add": "confirmed", "confirm": "confirmed", "reject": "rejected"}[body.action]
                conn.execute(
                    "INSERT INTO content_categories(content_id, category_id, score, source, state, updated_at) "
                    "VALUES (?,?,NULL,'user',?,?) ON CONFLICT(content_id, category_id) "
                    "DO UPDATE SET state=excluded.state, updated_at=excluded.updated_at",
                    (content_id, body.category_id, state, now))
    return {"updated": len(body.content_ids)}
