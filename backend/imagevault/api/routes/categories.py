"""Category CRUD, bulk assignment, structured rules, preview/apply, conflicts and feedback (lead-owned;
docs/CONTRACT-v0.4.0.md C2). Assignments are virtual (R-G5): nothing here touches files."""
from __future__ import annotations

import json
import sqlite3
from typing import Any, Literal, Optional

from fastapi import APIRouter, Body, Depends, HTTPException
from pydantic import BaseModel, Field

from ...ai.categories import EMPTY_COUNTS, category_counts, conflicts as category_conflicts, ensure_digests, seed_categories
from ...db.database import transaction, utcnow
from ..deps import get_conn
from ..schemas import BulkCategoryRequest, Category as BaseCategory, CategoryIn as BaseCategoryIn, CategoryPatch as BaseCategoryPatch
from ..schemas import Job

router = APIRouter()


class CategoryCounts(BaseModel):
    assigned: int = 0
    strong: int = 0
    possible: int = 0
    review: int = 0
    conflicts: int = 0
    stale: int = 0


class Category(BaseCategory):
    negative_prompts: list[str]
    description: Optional[str] = None
    parent_id: Optional[int] = None
    priority: int = 0
    rules: Optional[dict[str, Any]] = None
    rules_digest: Optional[str] = None
    organizational: bool = True        # v0.4.0 M3: may be a primary (folder) category
    counts: CategoryCounts = Field(default_factory=CategoryCounts)


class CategoryIn(BaseCategoryIn):
    negative_prompts: list[str] = Field(default_factory=list)
    description: Optional[str] = None
    parent_id: Optional[int] = None
    priority: int = 0
    rules: Optional[dict[str, Any]] = None
    organizational: bool = True


class CategoryPatch(BaseCategoryPatch):
    negative_prompts: Optional[list[str]] = None
    description: Optional[str] = None
    parent_id: Optional[int] = None
    priority: Optional[int] = None
    rules: Optional[dict[str, Any]] = None
    clear_rules: bool = False          # back to prompt-only scoring (rules_json NULL)
    organizational: Optional[bool] = None
    # parent_id: an explicit null clears the parent (subcategory -> top level); omitted = unchanged.


class DraftIn(BaseModel):
    prompts: Optional[list[str]] = None
    negative_prompts: Optional[list[str]] = None
    rules: Optional[dict[str, Any]] = None
    threshold: Optional[float] = Field(None, ge=0.0, le=1.0)
    name: Optional[str] = None


class PreviewIn(BaseModel):
    category_id: Optional[int] = None
    draft: DraftIn = Field(default_factory=DraftIn)
    sample_per_tier: int = Field(24, ge=0, le=200)
    content_ids: Optional[list[int]] = Field(None, max_length=100_000)   # evaluate only these (M3)


class ReferenceIn(BaseModel):
    content_id: int
    polarity: Literal["positive", "negative"] = "positive"


class FeedbackIn(BaseModel):
    content_id: int
    verdict: Literal["confirm", "reject"]


def _model(conn) -> str:
    from ...ai.service import embedding_key
    return embedding_key(conn)


def _validated_rules(rules: dict | None) -> str | None:
    from ...ai.rules import normalize_rules
    if rules is None:
        return None
    try:
        return json.dumps(normalize_rules(rules))
    except (ValueError, TypeError) as exc:
        raise HTTPException(422, f"invalid rules: {exc}") from exc


def _row(r: sqlite3.Row, counts: dict | None = None) -> Category:
    return Category(id=r["id"], name=r["name"], kind=r["kind"], prompts=json.loads(r["prompts_json"] or "[]"),
                    threshold=r["threshold"], color=r["color"], enabled=bool(r["enabled"]),
                    image_count=r["image_count"] or 0, negative_prompts=json.loads(r["negative_prompts_json"] or "[]"),
                    description=r["description"], parent_id=r["parent_id"], priority=r["priority"] or 0,
                    rules=json.loads(r["rules_json"]) if r["rules_json"] else None, rules_digest=r["rules_digest"],
                    organizational=bool(r["organizational"]) if "organizational" in r.keys() else True,
                    counts=CategoryCounts(**(counts or {**EMPTY_COUNTS, "assigned": r["image_count"] or 0})))


_SELECT = """SELECT c.*, (SELECT COUNT(*) FROM content_categories cc
              WHERE cc.category_id=c.id AND cc.state!='rejected') AS image_count FROM categories c"""


def _one(conn, cid: int) -> Category:
    counts = category_counts(conn, _model(conn), cid).get(cid)     # also refreshes rules_digest
    return _row(conn.execute(_SELECT + " WHERE c.id=?", (cid,)).fetchone(), counts)


def _check_parent(conn, cid: int | None, parent_id: int | None) -> None:
    if parent_id is None:
        return
    if parent_id == cid or not conn.execute("SELECT 1 FROM categories WHERE id=?", (parent_id,)).fetchone():
        raise HTTPException(422, "invalid parent_id")
    if cid is not None:                # no cycles: walk up from the new parent (bounded by the category count)
        seen, node = set(), parent_id
        while node is not None and node not in seen:
            if node == cid:
                raise HTTPException(422, "invalid parent_id: this would create a cycle")
            seen.add(node)
            row = conn.execute("SELECT parent_id FROM categories WHERE id=?", (node,)).fetchone()
            node = row[0] if row else None


@router.get("/categories", response_model=list[Category])
def list_categories(conn: sqlite3.Connection = Depends(get_conn)):
    seed_categories(conn)
    counts = category_counts(conn, _model(conn))
    return [_row(r, counts.get(r["id"])) for r in conn.execute(_SELECT + " ORDER BY c.kind='custom', c.id")]


@router.post("/categories", response_model=Category)
def create_category(body: CategoryIn, conn: sqlite3.Connection = Depends(get_conn)):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "name required")
    rules = _validated_rules(body.rules)
    _check_parent(conn, None, body.parent_id)
    prompts = body.prompts or ([] if rules else [f"a photo of {name}"])
    try:
        cur = conn.execute(
            """INSERT INTO categories(name,kind,prompts_json,negative_prompts_json,threshold,color,created_at,
                                      rules_json,description,parent_id,priority,organizational)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (name, "custom", json.dumps(prompts), json.dumps(body.negative_prompts), body.threshold, body.color,
             utcnow(), rules, body.description, body.parent_id, body.priority, int(body.organizational)))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "category exists")
    return _one(conn, cur.lastrowid)


@router.post("/categories/preview")
def preview(body: PreviewIn, conn: sqlite3.Connection = Depends(get_conn)):
    """Counts/samples the draft would produce, from cached embeddings only. Nothing is assigned."""
    from ...ai.service import preview_category
    if body.category_id is not None and not conn.execute("SELECT 1 FROM categories WHERE id=? AND kind NOT IN ('system','taxonomy')",
                                                         (body.category_id,)).fetchone():
        raise HTTPException(404, "category not found")
    draft = body.draft.model_dump(exclude_unset=True)
    if draft.get("rules") is not None:
        draft["rules"] = json.loads(_validated_rules(draft["rules"]))
    if body.category_id is None and not draft.get("prompts") and not draft.get("rules"):
        raise HTTPException(422, "draft needs prompts or rules")
    try:
        return preview_category(conn, body.category_id, draft, body.sample_per_tier, content_ids=body.content_ids)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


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
    if body.description is not None:
        sets.append("description=?"); args.append(body.description)
    if body.parent_id is not None:
        _check_parent(conn, cid, body.parent_id)
        sets.append("parent_id=?"); args.append(body.parent_id)
    elif "parent_id" in body.model_fields_set:
        sets.append("parent_id=NULL")
    if body.priority is not None:
        sets.append("priority=?"); args.append(int(body.priority))
    if body.organizational is not None:
        if body.organizational and r["kind"] == "system":
            raise HTTPException(422, "system categories cannot be folders")
        sets.append("organizational=?"); args.append(int(body.organizational))
    if body.clear_rules:
        sets.append("rules_json=NULL")
    elif body.rules is not None:
        sets.append("rules_json=?"); args.append(_validated_rules(body.rules))
    if sets:
        try:
            conn.execute(f"UPDATE categories SET {', '.join(sets)} WHERE id=?", (*args, cid))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "category exists")
        ensure_digests(conn)      # recompute rules_digest: evidence written under the old one is now stale
        if body.threshold is not None:
            # Re-apply this category from cached embeddings (no model load). If changed prompts are not
            # cached yet, its evidence stays stale until POST /categories/{id}/apply.
            from ...ai.service import rethreshold_category  # lazy: torch-free helper
            rethreshold_category(conn, cid)
    return _one(conn, cid)


@router.delete("/categories/{cid}")
def delete_category(cid: int, conn: sqlite3.Connection = Depends(get_conn)):
    r = conn.execute("SELECT kind FROM categories WHERE id=?", (cid,)).fetchone()
    if not r:
        raise HTTPException(404, "not found")
    if r["kind"] != "custom":
        raise HTTPException(400, "built-in categories can be disabled, not deleted")
    conn.execute("UPDATE categories SET parent_id=NULL WHERE parent_id=?", (cid,))
    conn.execute("DELETE FROM categories WHERE id=?", (cid,))  # only DB rows; no files touched
    return {"deleted": cid}


@router.post("/categories/{cid}/apply", response_model=Job)
def apply_category(cid: int, conn: sqlite3.Connection = Depends(get_conn)):
    """Job 'category_apply': re-evaluates this category only, from cached embeddings/detections."""
    if not conn.execute("SELECT 1 FROM categories WHERE id=? AND kind NOT IN ('system','taxonomy')", (cid,)).fetchone():
        raise HTTPException(404, "category not found")
    from ...jobs.runner import get_runner
    runner = get_runner()
    return runner.get_job(runner.submit("category_apply", {"category_ids": [cid]}))


@router.get("/categories/{cid}/conflicts")
def get_conflicts(cid: int, conn: sqlite3.Connection = Depends(get_conn)):
    """Manual positive decisions whose current evidence has hard reasons: [{content_id, state, source, hard_reasons}]."""
    if not conn.execute("SELECT 1 FROM categories WHERE id=?", (cid,)).fetchone():
        raise HTTPException(404, "category not found")
    return category_conflicts(conn, _model(conn), cid)


def _set_reference(conn, cid: int, content_id: int, polarity: str | None) -> dict:
    """Add (polarity) or remove (None) a reference example in rules.references; the rules digest changes, so
    this category's evidence becomes stale until it is re-applied. A legacy custom category (rules NULL) gets
    its equivalent synthesized rules; built-in categories on measured legacy scoring need rules first."""
    from ...ai.rules import effective_rules
    r = conn.execute("SELECT * FROM categories WHERE id=? AND kind!='system'", (cid,)).fetchone()
    if r is None:
        raise HTTPException(404, "category not found")
    if not conn.execute("SELECT 1 FROM contents WHERE id=?", (content_id,)).fetchone():
        raise HTTPException(404, "content not found")
    rules = effective_rules(r["kind"], json.loads(r["prompts_json"] or "[]"),
                            json.loads(r["negative_prompts_json"] or "[]"), r["rules_json"])
    if rules is None:
        raise HTTPException(422, "this built-in category uses measured legacy scoring; give it rules first")
    refs = rules["references"]
    for key in ("positive", "negative"):
        refs[key] = [v for v in refs[key] if v != content_id]
    if polarity is not None:
        refs[polarity].append(content_id)
    with transaction(conn):
        conn.execute("UPDATE categories SET rules_json=? WHERE id=?", (_validated_rules(rules), cid))
        ensure_digests(conn)
    return {"category_id": cid, "references": refs}


@router.get("/categories/{cid}/references")
def get_references(cid: int, conn: sqlite3.Connection = Depends(get_conn)):
    r = conn.execute("SELECT rules_json FROM categories WHERE id=?", (cid,)).fetchone()
    if r is None:
        raise HTTPException(404, "category not found")
    refs = (json.loads(r[0]) if r[0] else {}).get("references") or {}
    return {"category_id": cid, "references": {k: list(refs.get(k) or []) for k in ("positive", "negative")}}


@router.post("/categories/{cid}/references")
def add_reference(cid: int, body: ReferenceIn, conn: sqlite3.Connection = Depends(get_conn)):
    """Use an image as a positive/negative reference example (stored in rules.references)."""
    return _set_reference(conn, cid, body.content_id, body.polarity)


@router.delete("/categories/{cid}/references")
def remove_reference(cid: int, content_id: Optional[int] = None, body: Optional[ReferenceIn] = Body(None),
                     conn: sqlite3.Connection = Depends(get_conn)):
    """``DELETE /categories/{id}/references?content_id=`` (or body ``{content_id}``) removes the example."""
    target = content_id if content_id is not None else (body.content_id if body else None)
    if target is None:
        raise HTTPException(422, "content_id required")
    return _set_reference(conn, cid, target, None)


@router.post("/categories/{cid}/feedback")
def feedback(cid: int, body: FeedbackIn, conn: sqlite3.Connection = Depends(get_conn)):
    """Records a manual decision (confirmed / rejected). It is never changed by re-analysis and teaches the
    category (reference example) once enough images are confirmed (D-21)."""
    if not conn.execute("SELECT 1 FROM categories WHERE id=? AND kind!='system'", (cid,)).fetchone():
        raise HTTPException(404, "category not found")
    if not conn.execute("SELECT 1 FROM contents WHERE id=?", (body.content_id,)).fetchone():
        raise HTTPException(404, "content not found")
    state = "confirmed" if body.verdict == "confirm" else "rejected"
    now = utcnow()
    with transaction(conn):
        conn.execute(
            "INSERT INTO content_categories(content_id, category_id, score, source, state, updated_at) "
            "VALUES (?,?,NULL,'user',?,?) ON CONFLICT(content_id, category_id) "
            "DO UPDATE SET source='user', state=excluded.state, updated_at=excluded.updated_at",
            (body.content_id, cid, state, now))
        if state == "confirmed":      # no longer Uncategorized / Needs review
            conn.execute("""DELETE FROM content_categories WHERE content_id=? AND state='auto'
                            AND category_id IN (SELECT id FROM categories WHERE kind='system')""", (body.content_id,))
    return {"content_id": body.content_id, "category_id": cid, "state": state, "source": "user"}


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
