"""Rule configuration and exclusion review."""
from __future__ import annotations

import json
import os
import re
import stat
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from pydantic import BaseModel

from ... import safety
from ...db.database import transaction, utcnow
from ...scanner.discovery import canonical_path, checked_stat, forbidden, forbidden_roots
from ...scanner.rules import RuleEngine, normalize_path, validate_pattern
from ..deps import get_conn, settings_dep
from ..schemas import (
    ExcludedDir, FolderOverride, FolderOverrideIn, ImagePage, ImageQuery, Rule, RuleIn, RulePatch,
    RuleTestResult,
)
from .images import query_page

router = APIRouter()


class RuleTestIn(BaseModel):
    path: str


def _row(conn, rule_id):
    row = conn.execute("SELECT * FROM rules WHERE id=?", (rule_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Rule not found")
    return row


def _rule_pattern(kind, pattern):
    try:
        validate_pattern(kind, pattern)
    except (ValueError, re.error) as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/rules", response_model=list[Rule])
def rules(conn=Depends(get_conn)):
    return [dict(row) for row in conn.execute("SELECT * FROM rules ORDER BY builtin DESC,id")]


@router.post("/rules", response_model=Rule)
def add_rule(body: RuleIn, conn=Depends(get_conn)):
    _rule_pattern(body.kind, body.pattern)
    rule_id = f"user.{uuid4().hex}"
    conn.execute("INSERT INTO rules(id,kind,pattern,action,weight,description,created_at) VALUES (?,?,?,?,?,?,?)",
                 (rule_id, body.kind, body.pattern, body.action, body.weight, body.description, utcnow()))
    return dict(_row(conn, rule_id))


@router.patch("/rules/{rule_id}", response_model=Rule)
def patch_rule(rule_id: str, body: RulePatch, conn=Depends(get_conn)):
    changes = body.model_dump(exclude_none=True)
    with transaction(conn):
        row = _row(conn, rule_id)
        if row["builtin"] and changes.keys() - {"enabled"}:
            raise HTTPException(409, "Built-in rule settings are limited to enabled")
        if "pattern" in changes:
            _rule_pattern(row["kind"], changes["pattern"])
        if changes:
            columns = ",".join(f"{column}=?" for column in changes)
            conn.execute(f"UPDATE rules SET {columns} WHERE id=?", (*changes.values(), rule_id))
        return dict(_row(conn, rule_id))


@router.delete("/rules/{rule_id}", response_model=Rule)
def delete_rule(rule_id: str, conn=Depends(get_conn)):
    with transaction(conn):
        row = _row(conn, rule_id)
        if row["builtin"]:
            conn.execute("UPDATE rules SET enabled=0 WHERE id=?", (rule_id,))
            return dict(_row(conn, rule_id))
        conn.execute("DELETE FROM rules WHERE id=?", (rule_id,))
        return dict(row)


@router.get("/overrides", response_model=list[FolderOverride])
def overrides(conn=Depends(get_conn)):
    return [dict(row) for row in conn.execute("SELECT * FROM folder_overrides ORDER BY path")]


def _path(value):
    if not value.strip() or not os.path.isabs(value) or "\0" in value:
        raise HTTPException(422, "An absolute path is required")
    return canonical_path(normalize_path(value))


@router.post("/overrides", response_model=FolderOverride)
def add_override(body: FolderOverrideIn, conn=Depends(get_conn)):
    path = _path(body.path)
    with transaction(conn):
        prior = next((row for row in conn.execute("SELECT id,path FROM folder_overrides")
                      if safety.norm(row["path"]) == safety.norm(path)), None)
        if prior:
            override_id = prior["id"]
            conn.execute("UPDATE folder_overrides SET action=?,note=? WHERE id=?",
                         (body.action, body.note, override_id))
        else:
            override_id = conn.execute("INSERT INTO folder_overrides(path,action,note,created_at) VALUES (?,?,?,?)",
                                       (path, body.action, body.note, utcnow())).lastrowid
        row = conn.execute("SELECT * FROM folder_overrides WHERE id=?", (override_id,)).fetchone()
    return dict(row)


@router.delete("/overrides/{override_id}", status_code=204)
def delete_override(override_id: int, conn=Depends(get_conn)):
    if not conn.execute("DELETE FROM folder_overrides WHERE id=?", (override_id,)).rowcount:
        raise HTTPException(404, "Folder override not found")
    return Response(status_code=204)


@router.get("/exclusions/dirs")
def excluded_dirs(offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=1000), conn=Depends(get_conn)):
    rows = conn.execute("SELECT * FROM excluded_dirs ORDER BY path LIMIT ? OFFSET ?", (limit, offset))
    return {"items": [ExcludedDir(**dict(row)) for row in rows],
            "total": conn.execute("SELECT count(*) FROM excluded_dirs").fetchone()[0]}


@router.get("/exclusions/files", response_model=ImagePage)
def excluded_files(offset: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=1000), conn=Depends(get_conn)):
    return query_page(conn, ImageQuery(excluded_only=True, offset=offset, limit=limit))


@router.post("/rules/test", response_model=RuleTestResult)
def test_rule(body: RuleTestIn, conn=Depends(get_conn), settings=Depends(settings_dep)):
    path = _path(body.path)
    row = conn.execute(
        """SELECT f.override,c.width,c.height,c.exif_json FROM files f LEFT JOIN contents c ON c.id=f.content_id
           WHERE f.path_lc=?""", (os.path.normcase(path).lower(),)
    ).fetchone()
    engine = RuleEngine(conn, settings.prefs.min_image_dimension)
    try:
        directory = stat.S_ISDIR(checked_stat(path).st_mode)
    except OSError:
        directory = row is None and not os.path.splitext(path)[1]
    root = next((item[0] for item in conn.execute("SELECT path FROM sources ORDER BY length(path) DESC")
                 if safety.is_within(path, item[0])), None)
    result = engine.evaluate(path, directory=directory, root=root, override=row["override"] if row else None,
                             width=row["width"] if row else None, height=row["height"] if row else None,
                             exif=json.loads(row["exif_json"] or "{}") if row else None)
    if result.pruned and engine.has_include_below(path, conn):
        result.pruned = False
    if forbidden(path, forbidden_roots(conn, settings.data_dir)):
        result.excluded, result.pruned = True, directory
        result.reason("safety.forbidden", "prune" if directory else "exclude", "Application data or export destination")
    return RuleTestResult(path=path, pruned=result.pruned, excluded=result.excluded, origin=result.origin,
                          origin_score=result.score, reasons=result.reasons)
