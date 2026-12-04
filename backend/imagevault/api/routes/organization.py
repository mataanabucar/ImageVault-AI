"""Organization model API (v0.4.0 M3, docs/CONTRACT-v0.4.0.md "M3 contract"): primary category / subcategory
overrides, tags, destination mappings and destination preview. Database only: nothing here touches files;
managed archives become dirty through their lazy library digest (archive.managed.library_digest)."""
from __future__ import annotations

import sqlite3
from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ... import organization as org
from ..deps import get_conn

router = APIRouter()


class OverrideIn(BaseModel):
    primary_category_id: Optional[int] = None      # null = clear the override (automatic resolution)
    subcategory_id: Optional[int] = None
    note: Optional[str] = Field(None, max_length=500)


class BulkOverrideIn(OverrideIn):
    content_ids: list[int] = Field(min_length=1, max_length=100_000)


class TagsIn(BaseModel):
    tags: list[str] = Field(min_length=1, max_length=200)


class BulkTagsIn(BaseModel):
    content_ids: list[int] = Field(min_length=1, max_length=100_000)
    add: list[str] = Field(default_factory=list, max_length=200)
    remove: list[str] = Field(default_factory=list, max_length=200)


class MappingIn(BaseModel):
    category_id: int
    template: Optional[str] = None                 # null/empty = remove the mapping


def _archive(conn, archive_id: Optional[int]):
    if archive_id is None:
        return None
    row = conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "archive not found")
    return row


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except KeyError as exc:
        raise HTTPException(404, f"content {exc.args[0]} not found") from None
    except org.OrganizationError as exc:
        raise HTTPException(422, str(exc)) from None


def _details(conn, content_id: int) -> dict:
    _guard(org._require_contents, conn, [content_id])
    info = dict(org.resolve(conn, [content_id])[content_id])
    from ...archive.managed import filename_overrides

    archives = []
    for archive in conn.execute("SELECT * FROM managed_archives ORDER BY id").fetchall():
        try:
            layout = org.options(archive)["layout"]
            dest = org.resolve_destinations(conn, archive, [content_id]).get(content_id)
        except ValueError:
            layout, dest = None, None
        entry = conn.execute("""SELECT rel_path FROM archive_entries WHERE archive_id=? AND content_id=?
                                AND state='active' ORDER BY id LIMIT 1""", (archive["id"], content_id)).fetchone()
        archives.append({"archive_id": archive["id"], "name": archive["name"], "layout": layout,
                         "planned_dir": dest.dir if dest else None, "current_rel_path": entry[0] if entry else None,
                         "filename_override": filename_overrides(conn, archive["id"], [content_id]).get(content_id)})
    info["archives"] = archives
    return info


# Static paths first: "/organization/mappings" must not be parsed as a content id.
@router.get("/organization/mappings")
def get_mappings(archive_id: Optional[int] = None, conn: sqlite3.Connection = Depends(get_conn)):
    _archive(conn, archive_id)
    return org.get_mappings(conn, archive_id)


@router.put("/organization/mappings")
def put_mappings(body: list[MappingIn] = Body(...), archive_id: Optional[int] = None,
                 conn: sqlite3.Connection = Depends(get_conn)):
    _archive(conn, archive_id)
    return _guard(org.put_mappings, conn, archive_id, [m.model_dump() for m in body])


@router.get("/organization/preview")
def preview(archive_id: Optional[int] = None, limit: int = Query(100, ge=1, le=5000),
            conn: sqlite3.Connection = Depends(get_conn)):
    """``{destinations: [{rel_dir, count}], unsorted, conflicts, total, destination_count}``."""
    return org.preview(conn, _archive(conn, archive_id), limit=limit)


@router.post("/organization/bulk")
def bulk_override(body: BulkOverrideIn, conn: sqlite3.Connection = Depends(get_conn)):
    updated = _guard(org.set_override, conn, body.content_ids, body.primary_category_id, body.subcategory_id,
                     note=body.note)
    return {"updated": updated}


@router.get("/organization/{content_id}")
def get_organization(content_id: int, conn: sqlite3.Connection = Depends(get_conn)):
    return _details(conn, content_id)


@router.put("/organization/{content_id}")
def put_organization(content_id: int, body: OverrideIn, conn: sqlite3.Connection = Depends(get_conn)):
    _guard(org.set_override, conn, [content_id], body.primary_category_id, body.subcategory_id, note=body.note)
    return _details(conn, content_id)


@router.post("/tags/bulk")
def bulk_tags(body: BulkTagsIn, conn: sqlite3.Connection = Depends(get_conn)):
    if not body.add and not body.remove:
        raise HTTPException(422, "nothing to add or remove")
    added = _guard(org.add_tags, conn, body.content_ids, body.add) if body.add else 0
    removed = _guard(org.remove_tags, conn, body.content_ids, body.remove) if body.remove else 0
    return {"content_ids": len(set(body.content_ids)), "added": added, "removed": removed}


@router.get("/tags/{content_id}")
def get_tags(content_id: int, conn: sqlite3.Connection = Depends(get_conn)):
    return _guard(org.get_tags, conn, content_id)


@router.post("/tags/{content_id}")
def add_tags(content_id: int, body: TagsIn, conn: sqlite3.Connection = Depends(get_conn)):
    _guard(org.add_tags, conn, [content_id], body.tags)
    return org.get_tags(conn, content_id)


@router.delete("/tags/{content_id}")
def delete_tags(content_id: int, tag: list[str] = Query(default=[]), body: Optional[TagsIn] = Body(None),
                conn: sqlite3.Connection = Depends(get_conn)):
    """Remove user/auto tags: ``?tag=a&tag=b`` or body ``{tags: [...]}``. Category-derived tags are removed by
    removing the category assignment."""
    tags = [*tag, *(body.tags if body else [])]
    if not tags:
        raise HTTPException(422, "no tags given")
    _guard(org.remove_tags, conn, [content_id], tags)
    return org.get_tags(conn, content_id)
