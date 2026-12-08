"""v0.5.0 Phase 1: external AI organization preview (read-only views over imported hosted-agent intelligence).

The copy-only plan itself uses the existing exports API (POST /api/exports with layout 'ai_organized'); nothing
here writes outside the data dir or executes a copy."""
from __future__ import annotations

from collections import Counter
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ...ai import external as X
from ..deps import get_conn, settings_dep

router = APIRouter()


@router.get("/external/summary")
def summary(conn=Depends(get_conn), settings=Depends(settings_dep)):
    lib = settings.data_dir
    tax = X.taxonomy(lib)
    rows = X.review_rows(conn, lib)
    folders = Counter(r["folder"] for r in rows if r["status"] == "assigned")
    tree = Counter()
    for f, n in folders.items():
        parts = f.split("/")
        for i in range(1, len(parts) + 1):
            tree["/".join(parts[:i])] += n
    groups = Counter(r["group"] for r in rows if r["group"])
    plan = conn.execute("SELECT id, state, dest_root, files_planned, bytes_planned, conflicts, created_at FROM exports "
                        "WHERE layout='ai_organized' AND state<>'superseded' ORDER BY id DESC LIMIT 1").fetchone()
    edits = conn.execute("SELECT count(folder), count(file_stem) FROM external_edits").fetchone()
    renames = [dict(r) for r in conn.execute("SELECT from_path, to_path FROM external_folder_renames ORDER BY 1")]
    return {
        "analysis": X.status(lib)["by_status"],
        "usage": X.usage_summary(lib),
        "taxonomy": {"version": X.active_version(conn) or tax["version"], "folders": tax.get("folders", [])}
        if tax else None,
        "owner_edits": {"moved": edits[0], "renamed_files": edits[1], "folder_renames": renames},
        "statuses": dict(Counter(r["status"] for r in rows)),
        "tree": [{"path": p, "count": n, "depth": p.count("/")} for p, n in sorted(tree.items())],
        "exceptions": [{"group": g, "count": n} for g, n in groups.most_common()],
        "plan": dict(plan) if plan else None,
    }


@router.get("/external/items")
def items(folder: Optional[str] = None, group: Optional[str] = None,
          status: Optional[Literal["assigned", "unresolved", "not_analysed", "human"]] = None,
          q: Optional[str] = Query(None, max_length=200), offset: int = Query(0, ge=0),
          limit: int = Query(200, ge=1, le=1000), conn=Depends(get_conn), settings=Depends(settings_dep)):
    rows = X.review_rows(conn, settings.data_dir)
    if folder is not None:      # folder and its sub-folders
        rows = [r for r in rows if r["folder"] and (r["folder"] == folder or r["folder"].startswith(folder + "/"))]
    if group is not None:
        rows = [r for r in rows if r["group"] == group]
    if status is not None:
        rows = [r for r in rows if r["status"] == status]
    if q:
        terms = q.lower().split()

        def hay(r):
            return " ".join(str(r.get(k) or "") for k in ("description", "primary_subject", "category", "subcategory",
                                                          "context", "folder", "file_name")).lower() + " " + \
                " ".join(r.get("tags") or []) + " " + " ".join(r.get("objects") or []).lower()
        rows = [r for r in rows if all(t in hay(r) for t in terms)]
    rows.sort(key=lambda r: (r["folder"] or "~", r["file_name"] or "", r["content_id"]))
    return {"total": len(rows), "items": rows[offset:offset + limit]}


class DestinationEdit(BaseModel):
    content_ids: list[int] = Field(min_length=1, max_length=5000)
    folder: Optional[str] = Field(None, max_length=600)     # None = restore the AI proposal


class NameEdit(BaseModel):
    content_id: int
    file_stem: Optional[str] = Field(None, max_length=120)  # None = restore the AI proposal


class FolderRename(BaseModel):
    from_path: str = Field(min_length=1, max_length=600)
    to_path: str = Field(min_length=1, max_length=600)


class Regenerate(BaseModel):
    dest_root: Optional[str] = Field(None, max_length=1000)  # None = the last plan's destination


def _owner_edit(fn, conn, settings):
    try:
        out = fn()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    counts = X.assign(conn, settings.data_dir)               # preview reflects the edit immediately
    return {"result": out, "assignment": counts}


@router.post("/external/destination")
def edit_destination(body: DestinationEdit, conn=Depends(get_conn), settings=Depends(settings_dep)):
    """Owner: move one or many images to a folder (or restore the proposal). The copy plan is refreshed only by
    /external/regenerate."""
    return _owner_edit(lambda: X.set_destination(conn, body.content_ids, body.folder), conn, settings)


@router.post("/external/name")
def edit_name(body: NameEdit, conn=Depends(get_conn), settings=Depends(settings_dep)):
    return _owner_edit(lambda: X.set_name(conn, body.content_id, body.file_stem), conn, settings)


@router.post("/external/rename-folder")
def rename_folder(body: FolderRename, conn=Depends(get_conn), settings=Depends(settings_dep)):
    return _owner_edit(lambda: X.rename_folder(conn, body.from_path, body.to_path), conn, settings)


@router.post("/external/regenerate")
def regenerate(body: Regenerate, conn=Depends(get_conn), settings=Depends(settings_dep)):
    """Re-apply the hierarchy + owner edits and create a fresh dry-run copy-only plan (never executes it; never
    calls a vision provider)."""
    try:
        return X.regenerate(conn, settings.data_dir, settings, dest_root=body.dest_root)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
