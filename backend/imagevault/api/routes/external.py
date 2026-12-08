"""v0.5.0 Phase 1: external AI organization preview (read-only views over imported hosted-agent intelligence).

The copy-only plan itself uses the existing exports API (POST /api/exports with layout 'ai_organized'); nothing
here writes outside the data dir or executes a copy."""
from __future__ import annotations

from collections import Counter
from typing import Literal, Optional

from fastapi import APIRouter, Depends, Query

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
                        "WHERE layout='ai_organized' ORDER BY id DESC LIMIT 1").fetchone()
    return {
        "analysis": X.status(lib)["by_status"],
        "usage": X.usage_summary(lib),
        "taxonomy": {"version": tax["version"], "folders": tax.get("folders", [])} if tax else None,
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
