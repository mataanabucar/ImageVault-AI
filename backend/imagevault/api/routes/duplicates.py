"""Duplicate groups, review decisions and job submission."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from ...db.database import transaction, utcnow
from ...dedup.relations import LOCAL_VERIFICATION_VERSION
from ..deps import get_conn
from ..schemas import DupDecision, DupGroup, DupGroupPage, DupSummary, Job

router = APIRouter()

_STATUS = ("CASE WHEN kind='visual' AND status='confirmed' AND algo_version<>"
           f"'{LOCAL_VERIFICATION_VERSION}' THEN 'uncertain' ELSE status END")
_COUNTS = f"""
    SELECT g.*, ({_STATUS}) AS effective_status,
        (SELECT count(*) FROM dup_members WHERE group_id=g.id) AS member_count,
        (SELECT count(*) FROM dup_members m JOIN files f ON f.content_id=m.content_id
            WHERE m.group_id=g.id AND f.excluded=0 AND f.status NOT IN ('missing','error')) AS file_count,
        (SELECT coalesce(sum(c.size),0) FROM dup_members m JOIN contents c ON c.id=m.content_id
            WHERE m.group_id=g.id
            AND EXISTS(SELECT 1 FROM files f WHERE f.content_id=m.content_id AND f.excluded=0
                AND f.status NOT IN ('missing','error'))
            AND ((g.user_keep_json IS NULL AND m.role='duplicate')
                OR (g.user_keep_json IS NOT NULL AND m.content_id NOT IN
                    (SELECT value FROM json_each(g.user_keep_json))))) AS candidate_bytes
    FROM dup_groups g
"""
_SIZES = f"""
    SELECT d.*, CASE WHEN status='dismissed' THEN 0
        WHEN kind='exact' THEN max(0,file_count-1) *
            coalesce((SELECT size FROM contents WHERE id=d.anchor_content_id),0)
        WHEN effective_status IN ('confirmed','reviewed') AND EXISTS(
             SELECT 1 FROM dup_members m JOIN files f ON m.content_id=f.content_id
             WHERE m.group_id=d.id AND f.excluded=0 AND f.status NOT IN ('missing','error')
             AND (CASE WHEN d.user_keep_json IS NULL THEN m.role='keep'
                       ELSE m.content_id IN (SELECT value FROM json_each(d.user_keep_json)) END))
             THEN candidate_bytes ELSE 0 END AS recoverable_bytes
    FROM ({_COUNTS}) d
"""


def _file(row):
    values = dict(row)
    values["mtime"] = datetime.fromtimestamp(row["mtime_ns"] / 1e9, timezone.utc).isoformat()
    values["origin_reasons"] = json.loads(row["origin_reasons"] or "[]")
    return values


def _group(conn, row, expand=False):
    data = dict(row)
    data["status"] = row["effective_status"]
    data["recommendation"] = json.loads(row["recommendation_json"] or "{}")
    if expand:
        explicit = set(json.loads(row["user_keep_json"])) if row["user_keep_json"] else None
        data["members"] = []
        for member in conn.execute("""
            SELECT c.*,m.role,m.relation,m.similarity FROM dup_members m
            JOIN contents c ON c.id=m.content_id WHERE m.group_id=?
            ORDER BY (m.content_id=?) DESC, (m.role='keep') DESC,c.id
        """, (row["id"], row["recommended_content_id"])):
            key = member["id"]
            files = conn.execute("""
                SELECT * FROM files WHERE content_id=? AND excluded=0 AND status NOT IN ('missing','error')
                ORDER BY (id=?) DESC,mtime_ns,id
            """, (key, row["recommended_file_id"]))
            data["members"].append(dict(member) | {
                "content_id": key, "has_exif": bool(json.loads(member["exif_json"] or "{}")),
                "recommended": member["role"] == "keep",
                "user_keep": key in explicit if explicit is not None else None,
                "files": [_file(f) for f in files],
                "thumb_url": f"/api/thumbs/{key}", "preview_url": f"/api/contents/{key}/preview",
            })
    return data


def _get_group(conn, group_id):
    row = conn.execute(f"{_SIZES} WHERE d.id=?", (group_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Duplicate group not found")
    return _group(conn, row, expand=True)


@router.get("/duplicates/summary", response_model=DupSummary)
def summary(conn=Depends(get_conn)):
    row = conn.execute(f"""
        SELECT
            sum(kind='exact') AS exact_groups,
            sum(CASE WHEN kind='exact' AND status<>'dismissed' THEN max(file_count-1,0) ELSE 0 END)
                AS exact_redundant_files,
            sum(kind='visual' AND effective_status='confirmed') AS visual_confirmed,
            sum(kind='visual' AND effective_status='uncertain') AS visual_uncertain,
            sum(status='reviewed') AS reviewed, sum(status='dismissed') AS dismissed,
            sum(CASE WHEN kind='exact' THEN recoverable_bytes ELSE 0 END) AS recoverable_bytes_exact,
            sum(CASE WHEN kind='visual' THEN recoverable_bytes ELSE 0 END) AS recoverable_bytes_visual
        FROM ({_SIZES})
    """).fetchone()
    return {key: row[key] or 0 for key in row.keys()}


@router.get("/duplicates/groups", response_model=DupGroupPage)
def list_groups(kind: Literal["exact", "visual"] | None = None,
                status: Literal["confirmed", "uncertain", "reviewed", "dismissed"] | None = None,
                offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000),
                expand: bool = False, conn=Depends(get_conn)):
    terms, args = [], []
    for column, value in (("kind", kind), ("effective_status", status)):
        if value is not None:
            terms.append(f"{column}=?")
            args.append(value)
    where = " WHERE " + " AND ".join(terms) if terms else ""
    total = conn.execute(f"""
        SELECT count(*) FROM (SELECT kind,({_STATUS}) AS effective_status FROM dup_groups){where}
    """, args).fetchone()[0]
    rows = conn.execute(f"""
        SELECT * FROM ({_SIZES}){where} ORDER BY confidence DESC,id LIMIT ? OFFSET ?
    """, (*args, limit, offset))
    return {"items": [_group(conn, row, expand) for row in rows], "total": total,
            "offset": offset, "limit": limit}


@router.get("/duplicates/groups/{group_id}", response_model=DupGroup)
def get_group(group_id: int, conn=Depends(get_conn)):
    return _get_group(conn, group_id)


@router.post("/duplicates/groups/{group_id}/decision", response_model=DupGroup)
def decide(group_id: int, decision: DupDecision, conn=Depends(get_conn)):
    with transaction(conn):
        group = conn.execute("SELECT * FROM dup_groups WHERE id=?", (group_id,)).fetchone()
        if group is None:
            raise HTTPException(404, "Duplicate group not found")
        explicit = None
        reviewed = utcnow()
        if decision.action == "override":
            members = {r[0] for r in conn.execute("SELECT content_id FROM dup_members WHERE group_id=?", (group_id,))}
            keeps = set(decision.keep_content_ids or [])
            if not keeps or not keeps <= members:
                raise HTTPException(422, "Choose at least one content ID from the group")
            explicit = json.dumps(sorted(keeps))
            status = "reviewed"
        elif decision.action == "accept":
            # Accept the suggested set, including variants and close contenders.
            keeps = [r[0] for r in conn.execute("""
                SELECT content_id FROM dup_members WHERE group_id=? AND role IN ('keep','variant','candidate')
                ORDER BY content_id
            """, (group_id,))]
            explicit = json.dumps(keeps) if keeps else None
            status = "reviewed"
        elif decision.action == "dismiss":
            status = "dismissed"
        else:
            recommendation = json.loads(group["recommendation_json"] or "{}")
            verified = group["kind"] == "exact" or group["algo_version"] == LOCAL_VERIFICATION_VERSION
            status = "confirmed" if verified and recommendation.get("confident") else "uncertain"
            reviewed = None
        conn.execute("UPDATE dup_groups SET status=?,user_keep_json=?,reviewed_at=? WHERE id=?",
                     (status, explicit, reviewed, group_id))
    return _get_group(conn, group_id)


@router.post("/dedup/run", response_model=Job)
def submit_dedup(conn=Depends(get_conn)):
    from ...jobs.runner import InvalidJobState, get_runner
    from .jobs import job_from_row

    try:
        job_id = get_runner().submit("dedup", {})
    except InvalidJobState as exc:
        raise HTTPException(409, str(exc)) from exc
    return job_from_row(conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
