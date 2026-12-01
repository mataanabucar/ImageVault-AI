"""Face groups (lead-owned). Optional feature; all processing local."""
from __future__ import annotations

import io
import json
import sqlite3

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ...config import get_settings
from ...db.database import transaction
from ..deps import get_conn
from ..schemas import Face as BaseFace, FaceCluster, Job

router = APIRouter()


class RenameIn(BaseModel):
    name: str | None


class AssignIn(BaseModel):
    cluster_id: int | None = None   # None => create a new cluster for this face


class MergeIn(BaseModel):
    source_ids: list[int]
    target_id: int


class Face(BaseFace):
    ignored: bool
    det_scale: float


class SplitIn(BaseModel):
    face_ids: list[int] = Field(min_length=1)


class IgnoreIn(BaseModel):
    ignored: bool


class Suggestion(Face):
    similarity: float


def _face(r) -> Face:
    return Face(id=r["id"], content_id=r["content_id"], bbox=json.loads(r["bbox_json"]), score=r["score"],
                cluster_id=r["cluster_id"], crop_url=f"/api/faces/{r['id']}/crop",
                ignored=bool(r["ignored"]), det_scale=r["det_scale"] or 1.0)


_CLUSTERS = """SELECT fc.*, (SELECT COUNT(DISTINCT content_id) FROM faces f
               WHERE f.cluster_id=fc.id AND f.ignored=0) AS images FROM face_clusters fc"""


def _cluster(r):
    return FaceCluster(id=r["id"], name=r["name"], face_count=r["face_count"], image_count=r["images"],
                       cover_face_id=r["cover_face_id"],
                       cover_url=f"/api/faces/{r['cover_face_id']}/crop" if r["cover_face_id"] else None)


def _cluster_by_id(conn, cid):
    r = conn.execute(_CLUSTERS + " WHERE fc.id=?", (cid,)).fetchone()
    if r is None:
        raise HTTPException(404, "Cluster not found")
    return _cluster(r)


@router.get("/people/clusters", response_model=list[FaceCluster])
def clusters(min_faces: int = 1, conn: sqlite3.Connection = Depends(get_conn)):
    rows = conn.execute(_CLUSTERS + """ WHERE fc.face_count>=? OR (?=1 AND EXISTS (
        SELECT 1 FROM faces f WHERE f.cluster_id=fc.id AND f.ignored=1))
        ORDER BY fc.name IS NULL, fc.face_count DESC""", (min_faces, min_faces))
    return [_cluster(r) for r in rows]


@router.patch("/people/clusters/{cid}", response_model=FaceCluster)
def rename(cid: int, body: RenameIn, conn: sqlite3.Connection = Depends(get_conn)):
    if not conn.execute("SELECT 1 FROM face_clusters WHERE id=?", (cid,)).fetchone():
        raise HTTPException(404, "not found")
    conn.execute("UPDATE face_clusters SET name=? WHERE id=?", ((body.name or "").strip() or None, cid))
    return _cluster_by_id(conn, cid)


@router.get("/people/clusters/{cid}/faces", response_model=list[Face])
def cluster_faces(cid: int, limit: int = 500, conn: sqlite3.Connection = Depends(get_conn)):
    return [_face(r) for r in conn.execute(
        "SELECT * FROM faces WHERE cluster_id=? ORDER BY ignored,score DESC LIMIT ?", (cid, limit))]


@router.post("/people/faces/{fid}/assign", response_model=Face)
def assign(fid: int, body: AssignIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.faces import refresh_cluster_counts, refresh_face_count
    from ...db.database import utcnow
    if not conn.execute("SELECT 1 FROM faces WHERE id=?", (fid,)).fetchone():
        raise HTTPException(404, "face not found")
    with transaction(conn):
        target = body.cluster_id
        if target is None:
            target = conn.execute("INSERT INTO face_clusters(name, face_count, created_at) VALUES (NULL,0,?)", (utcnow(),)).lastrowid
        elif not conn.execute("SELECT 1 FROM face_clusters WHERE id=?", (target,)).fetchone():
            raise HTTPException(404, "cluster not found")
        conn.execute("UPDATE faces SET cluster_id=?,user_assigned=1,ignored=0 WHERE id=?", (target, fid))
        refresh_face_count(conn, conn.execute("SELECT content_id FROM faces WHERE id=?", (fid,)).fetchone()[0])
        refresh_cluster_counts(conn)
    return _face(conn.execute("SELECT * FROM faces WHERE id=?", (fid,)).fetchone())


@router.post("/people/clusters/merge")
def merge(body: MergeIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.faces import refresh_cluster_counts
    with transaction(conn):
        _cluster_by_id(conn, body.target_id)
        for s in body.source_ids:
            if s != body.target_id:
                conn.execute("UPDATE faces SET cluster_id=?, user_assigned=1 WHERE cluster_id=?", (body.target_id, s))
        refresh_cluster_counts(conn)
    return {"merged": body.source_ids, "into": body.target_id}


@router.post("/people/clusters/{cid}/split", response_model=FaceCluster)
def split(cid: int, body: SplitIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.faces import _create_cluster, refresh_cluster_counts

    ids = sorted(set(body.face_ids))
    with transaction(conn):
        _cluster_by_id(conn, cid)
        selection = json.dumps(ids)
        matched = conn.execute("""SELECT count(*) FROM faces WHERE cluster_id=?
                                  AND id IN (SELECT value FROM json_each(?))""", (cid, selection)).fetchone()[0]
        if matched != len(ids):
            raise HTTPException(422, "All selected faces must belong to this cluster")
        new_cluster = _create_cluster(conn)
        conn.execute("""UPDATE faces SET cluster_id=?,user_assigned=1
                        WHERE id IN (SELECT value FROM json_each(?))""", (new_cluster, selection))
        refresh_cluster_counts(conn)
        return _cluster_by_id(conn, new_cluster)


def _face_by_id(conn, fid):
    row = conn.execute("SELECT * FROM faces WHERE id=?", (fid,)).fetchone()
    if row is None:
        raise HTTPException(404, "Face not found")
    return row


@router.post("/people/faces/{fid}/unassign", response_model=Face)
def unassign(fid: int, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.faces import refresh_cluster_counts

    with transaction(conn):
        _face_by_id(conn, fid)
        conn.execute("UPDATE faces SET cluster_id=NULL,user_assigned=1 WHERE id=?", (fid,))
        refresh_cluster_counts(conn)
        return _face(_face_by_id(conn, fid))


@router.post("/people/faces/{fid}/ignore", response_model=Face)
def ignore(fid: int, body: IgnoreIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.faces import refresh_cluster_counts, refresh_face_count

    with transaction(conn):
        row = _face_by_id(conn, fid)
        conn.execute("UPDATE faces SET ignored=? WHERE id=?", (int(body.ignored), fid))
        refresh_face_count(conn, row["content_id"])
        refresh_cluster_counts(conn)
        return _face(_face_by_id(conn, fid))


@router.post("/people/recluster", response_model=Job)
def recluster():
    from .ai import submit_job
    return submit_job("faces_recluster", {})


@router.get("/people/clusters/{cid}/suggestions", response_model=list[Suggestion])
def suggestions(cid: int, limit: int = Query(50, ge=1, le=500), conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.faces import suggestions as suggested_faces
    _cluster_by_id(conn, cid)
    return [Suggestion(**_face(row).model_dump(), similarity=score) for row, score in suggested_faces(conn, cid, limit)]


@router.get("/faces/{fid}/crop")
def crop(fid: int, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.service import _thumb

    r = conn.execute("SELECT f.bbox_json, c.thumb_path FROM faces f JOIN contents c ON c.id=f.content_id WHERE f.id=?", (fid,)).fetchone()
    if not r or not r["thumb_path"]:
        raise HTTPException(404, "not found")
    x0, y0, x1, y1 = json.loads(r["bbox_json"])
    im = _thumb(get_settings().data_dir, r["thumb_path"])
    if im is None:
        raise HTTPException(404, "Thumbnail not found")
    W, H = im.size
    pad = 0.25 * max(x1 - x0, y1 - y0)
    box = (int(max(0, x0 - pad) * W), int(max(0, y0 - pad) * H), int(min(1, x1 + pad) * W), int(min(1, y1 + pad) * H))
    c = im.crop(box)
    c.thumbnail((160, 160))
    buf = io.BytesIO()
    c.save(buf, "JPEG", quality=88)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})
