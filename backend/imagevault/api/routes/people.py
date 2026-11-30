"""Face groups (lead-owned). Optional feature; all processing local."""
from __future__ import annotations

import io
import json
import sqlite3

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel

from ...config import get_settings
from ...db.database import transaction
from ..deps import get_conn
from ..schemas import Face, FaceCluster

router = APIRouter()


class RenameIn(BaseModel):
    name: str | None


class AssignIn(BaseModel):
    cluster_id: int | None = None   # None => create a new cluster for this face


class MergeIn(BaseModel):
    source_ids: list[int]
    target_id: int


def _face(r) -> Face:
    return Face(id=r["id"], content_id=r["content_id"], bbox=json.loads(r["bbox_json"]), score=r["score"],
                cluster_id=r["cluster_id"], crop_url=f"/api/faces/{r['id']}/crop")


@router.get("/people/clusters", response_model=list[FaceCluster])
def clusters(min_faces: int = 1, conn: sqlite3.Connection = Depends(get_conn)):
    rows = conn.execute(
        "SELECT fc.*, (SELECT COUNT(DISTINCT content_id) FROM faces f WHERE f.cluster_id=fc.id) AS images "
        "FROM face_clusters fc WHERE fc.face_count>=? ORDER BY fc.name IS NULL, fc.face_count DESC", (min_faces,))
    return [FaceCluster(id=r["id"], name=r["name"], face_count=r["face_count"], image_count=r["images"],
                        cover_face_id=r["cover_face_id"],
                        cover_url=f"/api/faces/{r['cover_face_id']}/crop" if r["cover_face_id"] else None) for r in rows]


@router.patch("/people/clusters/{cid}", response_model=FaceCluster)
def rename(cid: int, body: RenameIn, conn: sqlite3.Connection = Depends(get_conn)):
    if not conn.execute("SELECT 1 FROM face_clusters WHERE id=?", (cid,)).fetchone():
        raise HTTPException(404, "not found")
    conn.execute("UPDATE face_clusters SET name=? WHERE id=?", ((body.name or "").strip() or None, cid))
    return next(c for c in clusters(0, conn) if c.id == cid)


@router.get("/people/clusters/{cid}/faces", response_model=list[Face])
def cluster_faces(cid: int, limit: int = 500, conn: sqlite3.Connection = Depends(get_conn)):
    return [_face(r) for r in conn.execute("SELECT * FROM faces WHERE cluster_id=? ORDER BY score DESC LIMIT ?", (cid, limit))]


@router.post("/people/faces/{fid}/assign", response_model=Face)
def assign(fid: int, body: AssignIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.faces import refresh_cluster_counts
    from ...db.database import utcnow
    if not conn.execute("SELECT 1 FROM faces WHERE id=?", (fid,)).fetchone():
        raise HTTPException(404, "face not found")
    with transaction(conn):
        target = body.cluster_id
        if target is None:
            target = conn.execute("INSERT INTO face_clusters(name, face_count, created_at) VALUES (NULL,0,?)", (utcnow(),)).lastrowid
        elif not conn.execute("SELECT 1 FROM face_clusters WHERE id=?", (target,)).fetchone():
            raise HTTPException(404, "cluster not found")
        conn.execute("UPDATE faces SET cluster_id=?, user_assigned=1 WHERE id=?", (target, fid))
        refresh_cluster_counts(conn)
    return _face(conn.execute("SELECT * FROM faces WHERE id=?", (fid,)).fetchone())


@router.post("/people/clusters/merge")
def merge(body: MergeIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.faces import refresh_cluster_counts
    with transaction(conn):
        for s in body.source_ids:
            if s != body.target_id:
                conn.execute("UPDATE faces SET cluster_id=?, user_assigned=1 WHERE cluster_id=?", (body.target_id, s))
        refresh_cluster_counts(conn)
    return {"merged": body.source_ids, "into": body.target_id}


@router.get("/faces/{fid}/crop")
def crop(fid: int, conn: sqlite3.Connection = Depends(get_conn)):
    r = conn.execute("SELECT f.bbox_json, c.thumb_path FROM faces f JOIN contents c ON c.id=f.content_id WHERE f.id=?", (fid,)).fetchone()
    if not r or not r["thumb_path"]:
        raise HTTPException(404, "not found")
    x0, y0, x1, y1 = json.loads(r["bbox_json"])
    with Image.open(get_settings().data_dir / r["thumb_path"]) as im:
        W, H = im.size
        pad = 0.25 * max(x1 - x0, y1 - y0)
        box = (int(max(0, x0 - pad) * W), int(max(0, y0 - pad) * H), int(min(1, x1 + pad) * W), int(min(1, y1 + pad) * H))
        c = im.convert("RGB").crop(box)
        c.thumbnail((160, 160))
        buf = io.BytesIO()
        c.save(buf, "JPEG", quality=88)
    return Response(buf.getvalue(), media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})
