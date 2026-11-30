"""AI status/run + semantic & reference-image search (lead-owned)."""
from __future__ import annotations

import io
import sqlite3
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from ...config import get_settings
from ..deps import get_conn
from ..schemas import AiStatus, ImageQuery, Job

router = APIRouter()


class AiRunIn(BaseModel):
    recompute: bool = False
    rescore: bool = False          # re-apply categories from stored embeddings only (no image inference)
    people: bool = True
    faces: Optional[bool] = None


class SemanticIn(BaseModel):
    query: str
    filter: Optional[ImageQuery] = None
    limit: int = 200


@router.get("/ai/status", response_model=AiStatus)
def ai_status(conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.models import manager
    from ...ai.service import SIGLIP_ID
    m = manager()
    emb = conn.execute("SELECT COUNT(*) FROM embeddings WHERE model=?", (SIGLIP_ID,)).fetchone()[0]
    pending = conn.execute("SELECT COUNT(*) FROM contents WHERE decode_status='ok' AND ai_status='pending'").fetchone()[0]
    faces = conn.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
    clusters = conn.execute("SELECT COUNT(*) FROM face_clusters").fetchone()[0]
    device = m.device
    if device == "cpu":
        try:
            import torch
            device = "cuda" if (torch.cuda.is_available() and get_settings().limits.allow_gpu) else "cpu"
        except Exception:
            pass
    return AiStatus(device=device, model=SIGLIP_ID, model_loaded="siglip2" in m.loaded(), embedded=emb,
                    pending=pending, faces_detected=faces, face_clusters=clusters,
                    fp16=get_settings().limits.use_fp16 and device == "cuda", batch_size=m.batch_size)


@router.post("/ai/run", response_model=Job)
def ai_run(body: AiRunIn = AiRunIn()):
    from ...jobs.runner import get_runner
    params = body.model_dump()
    if params["faces"] is None:
        params["faces"] = get_settings().prefs.face_grouping_enabled
    job_id = get_runner().submit("ai", params)
    return get_runner().get_job(job_id)


def _hits_to_page(conn, hits: list[tuple[int, float]], flt: Optional[ImageQuery], limit: int):
    from .images import items_for_content_ids  # WS-A helper (lead integration point)
    return items_for_content_ids(conn, hits, flt, limit)


@router.post("/search/semantic")
def search_semantic(body: SemanticIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai import service
    if not body.query.strip():
        raise HTTPException(400, "query required")
    hits = service.search_text(conn, body.query.strip(), limit=max(body.limit * 5, 500))
    return _hits_to_page(conn, hits, body.filter, body.limit)


@router.post("/search/image")
async def search_image(file: Optional[UploadFile] = File(None), content_id: Optional[int] = Form(None),
                       limit: int = Form(200), conn: sqlite3.Connection = Depends(get_conn)):
    """Reference image: uploaded bytes are processed in memory only and never stored or sent anywhere."""
    from PIL import Image

    from ...ai import service
    if content_id is not None:
        hits = service.search_similar_content(conn, content_id, limit=max(limit * 5, 500))
    elif file is not None:
        data = await file.read()
        if len(data) > 100 * 2**20:
            raise HTTPException(413, "reference image too large")
        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.thumbnail((512, 512))
        except Exception:
            raise HTTPException(400, "unreadable image")
        hits = service.search_image(conn, img, limit=max(limit * 5, 500))
    else:
        raise HTTPException(400, "file or content_id required")
    return _hits_to_page(conn, hits, None, limit)
