"""AI status/run + semantic & reference-image search (lead-owned)."""
from __future__ import annotations

import io
import json
import sqlite3
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from ...config import get_settings
from ...db.database import transaction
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


class AnalyzeIn(BaseModel):
    content_ids: list[int] = Field(min_length=1)
    detailed: bool = True


class ModelSelection(BaseModel):
    role: Literal["classifier", "captions"]
    id: str


class SearchIn(BaseModel):
    q: str = ""
    modes: list[Literal["visual", "text", "metadata", "people"]] = Field(
        default_factory=lambda: ["visual", "text", "metadata", "people"])
    filters: ImageQuery = Field(default_factory=ImageQuery)
    limit: int = Field(200, ge=1, le=1000)
    offset: int = Field(0, ge=0)


@router.get("/ai/status", response_model=AiStatus)
def ai_status(conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.models import manager
    from ...ai.model_store import selected
    from ...ai.service import embedding_key
    m = manager()
    model = selected("classifier", conn)
    emb = conn.execute("SELECT COUNT(*) FROM embeddings WHERE model=?", (embedding_key(conn),)).fetchone()[0]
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
    return AiStatus(device=device, model=model, model_loaded=model in m.loaded(), embedded=emb,
                    pending=pending, faces_detected=faces, face_clusters=clusters,
                    fp16=get_settings().limits.use_fp16 and device == "cuda", batch_size=m.batch_size)


@router.post("/ai/run", response_model=Job)
def ai_run(body: AiRunIn = AiRunIn()):
    params = body.model_dump()
    if params["faces"] is None:
        params["faces"] = get_settings().prefs.face_grouping_enabled
    return submit_job("ai", params)


def submit_job(kind, params):
    from ...jobs.runner import get_runner
    runner = get_runner()
    return runner.get_job(runner.submit(kind, params))


@router.get("/ai/models")
def list_models(conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.model_store import overview
    return overview(conn)


@router.post("/ai/models/unload")
def unload_models():
    from ...ai.models import manager
    return {"unloaded": manager().unload_all()}


@router.post("/ai/models/select")
def select_model(body: ModelSelection, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai import model_store, registry
    from ...ai.models import manager, model_lock

    entry = registry.get(body.id)
    if entry is None or entry["role"] != body.role or body.id not in model_store.REVISIONS:
        raise HTTPException(422, "Model is not supported for this role")
    if not model_lock.acquire(blocking=False):
        raise HTTPException(409, "AI is using the models")
    try:
        if not model_store.installed(body.id):
            raise HTTPException(409, "Install this model before selecting it")
        previous = model_store.selected(body.role, conn)
        if previous != body.id:
            with transaction(conn):
                if conn.execute("SELECT 1 FROM jobs WHERE state IN ('running','paused','cancelling') LIMIT 1").fetchone():
                    raise HTTPException(409, "Finish the active job before changing models")
                conn.execute(
                    """INSERT INTO settings(key,value_json) VALUES (?,?)
                       ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json""",
                    (f"ai_model:{body.role}", json.dumps(body.id)),
                )
                if body.role == "classifier":
                    conn.execute("UPDATE contents SET ai_status='pending' WHERE decode_status='ok' AND ai_model IS NOT NULL")
            manager().unload(previous)
        return {**get_settings().to_public_dict(), "models": {role: model_store.selected(role, conn)
                                                             for role in model_store.DEFAULTS}}
    finally:
        model_lock.release()


@router.post("/ai/models/{model_id:path}/install", response_model=Job)
def install_model(model_id: str):
    from ...ai import model_store, registry
    if registry.get(model_id) is None:
        raise HTTPException(404, "Unknown model")
    if not model_store.installable(model_id):
        raise HTTPException(422, "Model is not supported for installation")
    return submit_job("model_install", {"id": model_id})


@router.delete("/ai/models/{model_id:path}")
def remove_model(model_id: str, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai import model_store, registry
    if registry.get(model_id) is None:
        raise HTTPException(404, "Unknown model")
    try:
        return model_store.remove(conn, model_id)
    except PermissionError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/ai/analyze", response_model=Job)
def analyze(body: AnalyzeIn):
    return submit_job("ai_detailed", body.model_dump())


@router.get("/ai/explain/{content_id}")
def explain(content_id: int, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.service import explain as explain_content
    result = explain_content(conn, content_id)
    if result is None:
        raise HTTPException(404, "Content not found")
    return result


@router.post("/search")
def search(body: SearchIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.search import search as unified_search
    return unified_search(conn, body.q.strip(), set(body.modes), body.filters, body.limit, body.offset)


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
