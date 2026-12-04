"""AI status/run + semantic & reference-image search (lead-owned)."""
from __future__ import annotations

import io
import json
import sqlite3
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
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


class SearchFiltersIn(BaseModel):
    """v0.3.1 relevance + filters shared by /search, /search/semantic and /search/image (contract C4)."""
    relevance: Literal["strict", "balanced", "broad"] = "balanced"
    min_relevance: Optional[float] = Field(None, ge=0, le=1)   # overrides the preset cut-off
    category_ids: Optional[list[int]] = None                   # any of these
    exclude_category_ids: Optional[list[int]] = None           # none of these
    people: Optional[dict] = None                              # {min?, max?, unknown: include|exclude|only}


class SemanticIn(SearchFiltersIn):
    query: str
    filter: Optional[ImageQuery] = None
    limit: int = Field(200, ge=1, le=1000)
    offset: int = Field(0, ge=0)


class AnalyzeIn(BaseModel):
    content_ids: list[int] = Field(min_length=1)
    detailed: bool = True


class ModelSelection(BaseModel):
    role: Literal["classifier", "captions"]
    id: str


class SearchIn(SearchFiltersIn):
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


# ------------------------------------------------------------------ AI actions (C3)
class AiAction(BaseModel):
    id: str
    label: str
    description: str
    uses_cache: bool
    affected: int


class AiActionRunIn(BaseModel):
    content_ids: Optional[list[int]] = None
    category_ids: Optional[list[int]] = None


_ACTIONS = {
    "analyze_pending": ("Analyze new images", "Runs AI on images that have not been analyzed yet.", False),
    "reapply_rules": ("Re-apply category rules", "Re-evaluates categories from stored embeddings and detections. "
                      "No image inference; manual decisions are kept.", True),
    "reanalyze_selected": ("Re-analyze selected images", "Runs AI inference again for the selected images.", False),
    "reanalyze_all": ("Re-analyze all images", "Runs AI inference again for every image (slow).", False),
    "verify_uncertain": ("Verify uncertain matches", "Florence-2 checks images in review for categories with "
                         "balanced or advanced verification. Hard rules still apply.", False),
}
_ANALYZABLE = """FROM contents c WHERE c.decode_status='ok' AND c.thumb_path IS NOT NULL
                 AND EXISTS (SELECT 1 FROM files f WHERE f.content_id=c.id AND f.excluded=0 AND f.status!='missing')"""


def _id_list(value: Optional[str]) -> Optional[list[int]]:
    if value is None or not value.strip():
        return None
    try:
        return [int(v) for v in value.split(",") if v.strip()]
    except ValueError:
        raise HTTPException(422, "content_ids must be comma-separated integers")


def _affected(conn, action: str, content_ids: Optional[list[int]]) -> int:
    from ...ai.categories import ensure_digests
    from ...ai.service import embedding_key
    selection = json.dumps(content_ids) if content_ids is not None else None
    sel = " AND c.id IN (SELECT value FROM json_each(?))" if selection else ""
    args = (selection,) if selection else ()
    if action == "analyze_pending":
        return conn.execute(f"SELECT count(*) {_ANALYZABLE} AND c.ai_status='pending'{sel}", args).fetchone()[0]
    if action in ("reanalyze_all", "reanalyze_selected"):
        if action == "reanalyze_selected" and not selection:
            return 0
        return conn.execute(f"SELECT count(*) {_ANALYZABLE}{sel}", args).fetchone()[0]
    if action == "reapply_rules":
        return conn.execute(f"SELECT count(*) FROM embeddings e JOIN contents c ON c.id=e.content_id WHERE e.model=?{sel}",
                            (embedding_key(conn), *args)).fetchone()[0]
    ensure_digests(conn)
    return conn.execute(
        f"""SELECT count(DISTINCT ce.content_id) FROM category_evidence ce JOIN categories k ON k.id=ce.category_id
            JOIN contents c ON c.id=ce.content_id
            WHERE ce.decision='review' AND ce.model=? AND ce.rules_digest=k.rules_digest
              AND NOT (k.kind='builtin' AND k.rules_json IS NULL)
              AND COALESCE(json_extract(k.rules_json,'$.verification'),'balanced')<>'fast'{sel}""",
        (embedding_key(conn), *args)).fetchone()[0]


@router.get("/ai/actions", response_model=list[AiAction])
def ai_actions(content_ids: Optional[str] = None, conn: sqlite3.Connection = Depends(get_conn)):
    ids = _id_list(content_ids)
    return [AiAction(id=key, label=label, description=text, uses_cache=cache, affected=_affected(conn, key, ids))
            for key, (label, text, cache) in _ACTIONS.items()]


@router.post("/ai/actions/{action_id}/run", response_model=Job)
def run_ai_action(action_id: str, body: AiActionRunIn = AiActionRunIn()):
    """Starts the job for an AI action. Category counts and review data are current when it completes."""
    if action_id not in _ACTIONS:
        raise HTTPException(404, "Unknown AI action")
    st = get_settings()
    if action_id == "analyze_pending":
        return submit_job("ai", {"faces": st.prefs.face_grouping_enabled})
    if action_id == "reapply_rules":
        return submit_job("category_apply", {"category_ids": body.category_ids})
    if action_id == "reanalyze_selected":
        if not body.content_ids:
            raise HTTPException(422, "content_ids required")
        return submit_job("ai", {"recompute": True, "content_ids": body.content_ids,
                                 "faces": st.prefs.face_grouping_enabled})
    if action_id == "reanalyze_all":
        return submit_job("ai", {"recompute": True, "faces": st.prefs.face_grouping_enabled})
    return submit_job("ai_verify", {"content_ids": body.content_ids, "category_ids": body.category_ids})


def _search_options(body: SearchFiltersIn) -> dict:
    """Validated relevance/filter keyword arguments for ai.search.search (C4)."""
    from pydantic import ValidationError

    from .images import PeopleFilter
    try:
        people = PeopleFilter.model_validate(body.people) if body.people is not None else None
    except ValidationError as exc:
        raise HTTPException(422, f"Invalid people filter: {exc.errors()[0]['msg']}") from exc
    return {"relevance": body.relevance, "min_relevance": body.min_relevance, "category_ids": body.category_ids,
            "exclude_category_ids": body.exclude_category_ids, "people": people}


@router.post("/search")
def search(body: SearchIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.search import search as unified_search
    return unified_search(conn, body.q.strip(), set(body.modes), body.filters, body.limit, body.offset,
                          **_search_options(body))


def _ranked_page(conn, result: dict, flt: Optional[ImageQuery], options: dict, limit: int) -> dict:
    """Hydrate ranked search hits into gallery items (same filters), keeping relevance and tier."""
    from ...ai.search import effective_filters
    from .images import items_for_content_ids  # WS-A helper (lead integration point)
    ranked = {item["content_id"]: item for item in result["items"]}
    query = effective_filters(flt, category_ids=options["category_ids"],
                              exclude_category_ids=options["exclude_category_ids"], people=options["people"])
    page = items_for_content_ids(conn, [(cid, item["score"]) for cid, item in ranked.items()], query, limit)
    items = [item.model_dump() | {"score": ranked[item.content_id]["score"], "tier": ranked[item.content_id]["tier"]}
             for item in page["items"]]
    return {"items": items, "total": result["total"], "tier_counts": result["tier_counts"],
            "min_relevance": result["min_relevance"]}


@router.post("/search/semantic")
def search_semantic(body: SemanticIn, conn: sqlite3.Connection = Depends(get_conn)):
    from ...ai.search import search as unified_search
    if not body.query.strip():
        raise HTTPException(400, "query required")
    options = _search_options(body)
    result = unified_search(conn, body.query.strip(), {"visual"}, body.filter, body.limit, body.offset, **options)
    return _ranked_page(conn, result, body.filter, options, body.limit)


class ImageSearchIn(SearchFiltersIn):
    content_id: Optional[int] = None
    filter: Optional[ImageQuery] = None
    limit: int = Field(200, ge=1, le=1000)
    offset: int = Field(0, ge=0)


@router.post("/search/image")
async def search_image(request: Request, conn: sqlite3.Connection = Depends(get_conn)):
    """Reference image search. JSON body (ImageSearchIn) or multipart form (file | content_id, limit,
    relevance, min_relevance). Uploaded bytes are processed in memory only and never stored or sent anywhere."""
    from PIL import Image
    from pydantic import ValidationError

    from ...ai import service
    from ...ai.models import model_lock
    from ...ai.search import search as unified_search

    upload = None
    try:
        if request.headers.get("content-type", "").startswith("multipart/"):
            form = await request.form()
            upload = form.get("file")
            fields = {key: form.get(key) for key in ("content_id", "limit", "offset", "relevance", "min_relevance")
                      if form.get(key) not in (None, "")}
            body = ImageSearchIn.model_validate(fields)
        else:
            body = ImageSearchIn.model_validate(await request.json())
    except (ValidationError, ValueError) as exc:
        raise HTTPException(422, "Invalid image search request") from exc
    options = _search_options(body)
    flt = (body.filter or ImageQuery())
    vector = None
    if body.content_id is not None:
        flt = flt.model_copy(update={"similar_to_content_id": body.content_id})
    elif upload is not None and hasattr(upload, "read"):
        data = await upload.read()
        if len(data) > 100 * 2**20:
            raise HTTPException(413, "reference image too large")
        try:
            img = Image.open(io.BytesIO(data)).convert("RGB")
            img.thumbnail((512, 512))
        except Exception:
            raise HTTPException(400, "unreadable image")
        with model_lock:
            vector = service.embed_images([img])[0]
    else:
        raise HTTPException(400, "file or content_id required")
    result = unified_search(conn, "", {"visual"}, flt, body.limit, body.offset, reference_vector=vector, **options)
    return _ranked_page(conn, result, flt, options, body.limit)
