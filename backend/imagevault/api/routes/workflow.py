"""Workflow preferences, execution and review queue."""
from fastapi import APIRouter, Depends
from pydantic import BaseModel

from ...jobs.runner import get_runner
from ...workflow import review_queue, stages_for
from ..deps import get_conn, settings_dep
from .system import update_settings

router = APIRouter(prefix="/workflow")


class Stages(BaseModel):
    scan: bool
    dedup: bool
    classify: bool
    faces: bool
    ocr: bool
    captions: bool
    index: bool


class WorkflowPreferences(BaseModel):
    stages: Stages


class WorkflowRequest(BaseModel):
    source_ids: list[int] | None = None


@router.get("")
def read(settings=Depends(settings_dep)):
    return {"stages": stages_for(settings.prefs)}


@router.put("")
def update(body: WorkflowPreferences, conn=Depends(get_conn)):
    stages = body.stages.model_dump()
    update_settings({"prefs": {f"workflow_{key}": enabled for key, enabled in stages.items()}}, conn)
    return {"stages": stages}


@router.post("/run")
def run(body: WorkflowRequest | None = None, settings=Depends(settings_dep)):
    stages = stages_for(settings.prefs)
    runner = get_runner()
    params = {"source_ids": body.source_ids if body else None, "workflow": stages}
    return runner.get_job(runner.submit("scan" if stages["scan"] else "workflow", params))


@router.get("/review-queue")
def review(conn=Depends(get_conn)):
    return review_queue(conn)
