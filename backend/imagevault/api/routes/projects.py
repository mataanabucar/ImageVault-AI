"""Guided organization projects (v0.4.0 M4). Mutations are loopback + Origin protected by the app middleware."""
from __future__ import annotations

from threading import Lock
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from ... import workflow_projects as projects
from ...jobs.runner import InvalidJobState, get_runner
from ..deps import get_conn

router = APIRouter()
_mutation_lock = Lock()


class ProjectCreate(BaseModel):
    name: str
    preset: Optional[str] = None


class ProjectPatch(BaseModel):
    name: Optional[str] = None
    step: Optional[str] = None
    state: Optional[dict[str, Any]] = None
    status: Optional[str] = None
    archive_id: Optional[int] = None


def _call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except projects.ProjectNotFound:
        raise HTTPException(404, "Project not found") from None
    except projects.ProjectError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (projects.ProjectConflict, InvalidJobState) as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/projects/presets")
def list_presets():
    return projects.presets()


@router.get("/projects")
def list_projects(conn=Depends(get_conn)):
    return projects.listing(conn)


@router.post("/projects")
def create_project(body: ProjectCreate, conn=Depends(get_conn)):
    return _call(projects.create, conn, body.name, body.preset)


@router.get("/projects/{project_id:int}")
def get_project(project_id: int, conn=Depends(get_conn)):
    return _call(projects.get, conn, project_id)


@router.patch("/projects/{project_id:int}")
def patch_project(project_id: int, body: ProjectPatch, conn=Depends(get_conn)):
    extra = {"archive_id": body.archive_id} if "archive_id" in body.model_fields_set else {}
    with _mutation_lock:
        return _call(projects.update, conn, project_id, name=body.name, step=body.step, state=body.state,
                     status=body.status, **extra)


@router.delete("/projects/{project_id:int}")
def delete_project(project_id: int, conn=Depends(get_conn)):
    """Removes the project record only: sources, jobs, overrides, archives and files are untouched."""
    with _mutation_lock:
        return _call(projects.delete, conn, project_id)


@router.post("/projects/{project_id:int}/run")
def run_project(project_id: int, conn=Depends(get_conn)):
    with _mutation_lock:
        return _call(projects.run, conn, project_id, get_runner())


@router.get("/projects/{project_id:int}/status")
def project_status(project_id: int, conn=Depends(get_conn)):
    return _call(projects.status, conn, project_id)
