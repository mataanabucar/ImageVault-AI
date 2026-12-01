"""Named library and cross-library comparison endpoints."""
from contextlib import closing
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from ... import libraries
from ...db.database import connect
from ...jobs.cross_library import result_prefix
from ...jobs.runner import InvalidJobState, get_runner
from ..deps import get_conn, settings_dep
from .jobs import _job_row

router = APIRouter(prefix="/libraries")


class LibraryName(BaseModel):
    name: str = Field(min_length=1, max_length=120)

    @field_validator("name", mode="before")
    @classmethod
    def strip_name(cls, value):
        return value.strip() if isinstance(value, str) else value


class CrossDuplicates(BaseModel):
    library_ids: list[str] = Field(min_length=1)
    mode: Literal["exact", "visual"]


def _find(settings, library_id):
    data = libraries.registry(settings)
    entry = libraries.find(data, library_id)
    if not entry:
        raise HTTPException(404, "Library not found")
    return data, entry


@router.get("")
def listing(settings=Depends(settings_dep)):
    data = libraries.registry(settings)
    return {"active": data["active"], "libraries": [libraries.describe(settings, item) for item in data["libraries"]]}


@router.post("")
def create(body: LibraryName, settings=Depends(settings_dep)):
    return libraries.describe(settings, libraries.create(settings, body.name))


@router.post("/cross-duplicates")
def start_cross_duplicates(body: CrossDuplicates, settings=Depends(settings_dep)):
    data = libraries.registry(settings)
    ids = list(dict.fromkeys(body.library_ids))
    for library_id in ids:
        if not libraries.find(data, library_id):
            raise HTTPException(404, "Library not found")
        if library_id == data["active"]:
            raise HTTPException(422, "Choose libraries other than the active library")
    runner = get_runner()
    return runner.get_job(runner.submit("cross_library_dedup", {"library_ids": ids, "mode": body.mode}))


@router.get("/cross-duplicates/{job_id}")
def cross_duplicates(job_id: int, conn=Depends(get_conn), settings=Depends(settings_dep)):
    row = _job_row(conn, job_id)
    if row["kind"] != "cross_library_dedup":
        raise HTTPException(404, "Comparison job not found")
    if row["state"] != "completed":
        return {"items": []}
    path = settings.db_path

    def stream():
        yield '{"items":['
        first = True
        prefix = result_prefix(job_id)
        with closing(connect(path, readonly=True)) as db:
            for (payload,) in db.execute("SELECT value_json FROM settings WHERE key>=? AND key<? ORDER BY key",
                                         (prefix, prefix + "\uffff")):
                yield ("" if first else ",") + payload[1:-1]
                first = False
        yield "]}"

    return StreamingResponse(stream(), media_type="application/json")


@router.patch("/{library_id}")
def rename(library_id: str, body: LibraryName, settings=Depends(settings_dep)):
    data, entry = _find(settings, library_id)
    return libraries.describe(settings, libraries.rename(settings, data, entry, body.name))


@router.post("/{library_id}/activate")
def activate(library_id: str, settings=Depends(settings_dep)):
    data, _ = _find(settings, library_id)
    try:
        libraries.activate(settings, data, library_id)
    except InvalidJobState as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"active": library_id}


@router.delete("/{library_id}")
def unregister(library_id: str, settings=Depends(settings_dep)):
    data, entry = _find(settings, library_id)
    if library_id in ("default", data["active"]):
        raise HTTPException(409, "The active or legacy library cannot be unregistered")
    libraries.unregister(settings, data, entry)
    return {"removed": library_id}
