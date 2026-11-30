"""Job submission, controls and persisted progress."""
from fastapi import APIRouter, Depends, HTTPException, Query

from ...jobs.runner import InvalidJobState, get_runner, job_from_row
from ..deps import get_conn
from ..schemas import Job, JobError, ScanRequest

router = APIRouter()


def _job_row(conn, job_id):
    row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Job not found")
    return row


@router.post("/scan", response_model=Job)
def submit_scan(request: ScanRequest, conn=Depends(get_conn)):
    # Automatic workflow: scan -> exact + visual duplicates -> classify new images (and faces) -> indexes.
    # It never approves duplicate groups or runs a copy.
    from ...config import get_settings
    prefs = get_settings().prefs
    params = request.model_dump()
    if params["run_dedup"] is None:
        params["run_dedup"] = prefs.auto_detect_duplicates
    if params["run_ai"] is None:
        params["run_ai"] = prefs.auto_classify
    job_id = get_runner().submit("scan", params)
    return job_from_row(_job_row(conn, job_id))


@router.get("/jobs", response_model=list[Job])
def list_jobs(limit: int = Query(100, ge=1, le=1000), conn=Depends(get_conn)):
    return [job_from_row(row) for row in conn.execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))]


@router.get("/jobs/{job_id}", response_model=Job)
def get_job(job_id: int, conn=Depends(get_conn)):
    return job_from_row(_job_row(conn, job_id))


@router.get("/jobs/{job_id}/errors", response_model=list[JobError])
def job_errors(job_id: int, conn=Depends(get_conn)):
    _job_row(conn, job_id)
    return [dict(row) for row in conn.execute("SELECT * FROM job_errors WHERE job_id=? ORDER BY id", (job_id,))]


def _control(job_id, action):
    try:
        return job_from_row(get_runner().control(job_id, action))
    except KeyError as exc:
        raise HTTPException(404, "Job not found") from exc
    except InvalidJobState as exc:
        raise HTTPException(409, str(exc)) from exc


@router.post("/jobs/{job_id}/pause", response_model=Job)
def pause_job(job_id: int):
    return _control(job_id, "pause")


@router.post("/jobs/{job_id}/resume", response_model=Job)
def resume_job(job_id: int):
    return _control(job_id, "resume")


@router.post("/jobs/{job_id}/cancel", response_model=Job)
def cancel_job(job_id: int):
    return _control(job_id, "cancel")
