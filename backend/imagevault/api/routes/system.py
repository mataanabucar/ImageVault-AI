"""Local metrics, preferences and dashboard aggregates."""
from __future__ import annotations

import json
import math
import sys
import time
from copy import deepcopy
from functools import lru_cache
from importlib import metadata
from threading import Lock

import psutil
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from ... import __version__ as VERSION
from ...config import get_settings, set_settings
from ...dedup.profiles import PROFILES
from ...scanner.pipeline import MAX_READ_RETRIES
from ...workflow import sync_preferences
from ..deps import get_conn, settings_dep
from ..schemas import ActivityEntry, GpuInfo, Health, ResetRequest, Stats, SystemMetrics

router = APIRouter()
_MB = 1024 * 1024
_disk_lock = Lock()
_disk_sample = None
_settings_lock = Lock()


class ActiveJob(BaseModel):
    id: int
    kind: str
    state: str
    started_at: str | None
    rate: float | None


class LibrarySystemMetrics(SystemMetrics):
    gpu_util: float | None
    vram_used: int | None
    vram_total: int | None
    ram_used: int
    ram_total: int
    active_jobs: list[ActiveJob]


@router.get("/health", response_model=Health)
def health(settings=Depends(settings_dep)):
    return Health(version=VERSION, data_dir=str(settings.data_dir), db_path=str(settings.db_path))


@lru_cache(maxsize=1)
def _torch_version():
    try:
        return metadata.version("torch")
    except metadata.PackageNotFoundError:
        return None


@lru_cache(maxsize=1)
def _nvml():
    try:
        import pynvml
    except (ImportError, OSError):
        return None

    try:
        pynvml.nvmlInit()
        return pynvml, pynvml.nvmlDeviceGetHandleByIndex(0)
    except (pynvml.NVMLError, OSError):
        return None


def _string(value):
    return value.decode(errors="replace") if isinstance(value, bytes) else value


def _gpu():
    version = _torch_version()
    torch = sys.modules.get("torch")
    device = _nvml()
    result = GpuInfo(torch_version=version)
    if device:
        nvml, handle = device
        result.cuda_available = bool(version and "+cu" in version)
        if torch is not None and hasattr(torch, "version"):
            result.cuda_available = bool(getattr(torch.version, "cuda", None))
        try:
            info = nvml.nvmlDeviceGetMemoryInfo(handle)
            result.name = _string(nvml.nvmlDeviceGetName(handle))
            result.driver = _string(nvml.nvmlSystemGetDriverVersion())
            result.vram_total_mb = info.total // _MB
            result.vram_used_mb = info.used // _MB
            result.utilization_pct = nvml.nvmlDeviceGetUtilizationRates(handle).gpu
        except nvml.NVMLError:
            pass
    return result


def _disk_rates():
    global _disk_sample
    with _disk_lock:
        now, counters = time.monotonic(), psutil.disk_io_counters()
        if counters is None:
            return 0, 0
        prior, _disk_sample = _disk_sample, (now, counters)
        if not prior:
            return 0, 0
        then, previous = prior
        seconds = now - then
        return (max(0, counters.read_bytes - previous.read_bytes) / seconds / _MB,
                max(0, counters.write_bytes - previous.write_bytes) / seconds / _MB)


@router.get("/system", response_model=LibrarySystemMetrics)
def system(conn=Depends(get_conn)):
    memory = psutil.virtual_memory()
    read_rate, write_rate = _disk_rates()
    active = [dict(row) for row in conn.execute(
        "SELECT id,kind,state,started_at,rate FROM jobs WHERE state IN ('queued','running','paused','cancelling') ORDER BY id")]
    job = next((row for row in active if row["state"] != "queued" and row["started_at"]), None)
    gpu = _gpu()
    used, total = (memory.total - memory.available) // _MB, memory.total // _MB
    models = sys.modules.get("imagevault.ai.models")
    manager = getattr(models, "_manager", None)
    return LibrarySystemMetrics(
        cpu_pct=psutil.cpu_percent(), cpu_count=psutil.cpu_count() or 1,
        ram_total_mb=total, ram_used_mb=used, ram_total=total, ram_used=used,
        process_rss_mb=psutil.Process().memory_info().rss // _MB,
        disk_read_mb_s=read_rate, disk_write_mb_s=write_rate, gpu=gpu,
        gpu_util=gpu.utilization_pct, vram_used=gpu.vram_used_mb, vram_total=gpu.vram_total_mb, active_jobs=active,
        images_per_sec=(job["rate"] or 0) if job and job["kind"] == "scan" and job["state"] == "running" else 0,
        active_job_id=job["id"] if job else None, loaded_models=manager.loaded() if manager else [],
    )


def restore_settings(conn, settings):
    row = conn.execute("SELECT value_json FROM settings WHERE key='preferences'").fetchone()
    if row:
        settings.apply_update(sync_preferences(json.loads(row[0])))
        settings.prefs.read_retry_limit = max(0, min(MAX_READ_RETRIES, settings.prefs.read_retry_limit))


@router.get("/settings")
def read_settings(settings=Depends(settings_dep)):
    return settings.to_public_dict()


@router.put("/settings")
def update_settings(patch: dict, conn=Depends(get_conn)):
    with _settings_lock:
        settings = deepcopy(get_settings())
        try:
            settings.apply_update(sync_preferences(deepcopy(patch)))
            settings.prefs.read_retry_limit = max(0, min(MAX_READ_RETRIES, settings.prefs.read_retry_limit))
            for section in (settings.limits, settings.prefs):
                for field, value in vars(section).items():
                    if type(value) in (float, int):
                        minimum = 0 if field in ("read_retry_limit", "dedup_phash_radius", "dedup_pdq_radius",
                                                 "thumbnail_quality", "scan_cpu_slots", "backup_keep") else 1
                        invalid = value <= 0 if type(value) is float else value < minimum
                        if not math.isfinite(value) or invalid:
                            raise ValueError(f"Invalid value for {field}")
            if settings.prefs.thumbnail_quality > 100:
                raise ValueError("Thumbnail quality must be between 0 and 100")
            if settings.prefs.dedup_profile.strip().lower() not in PROFILES:
                raise ValueError(f"dedup_profile must be one of {sorted(PROFILES)}")
            settings.prefs.dedup_profile = settings.prefs.dedup_profile.strip().lower()
        except (ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(422, str(exc)) from exc
        conn.execute(
            """INSERT INTO settings(key,value_json) VALUES ('preferences',?)
               ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json""",
            (settings.dump(),),
        )
        set_settings(settings)
    return settings.to_public_dict()


@router.get("/stats", response_model=Stats)
def stats(conn=Depends(get_conn)):
    file_stats = conn.execute(
        """SELECT count(*) AS files_discovered, count(*) FILTER (WHERE f.excluded=0) AS files_included,
           count(*) FILTER (WHERE f.excluded=1) AS excluded_files,
           count(*) FILTER (WHERE f.origin='uncertain' AND f.excluded=0) AS uncertain_origin,
           count(*) FILTER (WHERE c.decode_status='corrupt') AS corrupt_files,
           coalesce(sum(f.size),0) AS total_bytes FROM files f
           LEFT JOIN contents c ON c.id=f.content_id WHERE f.status<>'missing'"""
    ).fetchone()
    contents = conn.execute(
        """WITH included AS (SELECT content_id,count(*) AS n FROM files
                             WHERE excluded=0 AND status<>'missing' GROUP BY content_id)
           SELECT count(*) AS unique_contents, coalesce(sum(n-1),0) AS exact_duplicate_files,
             coalesce(sum((n-1)*size),0) AS recoverable_bytes_exact,
             count(*) FILTER (WHERE ai_status='done') AS ai_done,
             count(*) FILTER (WHERE ai_status='pending') AS ai_pending
           FROM included JOIN contents ON id=content_id"""
    ).fetchone()
    visual = conn.execute(
        """SELECT count(*) FILTER (WHERE status='confirmed') AS visual_groups_confirmed,
           count(*) FILTER (WHERE status='uncertain') AS visual_groups_uncertain
           FROM dup_groups WHERE kind='visual'"""
    ).fetchone()
    recoverable = conn.execute(
        """SELECT coalesce(sum(size),0) FROM contents c WHERE EXISTS (
           SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
           WHERE m.content_id=c.id AND m.role='duplicate' AND g.kind='visual' AND g.status='confirmed'
             AND m.content_id IS NOT g.recommended_content_id)
           AND EXISTS (SELECT 1 FROM files f WHERE f.content_id=c.id AND f.excluded=0 AND f.status<>'missing')"""
    ).fetchone()[0]
    formats = dict(conn.execute(
        """SELECT c.format,count(*) FROM contents c WHERE c.format IS NOT NULL AND EXISTS
           (SELECT 1 FROM files f WHERE f.content_id=c.id AND f.excluded=0 AND f.status<>'missing')
           GROUP BY c.format"""
    ).fetchall())
    source_count, last_scan = conn.execute("SELECT count(*), max(last_scan_at) FROM sources").fetchone()
    return Stats(
        **dict(file_stats), **dict(contents), **dict(visual), sources=source_count, last_scan_at=last_scan,
        excluded_dirs=conn.execute("SELECT count(*) FROM excluded_dirs").fetchone()[0],
        errors=conn.execute("SELECT count(*) FROM job_errors").fetchone()[0],
        recoverable_bytes_visual=recoverable, formats=formats,
    )


@router.get("/activity", response_model=list[ActivityEntry])
def activity(level: str | None = None, limit: int = Query(100, ge=1, le=1000), conn=Depends(get_conn)):
    rows = conn.execute(
        "SELECT * FROM activity_log WHERE (? IS NULL OR level=?) ORDER BY id DESC LIMIT ?",
        (level, level, limit),
    )
    return [ActivityEntry(**dict(row), data=json.loads(row["data_json"]) if row["data_json"] else None)
            for row in rows]


@router.get("/system/reset-preview")
def reset_preview(conn=Depends(get_conn)):
    from ...maintenance import preview
    return preview(conn, get_settings())


@router.post("/system/reset")
def reset_all(body: ResetRequest, conn=Depends(get_conn)):
    """Clear all library data so the user can start from scratch (typed confirmation required)."""
    from dataclasses import asdict
    from ...config import ProcessingPrefs, ResourceLimits
    from ...jobs.runner import get_runner
    from ...maintenance import ResetOptions, ResetRefused, reset_library

    if body.confirm != "RESET":
        raise HTTPException(422, 'Type RESET to confirm')
    options = ResetOptions(keep_settings=body.keep_settings, keep_manifests=body.keep_manifests,
                           keep_export_folders=body.keep_export_folders, backup=body.backup)
    with _settings_lock:
        try:
            result = reset_library(conn, get_settings(), options, lock=get_runner()._lock)
        except ResetRefused as exc:
            raise HTTPException(409, str(exc)) from exc
        if not body.keep_settings:
            settings = deepcopy(get_settings())
            settings.limits, settings.prefs = ResourceLimits(), ProcessingPrefs()
            set_settings(settings)
    return asdict(result)


@router.get("/system/stages")
def stage_metrics():
    """Per-stage processing metrics of the current (or last) job: busy time, items, items/s."""
    from ... import perf
    return perf.snapshot()


@router.get("/system/performance")
def performance_overview(conn=Depends(get_conn)):
    """Hardware, the four performance profiles with concrete values for this machine, the active profile,
    the last quick-benchmark result and the recommendation (measured when a benchmark exists)."""
    from ... import performance as perf_mod
    from ...ai.registry import models_overview
    hw = perf_mod.hardware()
    bench = perf_mod.last_benchmark(conn)
    return {"hardware": hw, "active_profile": get_settings().prefs.performance_profile,
            "profiles": [{"id": p, "label": perf_mod.PROFILE_LABELS[p], **perf_mod.profile_settings(p, hw)}
                         for p in perf_mod.PROFILES],
            "benchmark": bench, "recommendation": perf_mod.recommend(hw, bench), "models": models_overview()}


@router.post("/system/performance/profile")
def apply_profile(body: dict, conn=Depends(get_conn)):
    from ... import performance as perf_mod
    profile = str(body.get("profile", "")).lower()
    if profile == "recommended":
        rec = perf_mod.recommend(perf_mod.hardware(), perf_mod.last_benchmark(conn))
        values, profile = rec["settings"], rec["profile"]
    elif profile in perf_mod.PROFILES:
        values = perf_mod.profile_settings(profile)
    else:
        raise HTTPException(422, f"profile must be one of {list(perf_mod.PROFILES)} or 'recommended'")
    patch = {"limits": values["limits"], "prefs": {**values["prefs"], "performance_profile": profile}}
    return update_settings(patch, conn)


@router.post("/system/benchmark")
def start_benchmark():
    from ...jobs.runner import get_runner
    from .jobs import job_from_row
    from ...db.database import connect
    from contextlib import closing
    job_id = get_runner().submit("benchmark", {})
    with closing(connect(get_settings().db_path)) as conn:
        return job_from_row(conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
