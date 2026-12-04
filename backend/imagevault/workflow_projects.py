"""Guided organization projects (v0.4.0 M4).

A project is a resumable wizard over existing machinery; it stores only its inputs and the ids of what it
started (``organization_projects.state_json``) and computes every step's state from the database on read:

    sources -> criteria -> processing -> run -> review -> organize -> preview -> archive -> verify -> done

- ``run`` submits ONE chained job through the existing workflow runner (a ``scan`` job of the project's sources
  whose follow-up stages are the project's processing toggles, ``workflow.run_followups``). Its state comes
  from the ``jobs`` table, so it survives restarts (interrupted jobs show as blocked until resumed/re-run).
- ``review`` shows review-center counts scoped to the project's sources (``review.summary``).
- ``preview`` / ``archive`` / ``verify`` reflect the linked managed archive's latest plan and status
  (``archive.managed``). A project never approves duplicates or executes archive plans by itself.
- Criteria reuse the scanner's folder overrides (include/exclude folders inside the project's sources, created
  on run only when the folder has no override yet; existing overrides are never changed) and the gallery filter
  semantics (formats, minimum dimensions) for the suggested archive scope.
"""
from __future__ import annotations

import json
import re

from . import review, safety
from .db.database import transaction, utcnow

STEPS = ("sources", "criteria", "processing", "run", "review", "organize", "preview", "archive", "verify", "done")
STATUSES = ("active", "paused", "completed", "archived")
MODES = ("fast", "balanced", "advanced")
TOGGLES = ("dedup", "classify", "faces", "ocr", "captions")
STATE_KEYS = ("source_ids", "criteria", "processing", "organize", "preset", "notes")
ACTIVE_JOB_STATES = ("queued", "running", "paused", "cancelling")
FAILED_JOB_STATES = ("failed", "cancelled", "interrupted")
_FORMAT = re.compile(r"^[a-z0-9]{2,10}$")

_CRITERIA_DEFAULT = {"formats": None, "min_width": None, "min_height": None,
                     "include_folders": [], "exclude_folders": []}

PRESETS = (
    {"id": "quick_tidy", "name": "Quick tidy",
     "description": "Find exact and near duplicates fast and skip tiny images; no AI classification.",
     "criteria": _CRITERIA_DEFAULT | {"min_width": 200, "min_height": 200},
     "processing": {"mode": "fast", "dedup": True, "classify": False, "faces": False, "ocr": False,
                    "captions": False}},
    {"id": "full_organize", "name": "Full organize",
     "description": "Duplicates, AI categories and people, then a managed archive organized by category.",
     "criteria": dict(_CRITERIA_DEFAULT),
     "processing": {"mode": "balanced", "dedup": True, "classify": True, "faces": True, "ocr": False,
                    "captions": False}},
    {"id": "product_catalog", "name": "Product catalog",
     "description": "Large product photos only, with categories, text (OCR) and captions for search and naming.",
     "criteria": _CRITERIA_DEFAULT | {"formats": ["jpeg", "png", "webp", "tiff", "heif", "raw"],
                                      "min_width": 800, "min_height": 800},
     "processing": {"mode": "advanced", "dedup": True, "classify": True, "faces": False, "ocr": True,
                    "captions": True}},
)
_PRESETS = {p["id"]: p for p in PRESETS}


class ProjectError(ValueError):
    """Invalid request (HTTP 422)."""


class ProjectConflict(RuntimeError):
    """Not allowed in the current state (HTTP 409)."""


class ProjectNotFound(KeyError):
    """HTTP 404."""


def presets() -> list[dict]:
    return json.loads(json.dumps(PRESETS))


# ---------------------------------------------------------------- validation

def _source_rows(conn, source_ids) -> dict[int, dict]:
    if not source_ids:
        return {}
    return {r["id"]: dict(r) for r in conn.execute(
        "SELECT id,path,label,enabled,status FROM sources WHERE id IN (SELECT value FROM json_each(?))",
        (json.dumps(list(source_ids)),))}


def _validate_source_ids(conn, value) -> list[int]:
    if not isinstance(value, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in value):
        raise ProjectError("source_ids must be a list of source ids")
    ids = sorted(set(value))
    missing = sorted(set(ids) - set(_source_rows(conn, ids)))
    if missing:
        raise ProjectError(f"Unknown source id(s): {missing}")
    return ids


def _folder(value) -> str:
    from .scanner.discovery import canonical_path
    from .scanner.rules import normalize_path
    import os
    if not isinstance(value, str) or not value.strip() or "\0" in value or not os.path.isabs(value):
        raise ProjectError("Criteria folders must be absolute paths")
    return canonical_path(normalize_path(value))


def _positive(name, value):
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 100_000:
        raise ProjectError(f"criteria.{name} must be a positive integer")
    return value


def validate_criteria(conn, criteria, source_ids=None) -> dict:
    if not isinstance(criteria, dict):
        raise ProjectError("criteria must be an object")
    unknown = sorted(set(criteria) - set(_CRITERIA_DEFAULT))
    if unknown:
        raise ProjectError(f"Unknown criteria field(s): {unknown}")
    out = _CRITERIA_DEFAULT | criteria
    formats = out["formats"]
    if formats is not None:
        if not isinstance(formats, list) or len(formats) > 30 or not all(
                isinstance(f, str) and _FORMAT.match(f.strip().lower()) for f in formats):
            raise ProjectError("criteria.formats must be a list of format names (e.g. jpeg, png)")
        formats = sorted({f.strip().lower() for f in formats}) or None
    out["formats"] = formats
    out["min_width"] = _positive("min_width", out["min_width"])
    out["min_height"] = _positive("min_height", out["min_height"])
    roots = [r["path"] for r in _source_rows(conn, source_ids or []).values()]
    for key in ("include_folders", "exclude_folders"):
        folders = out[key] or []
        if not isinstance(folders, list) or len(folders) > 100:
            raise ProjectError(f"criteria.{key} must be a list of at most 100 folders")
        normalized = []
        for folder in folders:
            path = _folder(folder)
            if roots and not any(safety.is_within(path, root) for root in roots):
                raise ProjectError(f"{path} is not inside one of the project's sources")
            if safety.norm(path) not in {safety.norm(p) for p in normalized}:
                normalized.append(path)
        out[key] = normalized
    both = {safety.norm(p) for p in out["include_folders"]} & {safety.norm(p) for p in out["exclude_folders"]}
    if both:
        raise ProjectError("A folder cannot be both included and excluded")
    return out


def validate_processing(processing) -> dict:
    if not isinstance(processing, dict):
        raise ProjectError("processing must be an object")
    unknown = sorted(set(processing) - {"mode", *TOGGLES})
    if unknown:
        raise ProjectError(f"Unknown processing field(s): {unknown}")
    out = {"mode": "balanced", "dedup": True, "classify": False, "faces": False, "ocr": False,
           "captions": False} | processing
    if out["mode"] not in MODES:
        raise ProjectError(f"processing.mode must be one of {list(MODES)}")
    for toggle in TOGGLES:
        if not isinstance(out[toggle], bool):
            raise ProjectError(f"processing.{toggle} must be true or false")
    return out


def _validate_state_patch(conn, current: dict, patch: dict) -> dict:
    if not isinstance(patch, dict):
        raise ProjectError("state must be an object")
    unknown = sorted(set(patch) - set(STATE_KEYS))
    if unknown:
        raise ProjectError(f"state field(s) not editable: {unknown}; editable: {list(STATE_KEYS)}")
    out = dict(current)
    if "source_ids" in patch:
        out["source_ids"] = _validate_source_ids(conn, patch["source_ids"])
    if "criteria" in patch or "source_ids" in patch:
        out["criteria"] = validate_criteria(conn, patch.get("criteria", out.get("criteria") or {}),
                                            out.get("source_ids"))
    if "processing" in patch:
        out["processing"] = validate_processing(patch["processing"])
    if "organize" in patch:
        organize = patch["organize"]
        if organize is not None and (not isinstance(organize, dict) or len(json.dumps(organize)) > 20_000):
            raise ProjectError("organize must be an object (layout / naming / mappings)")
        out["organize"] = organize or {}
    if "preset" in patch:
        if patch["preset"] is not None and patch["preset"] not in _PRESETS:
            raise ProjectError(f"Unknown preset; expected one of {list(_PRESETS)}")
        out["preset"] = patch["preset"]
    if "notes" in patch:
        if patch["notes"] is not None and (not isinstance(patch["notes"], str) or len(patch["notes"]) > 5000):
            raise ProjectError("notes must be text (at most 5000 characters)")
        out["notes"] = patch["notes"]
    return out


def _name(value) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 200:
        raise ProjectError("name must be 1..200 characters")
    return value.strip()


# ---------------------------------------------------------------- CRUD

def _row(conn, project_id: int):
    row = conn.execute("SELECT * FROM organization_projects WHERE id=?", (project_id,)).fetchone()
    if row is None:
        raise ProjectNotFound(project_id)
    return row


def _state(row) -> dict:
    try:
        state = json.loads(row["state_json"] or "{}")
    except ValueError:
        state = {}
    return state if isinstance(state, dict) else {}


def archive_scope(state: dict) -> dict | None:
    """Suggested managed-archive scope (C5 Scope) for this project: its sources + formats/min dimensions."""
    if not state.get("source_ids"):
        return None
    criteria = state.get("criteria") or {}
    flt = {k: criteria[k] for k in ("formats", "min_width", "min_height") if criteria.get(k)}
    return {"source_ids": state["source_ids"], **({"filter": flt} if flt else {})}


def to_dict(row) -> dict:
    state = _state(row)
    return {"id": row["id"], "name": row["name"], "step": row["step"], "status": row["status"],
            "archive_id": row["archive_id"], "state": state, "archive_scope": archive_scope(state),
            "created_at": row["created_at"], "updated_at": row["updated_at"]}


def listing(conn) -> list[dict]:
    return [to_dict(r) for r in conn.execute(
        "SELECT * FROM organization_projects ORDER BY (status='archived'), updated_at DESC, id DESC")]


def get(conn, project_id: int) -> dict:
    return to_dict(_row(conn, project_id))


def create(conn, name, preset: str | None = None) -> dict:
    name = _name(name)
    if preset is not None and preset not in _PRESETS:
        raise ProjectError(f"Unknown preset; expected one of {list(_PRESETS)}")
    chosen = _PRESETS.get(preset or "full_organize")
    state = {"preset": preset, "source_ids": [], "criteria": dict(chosen["criteria"]),
             "processing": dict(chosen["processing"]), "organize": {}, "jobs": []}
    now = utcnow()
    with transaction(conn):
        project_id = conn.execute("""INSERT INTO organization_projects(name,step,state_json,status,created_at,updated_at)
                                     VALUES (?,?,?,?,?,?)""",
                                  (name, "sources", json.dumps(state), "active", now, now)).lastrowid
    return get(conn, project_id)


_UNSET = object()


def update(conn, project_id: int, *, name=None, step=None, state=None, status=None, archive_id=_UNSET,
           settings=None) -> dict:
    row = _row(conn, project_id)
    current = _state(row)
    new_state = _validate_state_patch(conn, current, state) if state is not None else current
    sets: dict = {}
    if name is not None:
        sets["name"] = _name(name)
    if status == "completed" and step != "done" and row["step"] != "done":
        raise ProjectConflict("Finish verification before completing the project")
    if step == "done":
        status = "completed"
    if status is not None:
        if status not in STATUSES:
            raise ProjectError(f"status must be one of {list(STATUSES)}")
        sets["status"] = status
    if archive_id is not _UNSET:
        if archive_id is not None and conn.execute("SELECT 1 FROM managed_archives WHERE id=?",
                                                   (archive_id,)).fetchone() is None:
            raise ProjectError(f"Unknown managed archive {archive_id}")
        sets["archive_id"] = archive_id
    if step is not None:
        if step not in STEPS:
            raise ProjectError(f"step must be one of {list(STEPS)}")
        merged = dict(row) | {"state_json": json.dumps(new_state)} | sets
        _check_step(conn, merged, new_state, step)
        sets["step"] = step
    if state is not None:
        sets["state_json"] = json.dumps(new_state)
    if sets:
        sets["updated_at"] = utcnow()
        with transaction(conn):
            conn.execute(f"UPDATE organization_projects SET {','.join(f'{k}=?' for k in sets)} WHERE id=?",
                         (*sets.values(), project_id))
    return get(conn, project_id)


def delete(conn, project_id: int) -> dict:
    _row(conn, project_id)
    with transaction(conn):
        conn.execute("DELETE FROM organization_projects WHERE id=?", (project_id,))
    return {"id": project_id, "deleted": True}


def _check_step(conn, row, state: dict, step: str) -> None:
    """Moving back is always allowed; moving forward needs the prerequisites of the steps passed over."""
    target = STEPS.index(step)
    if target > STEPS.index("sources"):
        if not state.get("source_ids"):
            raise ProjectConflict("Choose at least one source first")
        missing = sorted(set(state["source_ids"]) - set(_source_rows(conn, state["source_ids"])))
        if missing:
            raise ProjectConflict(f"Source(s) {missing} no longer exist; update the project's sources")
    if target > STEPS.index("run"):
        run_state, _, _ = _run_state(conn, state)
        if run_state != "done":
            raise ProjectConflict("Run processing and let it finish first")
    if target > STEPS.index("preview"):
        archive = _archive_info(conn, row["archive_id"])
        if archive is None:
            raise ProjectConflict("Create or attach a managed archive first")
        if archive["latest_plan_state"] not in ("previewed", "completed") or archive["dirty"]:
            raise ProjectConflict("Create a current archive preview first")
        if target > STEPS.index("archive") and not _synced(archive):
            raise ProjectConflict("Finish synchronizing the archive first")
        if step == "done" and not _verified(archive):
            raise ProjectConflict("Verify the archive after synchronizing it")


# ---------------------------------------------------------------- run

def _jobs(conn, ids) -> list[dict]:
    if not ids:
        return []
    return [{"id": r["id"], "kind": r["kind"], "state": r["state"], "stage": r["stage"],
             "progress_done": r["progress_done"], "progress_total": r["progress_total"],
             "error_count": r["error_count"], "message": r["message"], "created_at": r["created_at"],
             "finished_at": r["finished_at"]}
            for r in conn.execute("SELECT * FROM jobs WHERE id IN (SELECT value FROM json_each(?)) ORDER BY id",
                                  (json.dumps(list(ids)),))]


def _run_state(conn, state: dict) -> tuple[str, str, list[dict]]:
    run = state.get("run") or {}
    jobs = _jobs(conn, run.get("job_ids") or [])
    if not jobs:
        return "todo", "Not run yet", jobs
    if sorted(run.get("source_ids") or []) != sorted(state.get("source_ids") or []):
        return "todo", "Sources changed since the last run; run again", jobs
    states = [j["state"] for j in jobs]
    if any(s in ACTIVE_JOB_STATES for s in states):
        job = next(j for j in jobs if j["state"] in ACTIVE_JOB_STATES)
        stage = f" ({job['stage']})" if job["stage"] else ""
        return "active", f"Job #{job['id']} {job['state']}{stage}", jobs
    if any(s in FAILED_JOB_STATES for s in states):
        job = next(j for j in jobs if j["state"] in FAILED_JOB_STATES)
        return "blocked", f"Job #{job['id']} {job['state']}; resume it or run again", jobs
    if all(s == "completed" for s in states):
        if ("criteria" in run and run["criteria"] != state.get("criteria")) or (
            "processing" in run and run["processing"] != state.get("processing")
        ):
            return "todo", "Criteria or processing settings changed; run again", jobs
        errors = sum(j["error_count"] or 0 for j in jobs)
        return "done", "Processing completed" + (f" with {errors} file error(s)" if errors else ""), jobs
    return "blocked", f"Unexpected job state(s): {sorted(set(states))}", jobs


def _stages(processing: dict) -> dict:
    stages = {"scan": True, **{t: bool(processing.get(t)) for t in TOGGLES}}
    stages["index"] = bool(processing.get("classify") or processing.get("ocr") or processing.get("captions"))
    return stages


def _apply_folder_criteria(conn, project_id: int, criteria: dict) -> list[int]:
    """Create include/exclude folder overrides for criteria folders that have none (never changes one)."""
    created = []
    existing = {safety.norm(r["path"]) for r in conn.execute("SELECT path FROM folder_overrides")}
    for action, key in (("exclude", "exclude_folders"), ("include", "include_folders")):
        for path in criteria.get(key) or []:
            if safety.norm(path) in existing:
                continue
            created.append(conn.execute(
                "INSERT INTO folder_overrides(path,action,note,created_at) VALUES (?,?,?,?)",
                (path, action, f"Organization project #{project_id}", utcnow())).lastrowid)
            existing.add(safety.norm(path))
    return created


def run(conn, project_id: int, runner) -> dict:
    """Snapshot the project's inputs and submit one resumable workflow job."""
    row = _row(conn, project_id)
    state = _state(row)
    if row["status"] == "archived":
        raise ProjectConflict("This project is archived")
    source_ids = state.get("source_ids") or []
    if not source_ids:
        raise ProjectConflict("Choose at least one source before running")
    sources = _source_rows(conn, source_ids)
    missing = sorted(set(source_ids) - set(sources))
    if missing:
        raise ProjectConflict(f"Source(s) {missing} no longer exist")
    disabled = sorted(s for s, r in sources.items() if not r["enabled"])
    if disabled:
        raise ProjectConflict(f"Source(s) {disabled} are disabled")
    previous = _jobs(conn, (state.get("run") or {}).get("job_ids") or [])
    if any(j["state"] in ACTIVE_JOB_STATES for j in previous):
        raise ProjectConflict("This project's processing is still running")
    criteria = validate_criteria(conn, state.get("criteria") or {}, source_ids)
    processing = validate_processing(state.get("processing") or {})
    stages = _stages(processing)
    with transaction(conn):
        overrides = _apply_folder_criteria(conn, project_id, criteria)
    job_id = runner.submit("scan", {"source_ids": source_ids, "workflow": stages, "project_id": project_id,
                                    "project_scope": archive_scope(state), "ai_mode": processing["mode"]})
    state["run"] = {"job_ids": [job_id], "source_ids": source_ids, "stages": stages, "mode": processing["mode"],
                    "criteria": criteria, "processing": processing,
                    "started_at": utcnow(), "folder_override_ids": overrides}
    state["jobs"] = [*(state.get("jobs") or []), job_id]
    step = row["step"] if STEPS.index(row["step"]) >= STEPS.index("run") else "run"
    with transaction(conn):
        conn.execute("UPDATE organization_projects SET state_json=?,step=?,updated_at=? WHERE id=?",
                     (json.dumps(state), step, utcnow(), project_id))
    return status(conn, project_id)


# ---------------------------------------------------------------- status

def _archive_info(conn, archive_id):
    if archive_id is None:
        return None
    from .archive import managed
    archive = conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()
    if archive is None:
        return None
    view = managed.view(conn, archive, write=False)
    plan = managed.latest_plan(conn, archive_id)
    return {"id": archive_id, "name": view["name"], "status": view["status"], "online": view["online"],
            "dirty": view["dirty"], "latest_plan_id": plan["id"] if plan else None,
            "latest_plan_state": plan["state"] if plan else None,
            "pending_actions": managed.pending_actions(conn, plan["id"]) if plan else 0,
            "last_sync_at": view["last_sync_at"], "last_verified_at": view["last_verified_at"]}


def _synced(archive: dict) -> bool:
    # Verification and no-op previews produce a previewed plan with zero pending operations.
    return archive["status"] == "up_to_date" and archive["latest_plan_state"] in ("previewed", "completed")


def _verified(archive: dict) -> bool:
    return bool(_synced(archive) and archive["last_verified_at"]
                and archive["last_verified_at"] >= (archive["last_sync_at"] or ""))


def _step(current: int, index: int, *, done: bool, blocked: bool = False) -> str:
    if done:
        return "done"
    if blocked and index <= current:
        return "blocked"
    return "active" if index == current else "todo"


def status(conn, project_id: int) -> dict:
    row = _row(conn, project_id)
    state = _state(row)
    cur = STEPS.index(row["step"]) if row["step"] in STEPS else 0
    source_ids = state.get("source_ids") or []
    sources = _source_rows(conn, source_ids)
    missing = sorted(set(source_ids) - set(sources))
    run_state, run_summary, _ = _run_state(conn, state)
    jobs = _jobs(conn, (state.get("jobs") or [])[-20:])
    counts = review.summary(conn, source_ids) if source_ids else {"kinds": [], "total": 0}
    review_counts = {k["kind"]: k["count"] for k in counts["kinds"]} | {"total": counts["total"]}
    archive = _archive_info(conn, row["archive_id"])
    steps = []

    def add(step_id, state_, summary):
        steps.append({"id": step_id, "state": state_, "summary": summary})

    idx = STEPS.index
    if missing:
        add("sources", "blocked", f"Source(s) {missing} no longer exist")
    elif source_ids:
        add("sources", "done", f"{len(source_ids)} source(s): " + ", ".join(
            sources[s]["label"] or sources[s]["path"] for s in source_ids))
    else:
        add("sources", "active" if cur == 0 else "blocked" if cur > 0 else "todo", "Choose one or more sources")
    criteria = state.get("criteria") or {}
    parts = [f"formats {', '.join(criteria['formats'])}" if criteria.get("formats") else "all formats"]
    if criteria.get("min_width") or criteria.get("min_height"):
        parts.append(f"min {criteria.get('min_width') or 0}x{criteria.get('min_height') or 0}px")
    for key, word in (("exclude_folders", "excluded"), ("include_folders", "included")):
        if criteria.get(key):
            parts.append(f"{len(criteria[key])} folder(s) {word}")
    add("criteria", _step(cur, idx("criteria"), done=cur > idx("criteria")), "; ".join(parts))
    processing = state.get("processing") or {}
    enabled = [t for t in TOGGLES if processing.get(t)]
    add("processing", _step(cur, idx("processing"), done=cur > idx("processing")),
        f"{processing.get('mode', 'balanced')} mode: " + (", ".join(enabled) or "scan only"))
    if not source_ids and run_state == "todo":
        add("run", "blocked" if cur >= idx("run") else "todo", "Choose sources before running")
    else:
        add("run", run_state if run_state != "todo" else ("active" if cur == idx("run") else "todo"), run_summary)
    run_done = run_state == "done"
    total = review_counts["total"]
    add("review", _step(cur, idx("review"), done=run_done and (cur > idx("review") or total == 0),
                        blocked=not run_done),
        f"{total} item(s) to review" if run_done else "Waiting for processing")
    organize = state.get("organize") or {}
    add("organize", _step(cur, idx("organize"), done=cur > idx("organize")),
        f"Layout: {organize.get('layout') or (organize.get('organization') or {}).get('layout') or 'archive default'}")
    plan_state = archive and archive["latest_plan_state"]
    if archive is None:
        add("preview", _step(cur, idx("preview"), done=False, blocked=cur > idx("preview")),
            "Create or attach a managed archive, then preview the changes")
    else:
        add("preview", _step(cur, idx("preview"), done=plan_state in ("previewed", "running", "completed"),
                             blocked=not archive["online"]),
            f"Plan #{archive['latest_plan_id']} ({plan_state}), {archive['pending_actions']} pending change(s)"
            if archive["latest_plan_id"] else f"Archive '{archive['name']}': no plan yet")
    if archive is None:
        add("archive", _step(cur, idx("archive"), done=False, blocked=cur > idx("archive")), "No archive linked")
        add("verify", _step(cur, idx("verify"), done=False, blocked=cur > idx("verify")), "No archive linked")
    else:
        synced = _synced(archive)
        add("archive", _step(cur, idx("archive"), done=synced,
                             blocked=archive["status"] in ("offline", "conflicts")),
            f"Archive status: {archive['status']}" + (
                f"; approve {archive['pending_actions']} change(s) in Synchronization"
                if plan_state == "previewed" and archive["pending_actions"] else ""))
        verified = _verified(archive)
        add("verify", _step(cur, idx("verify"), done=verified, blocked=not archive["online"]),
            f"Verified {archive['last_verified_at']}" if verified else "Not verified since the last sync")
    add("done", "done" if row["status"] == "completed" or row["step"] == "done" else
        ("active" if cur == idx("done") else "todo"),
        "Project completed" if row["status"] == "completed" else "")
    next_step = next((s["id"] for s in steps if s["state"] != "done"), "done")
    return {"id": row["id"], "name": row["name"], "step": row["step"], "status": row["status"],
            "next_step": next_step, "steps": steps, "jobs": jobs, "review_counts": review_counts,
            "archive": archive, "archive_scope": archive_scope(state)}
