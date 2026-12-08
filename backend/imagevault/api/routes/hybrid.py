"""v0.5.0 hybrid vision intelligence API (experimental). Proposals never change the organization until a person
activates a completed run; rollback re-evaluates from cached evidence."""
from __future__ import annotations

import json
import sqlite3
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ...learning import data as LD
from ...learning import hybrid as HY
from ..deps import get_conn

router = APIRouter()
TEACHER_URL = "http://127.0.0.1:8791"
STARTUP = ("Start the local vision server yourself: in PowerShell run "
           "tools\\start_teacher_server.ps1 -Parallel auto  (verifies checksums, binds 127.0.0.1 only, per-install "
           "API key, prompt RAM cache disabled). ImageVault never launches executables.")
MODE_INFO = {
    "fast": "Existing classifier only. No vision-model calls.",
    "balanced": "Escalates uncertain, conflicting or broad-only classifications to the local vision model.",
    "deep": "Analyses every eligible image with the local vision model (cached observations are reused).",
}


class HScope(BaseModel):
    kind: Literal["library", "sources", "new", "needs_review", "domains", "nodes", "conflicts", "ids"] = "library"
    source_ids: list[int] = Field(default_factory=list)
    folder: Optional[str] = None
    domains: list[str] = Field(default_factory=list)
    nodes: list[str] = Field(default_factory=list)
    content_ids: list[int] = Field(default_factory=list, max_length=20000)


class HBudgets(BaseModel):
    max_images: int = Field(250, ge=1, le=100000)
    max_verifications: int = Field(400, ge=0, le=200000)
    max_hires: int = Field(40, ge=0, le=10000)
    max_runtime_s: int = Field(4 * 3600, ge=60, le=7 * 24 * 3600)
    ram_mb: int = Field(14000, ge=2000, le=256000)
    min_free_ram_mb: int = Field(1500, ge=256, le=64000)
    vram_mb: int = Field(7800, ge=1000, le=96000)


class HRunRequest(BaseModel):
    mode: Literal["fast", "balanced", "deep"] = "balanced"
    scope: HScope = Field(default_factory=HScope)
    budgets: HBudgets = Field(default_factory=HBudgets)
    parallel: str | int = "auto"
    hires: bool = True
    order: Literal["diverse", "id"] = "diverse"
    activation_include_auto: bool = True
    include_protected: bool = False          # frozen-config inference on held-out images (evaluation only)
    chunk: int = Field(16, ge=1, le=64)       # images per checkpoint (pause / cancel take effect between chunks)
    teacher_url: str = TEACHER_URL


class ReviewRequest(BaseModel):
    members: list[int] = Field(min_length=1, max_length=2000)
    action: Literal["approve", "reject", "correct", "leave"]
    node: Optional[str] = None
    exclude: list[int] = Field(default_factory=list)
    attributes: dict[str, str] = Field(default_factory=dict)
    group_id: Optional[str] = None


def _teacher_status(url: str = TEACHER_URL) -> dict:
    from ...learning import teacher as T
    out = {"url": url, "available": False, "model": "Qwen3-VL-4B-Instruct-Q4_K_M", "instructions": STARTUP}
    try:
        import httpx
        out["available"] = httpx.get(url + "/health", timeout=0.6).status_code == 200
    except Exception:  # noqa: BLE001
        return out
    if out["available"]:
        be = T.LlamaCppBackend(url)
        try:
            out.update(HY.server_info(be))
        finally:
            be.close()
        out["authenticated"] = bool(T._teacher_key())
    out["resources"] = HY.Resources({"ram_mb": 1e9, "vram_mb": 1e9, "min_free_ram_mb": 0}).sample()
    return out


def _active_job(conn) -> int | None:
    for table in ("hybrid_runs", "learning_runs"):
        r = conn.execute(f"SELECT r.id, j.state FROM {table} r LEFT JOIN jobs j ON j.id=r.job_id "
                         "WHERE r.status='running' ORDER BY r.id DESC").fetchone()
        if r and r[1] in ("queued", "running", "paused"):
            return r[0]
    return None


@router.get("/hybrid/status")
def status(conn: sqlite3.Connection = Depends(get_conn)):
    obs = conn.execute("SELECT count(*), count(DISTINCT content_hash) FROM visual_observations").fetchone()
    runs = conn.execute("SELECT id FROM hybrid_runs ORDER BY id DESC LIMIT 20").fetchall()
    return {"teacher": _teacher_status(), "active_run": HY.active_run_id(conn), "modes": MODE_INFO,
            "observations": {"total": obs[0], "images": obs[1]},
            "runs": [HY.get_run(conn, r[0]) for r in runs],
            "note": "Experimental. The vision model only describes what it sees; ImageVault resolves destinations. "
                    "Self-reported confidence is never used. Nothing changes until you activate a completed run."}


@router.post("/hybrid/runs")
def start(req: HRunRequest, conn: sqlite3.Connection = Depends(get_conn)):
    from ...jobs.runner import get_runner
    url = req.teacher_url.rstrip("/")
    if not url.startswith(("http://127.0.0.1", "http://localhost")):
        raise HTTPException(422, "The vision server must be local (loopback).")
    if req.mode != "fast" and not _teacher_status(url)["available"]:
        raise HTTPException(409, "The local vision server is not running. " + STARTUP)
    busy = _active_job(conn)
    if busy:
        raise HTTPException(409, f"Run {busy} is still active.")
    cfg = HY.config_with_defaults({"mode": req.mode, "scope": req.scope.model_dump(),
                                   "budgets": req.budgets.model_dump(), "parallel": req.parallel,
                                   "hires": req.hires, "order": req.order,
                                   "activation_include_auto": req.activation_include_auto, "chunk": req.chunk,
                                   "include_protected": req.include_protected,
                                   "teacher": {"url": url}})
    run_id = HY.create_run(conn, cfg)
    job_id = get_runner().submit("hybrid", {"config": cfg, "run_id": run_id})
    HY.update_run(conn, run_id, job_id=job_id)
    return {"run_id": run_id, "job_id": job_id}


@router.get("/hybrid/runs")
def runs(conn: sqlite3.Connection = Depends(get_conn)):
    return {"runs": [HY.get_run(conn, r[0]) for r in conn.execute("SELECT id FROM hybrid_runs ORDER BY id DESC")]}


def _run_or_404(conn, run_id: int) -> dict:
    r = HY.get_run(conn, run_id)
    if not r:
        raise HTTPException(404, "Run not found")
    return r


@router.get("/hybrid/runs/{run_id}")
def run_detail(run_id: int, conn: sqlite3.Connection = Depends(get_conn)):
    r = _run_or_404(conn, run_id)
    row = conn.execute("SELECT id,state,stage,progress_done,progress_total,message FROM jobs WHERE id=?",
                       (r["job_id"],)).fetchone() if r["job_id"] else None
    r["job"] = None if row is None else {"id": row[0], "state": row[1], "stage": row[2], "done": row[3],
                                         "total": row[4], "message": row[5]}
    r["counts"] = HY.summarize(conn, run_id)
    r["activatable"] = r["status"] in ("completed", "rolled_back") and HY.activation_block(conn, r) is None
    return r


@router.get("/hybrid/runs/{run_id}/proposals")
def proposals(run_id: int, decision: Optional[str] = None, changed_only: bool = False,
              review_state: Optional[str] = None, limit: int = Query(100, le=1000), offset: int = 0,
              conn: sqlite3.Connection = Depends(get_conn)):
    _run_or_404(conn, run_id)
    q = ("SELECT content_id, trusted_node, trusted_status, teacher_node, proposed_node, decision, reason, "
         "evidence_json, passes, review_state, review_node FROM hybrid_proposals WHERE run_id=?")
    args: list = [run_id]
    if decision:
        q += " AND decision IN (SELECT value FROM json_each(?))"
        args.append(json.dumps(decision.split(",")))
    if review_state:
        q += " AND review_state=?"
        args.append(review_state)
    if changed_only:
        q += " AND decision IN ('fill','correct','refine') AND coalesce(proposed_node,'')<>coalesce(trusted_node,'')"
    total = conn.execute(f"SELECT count(*) FROM ({q})", args).fetchone()[0]
    q += " ORDER BY CASE decision WHEN 'unresolved' THEN 0 WHEN 'correct' THEN 1 WHEN 'fill' THEN 2 " \
         "WHEN 'refine' THEN 3 WHEN 'blocked' THEN 4 ELSE 5 END, content_id LIMIT ? OFFSET ?"
    items = []
    for c, tn, ts, te, pn, dec, reason, ej, passes, rs, rn in conn.execute(q, args + [limit, offset]):
        ev = json.loads(ej)
        items.append({"content_id": c, "trusted_node": tn, "trusted_status": ts, "teacher_node": te,
                      "proposed_node": pn, "decision": dec, "reason": reason, "passes": passes,
                      "review_state": rs, "review_node": rn, "human_node": ev.get("human_node"),
                      "effective_node": HY.effective_node(tn, pn, dec, rs, rn, ev.get("human_node")),
                      "candidate_node": ev.get("candidate_node"), "contradictions": ev.get("contradictions") or [],
                      "alternatives": ev.get("alternatives") or [], "escalation": ev.get("escalation"),
                      "cached": bool(ev.get("cached_keys")) and not ev.get("new_keys"),
                      "observations": ev.get("observations") or {}})
    return {"items": items, "total": total}


@router.get("/hybrid/runs/{run_id}/preview")
def preview(run_id: int, conn: sqlite3.Connection = Depends(get_conn)):
    """Before / after organization tree for the images in this run (nothing is moved or written)."""
    from ...ai.hierarchy import NODES
    _run_or_404(conn, run_id)
    before: dict[str, int] = {}
    after: dict[str, int] = {}
    moves: dict[str, int] = {}
    for tn, pn, dec, rs, rn, ej in conn.execute(
            "SELECT trusted_node, proposed_node, decision, review_state, review_node, evidence_json "
            "FROM hybrid_proposals WHERE run_id=?", (run_id,)):
        hn = json.loads(ej).get("human_node")
        b = hn or tn or "review"
        a = HY.effective_node(tn, pn, dec, rs, rn, hn) or "review"
        before[b] = before.get(b, 0) + 1
        after[a] = after.get(a, 0) + 1
        if a != b:
            moves[f"{b} -> {a}"] = moves.get(f"{b} -> {a}", 0) + 1

    def folder(key):
        if key == "review":
            return "Needs Review"
        n = NODES.get(key)
        if not n:
            return key
        return f"{NODES[n.parent].folder}/{n.folder}" if n.parent else n.folder
    roots: dict[str, dict] = {}
    for key in set(before) | set(after):
        root = LD.root_of(key) if key != "review" else "review"
        r = roots.setdefault(root, {"key": root, "folder": folder(root), "before": 0, "after": 0, "children": {}})
        r["before"] += before.get(key, 0)
        r["after"] += after.get(key, 0)
        if key != root:
            r["children"][key] = {"key": key, "folder": folder(key), "before": before.get(key, 0),
                                  "after": after.get(key, 0)}
    tree = sorted(({**r, "children": sorted(r["children"].values(), key=lambda c: -c["after"])}
                   for r in roots.values()), key=lambda r: -r["after"])
    return {"tree": tree, "moves": dict(sorted(moves.items(), key=lambda kv: -kv[1])), "changed": sum(moves.values()),
            "note": "Preview only. Files are never moved; activation changes automatic classifications only."}


@router.get("/hybrid/runs/{run_id}/groups")
def groups(run_id: int, only_disagreements: bool = False, include_reviewed: bool = False,
           limit: int = Query(60, le=500), conn: sqlite3.Connection = Depends(get_conn)):
    _run_or_404(conn, run_id)
    return HY.review_groups(conn, run_id, only_disagreements=only_disagreements, include_reviewed=include_reviewed,
                            limit=limit)


@router.post("/hybrid/runs/{run_id}/groups/review")
def group_review(run_id: int, req: ReviewRequest, conn: sqlite3.Connection = Depends(get_conn)):
    _run_or_404(conn, run_id)
    try:
        return HY.review(conn, run_id, req.members, req.action, node=req.node, exclude=req.exclude,
                         attributes=req.attributes, group_id=req.group_id)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e


@router.post("/hybrid/runs/{run_id}/activate")
def activate(run_id: int, conn: sqlite3.Connection = Depends(get_conn)):
    try:
        return HY.activate(conn, run_id)
    except LookupError as e:
        raise HTTPException(404, str(e)) from e
    except PermissionError as e:
        raise HTTPException(409, str(e)) from e


@router.post("/hybrid/rollback")
def rollback(conn: sqlite3.Connection = Depends(get_conn)):
    return HY.rollback(conn)


@router.get("/hybrid/compare")
def compare(runs: str, conn: sqlite3.Connection = Depends(get_conn)):
    """Development diagnostics on human-verified learning labels (not independent accuracy)."""
    ids = {f"run {r}": int(r) for r in runs.split(",") if r.strip().isdigit()}
    return {"results": HY.compare(conn, ids),
            "note": "Development diagnostic on human-verified learning labels; not independent accuracy."}
