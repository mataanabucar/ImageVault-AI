"""v0.5.0 experimental Autonomous Learning Center API (lead-owned)."""
from __future__ import annotations

import json
import sqlite3
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from ...learning import activation as ACT
from ...learning import agent as AG
from ...learning import data as LD
from ...learning import groups as GR
from ...learning import store as S
from ..deps import get_conn, settings_dep

router = APIRouter()


class Scope(BaseModel):
    kind: Literal["library", "sources", "new", "needs_review", "domains", "conflicts", "ids"] = "library"
    source_ids: list[int] = Field(default_factory=list)
    folder: Optional[str] = None
    domains: list[str] = Field(default_factory=list)
    content_ids: list[int] = Field(default_factory=list, max_length=5000)


class Budgets(BaseModel):
    max_images: int = Field(500, ge=1, le=5000)
    max_rounds: int = Field(3, ge=1, le=10)
    max_runtime_s: int = Field(3 * 3600, ge=60, le=48 * 3600)
    ram_mb: int = Field(12000, ge=1000, le=64000)
    vram_mb: int = Field(7000, ge=1000, le=48000)


class Teacher(BaseModel):
    backend: Literal["transformers", "llama.cpp"] = "transformers"
    model: str = "Qwen/Qwen3-VL-2B-Instruct"
    url: Optional[str] = None
    batch: int = Field(8, ge=1, le=16)


class RunRequest(BaseModel):
    scope: Scope = Field(default_factory=Scope)
    strategy: Literal["fast", "balanced", "deep"] = "balanced"
    teacher: Teacher = Field(default_factory=Teacher)
    budgets: Budgets = Field(default_factory=Budgets)
    involvement: Literal["minimal", "balanced", "careful"] = "balanced"


class GroupApproval(BaseModel):
    members: list[int] = Field(min_length=1, max_length=500)
    node: str
    attributes: dict[str, str] = Field(default_factory=dict)
    exceptions: list[int] = Field(default_factory=list)


def _teachers(settings) -> list[dict]:
    hub = settings.models_dir / "hf" / "hub"
    out = [{"backend": "transformers", "model": "Qwen/Qwen3-VL-2B-Instruct",
            "available": (hub / "models--Qwen--Qwen3-VL-2B-Instruct").is_dir(), "local": True,
            "note": "In-process FP16 on CUDA; batched; JSON validated (no grammar constraint)."}]
    import os
    from pathlib import Path
    extra = os.environ.get("IMAGEVAULT_TEACHER_HF")
    has4b = (hub / "models--Qwen--Qwen3-VL-4B-Instruct").is_dir() or bool(
        extra and (Path(extra) / "models--Qwen--Qwen3-VL-4B-Instruct").is_dir())
    out.append({"backend": "transformers", "model": "Qwen/Qwen3-VL-4B-Instruct", "available": has4b, "local": True,
                "note": "In-process; language model quantized to int8 (W8A8, pure PyTorch) to fit 8 GB. About 8 s per "
                        "image; 22/38 on the development benchmark."})
    url = "http://127.0.0.1:8791"
    up = False
    try:
        import httpx
        up = httpx.get(url + "/health", timeout=0.5).status_code == 200      # /health needs no key
    except Exception:  # noqa: BLE001
        pass
    out.append({"backend": "llama.cpp", "model": "Qwen3-VL-4B-Instruct-Q4_K_M", "url": url, "available": up,
                "local": True, "recommended": True,
                "note": "Separate llama-server process on loopback (tools/start_teacher_server.ps1); grammar-constrained "
                        "JSON; about 1.7 s per image with 4 parallel slots; 25/38 on the development benchmark. "
                        "ImageVault never launches it."})
    return out


@router.get("/learning/status")
def status(conn: sqlite3.Connection = Depends(get_conn), settings=Depends(settings_dep)):
    ids, emb = LD.embeddings(conn)
    prot = LD.protected_ids(conn, ids, emb)
    humans = LD.human_labels(conn)
    pending = conn.execute("SELECT count(*) FROM learning_labels WHERE status='pending'").fetchone()[0]
    active = ACT.active_model_id(conn)
    return {"active_model": active, "teachers": _teachers(settings), "images": len(ids),
            "protected": len(prot), "human_anchors": len([h for h in humans if h.content_id not in prot]),
            "pending_review": pending, "runs": S.list_runs(conn, 10),
            "strategies": {k: {kk: vv for kk, vv in v.items() if kk != "algos"} | {"algos": [a for a, _ in v["algos"]]}
                           for k, v in AG.STRATEGIES.items()},
            "defaults": AG.DEFAULTS,
            "note": "Experimental. Teacher labels are provisional and never count as human-verified. Held-out "
                    "evaluation images and their duplicates are excluded from every autonomous step."}


@router.post("/learning/runs")
def start_run(req: RunRequest, conn: sqlite3.Connection = Depends(get_conn)):
    from ...jobs.runner import get_runner
    cfg = AG.config_with_defaults(json.loads(req.model_dump_json()))
    if cfg["teacher"]["backend"] == "llama.cpp":
        url = cfg["teacher"].get("url") or "http://127.0.0.1:8791"
        if not url.startswith(("http://127.0.0.1", "http://localhost")):
            raise HTTPException(422, "The teacher server must be local (loopback).")
        cfg["teacher"]["url"] = url
    running = conn.execute("SELECT id FROM learning_runs WHERE status='running'").fetchone()
    if running:
        job = conn.execute("SELECT j.state FROM learning_runs r LEFT JOIN jobs j ON j.id=r.job_id WHERE r.id=?",
                           (running[0],)).fetchone()
        if job and job[0] in ("queued", "running", "paused"):
            raise HTTPException(409, f"Learning run {running[0]} is still active.")
    run_id = S.create_run(conn, cfg)
    job_id = get_runner().submit("autolearn", {"config": cfg, "run_id": run_id})
    S.update_run(conn, run_id, job_id=job_id)
    return {"run_id": run_id, "job_id": job_id}


@router.get("/learning/runs")
def runs(conn: sqlite3.Connection = Depends(get_conn)):
    return {"runs": S.list_runs(conn, 50)}


@router.get("/learning/runs/{run_id}")
def run_detail(run_id: int, conn: sqlite3.Connection = Depends(get_conn)):
    r = S.get_run(conn, run_id)
    if not r:
        raise HTTPException(404, "Run not found")
    row = conn.execute("SELECT id,state,stage,progress_done,progress_total,message FROM jobs WHERE id=?",
                       (r["job_id"],)).fetchone() if r["job_id"] else None
    job = None if row is None else {"id": row[0], "state": row[1], "progress_json": {
        "stage": row[2], "done": row[3], "total": row[4], "message": row[5]}}
    counts = {f"{p}:{s}": n for p, s, n in conn.execute(
        "SELECT provenance,status,count(*) FROM learning_labels WHERE run_id=? GROUP BY 1,2", (run_id,))}
    rounds = {rnd: n for rnd, n in conn.execute(
        "SELECT round,count(*) FROM teacher_labels WHERE run_id=? GROUP BY 1", (run_id,))}
    return {**r, "job": job, "label_counts": counts, "teacher_by_round": rounds,
            "models": S.models(conn, run_id)}


@router.get("/learning/runs/{run_id}/labels")
def run_labels(run_id: int, provenance: Optional[str] = None, status_: Optional[str] = Query(None, alias="status"),
               limit: int = Query(60, ge=1, le=500), offset: int = Query(0, ge=0),
               conn: sqlite3.Connection = Depends(get_conn)):
    q = """SELECT l.id,l.content_id,l.round,l.provenance,l.status,l.root,l.node,l.weight,l.reason,l.agreement_json,
                  t.label_json,t.model,t.prompt_version FROM learning_labels l
           LEFT JOIN teacher_labels t ON t.id=l.teacher_label_id WHERE l.run_id=?"""
    args: list = [run_id]
    if provenance:
        q += " AND l.provenance=?"
        args.append(provenance)
    if status_:
        q += " AND l.status=?"
        args.append(status_)
    total = conn.execute(f"SELECT count(*) FROM ({q})", args).fetchone()[0]
    items = []
    for r in conn.execute(q + " ORDER BY l.id LIMIT ? OFFSET ?", (*args, limit, offset)):
        d = dict(r)
        d["agreement"] = json.loads(d.pop("agreement_json") or "{}")
        d["teacher"] = json.loads(d.pop("label_json") or "null")
        d["thumb_url"] = f"/api/thumbs/{d['content_id']}"
        items.append(d)
    return {"total": total, "items": items}


@router.get("/learning/queue")
def queue(limit: int = Query(100, ge=1, le=500), conn: sqlite3.Connection = Depends(get_conn)):
    """Issues that need human judgment (the job never stops for them)."""
    rows = conn.execute("""SELECT l.id,l.run_id,l.content_id,l.root,l.node,l.reason,l.agreement_json FROM learning_labels l
                           WHERE l.status='pending' AND l.id IN (SELECT max(id) FROM learning_labels GROUP BY content_id)
                           ORDER BY l.id DESC LIMIT ?""", (limit,)).fetchall()
    by_reason: dict[str, int] = {}
    items = []
    for r in rows:
        d = dict(r)
        d["agreement"] = json.loads(d.pop("agreement_json") or "{}")
        d["thumb_url"] = f"/api/thumbs/{d['content_id']}"
        by_reason[d["reason"]] = by_reason.get(d["reason"], 0) + 1
        items.append(d)
    return {"items": items, "by_reason": by_reason}


@router.get("/learning/models")
def models(conn: sqlite3.Connection = Depends(get_conn)):
    return {"models": S.models(conn), "active": ACT.active_model_id(conn)}


@router.get("/learning/models/{model_id}")
def model_detail(model_id: int, conn: sqlite3.Connection = Depends(get_conn)):
    m = next((x for x in S.models(conn) if x["id"] == model_id), None)
    if not m:
        raise HTTPException(404, "Model not found")
    return m


@router.post("/learning/models/{model_id}/activate")
def activate(model_id: int, conn: sqlite3.Connection = Depends(get_conn)):
    try:
        return ACT.activate(conn, model_id)
    except ValueError as e:
        raise HTTPException(409, str(e)) from e


@router.post("/learning/rollback")
def rollback(conn: sqlite3.Connection = Depends(get_conn)):
    return ACT.rollback(conn)


@router.get("/learning/groups")
def groups(sim: float = Query(GR.GROUP_SIM, ge=0.7, le=0.99), limit: int = Query(30, ge=1, le=200),
           conn: sqlite3.Connection = Depends(get_conn)):
    return GR.suggestions(conn, sim=sim, limit=limit)


@router.post("/learning/groups/approve")
def approve_group(req: GroupApproval, conn: sqlite3.Connection = Depends(get_conn)):
    try:
        return GR.approve(conn, req.members, req.node, req.attributes, req.exceptions)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
