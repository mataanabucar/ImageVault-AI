"""Persistence for autonomous learning (tables in schema v12). Every write is parameterized and batched."""
from __future__ import annotations

import json

from ..db.database import transaction, utcnow


def create_run(conn, config: dict, job_id: int | None = None) -> int:
    now = utcnow()
    with transaction(conn):
        cur = conn.execute("""INSERT INTO learning_runs(job_id,status,state,round,config_json,progress_json,created_at,
                              updated_at) VALUES (?,?,?,?,?,?,?,?)""",
                           (job_id, "running", "init", 0, json.dumps(config), json.dumps({}), now, now))
        return int(cur.lastrowid)


def update_run(conn, run_id: int, **fields) -> None:
    cols, vals = [], []
    for k, v in fields.items():
        cols.append(f"{k}=?")
        vals.append(json.dumps(v) if k.endswith("_json") else v)
    cols.append("updated_at=?")
    vals.append(utcnow())
    with transaction(conn):
        conn.execute(f"UPDATE learning_runs SET {','.join(cols)} WHERE id=?", (*vals, run_id))


def get_run(conn, run_id: int) -> dict | None:
    r = conn.execute("SELECT * FROM learning_runs WHERE id=?", (run_id,)).fetchone()
    return _run(r) if r else None


def _run(r) -> dict:
    d = dict(r)
    for k in ("config_json", "progress_json", "summary_json"):
        d[k[:-5]] = json.loads(d.pop(k) or "null")
    return d


def list_runs(conn, limit: int = 20) -> list[dict]:
    return [_run(r) for r in conn.execute("SELECT * FROM learning_runs ORDER BY id DESC LIMIT ?", (limit,))]


def content_hashes(conn, ids: list[int]) -> dict[int, str]:
    return {int(c): h for c, h in conn.execute(
        "SELECT id, blake3 FROM contents WHERE id IN (SELECT value FROM json_each(?))", (json.dumps(ids),))}


def save_teacher(conn, run_id: int, rnd: int, backend: dict, rows: list[dict]) -> dict[int, int]:
    """rows: {content_id, ok, label, raw, error, seconds, verification}. Returns content_id -> teacher_labels.id"""
    now = utcnow()
    hashes = content_hashes(conn, [r["content_id"] for r in rows])
    out = {}
    with transaction(conn):
        for r in rows:
            cur = conn.execute(
                """INSERT INTO teacher_labels(run_id,content_id,content_hash,round,backend,model,prompt_version,ok,
                   label_json,raw_text,error,seconds,verification_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (run_id, r["content_id"], hashes.get(r["content_id"]), rnd, backend["backend"], backend["model"],
                 backend["prompt_version"], int(r["ok"]), json.dumps(r["label"]) if r["label"] else None,
                 (r.get("raw") or "")[:4000], r.get("error"), r.get("seconds"),
                 json.dumps(r.get("verification")) if r.get("verification") else None, now))
            out[r["content_id"]] = int(cur.lastrowid)
    return out


def set_verification(conn, teacher_id: int, verification: dict) -> None:
    with transaction(conn):
        conn.execute("UPDATE teacher_labels SET verification_json=? WHERE id=?", (json.dumps(verification), teacher_id))


def teacher_rows(conn, run_id: int, rnd: int | None = None) -> list[dict]:
    q = "SELECT * FROM teacher_labels WHERE run_id=?" + (" AND round=?" if rnd is not None else "") + " ORDER BY id"
    out = []
    for r in conn.execute(q, (run_id, rnd) if rnd is not None else (run_id,)):
        d = dict(r)
        d["label"] = json.loads(d.pop("label_json") or "null")
        d["verification"] = json.loads(d.pop("verification_json") or "null")
        out.append(d)
    return out


def save_labels(conn, run_id: int, rnd: int, rows: list[dict]) -> None:
    now = utcnow()
    with transaction(conn):
        conn.executemany(
            """INSERT INTO learning_labels(run_id,content_id,round,provenance,status,root,node,attributes_json,
               excluded_fields_json,weight,agreement_json,reason,teacher_label_id,created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            [(run_id, r["content_id"], rnd, r["provenance"], r["status"], r.get("root"), r.get("node"),
              json.dumps(r.get("attributes") or {}), json.dumps(r.get("excluded") or []), r.get("weight", 0.0),
              json.dumps(r.get("agreement") or {}), r.get("reason"), r.get("teacher_label_id"), now) for r in rows])


def accepted_labels(conn, run_id: int | None = None) -> list[dict]:
    """Accepted provisional labels of a run, plus human-approved group labels from any run (people's decisions
    persist). Superseded rows are never returned."""
    rows = conn.execute(
        """SELECT * FROM learning_labels WHERE status='accepted' AND (run_id=? OR provenance='human_group')
           ORDER BY id""", (run_id,))
    out = {}
    for r in rows:
        d = dict(r)
        d["attributes"] = json.loads(d.pop("attributes_json") or "{}")
        out[d["content_id"]] = d            # latest accepted label per image wins
    return list(out.values())


def save_model(conn, *, run_id, rnd, target, algo, embedding_model, params, blob, training, metrics, status,
               decision) -> int:
    with transaction(conn):
        cur = conn.execute(
            """INSERT INTO learning_models(run_id,round,target,algo,embedding_model,params_json,blob,training_json,
               metrics_json,status,decision_json,created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_id, rnd, target, algo, embedding_model, json.dumps(params), blob, json.dumps(training),
             json.dumps(metrics), status, json.dumps(decision), utcnow()))
        return int(cur.lastrowid)


def set_model_status(conn, model_id: int, status: str, decision: dict | None = None) -> None:
    with transaction(conn):
        if decision is None:
            conn.execute("UPDATE learning_models SET status=? WHERE id=?", (status, model_id))
        else:
            conn.execute("UPDATE learning_models SET status=?, decision_json=? WHERE id=?",
                         (status, json.dumps(decision), model_id))


def models(conn, run_id: int | None = None, target: str | None = None) -> list[dict]:
    q, a = "SELECT id,run_id,round,target,algo,embedding_model,params_json,training_json,metrics_json,status," \
           "decision_json,created_at,activated_at,deactivated_at FROM learning_models WHERE 1=1", []
    if run_id is not None:
        q += " AND run_id=?"
        a.append(run_id)
    if target:
        q += " AND target=?"
        a.append(target)
    out = []
    for r in conn.execute(q + " ORDER BY id", a):
        d = dict(r)
        for k in ("params_json", "training_json", "metrics_json", "decision_json"):
            d[k[:-5]] = json.loads(d.pop(k) or "null")
        out.append(d)
    return out


def model_blob(conn, model_id: int) -> tuple[dict, bytes] | None:
    r = conn.execute("SELECT id,target,algo,embedding_model,params_json,blob,status FROM learning_models WHERE id=?",
                     (model_id,)).fetchone()
    if not r:
        return None
    return {"id": r[0], "target": r[1], "algo": r[2], "embedding_model": r[3], "params": json.loads(r[4]),
            "status": r[6]}, r[5]
