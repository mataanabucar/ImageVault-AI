"""Explicit activation / rollback of an experimental broad-domain classifier.

Activation is a person's decision (API ``POST /api/learning/models/{id}/activate``). It applies a *guarded
overlay* to automatic hierarchy rows only:

* only the broad domain (root) changes; a changed root is organized broad-only (no inferred subfolder);
* abstentions, trusted person conflicts and confident person detections keep the trusted result;
* human-confirmed labels keep precedence (ai/manual_decisions.py is unchanged and reads them first);
* the previous automatic result is kept inside ``result_json.learned_overlay`` for audit and rollback.

Because the overlay changes automatic ``content_categories`` rows, every archive library digest changes and a
previewed archive plan is refused as ``plan_stale`` until it is previewed again. Nothing is ever executed.
Rollback clears the active setting and re-evaluates from cached evidence (no image inference).
"""
from __future__ import annotations

import json

from ..db.database import transaction, utcnow
from . import classifiers as C
from . import data as LD
from . import evaluation as E
from . import store as S

ACTIVE_KEY = "learning_active_model"


def active_model_id(conn) -> int | None:
    r = conn.execute("SELECT value_json FROM settings WHERE key=?", (ACTIVE_KEY,)).fetchone()
    return (json.loads(r[0]) or {}).get("model_id") if r else None


def _overlay(conn, model_id: int) -> dict:
    from ..ai.hierarchy import NODES, ROOTS, ensure_taxonomy
    from .agent import library_predict
    got = S.model_blob(conn, model_id)
    if not got:
        raise ValueError("model not found")
    meta, blob = got
    model = C.loads(blob)
    spec = E.ModelSpec(**meta["params"]["spec"])
    ids, emb = LD.embeddings(conn, model=meta["embedding_model"])
    preds = LD.existing_predictions(conn)
    space = E.Space(ids, emb, {}, {c: p["root_scores"] for c, p in preds.items()})
    lib = library_predict(space, model, ids, list(ROOTS), spec, preds)
    nodes = ensure_taxonomy(conn)
    tax_ids = json.dumps(list(nodes.values()))
    changed = [(c, v) for c, v in lib.items() if v["root"] != v["trusted"] and v["root"] in NODES]
    now = utcnow()
    with transaction(conn):
        for cid, v in changed:
            row = conn.execute("SELECT root_key, sub_key, status, reason, result_json FROM hierarchy_results "
                               "WHERE content_id=?", (cid,)).fetchone()
            res = json.loads(row[4])
            res["learned_overlay"] = {"model_id": model_id, "previous": {"root": row[0], "sub": row[1],
                                      "status": row[2], "reason": row[3]}, "p": v["p"], "applied_at": now}
            res["root"], res["sub"], res["status"] = v["root"], None, "broad"
            reason = f"Experimental classifier #{model_id} (p={v['p']:.2f}); was {row[0] or 'Needs review'}"
            conn.execute("UPDATE hierarchy_results SET root_key=?, sub_key=NULL, status='broad', reason=?, "
                         "result_json=?, updated_at=? WHERE content_id=?",
                         (v["root"], reason, json.dumps(res, separators=(",", ":")), now, cid))
            conn.execute("""DELETE FROM content_categories WHERE source='hier' AND state='auto' AND content_id=?
                            AND category_id IN (SELECT value FROM json_each(?))""", (cid, tax_ids))
            conn.execute("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                            VALUES (?,?,?,'hier','auto',?) ON CONFLICT(content_id,category_id) DO NOTHING""",
                         (cid, nodes[v["root"]], v["p"], now))
    return {"changed": len(changed), "guards": {g: sum(v["guard"] == g for v in lib.values())
                                                for g in ("abstained", "person_conflict", "confident_person")}}


def activate(conn, model_id: int) -> dict:
    got = S.model_blob(conn, model_id)
    if not got:
        raise ValueError("model not found")
    meta, _ = got
    if meta["status"] not in ("retained", "candidate", "active", "retired"):
        raise ValueError("only a validated model (retained by its run) can be activated")
    if meta["status"] != "retained" and meta["status"] != "active":
        decision = conn.execute("SELECT decision_json FROM learning_models WHERE id=?", (model_id,)).fetchone()[0]
        if not (json.loads(decision or "{}").get("checks") or {}).get("person_safety", False):
            raise ValueError("model failed the person-safety check")
    previous = active_model_id(conn)
    if previous and previous != model_id:
        rollback(conn)
    from . import hybrid as HY
    if HY.active_run_id(conn):                    # one experimental overlay at a time
        with transaction(conn):
            conn.execute("DELETE FROM settings WHERE key=?", (HY.ACTIVE_KEY,))
            conn.execute("UPDATE hybrid_runs SET status='rolled_back', deactivated_at=? WHERE status='active'",
                         (utcnow(),))
    from ..ai import hierarchy as H
    H.evaluate(conn, need_model=False)            # clean trusted rows first (cached evidence only)
    now = utcnow()
    with transaction(conn):
        conn.execute("INSERT OR REPLACE INTO settings(key,value_json) VALUES (?,?)",
                     (ACTIVE_KEY, json.dumps({"model_id": model_id, "activated_at": now})))
        conn.execute("UPDATE learning_models SET status='active', activated_at=?, deactivated_at=NULL WHERE id=?",
                     (now, model_id))
    result = _overlay(conn, model_id)
    return {"active": model_id, "previous": previous, **result, "archive_previews": "stale (preview again)"}


def rollback(conn) -> dict:
    mid = active_model_id(conn)
    now = utcnow()
    with transaction(conn):
        conn.execute("DELETE FROM settings WHERE key=?", (ACTIVE_KEY,))
        if mid:
            conn.execute("UPDATE learning_models SET status='retired', deactivated_at=? WHERE id=?", (now, mid))
    from ..ai import hierarchy as H
    H.evaluate(conn, need_model=False)            # rewrites every automatic row from cached evidence
    return {"rolled_back": mid, "active": None}


def reapply_if_active(conn, content_ids=None) -> dict | None:
    """Hook called at the end of hierarchy.evaluate: an active overlay survives re-evaluation."""
    mid = active_model_id(conn)
    if not mid:
        return None
    try:
        return _overlay(conn, mid)
    except Exception:   # a broken model must never break re-evaluation; trusted rows stay as written
        return None
