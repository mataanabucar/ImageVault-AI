"""v0.5.0 hybrid vision intelligence: deterministic resolution, strict person rules, human precedence, the
observation cache and its invalidation, the resumable 'hybrid' job with budgets and memory enforcement,
group review, guarded activation / rollback. A fake vision model; synthetic embeddings only."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from imagevault.jobs.context import JobCancelled, NullJobContext
from imagevault.learning import hybrid as HY
from imagevault.learning import methods as M
from imagevault.learning import teacher as T

from test_v050_autolearn import slib, tlabel  # noqa: F401  (fixture)


def ob(method, broad, node=None, ok=True, res=448, person="none", kind=None, conf="high"):
    o = {"method": method, "resolution": res, "image_source": "thumbnail", "ok": ok, "broad": broad,
         "node": node or broad, "attributes": {"person_presence": person}, "self_reported_confidence": conf}
    if kind:
        o["image_kind"] = kind
    return o


def pred(root, status="broad", node=None, people=0, pscore=0.0, conflict=False, cand=None, ocr=""):
    return {"root": root, "sub": None, "node": node or root or "review", "status": status,
            "people_count": people, "person_score": pscore, "person_conflict": conflict,
            "root_candidate": cand, "root_scores": {}, "ocr": ocr, "faces": 0}


K = HY._key


# ----------------------------------------------------------------------------- resolution
def test_agreement_confirms_and_refines_broad_only():
    r = HY.resolve(pred("personal"), {K("staged", 448): ob("staged", "personal", "personal/family")})
    assert r["decision"] == "refine" and r["proposed_node"] == "personal/family"
    r = HY.resolve(pred("personal", status="specific", node="personal/portrait"),
                   {K("staged", 448): ob("staged", "personal", "personal/family")})
    assert r["decision"] == "confirm" and r["proposed_node"] == "personal/portrait"


def test_abstention_filled_only_when_independent_passes_agree():
    obs = {K("staged", 448): ob("staged", "screens", "screens/screenshot", kind="screenshot")}
    r = HY.resolve(pred(None, status="ambiguous", ocr="Settings"), obs)
    assert r["decision"] == "unresolved" and r["proposed_node"] is None and r["candidate_node"] == "screens/screenshot"
    obs[K("focused", 448)] = ob("focused", "screens", "screens/screenshot")
    r = HY.resolve(pred(None, status="ambiguous", ocr="Settings"), obs)
    assert r["decision"] == "fill" and r["proposed_node"] == "screens/screenshot"
    obs[K("focused", 448)] = ob("focused", "documents", "documents/scan")
    assert HY.resolve(pred(None, status="ambiguous", ocr="x"), obs)["decision"] == "unresolved"


def test_correction_needs_both_passes_and_a_consistent_forced_choice():
    base = {K("staged", 448): ob("staged", "food"), K("focused", 448): ob("focused", "food")}
    p = pred("products")
    assert HY.resolve(p, base)["decision"] == "unresolved"                       # no verification yet
    v = dict(base)
    v[K("verify_pair:food|products", 448)] = {"method": "verify_pair:food|products", "ok": True,
                                              "winner": "food", "consistent": True}
    r = HY.resolve(p, v)
    assert r["decision"] == "correct" and r["proposed_node"] == "food"
    v[K("verify_pair:food|products", 448)].update(winner="products")
    assert HY.resolve(p, v)["decision"] == "unresolved"
    v[K("verify_pair:food|products", 448)].update(winner=None, consistent=False)
    assert HY.resolve(p, v)["decision"] == "unresolved"


def test_self_reported_confidence_never_changes_the_outcome():
    for conf in ("high", "medium", "low"):
        r = HY.resolve(pred(None, status="ambiguous"), {K("staged", 448): ob("staged", "food", conf=conf),
                                                        K("focused", 448): ob("focused", "food", conf=conf)})
        assert r["decision"] == "fill"


def test_strict_person_rules_are_never_overridden():
    obs = {K("staged", 448): ob("staged", "textures"), K("focused", 448): ob("focused", "textures"),
           K("verify_pair:personal|textures", 448): {"method": "verify_pair", "ok": True, "winner": "textures",
                                                     "consistent": True}}
    r = HY.resolve(pred("personal", people=1, pscore=0.95), obs)
    assert r["decision"] == "blocked" and r["proposed_node"] == "personal"
    r = HY.resolve(pred("personal", conflict=True), obs)
    assert r["decision"] == "blocked"
    obs[K("verify_person", 448)] = {"method": "verify_person", "ok": True, "answer": "yes"}
    assert HY.resolve(pred("personal"), obs)["decision"] == "blocked"


def test_human_reference_conflict_and_other_domain_abstain():
    obs = {K("staged", 448): ob("staged", "food"), K("focused", 448): ob("focused", "food")}
    ref = {"content_id": 9, "node": "products", "sim": 0.97}
    assert HY.resolve(pred(None, status="ambiguous"), obs, ref=ref)["decision"] == "unresolved"
    assert HY.resolve(pred("products"), {K("staged", 448): ob("staged", "other")})["decision"] == "keep"
    assert HY.resolve(pred("products"), {K("staged", 448): ob("staged", None, ok=False)})["decision"] == "keep"


def test_hires_observation_takes_precedence_when_valid():
    obs = {K("staged", 448): ob("staged", "textures"), K("staged", 1024): ob("staged", "food", res=1024),
           K("focused", 448): ob("focused", "food")}
    assert HY.primary(obs)["resolution"] == 1024
    assert HY.resolve(pred(None, status="ambiguous"), obs)["decision"] == "fill"


def test_escalation_reasons():
    assert HY.escalation_reason(pred(None, status="ambiguous")) == "trusted classifier abstained"
    assert HY.escalation_reason(pred("personal", conflict=True)) == "conflicting person evidence"
    assert HY.escalation_reason(pred("personal", status="broad")).startswith("broad only")
    assert HY.escalation_reason(pred("personal", status="specific", node="personal/family")) is None


# ----------------------------------------------------------------------------- the job (fake vision model)
@pytest.fixture
def fake(monkeypatch, slib):  # noqa: F811
    """Vision model that sees the truth, except image 11 (wrong) and image 7 ('texture' despite a confident
    person detection). Counts calls."""
    settings, conn, _, truth = slib
    calls = {"staged": 0, "focused": 0, "pair": 0, "person": 0}
    monkeypatch.setattr(T, "thumb_jpeg", lambda path, max_side=448: Path(path).stem.encode())

    def see(image):
        cid = int(image.decode())
        broad = truth[cid]
        if cid == 11:
            broad = "screens" if truth[cid] != "screens" else "textures"
        if cid == 7:
            broad = "textures"
        return tlabel(broad, person="single" if broad == "personal" else "none",
                      repr_="real_person" if broad == "personal" else "none")

    def staged(be, image, **_):
        calls["staged"] += 1
        return see(image), {"stage1": {"alternative": "screens"}}

    def focused(be, image, **_):
        calls["focused"] += 1
        return see(image), {"kind": "camera_photo"}

    def vpair(be, image, a, b):
        calls["pair"] += 1
        mine = see(image)["destination"]
        return {"winner": mine if mine in (a, b) else None, "consistent": mine in (a, b), "answers": []}

    def vperson(be, image):
        calls["person"] += 1
        return {"answer": "yes" if int(image.decode()) == 7 else "no"}
    monkeypatch.setitem(M.METHODS, "staged", staged)
    monkeypatch.setitem(M.METHODS, "focused", focused)
    monkeypatch.setattr(T, "verify_pair", vpair)
    monkeypatch.setattr(T, "verify_person", vperson)
    monkeypatch.setattr(HY, "server_info", lambda be: {"slots": 2, "runtime": "fake-runtime", "model_path": None})
    return settings, conn, truth, calls


def _run(settings, conn, cfg, run_id=None, ctx=None):
    ctx = ctx or NullJobContext(settings.db_path)
    a = HY.HybridAgent(conn, ctx, settings.data_dir, {"hires": False, **cfg}, run_id=run_id)
    return a, a.run()


def _hier(conn):
    return conn.execute("SELECT content_id, root_key, sub_key, status, result_json FROM hierarchy_results "
                        "ORDER BY 1").fetchall()


def test_deep_run_proposes_without_touching_trusted_rows_or_labels(fake):
    settings, conn, truth, calls = fake
    hier = _hier(conn)
    calib = conn.execute("SELECT * FROM calibration_items ORDER BY 1").fetchall()
    a, summary = _run(settings, conn, {"mode": "deep", "budgets": {"max_images": 100}})
    rows = {r[0]: r[1:] for r in conn.execute("SELECT content_id, decision, proposed_node, evidence_json "
                                              "FROM hybrid_proposals WHERE run_id=?", (a.run_id,))}
    assert not {57, 58, 59, 60} & set(rows)                      # protected: held-out, dup group, near-dup
    assert rows[7][0] == "blocked"                               # confident person never overridden
    assert json.loads(rows[1][2])["human_node"] == truth[1]      # human decision recorded, not changed
    fills = [c for c, r in rows.items() if r[0] == "fill"]
    assert fills and all(rows[c][1] == truth[c] for c in fills if c not in (7, 11))
    corrected = [c for c, r in rows.items() if r[0] == "correct"]
    assert corrected and all(rows[c][1] == truth[c] for c in corrected)
    assert _hier(conn) == hier                                   # trusted classifier untouched
    assert conn.execute("SELECT * FROM calibration_items ORDER BY 1").fetchall() == calib
    assert HY.active_run_id(conn) is None and summary["never_activated_automatically"]
    assert HY.get_run(conn, a.run_id)["status"] == "completed"
    n = conn.execute("SELECT count(DISTINCT content_hash) FROM visual_observations WHERE method='staged'").fetchone()[0]
    assert n == len(rows)


def test_cached_observations_are_reused_and_invalidated_only_by_relevant_inputs(fake, monkeypatch):
    settings, conn, truth, calls = fake
    _run(settings, conn, {"mode": "deep"})
    first = dict(calls)
    # trusted classifier changes (rules / taxonomy): no new vision calls, proposals recomputed
    conn.execute("UPDATE hierarchy_results SET root_key='screens', status='broad' WHERE content_id=15")
    conn.commit()
    a, _ = _run(settings, conn, {"mode": "deep"})
    assert calls["staged"] == first["staged"] and calls["focused"] == first["focused"]
    # only the image whose trusted destination changed needs a new forced choice (its options changed)
    assert a.progress["analyzed"] <= 1 and a.progress["cached"] >= a.progress["selected"] - 1
    # content changed (new hash): only that image is analysed again
    conn.execute("UPDATE contents SET blake3=? WHERE id=12", ("f" * 64,))
    conn.commit()
    _run(settings, conn, {"mode": "deep"})
    assert calls["staged"] == first["staged"] + 1
    # method / prompt version changed: everything is analysed again
    monkeypatch.setattr(M, "METHODS_VERSION", "methods-test")
    _run(settings, conn, {"mode": "deep"})
    assert calls["staged"] == 2 * first["staged"] + 1


def test_balanced_escalates_only_uncertain_or_conflicting_results(fake):
    settings, conn, truth, calls = fake
    conn.execute("UPDATE hierarchy_results SET status='specific', sub_key=NULL WHERE content_id % 5 <> 0")
    conn.commit()
    a, s = _run(settings, conn, {"mode": "balanced"})
    escal = {r[0] for r in conn.execute("SELECT content_id FROM hierarchy_results WHERE status='ambiguous'")}
    analysed = {r[0] for r in conn.execute("SELECT content_id FROM hybrid_proposals WHERE run_id=? AND passes>0",
                                           (a.run_id,))}
    assert analysed and analysed <= escal | {7}
    kept = conn.execute("SELECT count(*) FROM hybrid_proposals WHERE run_id=? AND decision='keep' AND passes=0",
                        (a.run_id,)).fetchone()[0]
    assert kept > 0


def test_fast_mode_makes_no_vision_calls(fake):
    settings, conn, truth, calls = fake
    a, s = _run(settings, conn, {"mode": "fast"})
    assert sum(calls.values()) == 0 and s["decisions"] == {"keep": s["images"]}


def test_image_and_verification_budgets(fake):
    settings, conn, truth, calls = fake
    a, s = _run(settings, conn, {"mode": "deep", "budgets": {"max_images": 10, "max_verifications": 0}})
    assert a.progress["selected"] == 10 and calls["staged"] == 10
    assert calls["pair"] == 0 and calls["person"] == 0


def test_memory_pressure_reduces_parallelism_then_stops_safely(fake, monkeypatch):
    settings, conn, truth, calls = fake
    seq = iter([{"available_mb": 900}, {"available_mb": 900}, {"available_mb": 900}] + [{"available_mb": 900}] * 50)
    monkeypatch.setattr(HY.Resources, "sample", lambda self: next(seq))
    a, s = _run(settings, conn, {"mode": "deep", "parallel": 2, "chunk": 4,
                                 "budgets": {"min_free_ram_mb": 1000}})
    assert s["stop_reason"] == "memory_pressure"
    assert HY.get_run(conn, a.run_id)["status"] == "stopped"
    with pytest.raises(PermissionError):
        HY.activate(conn, a.run_id)
    r = HY.Resources({"ram_mb": 1000, "vram_mb": 9000, "min_free_ram_mb": 100})
    assert r.workers({"llama_ws_mb": 900, "self_rss_mb": 200, "available_mb": 5000}, 2, 4)[1] == "ram_budget"
    assert r.workers({"gpu_used_mb": 9500, "available_mb": 5000}, 2, 4)[1] == "vram_budget"
    assert r.workers({"available_mb": 50}, 4, 4) == (2, None)
    assert r.workers({"available_mb": 5000}, 2, 4) == (3, None)


def test_cancelled_run_is_resumable_and_cannot_be_activated(fake):
    settings, conn, truth, calls = fake

    class Ctx(NullJobContext):
        n = 0

        def check(self):
            Ctx.n += 1
            if Ctx.n == 3:
                raise JobCancelled()
    with pytest.raises(JobCancelled):
        _run(settings, conn, {"mode": "deep", "chunk": 8}, ctx=Ctx(settings.db_path))
    rid = conn.execute("SELECT max(id) FROM hybrid_runs").fetchone()[0]
    HY.update_run(conn, rid, status="cancelled")
    with pytest.raises(PermissionError):
        HY.activate(conn, rid)
    before = calls["staged"]
    a, s = _run(settings, conn, {"mode": "deep", "chunk": 8}, run_id=rid)      # resume: done images skipped
    assert s["stop_reason"] == "completed" and calls["staged"] - before < a.progress["selected"]


def test_run_whose_job_was_cancelled_after_the_last_image_cannot_be_activated(fake):
    """Race found in browser validation: the cancel lands after the final chunk, so the run row says 'completed'
    but the job is 'cancelled'. Interrupted jobs must never activate."""
    settings, conn, truth, calls = fake
    _run(settings, conn, {"mode": "deep"})
    rid = conn.execute("SELECT max(id) FROM hybrid_runs").fetchone()[0]
    conn.execute("INSERT INTO jobs(id,kind,state,params_json,created_at) VALUES (77,'hybrid','cancelled','{}','2026')")
    conn.execute("UPDATE hybrid_runs SET job_id=77 WHERE id=?", (rid,))
    conn.commit()
    assert HY.get_run(conn, rid)["status"] == "completed"
    with pytest.raises(PermissionError, match="cancelled"):
        HY.activate(conn, rid)
    assert HY.active_run_id(conn) is None
    conn.execute("UPDATE jobs SET state='completed' WHERE id=77")
    conn.commit()
    assert HY.activation_block(conn, HY.get_run(conn, rid)) is None


# ----------------------------------------------------------------------------- review and activation
def test_group_review_records_group_decisions_and_never_touches_humans(fake):
    settings, conn, truth, calls = fake
    a, _ = _run(settings, conn, {"mode": "deep"})
    g = HY.review_groups(conn, a.run_id)
    assert g["groups"] and "not duplication" in g["note"]
    grp = g["groups"][0]
    exc = grp["members"][:1]
    out = HY.review(conn, a.run_id, grp["members"] + [1], "approve", exclude=exc, group_id=grp["id"])
    states = dict(conn.execute("SELECT content_id, review_state FROM hybrid_proposals WHERE run_id=?", (a.run_id,)))
    assert states[exc[0]] == "excluded" and all(states[c] == "approved" for c in grp["members"][1:])
    assert states[1] == "auto"                                   # human-labelled image untouched
    info = json.loads(conn.execute("SELECT review_json FROM hybrid_proposals WHERE run_id=? AND content_id=?",
                                   (a.run_id, grp["members"][1])).fetchone()[0])
    assert info["individually_inspected"] is False and out["updated"] == len(grp["members"])
    with pytest.raises(ValueError):
        HY.review(conn, a.run_id, grp["members"], "correct", node="not-a-node")


def test_activation_applies_proposals_respects_humans_and_rolls_back(hlib):  # noqa: F811
    from imagevault.ai import hierarchy as H
    from imagevault.learning import activation as LA
    from test_v050_autolearn import _store_model
    _, conn, _ = hlib
    H.evaluate(conn)
    H.save_label(conn, [5], {"node": "nature"})                  # human decision
    H.evaluate(conn)
    snap = lambda: conn.execute("SELECT content_id,root_key,sub_key,status FROM hierarchy_results ORDER BY 1").fetchall()  # noqa: E731
    cats = lambda: conn.execute("SELECT content_id,category_id,source,state FROM content_categories "  # noqa: E731
                                "WHERE source='hier' ORDER BY 1,2").fetchall()
    before, before_cats = snap(), cats()
    ids = [r[0] for r in before][:4] + [5]
    rid = HY.create_run(conn, HY.config_with_defaults({"mode": "deep"}))
    rows = []
    for c in ids:
        rows.append((c, {"node": dict((r[0], r[1]) for r in before)[c], "status": "broad"},
                     {"decision": "correct", "proposed_node": "food/" + "x" if False else "food",
                      "teacher_node": "food", "evidence": {"human_node": None}}, 3))
    HY.save_proposals(conn, rid, rows)
    conn.commit()
    with pytest.raises(PermissionError):
        HY.activate(conn, rid)                                   # still 'running'
    HY.update_run(conn, rid, status="completed")
    mid = _store_model(conn)
    LA.activate(conn, mid)                                       # another overlay is active: replaced
    out = HY.activate(conn, rid)
    assert LA.active_model_id(conn) is None and HY.active_run_id(conn) == rid
    after = dict((r[0], r[1]) for r in snap())
    assert out["changed"] == len(ids) - 1 and after[5] != "food"  # human decision wins at activation time
    assert all(after[c] == "food" for c in ids if c != 5)
    assert cats() != before_cats                                 # archive digest inputs change -> plans stale
    res = json.loads(conn.execute("SELECT result_json FROM hierarchy_results WHERE content_id=?", (ids[0],))
                     .fetchone()[0])
    assert res["hybrid_overlay"]["run_id"] == rid
    H.evaluate(conn)                                             # overlay survives re-evaluation
    assert dict((r[0], r[1]) for r in snap())[ids[0]] == "food"
    HY.rollback(conn)
    assert HY.active_run_id(conn) is None and snap() == before and cats() == before_cats
    assert HY.get_run(conn, rid)["status"] == "rolled_back"


from test_v040_hierarchy import hlib  # noqa: E402,F401
from test_v031_rules_service import lib  # noqa: E402,F401


def test_api_modes_loopback_and_teacher_availability(fake, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from imagevault.api.routes import hybrid as route
    settings, conn, truth, calls = fake
    app = FastAPI()
    app.include_router(route.router, prefix="/api")
    submitted = []

    class Runner:
        def submit(self, kind, params):
            submitted.append((kind, params))
            return 1
    monkeypatch.setattr("imagevault.jobs.runner.get_runner", lambda: Runner())
    conn.execute("INSERT INTO jobs(id,kind,state,params_json,created_at) VALUES (1,'hybrid','queued','{}','2026')")
    conn.commit()
    monkeypatch.setattr(route, "_teacher_status", lambda url=route.TEACHER_URL: {"available": False})
    with TestClient(app) as c:
        assert c.post("/api/hybrid/runs", json={"teacher_url": "http://10.0.0.2:8791"}).status_code == 422
        r = c.post("/api/hybrid/runs", json={"mode": "deep"})
        assert r.status_code == 409 and "start_teacher_server" in r.json()["detail"]
        r = c.post("/api/hybrid/runs", json={"mode": "fast"})
        assert r.status_code == 200 and submitted[0][0] == "hybrid"
        rid = r.json()["run_id"]
        st = c.get("/api/hybrid/status").json()
        assert st["active_run"] is None and st["runs"][0]["id"] == rid
        assert c.post(f"/api/hybrid/runs/{rid}/activate").status_code == 409     # not completed
        a, _ = _run(settings, conn, {"mode": "deep"})
        d = c.get(f"/api/hybrid/runs/{a.run_id}").json()
        assert d["activatable"] and d["counts"]["images"] > 0
        p = c.get(f"/api/hybrid/runs/{a.run_id}/proposals", params={"changed_only": True}).json()
        assert p["total"] > 0 and all(i["decision"] in ("fill", "correct", "refine") for i in p["items"])
        pv = c.get(f"/api/hybrid/runs/{a.run_id}/preview").json()
        assert pv["changed"] >= p["total"] - 1 and pv["tree"]
        cmp = c.get("/api/hybrid/compare", params={"runs": str(a.run_id)}).json()["results"]
        assert cmp[f"run {a.run_id}"]["hybrid"]["n"] > 0
