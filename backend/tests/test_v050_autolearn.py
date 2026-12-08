"""v0.5.0 experimental autonomous learning: teacher validation, acceptance rules, classifiers, grouped
validation, protected data, the resumable job with a replay teacher, group calibration and activation.
Synthetic embeddings only (no GPU, no model downloads, no source images)."""
from __future__ import annotations

import json
from contextlib import closing

import numpy as np
import pytest

from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, init_db, utcnow
from imagevault.jobs.context import JobCancelled, NullJobContext
from imagevault.learning import acceptance as A
from imagevault.learning import agent as AG
from imagevault.learning import classifiers as C
from imagevault.learning import data as LD
from imagevault.learning import evaluation as E
from imagevault.learning import groups as GR
from imagevault.learning import store as S
from imagevault.learning import teacher as T

D = 32
MODEL = "google/siglip2-base-patch16-224"
CLASSES = {"screens": 0, "textures": 1, "personal": 2}


def tlabel(broad, spec=None, conf="high", person="none", repr_="none", **attrs):
    obj = {"visible_content": "x", "evidence": ["e"], "broad_domain": broad, "specific_category": spec or "none",
           "confidence": conf, "person_presence": person, "human_representation": repr_,
           "composition": "other_photo", "environment": "indoors", "image_origin": "camera_photo",
           "text_presence": "none", "garment_visible": "no", "dye_pattern": "not_applicable", "garment_type": "none",
           "uncertain_fields": [], "not_applicable_fields": ["dye_pattern"], "alternatives": []}
    obj.update(attrs)
    lab, err = T.validate(obj)
    assert err is None, err
    return lab


# ----------------------------------------------------------------------------- teacher output
def test_validate_closed_vocabulary_and_destination():
    lab = tlabel("art", "templates", person="none", repr_="garment_silhouette_or_mask")
    assert lab["destination"] == "art/templates"
    bad, err = T.validate({"broad_domain": "brand_x"})
    assert bad is None and "broad_domain" in err                       # never guessed
    odd, _ = T.validate({"broad_domain": "screens", "specific_category": "templates", "person_presence": "lots",
                         "evidence": "One. Two."})
    assert odd["destination"] == "screens"                              # child of another root is dropped
    assert odd["attributes"]["person_presence"] is None and "person_presence" in odd["uncertain_fields"]
    assert odd["evidence"] == ["One.", "Two."]


def test_parse_json_accepts_fences_and_trailing_commas():
    obj, repaired = T.parse_json('```json\n{"a": [1, 2,],}\n```')
    assert obj == {"a": [1, 2]} and repaired
    assert T.parse_json("no json here") == (None, False)


def test_schema_and_prompt_never_ask_for_unverifiable_facts():
    text = T.system_prompt().lower()
    assert "do not guess brands" in text and "not how it was made" in text
    assert set(T.json_schema()["properties"]["broad_domain"]["enum"]) == set(T.DOMAINS)


def test_human_vocabulary_mapping():
    h = T.to_human_vocab(tlabel("people_apparel", "catalog", person="single", repr_="real_person"))
    assert h["broad_domain"] == "fashion" and h["person"] == "person" and h["node"] == "people_apparel/catalog"


def test_pairwise_verification_requires_consistency_across_orders():
    class Fake(T.TeacherBackend):
        def __init__(self, answers):
            self.answers = list(answers)

        def ask(self, image, question, choices):
            return self.answers.pop(0), ""
    # always "A" = position bias -> inconsistent
    assert T.verify_pair(Fake(["A", "A"]), b"", "screens", "nature")["winner"] is None
    assert T.verify_pair(Fake(["A", "B"]), b"", "screens", "nature")["winner"] == "screens"


# ----------------------------------------------------------------------------- acceptance
def pred(root="screens", node=None, conflict=False, people=0, score=0.0, candidate=None):
    return {"root": root, "node": node or root or "review", "root_candidate": candidate or root,
            "person_conflict": conflict, "people_count": people, "person_score": score, "root_scores": {}}


def test_agreement_is_multi_model_and_weighted_below_humans():
    v = A.decide(tlabel("screens"), pred("screens"))
    assert (v.provenance, v.status) == ("multi_model", "accepted") and v.weight < A.WEIGHTS["human_verified"]
    v = A.decide(tlabel("screens"), pred(None, candidate="screens"))
    assert v.provenance == "multi_model" and v.weight < A.WEIGHTS["multi_model"]


def test_disagreement_needs_consistent_verification():
    lab = tlabel("screens")
    assert A.decide(lab, pred("nature")).provenance == "unresolved"
    assert A.decide(lab, pred("nature"), {"pair": {"winner": None}}).status == "pending"
    assert A.decide(lab, pred("nature"), {"pair": {"winner": "screens"}}).provenance == "teacher_verified"
    assert A.decide(lab, pred("nature"), {"pair": {"winner": "nature"}}).status == "rejected"
    med = tlabel("screens", conf="medium")
    assert A.decide(med, pred("nature"), {"pair": {"winner": "screens"}}).status == "pending"


def test_person_detection_is_never_overridden_by_a_garment_or_template_reading():
    mask = tlabel("art", "templates", repr_="garment_silhouette_or_mask")
    v = A.decide(mask, pred("art", people=1, score=0.95), {"pair": {"winner": "art/templates"}})
    assert v.provenance == "unresolved" and "person detector" in v.reason
    assert A.decide(tlabel("garment_products"), pred("garment_products", conflict=True)).status == "pending"
    assert A.decide(tlabel("screens", conf="low"), pred("screens")).status == "pending"


def test_unknown_and_not_applicable_fields_are_not_trained():
    lab = tlabel("textures", environment="unknown")
    attrs, excluded = A.trainable_attributes(lab)
    assert "environment" not in attrs and "environment" in excluded and "dye_pattern" in excluded


# ----------------------------------------------------------------------------- classifiers
def _blobs(n_per=10, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c, dim in CLASSES.items():
        for _ in range(n_per):
            v = np.zeros(D)
            v[dim] = 1
            v += 0.15 * rng.standard_normal(D)
            X.append(v / np.linalg.norm(v))
            y.append(c)
    return np.array(X), np.array(y)


@pytest.mark.parametrize("algo", ["logreg", "prototype", "knn"])
def test_classifiers_learn_and_round_trip(algo):
    X, y = _blobs()
    m = C.make(algo, list(CLASSES)).fit(X, y, np.ones(len(y)))
    acc = (np.array(list(CLASSES))[m.proba(X).argmax(1)] == y).mean()
    assert acc > 0.9
    m2 = C.loads(C.dumps(m))
    assert np.allclose(m.proba(X), m2.proba(X))


def test_balance_weights_limits_dominant_class():
    y = np.array(["a"] * 90 + ["b"] * 10)
    w = C.balance_weights(y, np.ones(100))
    assert w[y == "b"].sum() / w[y == "a"].sum() > 10 / 90


def test_prior_logreg_stays_near_prior_with_strong_regularization():
    X, y = _blobs(3)
    prior = np.log(np.full((len(y), 3), 1 / 3))
    prior[:, 0] += 3                                            # prior strongly prefers class 0
    m = C.make("logreg_prior", list(CLASSES), l2=1e6).fit(X, y, np.ones(len(y)), prior)
    assert (m.proba(X, prior).argmax(1) == 0).all()


def test_decide_abstains_on_low_margin():
    d = C.decide(np.array([[0.45, 0.44, 0.11]]), ["a", "b", "c"])[0]
    assert d.label == "review" and d.top == "a"


# ----------------------------------------------------------------------------- synthetic library
def _vec(dim, rng, noise=0.12):
    v = np.zeros(D, np.float32)
    v[dim] = 1
    v += noise * rng.standard_normal(D).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def slib(tmp_path):
    """60 images in three visual clusters. Trusted classifier is right on ~half, abstains on some, and is wrong on
    the rest. 6 human learning labels, 2 held-out images (+ a duplicate and a near-duplicate of one)."""
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "lib")
    settings.limits.allow_gpu = False
    settings.ensure_dirs()
    set_settings(settings)
    init_db(settings.db_path)
    rng = np.random.default_rng(7)
    truth = {}
    with closing(connect(settings.db_path)) as conn:
        now = utcnow()
        classes = list(CLASSES)
        vecs = {}
        for cid in range(1, 61):
            c = classes[(cid - 1) % 3]
            truth[cid] = c
            vecs[cid] = _vec(CLASSES[c], rng)
        vecs[60] = vecs[59] + 0.01 * rng.standard_normal(D).astype(np.float32)   # near-duplicate of held-out 59
        vecs[60] /= np.linalg.norm(vecs[60])
        truth[60] = truth[59]
        from PIL import Image
        for cid, v in vecs.items():
            thumb = f"thumbs/{cid}.png"
            Image.new("RGB", (8, 8), (cid, 0, 0)).save(settings.data_dir / thumb)
            conn.execute("""INSERT INTO contents(id,blake3,size,format,width,height,decode_status,thumb_path,created_at)
                            VALUES (?,?,1,'png',8,8,'ok',?,?)""", (cid, f"{cid:064x}", thumb, now))
            conn.execute("INSERT INTO embeddings(content_id,model,dim,vector,created_at) VALUES (?,?,?,?,?)",
                         (cid, MODEL, D, v.astype(np.float16).tobytes(), now))
            c = truth[cid]
            if cid % 5 == 0:
                root, status = None, "ambiguous"
            elif cid % 4 == 0:
                root, status = classes[(classes.index(c) + 1) % 3], "broad"   # wrong
            else:
                root, status = c, "broad"
            rs = {k: (0.6 if k == (root or c) else 0.2) for k in classes}
            det = {"people_count": 1 if cid == 7 else 0, "person_score": 0.97 if cid == 7 else 0.0}
            res = {"root": root, "sub": None, "status": status, "root_scores": rs, "root_candidate": root or c,
                   "detected": det}
            conn.execute("""INSERT INTO hierarchy_results(content_id,model,digest,root_key,sub_key,status,confidence,
                            reason,result_json,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                         (cid, MODEL, "d", root, None, status, 0.5, "", json.dumps(res), now))
        for pos, cid in enumerate((1, 2, 3, 4, 5, 6)):
            conn.execute("""INSERT INTO calibration_items(content_id,sample,split,position,status,label_json,updated_at)
                            VALUES (?,?,?,?,?,?,?)""", (cid, "challenge", "calibration", pos, "confirmed",
                                                        json.dumps({"node": truth[cid], "broad_domain": truth[cid]}), now))
        for pos, cid in enumerate((58, 59)):
            conn.execute("""INSERT INTO calibration_items(content_id,sample,split,position,status,updated_at)
                            VALUES (?,?,?,?,?,?)""", (cid, "random", "holdout", 10 + pos, "pending", now))
        g = conn.execute("""INSERT INTO dup_groups(kind,status,confidence,algo_version,created_at)
                            VALUES ('visual','uncertain',0.5,'t',?)""", (now,)).lastrowid
        for cid in (58, 57):
            conn.execute("INSERT INTO dup_members(group_id,content_id,relation,role) VALUES (?,?,?,?)",
                         (g, cid, "anchor" if cid == 58 else "visual", "candidate"))
        # recorded teacher: right except image 10 (wrong, would be rejected by verification) and image 7
        # (a confident person detection but the teacher says "texture" -> must be queued, never trained)
        lines = []
        for cid in range(1, 61):
            broad = truth[cid] if cid != 10 else "personal" if truth[cid] != "personal" else "screens"
            if cid == 7:
                broad = "textures"
            lab = tlabel(broad, person="single" if broad == "personal" else "none",
                         repr_="real_person" if broad == "personal" else "none")
            rec = {"content_id": cid, "label": lab}
            if cid == 10:
                rec["verify_pair"] = {"winner": None}
            else:
                rec["verify_pair"] = {"winner": broad}
            lines.append(json.dumps(rec))
        replay = tmp_path / "replay.jsonl"
        replay.write_text("\n".join(lines))
        try:
            yield settings, conn, replay, truth
        finally:
            set_settings(previous)


def test_protected_set_includes_duplicates_and_near_duplicates(slib):
    _, conn, _, _ = slib
    prot = LD.protected_ids(conn)
    assert {58, 59, 57, 60} <= set(prot)
    assert prot[57].startswith("duplicate group") and prot[60].startswith("near-duplicate")


def test_grouped_loo_removes_related_items_from_training(slib):
    _, conn, _, truth = slib
    ids, emb = LD.embeddings(conn)
    space = E.Space(ids, emb, {1: 99, 40: 99}, {})
    rel = space.related(1, [1, 40, 2, 3])
    assert rel == {1, 40}                                                # same group, leaves the fold


def _run(conn, settings, replay, **cfg):
    ctx = NullJobContext(settings.db_path, kind="autolearn")
    config = {"teacher": {"backend": "replay", "path": str(replay), "model": "replay-test"},
              "budgets": {"max_images": 50, "max_rounds": 3}, "min_new_accepted": 1, **cfg}
    agent = AG.Agent(conn, ctx, settings.data_dir, settings.data_dir, config)
    return agent, agent.run()


def test_agent_runs_rounds_with_provenance_and_never_touches_protected_or_trusted_rows(slib):
    settings, conn, replay, truth = slib
    before = conn.execute("SELECT content_id,root_key,status FROM hierarchy_results ORDER BY 1").fetchall()
    calib = conn.execute("SELECT * FROM calibration_items ORDER BY 1").fetchall()
    agent, summary = _run(conn, settings, replay)
    assert summary["rounds"] and summary["stop_reason"] in ("max_rounds", "plateau", "pool_exhausted",
                                                            "insufficient_new_evidence", "max_images")
    labelled = {r[0] for r in conn.execute("SELECT content_id FROM teacher_labels")}
    assert not labelled & {57, 58, 59, 60}                                # protected never labelled
    assert not labelled & {1, 2, 3, 4, 5, 6}                              # human anchors are not re-labelled
    prov = dict(conn.execute("SELECT content_id, provenance FROM learning_labels").fetchall())
    assert prov.get(7) == "unresolved"                                    # person conflict queued
    assert "human_verified" not in set(prov.values())                     # AI labels never claim to be human
    assert conn.execute("SELECT content_id,root_key,status FROM hierarchy_results ORDER BY 1").fetchall() == before
    assert conn.execute("SELECT * FROM calibration_items ORDER BY 1").fetchall() == calib
    models = S.models(conn)
    assert models and all(m["status"] in ("retained", "rejected", "candidate") for m in models)
    assert all("dev" in m["metrics"] and m["metrics"]["dev"]["total"] == 6 for m in models)
    row = conn.execute("SELECT model, prompt_version, content_hash FROM teacher_labels LIMIT 1").fetchone()
    assert row[0] == "replay-test" and row[1] == T.PROMPT_VERSION and row[2]


def test_agent_respects_image_budget_and_is_resumable(slib):
    settings, conn, replay, _ = slib
    ctx = NullJobContext(settings.db_path, kind="autolearn")
    cfg = {"teacher": {"backend": "replay", "path": str(replay), "model": "replay-test", "batch": 4},
           "budgets": {"max_images": 12, "max_rounds": 2}, "strategy": "fast"}
    agent = AG.Agent(conn, ctx, settings.data_dir, settings.data_dir, cfg)
    calls = {"n": 0}
    real = ctx.check

    def flaky():
        calls["n"] += 1
        if calls["n"] == 4:
            raise JobCancelled()
        real()
    ctx.check = flaky
    with pytest.raises(JobCancelled):
        agent.run()
    ctx.check = real
    again = AG.Agent(conn, ctx, settings.data_dir, settings.data_dir, cfg, run_id=agent.run_id)
    summary = again.run()
    n = conn.execute("SELECT count(*) FROM teacher_labels WHERE run_id=?", (agent.run_id,)).fetchone()[0]
    assert n <= 12 and summary["stop_reason"] in ("max_images", "max_rounds", "plateau")
    dup = conn.execute("SELECT content_id, round, count(*) FROM teacher_labels WHERE run_id=? GROUP BY 1,2 "
                       "HAVING count(*)>1", (agent.run_id,)).fetchall()
    assert dup == []                                                      # resume did not relabel


def test_careful_mode_queues_verified_disagreements(slib):
    settings, conn, replay, _ = slib
    _run(conn, settings, replay, involvement="careful")
    assert conn.execute("SELECT count(*) FROM learning_labels WHERE provenance='teacher_verified'").fetchone()[0] == 0


def test_scope_kinds(slib):
    _, conn, _, _ = slib
    assert set(AG.scope_ids(conn, {"kind": "needs_review"}, MODEL, "x")) == {c for c in range(5, 61, 5)}
    assert AG.scope_ids(conn, {"kind": "ids", "content_ids": [3, 4]}, MODEL, "x") == [3, 4]
    assert AG.scope_ids(conn, {"kind": "domains", "domains": ["textures"]}, MODEL, "x")


def test_group_suggestions_exclude_protected_and_humans_and_approval_has_own_provenance(slib):
    _, conn, _, _ = slib
    out = GR.suggestions(conn, sim=0.7)
    members = {c for g in out["groups"] for c in g["members"]}
    assert not members & {1, 2, 3, 4, 5, 6, 57, 58, 59, 60}
    g = out["groups"][0]
    res = GR.approve(conn, g["members"] + [59, 1], g["proposed_destination"] or "textures")
    assert 59 in res["skipped"]["protected"] and 1 in res["skipped"]["human_label"]
    assert {r[0] for r in conn.execute("SELECT DISTINCT provenance FROM learning_labels")} == {"human_group"}
    dup_before = conn.execute("SELECT * FROM dup_members").fetchall()
    assert conn.execute("SELECT * FROM dup_members").fetchall() == dup_before


def test_api_rejects_non_local_teacher_and_concurrent_runs(slib, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from imagevault.api.routes import learning as route
    settings, conn, _, _ = slib
    app = FastAPI()
    app.include_router(route.router, prefix="/api")
    submitted = []

    class Runner:
        def submit(self, kind, params):
            submitted.append((kind, params))
            return 1
    monkeypatch.setattr("imagevault.jobs.runner.get_runner", lambda: Runner())
    with TestClient(app) as client:
        r = client.post("/api/learning/runs", json={"teacher": {"backend": "llama.cpp", "url": "http://example.com"}})
        assert r.status_code == 422
        st = client.get("/api/learning/status").json()
        assert st["protected"] >= 4 and st["human_anchors"] == 6
        r = client.post("/api/learning/runs", json={"strategy": "fast"})
        assert r.status_code == 200 and submitted[0][0] == "autolearn"
        assert submitted[0][1]["config"]["budgets"]["max_images"] == 500
        # run detail with a real jobs row (regression: selected a non-existent jobs column)
        conn.execute("INSERT INTO jobs(id,kind,state,params_json,stage,progress_done,progress_total,created_at) "
                     "VALUES (1,'autolearn','running','{}','teacher',3,8,'2026-01-01T00:00:00Z')")
        conn.commit()
        d = client.get(f"/api/learning/runs/{r.json()['run_id']}")
        assert d.status_code == 200
        assert d.json()["job"] == {"id": 1, "state": "running", "progress_json": {
            "stage": "teacher", "done": 3, "total": 8, "message": None}}


# ----------------------------------------------------------------------------- activation / rollback
from test_v040_hierarchy import hlib  # noqa: E402,F401  (shared fixtures: lib + hierarchy routes)
from test_v031_rules_service import lib  # noqa: E402,F401


def _store_model(conn, status="retained", person_safety=True):
    from imagevault.ai import hierarchy as H
    ids, emb = LD.embeddings(conn)
    classes = list(H.ROOTS)
    m = C.Prototype(classes, temp=50.0)
    m.P = np.zeros((len(classes), emb.shape[1]))
    m.present = np.zeros(len(classes), bool)
    i = classes.index("textures")
    m.P[i] = emb.mean(axis=0) / np.linalg.norm(emb.mean(axis=0))
    m.present[i] = True
    return S.save_model(conn, run_id=None, rnd=1, target="broad", algo="prototype",
                        embedding_model=LD.model_name(conn),
                        params={"spec": E.ModelSpec("prototype", {}, 0.5, 0.15).__dict__}, blob=C.dumps(m),
                        training={}, metrics={}, status=status,
                        decision={"checks": {"person_safety": person_safety}})


def test_activation_is_guarded_reversible_and_stales_archive_inputs(hlib):
    from imagevault.ai import hierarchy as H
    from imagevault.learning import activation as ACT
    _, conn, _ = hlib
    H.evaluate(conn)
    H.save_label(conn, [5], {"node": "nature"})                                 # human decision
    H.evaluate(conn)
    snap = lambda: conn.execute("SELECT content_id,root_key,sub_key,status FROM hierarchy_results ORDER BY 1").fetchall()  # noqa: E731
    cats = lambda: conn.execute("SELECT content_id,category_id,source,state FROM content_categories "  # noqa: E731
                                "WHERE source='hier' ORDER BY 1,2").fetchall()
    calib = conn.execute("SELECT * FROM calibration_items ORDER BY 1").fetchall()
    before, before_cats = snap(), cats()
    mid = _store_model(conn)
    out = ACT.activate(conn, mid)
    assert out["active"] == mid and ACT.active_model_id(conn) == mid
    after = dict((r[0], r[1]) for r in snap())
    assert after[2] == dict((r[0], r[1]) for r in before)[2]                    # confident person (0.95) kept
    assert any(v == "textures" for c, v in after.items() if c != 2)
    res = json.loads(conn.execute("SELECT result_json FROM hierarchy_results WHERE root_key='textures' LIMIT 1")
                     .fetchone()[0])
    assert res["learned_overlay"]["model_id"] == mid                           # previous result kept for audit
    assert cats() != before_cats                                               # archive digest inputs changed
    assert conn.execute("SELECT * FROM calibration_items ORDER BY 1").fetchall() == calib
    H.evaluate(conn)                                                           # overlay survives re-evaluation
    assert any(r[1] == "textures" for r in snap())
    ACT.rollback(conn)
    assert ACT.active_model_id(conn) is None
    assert snap() == before and cats() == before_cats
    assert conn.execute("SELECT status FROM learning_models WHERE id=?", (mid,)).fetchone()[0] == "retired"


def test_activation_refuses_models_that_failed_person_safety(hlib):
    from imagevault.learning import activation as ACT
    _, conn, _ = hlib
    mid = _store_model(conn, status="rejected", person_safety=False)
    with pytest.raises(ValueError):
        ACT.activate(conn, mid)


def test_failed_or_interrupted_runs_never_replace_the_trusted_classifier(slib, monkeypatch):
    from imagevault.learning import activation as ACT
    settings, conn, replay, _ = slib
    before = conn.execute("SELECT content_id,root_key,sub_key,status,result_json FROM hierarchy_results "
                          "ORDER BY 1").fetchall()
    ctx = NullJobContext(settings.db_path, kind="autolearn")
    cfg = {"teacher": {"backend": "replay", "path": str(replay), "model": "replay-test"},
           "budgets": {"max_images": 40, "max_rounds": 2}, "min_new_accepted": 1}
    agent = AG.Agent(conn, ctx, settings.data_dir, settings.data_dir, cfg)
    real = agent.train_and_decide

    def crash(rnd):
        real(rnd)                       # a model is saved for the round ...
        raise RuntimeError("GPU lost")  # ... and the job dies before the round completes
    monkeypatch.setattr(agent, "train_and_decide", crash)
    with pytest.raises(RuntimeError):
        agent.run()
    assert ACT.active_model_id(conn) is None
    assert conn.execute("SELECT count(*) FROM learning_models WHERE status='active'").fetchone()[0] == 0
    assert conn.execute("SELECT content_id,root_key,sub_key,status,result_json FROM hierarchy_results "
                        "ORDER BY 1").fetchall() == before
    rejected = S.save_model(conn, run_id=agent.run_id, rnd=9, target="broad", algo="prototype",
                            embedding_model=MODEL, params={"spec": E.ModelSpec("prototype").__dict__},
                            blob=C.dumps(C.Prototype(["a", "b"])), training={}, metrics={}, status="rejected",
                            decision={"checks": {"person_safety": True}})
    with pytest.raises(ValueError):
        ACT.activate(conn, rejected)     # a rejected candidate can never be activated


def test_runtime_budget_stops_the_job(slib):
    settings, conn, replay, _ = slib
    _, summary = _run(conn, settings, replay, budgets={"max_images": 50, "max_rounds": 3, "max_runtime_s": 0})
    assert summary["stop_reason"] == "max_runtime"
    assert conn.execute("SELECT count(*) FROM teacher_labels").fetchone()[0] == 0


def test_llamacpp_backend_sends_api_key_and_refuses_non_loopback(tmp_path, monkeypatch):
    from imagevault.learning import teacher as T
    key = tmp_path / "k.txt"
    key.write_text("abc123\n")
    monkeypatch.setenv("IMAGEVAULT_TEACHER_KEY_FILE", str(key))
    be = T.LlamaCppBackend("http://127.0.0.1:9")
    assert be.client.headers["Authorization"] == "Bearer abc123"
    with pytest.raises(ValueError):
        T.LlamaCppBackend("http://192.168.1.5:8791")
