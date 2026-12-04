"""v0.3.1 rules engine integration (C1-C3): evidence persistence + digests, cache-only re-apply, model change,
manual decisions + conflicts, preview, single-category apply, detector storage, AI actions, verification.
Synthetic embeddings and stub models only (no GPU, no downloads)."""
from contextlib import closing
import hashlib
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from imagevault.ai import categories as cat_mod, rules as R, service
from imagevault.api.routes import ai as ai_route, categories as cat_route
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, init_db, utcnow
from imagevault.naming import describe

D = 16
E = np.eye(D, dtype=np.float32)
TEXT = {"an ice dyed shirt": E[0], "a striped shirt": E[2], "a dog": E[3], "a beach": E[4],
        "a photo of clothing": (E[0] + E[5]) / np.sqrt(2), "a photo of shirt": E[5]}
for prompt in R.BODY_PROMPTS:
    TEXT[prompt] = E[6]


def unit(*parts):
    v = sum(w * E[i] for i, w in parts)
    return (v / np.linalg.norm(v)).astype(np.float32)


def fake_text(texts):
    out = []
    for t in texts:
        if t in TEXT:
            out.append(TEXT[t])
        else:   # every other prompt / concept lives in the unused dimensions 8..15
            seed = int(hashlib.sha1(t.encode()).hexdigest()[:8], 16)
            v = np.random.default_rng(seed).standard_normal(8).astype(np.float32)
            out.append(np.concatenate([np.zeros(8, np.float32), v / np.linalg.norm(v)]))
    return np.stack(out)


GARMENT_RULES = {"require": [["an ice dyed shirt"]], "avoid": ["a striped shirt"], "people": {"max": 0}}
IMAGES = {   # content_id -> (embedding, people_count, detector_version, detections)
    1: (E[0], 0, 2, []),                                                       # flat-lay ice dye
    2: (E[0], 1, 2, [("person", 0.95, [0.2, 0.1, 0.8, 0.95])]),               # model wearing it
    3: (E[0], 0, 2, [("person", 0.42, [0.0, 0.5, 0.2, 1.0])]),                # cropped arm, low score
    4: (E[0], None, None, []),                                                 # detector never ran
    5: (unit((4, 1.0)), 0, 2, []),                                             # beach, unrelated
    6: (unit((0, 0.6), (2, 1.0), (5, 1.0)), 0, 2, []),                         # striped shirt
    7: (unit((4, 1.0), (5, 1.0)), 0, 2, []),                                   # shirt on a beach
}


@pytest.fixture
def lib(tmp_path, monkeypatch):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "lib")
    settings.limits.allow_gpu = False
    settings.ensure_dirs()
    set_settings(settings)
    init_db(settings.db_path)
    monkeypatch.setattr(service, "embed_texts", fake_text)
    monkeypatch.setattr(service, "_logit_params", lambda: (10.0, 0.0))
    monkeypatch.setattr(service, "embed_images", lambda ims: pytest.fail("image inference is not allowed here"))
    monkeypatch.setattr(service, "count_people", lambda ims: pytest.fail("detector inference is not allowed here"))
    try:
        with closing(connect(settings.db_path)) as conn:
            now = utcnow()
            conn.execute("INSERT INTO sources(id,path,created_at) VALUES (1,?,?)", (str(tmp_path / "src"), now))
            for cid, (emb, count, version, dets) in IMAGES.items():
                thumb = f"thumbs/{cid}.png"
                Image.new("RGB", (16, 16), (cid * 30, 20, 20)).save(settings.data_dir / thumb)
                conn.execute("""INSERT INTO contents(id,blake3,size,format,width,height,decode_status,thumb_path,
                                created_at,people_count,detector_version,ai_status) VALUES (?,?,1,'png',16,16,'ok',?,?,?,?,'done')""",
                             (cid, f"{cid:064x}", thumb, now, count, version))
                path = str(tmp_path / "src" / f"img{cid}.png")
                conn.execute("""INSERT INTO files(source_id,path,path_lc,rel_path,dir_path,name,size,mtime_ns,content_id,
                                first_seen_at,last_seen_at) VALUES (1,?,?,?,?,?,1,1,?,?,?)""",
                             (path, path.lower(), f"img{cid}.png", str(tmp_path / "src"), f"img{cid}.png", cid, now, now))
                conn.execute("INSERT INTO embeddings(content_id,model,dim,vector,created_at) VALUES (?,?,?,?,?)",
                             (cid, service.SIGLIP_ID, D, emb.astype(np.float16).tobytes(), now))
                for label, score, box in dets:
                    conn.execute("INSERT INTO detections(content_id,label,score,bbox_json) VALUES (?,?,?,?)",
                                 (cid, label, score, json.dumps(box)))
            cat_mod.seed_categories(conn)
            app = FastAPI()
            app.include_router(cat_route.router, prefix="/api")
            app.include_router(ai_route.router, prefix="/api")
            with TestClient(app) as client:
                yield settings, conn, client
    finally:
        set_settings(previous)


def make_category(client, name="Ice dyes (Diamond Dyes)", rules=GARMENT_RULES, threshold=0.42, **extra):
    body = {"name": name, "prompts": ["an ice dyed shirt"], "threshold": threshold, "rules": rules, **extra}
    response = client.post("/api/categories", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def evidence(conn, category_id):
    return {r["content_id"]: r for r in conn.execute("SELECT * FROM category_evidence WHERE category_id=?", (category_id,))}


def assigned(conn, category_id):
    return {r[0]: (r[1], r[2]) for r in conn.execute(
        "SELECT content_id, source, state FROM content_categories WHERE category_id=?", (category_id,))}


def counts(client, category_id):
    return next(c for c in client.get("/api/categories").json() if c["id"] == category_id)["counts"]


def test_garment_only_category_uses_detector_rules_and_writes_evidence(lib):
    settings, conn, client = lib
    cat = make_category(client)
    service.apply_categories(conn, [cat["id"]])
    ev = evidence(conn, cat["id"])
    decision = {cid: ev[cid]["decision"] for cid in ev}
    assert decision == {1: "strong", 2: "rejected", 3: "review", 4: "review", 5: "rejected", 6: "rejected",
                        7: "rejected"}
    assert json.loads(ev[2]["hard_reasons_json"])[0]["rule"] == "people.max"
    assert set(assigned(conn, cat["id"])) == {1}                       # only the flat-lay garment
    digest = conn.execute("SELECT rules_digest FROM categories WHERE id=?", (cat["id"],)).fetchone()[0]
    assert {r["rules_digest"] for r in ev.values()} == {digest}
    assert {r["model"] for r in ev.values()} == {service.SIGLIP_ID}
    assert counts(client, cat["id"]) == {"assigned": 1, "strong": 1, "possible": 0, "review": 2,
                                         "conflicts": 0, "stale": 0}
    explained = client.get("/api/ai/explain/2").json()
    item = next(c for c in explained["categories"] if c["category_id"] == cat["id"])
    assert item["tier"] == "rejected" and item["hard_reasons"][0]["rule"] == "people.max"
    # Unanalyzed review evidence makes "Needs review" the system label of an otherwise uncategorized image.
    needs_review = conn.execute("SELECT id FROM categories WHERE name='Needs review'").fetchone()[0]
    assert (needs_review in {r[0] for r in conn.execute(
        "SELECT category_id FROM content_categories WHERE content_id=3")})


def test_rule_change_invalidates_evidence_and_reapply_uses_cache_only(lib):
    settings, conn, client = lib
    cat = make_category(client)
    service.apply_categories(conn, [cat["id"]])
    patched = client.patch(f"/api/categories/{cat['id']}", json={"rules": {**GARMENT_RULES, "people": {"max": 1}}})
    assert patched.status_code == 200
    assert patched.json()["rules_digest"] != cat["rules_digest"]
    assert patched.json()["counts"]["stale"] == len(IMAGES)
    explained = client.get("/api/ai/explain/2").json()               # stale evidence re-evaluated before use
    item = next(c for c in explained["categories"] if c["category_id"] == cat["id"])
    assert item["stale"] is False and item["tier"] == "strong"
    # embed_images / count_people fail the test if called: re-apply runs on stored data only.
    service.apply_categories(conn, [cat["id"]])
    after = counts(client, cat["id"])
    assert after["stale"] == 0 and after["strong"] == 3        # one person (or an uncertain one) is allowed
    assert set(assigned(conn, cat["id"])) == {1, 2, 3}


def test_threshold_patch_reapplies_from_cache(lib):
    settings, conn, client = lib
    cat = make_category(client, "Beach", rules={"require": [["a beach"]]})
    service.apply_categories(conn, [cat["id"]])
    assert set(assigned(conn, cat["id"])) == {5, 7}
    patched = client.patch(f"/api/categories/{cat['id']}", json={"threshold": 0.95}).json()
    assert patched["counts"]["stale"] == 0                     # re-applied synchronously from the cache
    assert set(assigned(conn, cat["id"])) == {5}
    assert {r["rules_digest"] for r in evidence(conn, cat["id"]).values()} == {patched["rules_digest"]}


def test_model_change_marks_evidence_stale(lib, monkeypatch):
    settings, conn, client = lib
    cat = make_category(client)
    service.apply_categories(conn, [cat["id"]])
    assert counts(client, cat["id"])["stale"] == 0
    monkeypatch.setattr(service, "embedding_key", lambda conn=None: "google/siglip2-base-patch16-384:rev")
    c = counts(client, cat["id"])
    assert c["stale"] == len(IMAGES) and c["strong"] == 0 and c["review"] == 0


def test_manual_decisions_preserved_and_conflicts_reported(lib):
    settings, conn, client = lib
    cat = make_category(client)
    now = utcnow()
    conn.execute("INSERT INTO content_categories VALUES (2,?,NULL,'user','confirmed',?)", (cat["id"], now))  # person
    conn.execute("INSERT INTO content_categories VALUES (1,?,NULL,'user','rejected',?)", (cat["id"], now))   # strong
    service.apply_categories(conn, [cat["id"]])
    rows = assigned(conn, cat["id"])
    assert rows[2] == ("user", "confirmed") and rows[1] == ("user", "rejected")
    conflict = client.get(f"/api/categories/{cat['id']}/conflicts").json()
    assert [c["content_id"] for c in conflict] == [2]
    assert conflict[0]["state"] == "confirmed" and conflict[0]["hard_reasons"][0]["rule"] == "people.max"
    assert counts(client, cat["id"])["conflicts"] == 1
    feedback = client.post(f"/api/categories/{cat['id']}/feedback", json={"content_id": 5, "verdict": "reject"})
    assert feedback.json()["state"] == "rejected"
    service.apply_categories(conn, None)                                    # full re-apply keeps them too
    rows = assigned(conn, cat["id"])
    assert rows[2] == ("user", "confirmed") and rows[1] == ("user", "rejected") and rows[5] == ("user", "rejected")


def test_preview_counts_before_and_after_without_writing(lib):
    settings, conn, client = lib
    cat = make_category(client, rules=None)        # legacy custom category: synthesized {require, avoid}
    service.apply_categories(conn, [cat["id"]])
    before_rows = assigned(conn, cat["id"])
    before_evidence = {k: dict(v) for k, v in evidence(conn, cat["id"]).items()}
    assert set(before_rows) >= {1, 2, 3, 4}                               # people were not excluded
    response = client.post("/api/categories/preview", json={
        "category_id": cat["id"], "draft": {"rules": GARMENT_RULES}, "sample_per_tier": 2})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["before"]["assigned"] == len(before_rows)
    assert body["after"]["assigned"] == 1
    assert body["counts"] == {"strong": 1, "possible": 0, "review": 2, "rejected": 4}
    assert [s["content_id"] for s in body["samples"]["strong"]] == [1]
    assert len(body["samples"]["rejected"]) == 2
    assert assigned(conn, cat["id"]) == before_rows                       # nothing written
    assert {k: dict(v) for k, v in evidence(conn, cat["id"]).items()} == before_evidence
    draft_only = client.post("/api/categories/preview", json={"draft": {"prompts": ["a beach"], "threshold": 0.4}})
    assert draft_only.json()["counts"]["strong"] == 2 and draft_only.json()["before"]["assigned"] == 0
    assert client.post("/api/categories/preview", json={"draft": {}}).status_code == 422
    bad = client.post("/api/categories/preview", json={"category_id": cat["id"], "draft": {"rules": {"people": {"max": -2}}}})
    assert bad.status_code == 422


def test_single_category_apply_touches_only_that_category(lib, monkeypatch):
    settings, conn, client = lib
    a = make_category(client, "A")
    b = make_category(client, "B", rules={"require": [["a beach"]]})
    now = utcnow()
    conn.execute("INSERT INTO content_categories VALUES (4,?,0.123,'ai','auto',?)", (b["id"], now))  # marker row
    service.apply_categories(conn, [a["id"]])
    assert assigned(conn, b["id"]) == {4: ("ai", "auto")}
    assert conn.execute("SELECT score FROM content_categories WHERE category_id=?", (b["id"],)).fetchone()[0] == 0.123
    assert evidence(conn, b["id"]) == {}
    assert set(evidence(conn, a["id"])) == set(IMAGES)
    submitted = []

    class Runner:
        def submit(self, kind, params):
            submitted.append((kind, params))
            return 7

        def get_job(self, job_id):
            return {"id": job_id, "kind": submitted[-1][0], "state": "queued", "stage": None, "progress_done": 0,
                    "progress_total": None, "bytes_done": 0, "rate": None, "eta_seconds": None, "error_count": 0,
                    "message": None, "params": submitted[-1][1], "created_at": now, "started_at": None,
                    "finished_at": None}
    monkeypatch.setattr("imagevault.jobs.runner.get_runner", lambda: Runner())
    job = client.post(f"/api/categories/{a['id']}/apply").json()
    assert job["kind"] == "category_apply" and submitted[-1] == ("category_apply", {"category_ids": [a["id"]]})
    from imagevault.ai.jobs import run_category_apply
    from imagevault.jobs.context import NullJobContext
    run_category_apply(NullJobContext(settings.db_path, {"category_ids": [b["id"]]}, kind="category_apply"))
    assert set(assigned(conn, b["id"])) == {5, 7}                          # recomputed from cache: the beaches
    assert set(evidence(conn, a["id"])) == set(IMAGES)


def test_builtins_keep_legacy_scoring_and_write_evidence(lib):
    settings, conn, client = lib
    assert service.rescore_all(conn) == len(IMAGES)
    builtin = conn.execute("SELECT id FROM categories WHERE name='Animals'").fetchone()[0]
    ev = evidence(conn, builtin)
    assert set(ev) == set(IMAGES)
    assert {r["decision"] for r in ev.values()} <= {"strong", "possible", "review", "rejected"}
    signals = json.loads(ev[1]["signals_json"])
    assert signals[0]["kind"] == "prompt"
    for cid in IMAGES:     # every image is assigned somewhere, or Uncategorized / Needs review
        assert conn.execute("SELECT count(*) FROM content_categories WHERE content_id=?", (cid,)).fetchone()[0] >= 1


def test_detector_stores_all_labels_and_people_count_uses_high_scores(lib, monkeypatch):
    settings, conn, client = lib
    cat = make_category(client)
    found = service.Detected(1, [(0.9, [0.1, 0.1, 0.5, 0.9])], [
        ("person", 0.9, [0.1, 0.1, 0.5, 0.9]), ("person", 0.4, [0.6, 0.2, 0.9, 0.9]), ("dog", 0.35, [0, 0, 0.2, 0.2])])
    monkeypatch.setattr(service, "embed_images", lambda ims: np.stack([E[0]] * len(ims)))
    monkeypatch.setattr(service, "count_people", lambda ims: [found] * len(ims))
    settings.prefs.ai_mode = "fast"
    rows = conn.execute("SELECT id, thumb_path FROM contents WHERE id=5").fetchall()
    assert service.analyze_batch(conn, rows) == 1
    stored = sorted((r[0], r[1]) for r in conn.execute("SELECT label, score FROM detections WHERE content_id=5"))
    assert stored == [("dog", 0.35), ("person", 0.4), ("person", 0.9)]
    row = conn.execute("SELECT people_count, detector_version, ai_status FROM contents WHERE id=5").fetchone()
    assert tuple(row) == (1, 2, "done")
    assert service._people_info(conn, [5]) == [(1, [(0.9, [0.1, 0.1, 0.5, 0.9])])]   # counts stay >= 0.6
    assert evidence(conn, cat["id"])[5]["decision"] == "rejected"                    # analysis path uses rules


def test_ai_actions_list_and_run(lib, monkeypatch):
    settings, conn, client = lib
    cat = make_category(client)
    service.apply_categories(conn, [cat["id"]])
    conn.execute("UPDATE contents SET ai_status='pending' WHERE id=5")
    actions = {a["id"]: a for a in client.get("/api/ai/actions", params={"content_ids": "1,2"}).json()}
    assert set(actions) == {"analyze_pending", "reapply_rules", "reanalyze_selected", "reanalyze_all", "verify_uncertain"}
    assert actions["reapply_rules"]["uses_cache"] is True and actions["reanalyze_all"]["uses_cache"] is False
    assert actions["reanalyze_selected"]["affected"] == 2
    unfiltered = {a["id"]: a["affected"] for a in client.get("/api/ai/actions").json()}
    assert unfiltered["analyze_pending"] == 1 and unfiltered["reanalyze_selected"] == 0
    assert unfiltered["reapply_rules"] == len(IMAGES) and unfiltered["verify_uncertain"] == 2
    submitted = []
    monkeypatch.setattr(ai_route, "submit_job", lambda kind, params: submitted.append((kind, params)) or {
        "id": 1, "kind": kind, "state": "queued", "stage": None, "progress_done": 0, "progress_total": None,
        "bytes_done": 0, "rate": None, "eta_seconds": None, "error_count": 0, "message": None, "params": params,
        "created_at": utcnow(), "started_at": None, "finished_at": None})
    assert client.post("/api/ai/actions/reanalyze_selected/run", json={}).status_code == 422
    assert client.post("/api/ai/actions/nope/run", json={}).status_code == 404
    client.post("/api/ai/actions/reapply_rules/run", json={"category_ids": [cat["id"]]})
    client.post("/api/ai/actions/reanalyze_selected/run", json={"content_ids": [3]})
    client.post("/api/ai/actions/verify_uncertain/run", json={})
    assert submitted[0] == ("category_apply", {"category_ids": [cat["id"]]})
    assert submitted[1][0] == "ai" and submitted[1][1]["content_ids"] == [3] and submitted[1][1]["recompute"]
    assert submitted[2] == ("ai_verify", {"content_ids": None, "category_ids": None})


def test_verify_uncertain_uses_captions_without_overriding_hard_rules(lib, monkeypatch):
    settings, conn, client = lib
    cat = make_category(client, rules={**GARMENT_RULES, "verification": "advanced"})
    service.apply_categories(conn, [cat["id"]])
    assert {cid for cid, r in evidence(conn, cat["id"]).items() if r["decision"] == "review"} == {3, 4}
    captions = {3: "a woman wearing an ice dyed shirt", 4: "an ice dyed shirt on a hanger"}
    monkeypatch.setattr(describe, "caption_images", lambda ims: [captions[3], captions[4]][:len(ims)])
    result = service.verify_uncertain(conn)
    assert result["verified"] == 2
    ev = evidence(conn, cat["id"])
    assert ev[3]["decision"] == "rejected"                       # caption denies: a person is wearing it
    assert json.loads(ev[3]["hard_reasons_json"])[-1]["rule"] == "caption.people"
    assert ev[4]["decision"] == "review"                         # unknown detector still caps at review
    assert ev[2]["decision"] == "rejected"                       # untouched hard rejection
