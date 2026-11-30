"""v0.2.0 AI and performance-settings regressions: people rules, threshold upgrade, re-scoring that keeps
manual decisions, reference learning, duplicate-aware faces, face source decoding safety, caption cache
keys, performance profiles and the automatic workflow defaults."""
from contextlib import closing
import json

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from imagevault.ai import categories as cat_mod
from imagevault.ai import faces, service
from imagevault.api.deps import get_conn, settings_dep
from imagevault.api.routes import jobs as jobs_route, system
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, init_db, transaction, utcnow
from imagevault.naming import describe
from imagevault import performance
from test_dedup_pipeline import library  # noqa: F401


# ----------------------------------------------------------------------------- people rules
@pytest.mark.parametrize("name,auto,count,areas,expected", [
    ("Group photographs", False, 4, [0.05, 0.04, 0.03, 0.02], True),     # detector sees a group
    ("Group photographs", True, 1, [0.4], False),                         # one person is never a group
    ("Group photographs", True, 2, [0.2, 0.1], True),                     # two people: SigLIP decides
    ("Individual portraits", False, 1, [0.30], True),                     # one large person
    ("Individual portraits", True, 3, [0.3, 0.2, 0.1], False),            # several people: not a portrait
    ("People", False, 1, [0.05], True),
    ("People", False, 1, [0.005], False),                                 # tiny far-away figure only
    ("Animals", True, 0, [], True),                                       # other categories untouched
])
def test_people_rules_combine_detector_and_siglip(name, auto, count, areas, expected):
    boxes = [(0.9, [0.0, 0.0, a ** 0.5, a ** 0.5]) for a in areas]
    assert cat_mod.people_adjust(name, auto, count, boxes) is expected
    assert cat_mod.people_adjust(name, auto, None, None) is auto          # no detector data: unchanged


def _db(tmp_path):
    settings = Settings(data_dir=tmp_path / "data")
    settings.ensure_dirs()
    init_db(settings.db_path)
    return settings, connect(settings.db_path)


def test_threshold_upgrade_runs_once_and_respects_user_values(tmp_path):
    settings, conn = _db(tmp_path)
    with closing(conn):
        now = utcnow()
        conn.execute("INSERT INTO categories(name,kind,prompts_json,threshold,created_at) VALUES ('Documents','builtin','[\"x\"]',0.15,?)", (now,))
        conn.execute("INSERT INTO categories(name,kind,prompts_json,threshold,created_at) VALUES ('Animals','builtin','[\"x\"]',0.22,?)", (now,))
        cat_mod.seed_categories(conn)
        th = dict(conn.execute("SELECT name,threshold FROM categories"))
        assert th["Documents"] == cat_mod.TUNED_THRESHOLDS["Documents"]       # was the v0.1 default
        assert th["Animals"] == 0.22                                           # user-tuned value kept
        assert th["Vehicles"] == cat_mod.TUNED_THRESHOLDS["Vehicles"]          # new install: tuned seed
        conn.execute("UPDATE categories SET threshold=0.15 WHERE name='Documents'")   # user chooses 0.15 later
        cat_mod.seed_categories(conn)
        assert conn.execute("SELECT threshold FROM categories WHERE name='Documents'").fetchone()[0] == 0.15


def _fake_text_model(monkeypatch, dim=8):
    """Deterministic stand-in for SigLIP text/logit calls (no model download)."""
    rng = np.random.default_rng(0)
    cache = {}

    def embed_texts(texts):
        out = []
        for t in texts:
            if t not in cache:
                v = rng.standard_normal(dim).astype(np.float32)
                cache[t] = v / np.linalg.norm(v)
            out.append(cache[t])
        return np.stack(out)
    monkeypatch.setattr(service, "embed_texts", embed_texts)
    monkeypatch.setattr(service, "_logit_params", lambda: (10.0, 0.0))
    return embed_texts


def test_rescore_keeps_manual_decisions_and_applies_people_rules(tmp_path, monkeypatch):
    settings, conn = _db(tmp_path)
    _fake_text_model(monkeypatch)
    with closing(conn):
        cat_mod.seed_categories(conn)
        now = utcnow()
        ids = [conn.execute("INSERT INTO contents(blake3,size,created_at,people_count) VALUES (?,1,?,?)",
                            (f"{i:064x}", now, count)).lastrowid for i, count in enumerate([4, 1, 0])]
        for cid in ids:
            v = np.random.default_rng(cid).standard_normal(8).astype(np.float32)
            conn.execute("INSERT INTO embeddings(content_id,model,dim,vector,created_at) VALUES (?,?,8,?,?)",
                         (cid, service.SIGLIP_ID, (v / np.linalg.norm(v)).astype(np.float16).tobytes(), now))
        for k in range(4):
            conn.execute("INSERT INTO detections(content_id,label,score,bbox_json) VALUES (?,?,?,?)",
                         (ids[0], "person", 0.9, json.dumps([0.1 * k, 0.1, 0.1 * k + 0.2, 0.4])))
        conn.execute("INSERT INTO detections(content_id,label,score,bbox_json) VALUES (?,?,?,?)",
                     (ids[1], "person", 0.9, json.dumps([0.1, 0.0, 0.7, 0.9])))
        group = conn.execute("SELECT id FROM categories WHERE name='Group photographs'").fetchone()[0]
        portrait = conn.execute("SELECT id FROM categories WHERE name='Individual portraits'").fetchone()[0]
        conn.execute("INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at) VALUES (?,?,NULL,'user','rejected',?)",
                     (ids[0], group, now))                                       # the user said: not a group
        assert service.rescore_all(conn) == 3
        state = {(r[0], r[1]): r[2] for r in conn.execute("SELECT content_id,category_id,state FROM content_categories")}
        assert state[(ids[0], group)] == "rejected"                              # manual decision survives
        assert state.get((ids[1], portrait)) == "auto"                           # one large person -> portrait
        assert (ids[2], group) not in state and (ids[2], portrait) not in state


def test_reference_learning_needs_enough_examples_and_moves_scores():
    emb = np.eye(4, dtype=np.float32)
    shares = np.full(4, 0.2, np.float32)
    adjusted = cat_mod.reference_adjust(shares, emb, emb[[0, 0, 0]], emb[[1]])
    assert adjusted[0] > shares[0] and adjusted[1] < shares[1] and adjusted[2] == pytest.approx(shares[2])
    assert cat_mod.MIN_REFERENCES == 3


def test_detector_uses_measured_input_size():
    assert (service.DETECTOR_MIN_SIZE, service.DETECTOR_MAX_SIZE) == (512, 853)


# ----------------------------------------------------------------------------- faces
def test_face_input_reads_sources_read_only_and_falls_back_to_thumbnail(library, monkeypatch):
    conn, settings, source, expected, ids = library
    set_settings(settings)
    try:
        key = ids[expected["recommended_original"]]
        row = conn.execute("SELECT id,thumb_path FROM contents WHERE id=?", (key,)).fetchone()
        settings.prefs.face_detection_max_side = 1024
        image = faces._face_input(conn, row, settings)
        assert max(image.size) > settings.prefs.thumbnail_size and max(image.size) <= 1024
        settings.prefs.face_detection_max_side = settings.prefs.thumbnail_size      # thumbnails only
        assert max(faces._face_input(conn, row, settings).size) <= settings.prefs.thumbnail_size
        settings.prefs.face_detection_max_side = 1024
        monkeypatch.setattr("imagevault.scanner.discovery.forbidden", lambda path, roots: True)
        assert max(faces._face_input(conn, row, settings).size) <= settings.prefs.thumbnail_size   # never a forbidden path
    finally:
        set_settings(Settings())


def test_faces_skip_redundant_copies_in_verified_groups(library, monkeypatch):
    conn, settings, source, expected, ids = library
    from imagevault.ai import jobs as ai_jobs
    from imagevault.dedup.engine import run_dedup
    from imagevault.jobs.context import NullJobContext
    run_dedup(conn, NullJobContext(), settings)
    conn.execute("UPDATE contents SET people_count=1, ai_status='done'")
    redundant = {r[0] for r in conn.execute("""SELECT m.content_id FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                                               WHERE m.role='duplicate' AND g.kind='visual' AND g.status IN ('confirmed','reviewed')""")}
    assert redundant
    sql = ai_jobs._PENDING.format(cond="""c.face_count IS NULL AND COALESCE(c.people_count,0)>0
                AND NOT EXISTS (SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                                WHERE m.content_id=c.id AND m.role='duplicate' AND g.kind='visual'
                                AND g.status IN ('confirmed','reviewed'))""")
    picked = {r[0] for r in conn.execute(sql, (10**6,))}
    assert picked and not picked & redundant
    assert "m.role='duplicate'" in open(ai_jobs.__file__, encoding="utf-8").read()


# ----------------------------------------------------------------------------- captions, profiles, workflow
def test_caption_cache_key_includes_decoding_configuration():
    saved = get_settings()
    s = Settings()
    set_settings(s)
    try:
        assert describe.detailed_generator() == describe.DETAILED_GENERATOR       # beam 3 keeps the old cache
        s.prefs.caption_beams = 1
        assert describe.detailed_generator() == describe.DETAILED_GENERATOR + ":b1"
    finally:
        set_settings(saved)


def test_profiles_and_recommendation_are_hardware_aware():
    small = {"cpu_threads": 4, "cpu_cores": 2, "ram_gb": 8.0, "gpu": None, "vram_gb": None, "cuda": False}
    big = {"cpu_threads": 28, "cpu_cores": 20, "ram_gb": 64.0, "gpu": "x", "vram_gb": 16.0, "cuda": True}
    mid = {"cpu_threads": 28, "cpu_cores": 20, "ram_gb": 16.0, "gpu": "x", "vram_gb": 8.0, "cuda": True}
    assert performance.recommend(small)["profile"] == "low_resource"
    assert performance.recommend(big)["profile"] == "max_performance"
    assert performance.recommend(mid)["profile"] == "balanced"
    for profile in performance.PROFILES:
        values = performance.profile_settings(profile, mid)
        assert values["limits"]["gpu_memory_budget_gb"] <= mid["vram_gb"]
        assert values["limits"]["cpu_workers"] <= mid["cpu_threads"]
    assert performance.profile_settings("low_resource", small)["limits"]["allow_gpu"] is False
    bench = {"scan_scaling": [{"slots": 1, "images_per_s": 10}, {"slots": 8, "images_per_s": 38}, {"slots": 16, "images_per_s": 39}],
             "gpu_batch": [{"batch": 16, "images_per_s": 300}, {"batch": 32, "images_per_s": 420}, {"batch": 64, "images_per_s": 410}]}
    rec = performance.recommend(mid, bench)
    assert rec["settings"]["limits"]["scan_cpu_slots"] == 8 and rec["settings"]["limits"]["ai_batch_size"] == 32


def test_profile_endpoint_applies_values_and_scan_workflow_uses_prefs(tmp_path, monkeypatch):
    settings, conn = _db(tmp_path)
    saved = get_settings()
    set_settings(settings)
    app = FastAPI()
    app.include_router(system.router, prefix="/api")
    app.include_router(jobs_route.router, prefix="/api")
    app.dependency_overrides[get_conn] = lambda: conn
    app.dependency_overrides[settings_dep] = lambda: settings
    submitted = []

    class Runner:
        def submit(self, kind, params):
            submitted.append((kind, params))
            return conn.execute("INSERT INTO jobs(kind,state,params_json,created_at) VALUES (?,?,?,?)",
                                (kind, "queued", json.dumps(params), utcnow())).lastrowid
    monkeypatch.setattr(jobs_route, "get_runner", lambda: Runner())
    try:
        with TestClient(app, base_url="http://localhost", client=("127.0.0.1", 50000)) as client:
            overview = client.get("/api/system/performance").json()
            assert {p["id"] for p in overview["profiles"]} == set(performance.PROFILES)
            assert any(m["status"] == "default" for m in overview["models"])
            r = client.post("/api/system/performance/profile", json={"profile": "low_resource"})
            assert r.status_code == 200, r.text
            assert get_settings().limits.cpu_workers == 2 and get_settings().prefs.performance_profile == "low_resource"
            assert client.post("/api/system/performance/profile", json={"profile": "turbo"}).status_code == 422
            client.put("/api/settings", json={"prefs": {"auto_detect_duplicates": False, "auto_classify": True}})
            client.post("/api/scan", json={"mode": "incremental"})
            assert submitted[-1][1]["run_dedup"] is False and submitted[-1][1]["run_ai"] is True
            client.post("/api/scan", json={"mode": "incremental", "run_dedup": True})
            assert submitted[-1][1]["run_dedup"] is True                       # explicit request wins
            assert client.get("/api/system/stages").status_code == 200
    finally:
        set_settings(saved)
        conn.close()
