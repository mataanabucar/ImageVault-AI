"""v0.3 AI integration coverage using synthetic thumbnails and stub inference."""
from contextlib import closing
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from imagevault.ai import faces, model_store, service, text
from imagevault.ai.jobs import run_text_analysis
from imagevault.api.routes import ai, categories, people
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, init_db, utcnow
from imagevault.jobs.context import NullJobContext
from imagevault.naming import describe


@pytest.fixture
def library(tmp_path):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "app")
    settings.limits.allow_gpu = False
    settings.ensure_dirs()
    set_settings(settings)
    init_db(settings.db_path)
    try:
        with closing(connect(settings.db_path)) as conn:
            source = tmp_path / "fixture-images"
            source.mkdir()
            src = conn.execute("INSERT INTO sources(path,created_at) VALUES (?,?)", (str(source), utcnow())).lastrowid
            for cid, name in enumerate(("invoice-beach.png", "bicycle.png", "portrait.png"), 1):
                thumb_path = f"thumbs/{name}"
                Image.new("RGB", (32, 32), (32 * cid, 40, 60)).save(settings.data_dir / thumb_path)
                conn.execute(
                    """INSERT INTO contents(id,blake3,size,format,width,height,decode_status,thumb_path,created_at)
                       VALUES (?, ?,100,'png',32,32,'ok',?,?)""",
                    (cid, f"{cid:064x}", thumb_path, utcnow()),
                )
                path = str(source / name)
                conn.execute(
                    """INSERT INTO files(source_id,path,path_lc,rel_path,dir_path,name,size,mtime_ns,content_id,
                                         first_seen_at,last_seen_at) VALUES (?,?,?,?,?,?,100,1,?,?,?)""",
                    (src, path, path.lower(), name, str(source), name, cid, utcnow(), utcnow()),
                )
            app = FastAPI()
            for router in (ai.router, categories.router, people.router):
                app.include_router(router, prefix="/api")
            with TestClient(app) as client:
                yield settings, conn, client
    finally:
        set_settings(previous)


def test_modes_and_explain_preserve_manual_labels(library, monkeypatch):
    settings, conn, client = library
    beach = client.post("/api/categories", json={"name": "Beach", "prompts": ["beach"],
                        "negative_prompts": ["counterexample"], "threshold": 0.5}).json()
    document = client.post("/api/categories", json={"name": "Documents", "prompts": ["invoice"],
                           "threshold": 0.35})
    # Listing has not seeded the built-ins in this minimal API fixture.
    doc_id = document.json()["id"]
    assert beach["negative_prompts"] == ["counterexample"]
    patch = client.patch(f"/api/categories/{beach['id']}", json={"negative_prompts": ["poster"]})
    assert patch.json()["negative_prompts"] == ["poster"]
    conn.execute("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                    VALUES (1,?,0.7,'user','rejected',?)""", (beach["id"], utcnow()))
    monkeypatch.setattr(service, "embed_images", lambda images: np.tile([1.0, 0.0], (len(images), 1)).astype(np.float32))
    monkeypatch.setattr(service, "embed_texts", lambda prompts: np.array(
        [[0.51 if p == "poster" else 0.50, 0.0] for p in prompts], dtype=np.float32))
    monkeypatch.setattr(service, "_logit_params", lambda: (1.0, 0.0))
    monkeypatch.setattr(service, "count_people", lambda images: [(0, [])] * len(images))
    calls = []
    monkeypatch.setattr(describe, "caption_images", lambda ims: calls.append("caption") or ["An invoice on a desk"] * len(ims))
    monkeypatch.setattr(describe, "ocr_images", lambda ims: calls.append("ocr") or ["INVOICE 1032"] * len(ims))
    rows = conn.execute("SELECT id,thumb_path FROM contents WHERE id=1").fetchall()
    settings.prefs.ai_mode = "fast"
    service.analyze_batch(conn, rows)
    assert calls == []
    settings.prefs.ai_mode = "balanced"
    service.analyze_batch(conn, rows)
    assert calls == ["ocr"]
    settings.prefs.ai_mode = "advanced"
    settings.prefs.ambiguity_margin = 0.2
    service.analyze_batch(conn, rows)
    assert calls == ["ocr", "caption"]
    response = client.get("/api/ai/explain/1")
    assert response.status_code == 200
    explanation = response.json()
    assert explanation["ocr_text"] == "INVOICE 1032" and explanation["caption"] == "An invoice on a desk"
    by_category = {item["category_id"]: item for item in explanation["categories"]}
    assert by_category[beach["id"]]["state"] == "rejected"
    assert {s["kind"] for s in by_category[beach["id"]]["signals"]} >= {"prompt", "negative", "path"}
    assert any(s["kind"] == "advanced" for s in by_category[doc_id]["signals"])


def test_unified_search_backfills_cache_and_tracks_review_changes(library, monkeypatch):
    settings, conn, client = library
    now = utcnow()
    conn.execute("""INSERT INTO content_descriptions(content_id,generator,status,raw_caption,ocr_text,created_at)
                    VALUES (1,?,'ok','A typed invoice','Invoice INV1032',?)""", (describe.detailed_generator(), now))
    conn.execute("INSERT INTO face_clusters(id,name,face_count,created_at) VALUES (5,'Taylor Invoice',1,?)", (now,))
    conn.execute("INSERT INTO faces(content_id,bbox_json,score,cluster_id) VALUES (1,'[0,0,1,1]',0.9,5)")
    key = service.embedding_key(conn)
    for cid, vector in ((1, [1.0, 0.0]), (2, [0.6, 0.8])):
        conn.execute("INSERT INTO embeddings VALUES (?,?,?,?,?)",
                     (cid, key, 2, np.asarray(vector, np.float16).tobytes(), now))
    monkeypatch.setattr("imagevault.ai.search.installed", lambda _id: True)
    monkeypatch.setattr(service, "embed_texts", lambda prompts: np.array([[1.0, 0.0]], dtype=np.float32))
    first = client.post("/api/search", json={"q": "invoice", "filters": {"formats": ["png"]}, "limit": 1}).json()
    assert first["total"] == 2
    assert first["items"][0]["matched"] == ["metadata", "people", "text", "visual"]
    assert "invoice" in first["items"][0]["snippet"].casefold()
    filtered = client.post("/api/search", json={"q": "invoice", "filters": {"min_width": 33}}).json()
    assert filtered["items"] == [] and filtered["total"] == 0
    assert client.patch("/api/people/clusters/5", json={"name": "Robin"}).status_code == 200
    assert client.post("/api/search", json={"q": "Taylor", "modes": ["people"]}).json()["total"] == 0
    assert client.post("/api/search", json={"q": "Robin", "modes": ["people"]}).json()["total"] == 1
    face = conn.execute("SELECT id FROM faces").fetchone()[0]
    assert client.post(f"/api/people/faces/{face}/ignore", json={"ignored": True}).json()["ignored"]
    assert client.post("/api/search", json={"q": "Robin", "modes": ["people"]}).json()["total"] == 0
    monkeypatch.setattr(describe, "ocr_images", lambda *_: pytest.fail("expected legacy OCR cache"))
    run_text_analysis(NullJobContext(settings.db_path, {"content_ids": [1]}, kind="ai_ocr"))
    assert conn.execute("SELECT text FROM content_text WHERE content_id=1 AND kind='ocr'").fetchone()[0] == "Invoice INV1032"
    assert conn.execute("SELECT ocr FROM search_fts WHERE rowid=1").fetchone()[0] == "Invoice INV1032"


def test_selected_analysis_populates_caption_and_ocr_for_selected_content(library, monkeypatch):
    settings, conn, client = library
    monkeypatch.setattr(service, "embed_images", lambda images: np.ones((len(images), 2), np.float32))
    monkeypatch.setattr(service, "embed_texts", lambda prompts: np.ones((len(prompts), 2), np.float32))
    monkeypatch.setattr(service, "_logit_params", lambda: (1.0, 0.0))
    monkeypatch.setattr(service, "count_people", lambda images: [(0, [])] * len(images))
    monkeypatch.setattr(describe, "caption_images", lambda ims: ["A bicycle"] * len(ims))
    monkeypatch.setattr(describe, "ocr_images", lambda ims: [""] * len(ims))
    ctx = NullJobContext(settings.db_path, {"content_ids": [2], "detailed": True}, kind="ai_detailed")
    run_text_analysis(ctx)
    assert not ctx.errors
    assert [tuple(r) for r in conn.execute("SELECT content_id,kind,text FROM content_text ORDER BY kind")] == [
        (2, "caption", "A bicycle"), (2, "ocr", "")
    ]
    assert client.post("/api/search", json={"q": "bicycle", "modes": ["text"]}).json()["total"] == 1


def test_model_selection_separates_spaces_and_guards_removal(library, monkeypatch):
    settings, conn, client = library
    default = model_store.DEFAULTS["classifier"]
    other = "google/siglip2-base-patch16-384"
    for model in (default, other):
        folder = model_store.model_paths(model)[0] / "snapshots" / model_store.REVISIONS[model]
        folder.mkdir(parents=True)
        for name in ("config.json", "preprocessor_config.json", "tokenizer.json", "model.safetensors"):
            (folder / name).write_bytes(b"fixture")
    conn.execute("INSERT INTO embeddings VALUES (?,?,?,?,?)",
                 (1, service.SIGLIP_ID, 2, np.array([1, 0], np.float16).tobytes(), utcnow()))
    select = client.post("/api/ai/models/select", json={"role": "classifier", "id": other})
    assert select.json()["models"]["classifier"] == other
    new_space = service.embedding_key(conn)
    assert new_space.startswith(other + ":")
    conn.execute("INSERT INTO embeddings VALUES (?,?,?,?,?)",
                 (2, new_space, 2, np.array([1, 0], np.float16).tobytes(), utcnow()))
    assert service.search_vector(conn, np.asarray([1, 0], np.float32)) == [(2, 1.0)]
    assert client.delete(f"/api/ai/models/{other}").status_code == 409
    settings.models_root = settings.app_dir / "models"
    assert client.delete(f"/api/ai/models/{default}").status_code == 409
    settings.models_root = None
    removed = client.delete(f"/api/ai/models/{default}").json()
    assert removed == {"removed": True, "freed_bytes": 28}
    assert conn.execute("SELECT count(*) FROM embeddings").fetchone()[0] == 2
    submitted = []
    monkeypatch.setattr(ai, "submit_job", lambda kind, params: submitted.append((kind, params)))
    ai.install_model(default)
    ai.analyze(ai.AnalyzeIn(content_ids=[1], detailed=True))
    assert submitted == [("model_install", {"id": default}), ("ai_detailed", {"content_ids": [1], "detailed": True})]


def test_multiscale_and_face_review_keep_manual_choices(library, monkeypatch):
    settings, conn, client = library
    vector = np.ones(128, np.float32) / np.sqrt(np.float32(128))
    base_box = [0.1, 0.1, 0.5, 0.5]
    calls = []

    def detect(im):
        calls.append(im.size)
        result = [(base_box, 0.9, vector)]
        return result if len(calls) == 1 else result + [([0.7, 0.7, 0.8, 0.8], 0.95, vector)]

    monkeypatch.setattr(faces, "detect_faces", detect)
    conn.execute("UPDATE contents SET people_count=2 WHERE id=1")
    rows = conn.execute("SELECT id,thumb_path FROM contents WHERE id=1").fetchall()
    assert faces.process_contents(conn, rows) == 2
    assert calls == [(32, 32), (64, 64)]
    entries = conn.execute("SELECT id,cluster_id,det_scale FROM faces ORDER BY id").fetchall()
    assert all(r["det_scale"] == 2 for r in entries)
    a, b = entries
    assert a["cluster_id"] != b["cluster_id"]
    assert client.patch(f"/api/people/clusters/{a['cluster_id']}", json={"name": "Alex"}).status_code == 200
    cid = b["cluster_id"]
    new_group = client.post(f"/api/people/clusters/{cid}/split", json={"face_ids": [b["id"]]}).json()
    assert new_group["id"] != cid
    assert client.post(f"/api/people/faces/{b['id']}/unassign").json()["cluster_id"] is None
    conn.execute("INSERT INTO faces(content_id,bbox_json,score,embedding) VALUES (2,?,0.8,?)",
                 (json.dumps(base_box), vector.tobytes()))
    suggestion = client.get(f"/api/people/clusters/{a['cluster_id']}/suggestions").json()
    assert [item["content_id"] for item in suggestion] == [2]
    faces.recluster(conn, NullJobContext(settings.db_path))
    kept = conn.execute("SELECT id,cluster_id FROM faces ORDER BY id").fetchall()
    assert [(r[0], r[1]) for r in kept] == [
        (a["id"], a["cluster_id"]), (b["id"], None), (suggestion[0]["id"], a["cluster_id"]),
    ]
