"""Lead-owned tests: categories, AI scoring, people routes, GPU inference smoke."""
from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from imagevault.config import Settings, set_settings
from imagevault.db.database import connect, init_db, utcnow


@pytest.fixture()
def env(tmp_path):
    s = Settings(data_dir=tmp_path / "data")
    s.ensure_dirs()
    set_settings(s)
    init_db(s.db_path)
    yield s


def _content(conn, n, thumb=None):
    conn.execute("INSERT INTO contents(id, blake3, size, decode_status, thumb_path, created_at) VALUES (?,?,?,?,?,?)",
                 (n, f"{n:064x}", 100, "ok", thumb, utcnow()))


def test_relative_scores_are_multilabel_shares():
    from imagevault.ai.service import _score_categories
    rng = np.random.default_rng(0)
    cats = [{"id": i, "prompt_vecs": (v := rng.normal(size=(2, 8)).astype(np.float32)) / np.linalg.norm(v, axis=1, keepdims=True)}
            for i in range(4)]
    emb = rng.normal(size=(3, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    P = _score_categories(emb, cats, 100.0, -10.0)
    assert P.shape == (3, 4) and np.allclose(P.sum(1), 1, atol=1e-5)
    sub = _score_categories(emb, cats[1:2], 100.0, -10.0, all_cats=cats)
    assert np.allclose(sub[:, 0], P[:, 1])


def test_category_crud_and_bulk(env):
    from imagevault.api.app import create_app
    conn = connect(env.db_path)
    for i in (1, 2):
        _content(conn, i)
    with TestClient(create_app(), client=("127.0.0.1", 50000)) as c:
        cats = c.get("/api/categories").json()
        names = {x["name"] for x in cats}
        assert {"People", "Screenshots", "Uncategorized", "Needs review"} <= names
        new = c.post("/api/categories", json={"name": "Boats", "prompts": ["a photo of a boat"], "threshold": 0.2}).json()
        assert c.post("/api/categories", json={"name": "Boats"}).status_code == 409
        assert c.post("/api/categories/bulk", json={"content_ids": [1, 2], "category_id": new["id"], "action": "add"}).json()["updated"] == 2
        assert next(x for x in c.get("/api/categories").json() if x["id"] == new["id"])["image_count"] == 2
        c.post("/api/categories/bulk", json={"content_ids": [2], "category_id": new["id"], "action": "remove"})
        assert next(x for x in c.get("/api/categories").json() if x["id"] == new["id"])["image_count"] == 1
        builtin = next(x for x in cats if x["name"] == "People")
        assert c.delete(f"/api/categories/{builtin['id']}").status_code == 400
        assert c.delete(f"/api/categories/{new['id']}").status_code == 200


def test_people_routes_and_rename(env):
    from imagevault.api.app import create_app
    conn = connect(env.db_path)
    th = env.thumbs_dir / "ab" / "x.webp"
    th.parent.mkdir(parents=True)
    Image.new("RGB", (200, 150), (90, 90, 90)).save(th)
    _content(conn, 1, thumb="thumbs/ab/x.webp")
    cid = conn.execute("INSERT INTO face_clusters(name, face_count, created_at) VALUES (NULL,1,?)", (utcnow(),)).lastrowid
    fid = conn.execute("INSERT INTO faces(content_id, bbox_json, score, cluster_id) VALUES (1,?,0.9,?)",
                       (json.dumps([0.2, 0.2, 0.5, 0.6]), cid)).lastrowid
    with TestClient(create_app(), client=("127.0.0.1", 50000)) as c:
        assert c.get("/api/people/clusters").json()[0]["face_count"] == 1
        assert c.patch(f"/api/people/clusters/{cid}", json={"name": "Alex"}).json()["name"] == "Alex"
        assert c.get(f"/api/faces/{fid}/crop").headers["content-type"] == "image/jpeg"
        moved = c.post(f"/api/people/faces/{fid}/assign", json={"cluster_id": None}).json()
        assert moved["cluster_id"] != cid


def test_pick_folders_unavailable_is_501(env, monkeypatch):
    from imagevault import native_dialog
    from imagevault.api.app import create_app

    def boom(*a, **k):
        raise native_dialog.PickerUnavailable("no desktop")
    monkeypatch.setattr(native_dialog, "pick_folders", boom)
    with TestClient(create_app(), client=("127.0.0.1", 50000)) as c:
        r = c.post("/api/fs/pick-folders", json={"multiple": True})
        assert r.status_code == 501


torch = pytest.importorskip("torch")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_siglip_inference_and_category_assignment(env, monkeypatch):
    """Real local GPU inference (weights cached under data/models on first run)."""
    import os
    from imagevault.ai import service
    from imagevault.ai.categories import seed_categories
    from imagevault.ai.models import manager
    from imagevault.config import DEFAULT_DATA_DIR
    from pathlib import Path
    # Reuse the shared model cache read-only (removal refused); downloads, if any, are additive.
    shared = Path(os.environ.get("IMAGEVAULT_MODELS_DIR") or DEFAULT_DATA_DIR / "models").resolve()
    env.models_root = shared
    monkeypatch.setenv("HF_HOME", str(shared / "hf"))
    conn = connect(env.db_path)
    seed_categories(conn)
    for i, color in ((1, (30, 140, 40)), (2, (240, 240, 240))):
        im = Image.new("RGB", (384, 288), color)
        d = ImageDraw.Draw(im)
        if i == 2:
            d.rectangle((40, 40, 340, 80), fill=(20, 20, 20))
            d.text((50, 120), "Invoice #123  Total: $42.00", fill=(0, 0, 0))
        p = env.thumbs_dir / f"{i}.webp"
        im.save(p)
        _content(conn, i, thumb=f"thumbs/{i}.webp")
    rows = conn.execute("SELECT id, thumb_path FROM contents").fetchall()
    assert manager().pick_device() == "cuda"
    assert service.analyze_batch(conn, rows, do_people=True) == 2
    assert conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM contents WHERE ai_status='done'").fetchone()[0] == 2
    # every analyzed image ends up with at least one category (or Uncategorized/Needs review)
    for cid in (1, 2):
        assert conn.execute("SELECT COUNT(*) FROM content_categories WHERE content_id=?", (cid,)).fetchone()[0] >= 1
    hits = service.search_text(conn, "a document with text", limit=2)
    assert hits[0][0] == 2 and -1.0 <= hits[0][1] <= 1.0
    manager().unload_all()


def test_origin_guard_same_origin_any_port_but_not_rebinding(env):
    from imagevault.api.app import create_app
    with TestClient(create_app(), client=("127.0.0.1", 50000)) as c:
        ok = c.post("/api/images/query", json={"limit": 1},
                    headers={"host": "127.0.0.1:8795", "origin": "http://127.0.0.1:8795"})
        assert ok.status_code == 200
        evil = c.post("/api/images/query", json={"limit": 1},
                      headers={"host": "evil.example:8795", "origin": "http://evil.example:8795"})
        assert evil.status_code == 403
        cross = c.post("/api/images/query", json={"limit": 1},
                       headers={"host": "127.0.0.1:8795", "origin": "http://evil.example"})
        assert cross.status_code == 403


def test_data_dir_short_name_is_canonicalized(tmp_path):
    import ctypes
    import os
    buf = ctypes.create_unicode_buffer(1024)
    if os.name != "nt" or not ctypes.windll.kernel32.GetShortPathNameW(str(tmp_path), buf, 1024):
        pytest.skip("no 8.3 names")
    s = Settings(data_dir=buf.value)
    assert os.path.normcase(str(s.data_dir)) == os.path.normcase(os.path.realpath(tmp_path))


def test_export_root_short_name_canonicalized(env, tmp_path):
    import ctypes
    import os
    from pathlib import Path
    from imagevault.export.paths import validate_root
    dest = tmp_path / "Long Destination Folder"
    dest.mkdir()
    buf = ctypes.create_unicode_buffer(1024)
    if os.name != "nt" or not ctypes.windll.kernel32.GetShortPathNameW(str(dest), buf, 1024) or buf.value == str(dest):
        pytest.skip("no 8.3 names")
    conn = connect(env.db_path)
    got = validate_root(conn, Path(buf.value), env)
    assert os.path.normcase(str(got)) == os.path.normcase(os.path.realpath(dest))
