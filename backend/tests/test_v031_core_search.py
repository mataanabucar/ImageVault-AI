"""v0.3.1 search (contract C4): relevance cut-offs, tiers, identical filters across modes, unknown people,
stable pagination. Synthetic rows and stub embeddings (no model inference, no real drives)."""
from contextlib import closing
import io
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from imagevault.ai import service
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, init_db, utcnow

# content id -> (text->image cosine against the query vector [1, 0], people_count, file name)
ROWS = {
    1: (0.20, None, "beach-sunset.png"),   # relevance 1.0  strong, people unknown
    2: (0.13, 0, "beach-empty.png"),       # 0.80 strong
    3: (0.10, 2, "beach-family.png"),      # 0.50 possible
    4: (0.075, 1, "harbour.png"),          # 0.25 weak (broad only)
    5: (0.06, 0, "street.png"),            # 0.10 below broad
    6: (-0.40, 3, "office.png"),           # unrelated
}


OFF_AXIS = [-0.40, 0.0, math.sqrt(1 - 0.16)]   # content 6 lives in its own direction


def _vector(cos):
    return [cos, math.sqrt(1 - cos * cos), 0.0]


@pytest.fixture
def lib(tmp_path, monkeypatch):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "app")
    settings.limits.allow_gpu = False
    settings.ensure_dirs()
    set_settings(settings)
    init_db(settings.db_path)
    source = tmp_path / "fixture-images"
    source.mkdir()
    now = utcnow()
    with closing(connect(settings.db_path)) as conn:
        src = conn.execute("INSERT INTO sources(path,created_at) VALUES (?,?)", (str(source), now)).lastrowid
        key = service.embedding_key(conn)
        for cid, (cos, people, name) in ROWS.items():
            conn.execute("""INSERT INTO contents(id,blake3,size,format,width,height,decode_status,people_count,created_at)
                            VALUES (?,?,100,'png',64,64,'ok',?,?)""", (cid, f"{cid:064x}", people, now))
            path = str(source / name)
            conn.execute("""INSERT INTO files(source_id,path,path_lc,rel_path,dir_path,name,size,mtime_ns,content_id,
                                              first_seen_at,last_seen_at) VALUES (?,?,?,?,?,?,100,1,?,?,?)""",
                         (src, path, path.lower(), name, str(source), name, cid, now, now))
            conn.execute("INSERT INTO embeddings VALUES (?,?,?,?,?)",
                         (cid, key, 3, np.asarray(OFF_AXIS if cid == 6 else _vector(cos), np.float16).tobytes(), now))
        for cat_id, name in ((1, "Beach"), (2, "Family")):
            conn.execute("INSERT INTO categories(id,name,kind,created_at) VALUES (?,?,'custom',?)", (cat_id, name, now))
        for cid, cat_id, state in ((1, 1, "auto"), (2, 1, "confirmed"), (3, 1, "auto"), (3, 2, "auto"),
                                   (4, 1, "rejected")):
            conn.execute("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                            VALUES (?,?,0.9,'ai',?,?)""", (cid, cat_id, state, now))
    monkeypatch.setattr("imagevault.ai.search.installed", lambda _id: True)
    monkeypatch.setattr(service, "embed_texts", lambda prompts: np.array([[1.0, 0.0, 0.0]] * len(prompts), np.float32))
    from imagevault.api.app import create_app
    try:
        with TestClient(create_app(), client=("127.0.0.1", 50000), base_url="http://127.0.0.1") as client:
            yield client
    finally:
        set_settings(previous)


def _search(client, **body):
    response = client.post("/api/search", json={"q": "beach", "modes": ["visual"]} | body)
    assert response.status_code == 200, response.text
    return response.json()


def _ids(result):
    return [item["content_id"] for item in result["items"]]


def test_relevance_presets_tiers_and_total(lib):
    balanced = _search(lib)
    assert _ids(balanced) == [1, 2, 3]                      # no longer the whole library
    assert balanced["total"] == 3 and balanced["min_relevance"] == 0.45
    assert [i["tier"] for i in balanced["items"]] == ["strong", "strong", "possible"]
    assert balanced["tier_counts"] == {"strong": 2, "possible": 1, "weak": 0}
    strict = _search(lib, relevance="strict")
    assert _ids(strict) == [1, 2] and strict["tier_counts"] == {"strong": 2, "possible": 0, "weak": 0}
    broad = _search(lib, relevance="broad")
    assert _ids(broad) == [1, 2, 3, 4] and broad["tier_counts"]["weak"] == 1
    custom = _search(lib, min_relevance=0.05)
    assert _ids(custom) == [1, 2, 3, 4, 5] and custom["total"] == 5   # 6 is unrelated (negative cosine)
    # total counts only results >= min_relevance even when a page is smaller
    page = _search(lib, relevance="broad", limit=1)
    assert len(page["items"]) == 1 and page["total"] == 4
    assert lib.post("/api/search", json={"q": "x", "min_relevance": 1.5}).status_code == 422


def test_people_unknown_is_never_zero(lib):
    assert _ids(_search(lib, relevance="broad", people={"max": 0})) == [2]
    assert _ids(_search(lib, relevance="broad", people={"max": 0, "unknown": "include"})) == [1, 2]
    assert _ids(_search(lib, relevance="broad", people={"unknown": "only"})) == [1]
    assert _ids(_search(lib, relevance="broad", people={"unknown": "exclude"})) == [2, 3, 4]
    assert _ids(_search(lib, relevance="broad", people={"min": 1})) == [3, 4]
    assert lib.post("/api/search", json={"q": "beach", "people": {"unknown": "maybe"}}).status_code == 422
    # /images/query uses the same semantics
    gallery = lib.post("/api/images/query", json={"people": {"max": 0}, "sort": "name_asc"}).json()
    assert sorted(i["content_id"] for i in gallery["items"]) == [2, 5]
    gallery = lib.post("/api/images/query", json={"people": {"max": 0, "unknown": "include"}}).json()
    assert sorted(i["content_id"] for i in gallery["items"]) == [1, 2, 5]


def test_category_include_exclude(lib):
    assert _ids(_search(lib, relevance="broad", category_ids=[1])) == [1, 2, 3]   # rejected (4) is not assigned
    assert _ids(_search(lib, relevance="broad", category_ids=[1], exclude_category_ids=[2])) == [1, 2]
    assert _ids(_search(lib, relevance="broad", exclude_category_ids=[1])) == [4]
    gallery = lib.post("/api/images/query", json={"category_ids": [1], "exclude_category_ids": [2]}).json()
    assert sorted(i["content_id"] for i in gallery["items"]) == [1, 2]


def test_same_filters_across_modes(lib):
    filters = {"category_ids": [1], "people": {"max": 0, "unknown": "include"}}
    visual = _search(lib, relevance="broad", **filters)
    lexical = _search(lib, modes=["metadata"], relevance="broad", **filters)   # path words ("beach")
    assert _ids(visual) == [1, 2] and sorted(_ids(lexical)) == [1, 2]
    assert all(i["matched"] == ["metadata"] for i in lexical["items"])
    # reference image (similar to content 1): every vector is close to it, filters still apply
    similar = lib.post("/api/search", json={"q": "", "modes": ["visual"], "relevance": "broad",
                                            "filters": {"similar_to_content_id": 1}, **filters}).json()
    assert _ids(similar) == [1, 2]
    by_id = lib.post("/api/search/image", json={"content_id": 1, "relevance": "broad", **filters}).json()
    assert [i["content_id"] for i in by_id["items"]] == [1, 2] and by_id["total"] == 2
    assert {i["tier"] for i in by_id["items"]} == {"strong"}
    semantic = lib.post("/api/search/semantic", json={"query": "beach", **filters}).json()
    assert [i["content_id"] for i in semantic["items"]] == [1, 2] and semantic["tier_counts"]["strong"] == 2


def test_reference_upload_uses_image_calibration(lib, monkeypatch):
    # An uploaded reference that matches content 6 only (image->image cosine calibration 0.65..0.95).
    monkeypatch.setattr(service, "embed_images", lambda images: np.array([OFF_AXIS], np.float32))
    data = io.BytesIO()
    Image.new("RGB", (16, 16), "red").save(data, "PNG")
    result = lib.post("/api/search/image", files={"file": ("ref.png", data.getvalue(), "image/png")},
                      data={"relevance": "balanced"}).json()
    assert [i["content_id"] for i in result["items"]] == [6] and result["total"] == 1


def test_pagination_is_stable(lib):
    # Browse mode: every item has the same relevance, ties break by content id.
    body = {"q": "", "modes": ["metadata"], "limit": 2}
    pages = [lib.post("/api/search", json=body | {"offset": offset}).json() for offset in (0, 2, 4)]
    flat = [i for page in pages for i in _ids(page)]
    assert flat == [1, 2, 3, 4, 5, 6] and all(page["total"] == 6 for page in pages)
    again = [lib.post("/api/search", json=body | {"offset": offset}).json() for offset in (0, 2, 4)]
    assert again == pages
    ranked = [_ids(_search(lib, relevance="broad", limit=1, offset=k)) for k in range(4)]
    assert ranked == [[1], [2], [3], [4]]
