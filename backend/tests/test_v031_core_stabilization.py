"""v0.3.1 stabilization (contract C6): unchanged rescans skip duplicate analysis, the bulk-review keep set
follows D-17, review-queue category items, version. tmp_path only; never scans real drives."""
from __future__ import annotations

import json
from contextlib import closing

import pytest
from PIL import Image

from imagevault.api.routes.sources import _register_source
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, init_db, utcnow
from imagevault.jobs.context import NullJobContext
from imagevault.scanner import pipeline
from imagevault.scanner.identity import source_snapshot

from test_derivatives import _client, _group_of, _photo, _snapshot, lib  # noqa: F401  (pytest fixture)


@pytest.fixture
def small_library(tmp_path):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "data")
    set_settings(settings)
    settings.ensure_dirs()
    init_db(settings.db_path)
    src = tmp_path / "Photos"
    src.mkdir()
    base = _photo(3, (480, 360))
    base.save(src / "a.png")
    base.save(src / "a-copy.jpg", quality=80)
    _photo(4, (480, 360)).save(src / "b.png")
    with closing(connect(settings.db_path)) as conn:
        _register_source(conn, str(src), None, False, settings.data_dir, [])
    try:
        yield settings, src
    finally:
        set_settings(previous)


def _scan(settings, job_id):
    with closing(connect(settings.db_path)) as conn:
        targets = source_snapshot(conn, None)
    ctx = NullJobContext(settings.db_path, {"sources": targets, "run_dedup": True})
    ctx.job_id = job_id
    pipeline.run_scan(ctx)


def test_unchanged_rescan_skips_dedup(small_library, monkeypatch):
    settings, src = small_library
    from imagevault.dedup import jobs as dedup_jobs
    calls = []
    real = dedup_jobs.run_dedup
    monkeypatch.setattr(dedup_jobs, "run_dedup", lambda *a, **k: calls.append(1) or real(*a, **k))
    _scan(settings, 1)
    assert len(calls) == 1
    with closing(connect(settings.db_path)) as conn:
        groups = conn.execute("SELECT count(*) FROM dup_groups").fetchone()[0]
        assert conn.execute("SELECT 1 FROM settings WHERE key=?", (dedup_jobs.DIGEST_KEY,)).fetchone()
    _scan(settings, 2)                                       # nothing added/changed/removed
    assert len(calls) == 1
    _photo(5, (480, 360)).save(src / "c.png")                # added
    _scan(settings, 3)
    assert len(calls) == 2
    _scan(settings, 4)
    assert len(calls) == 2
    (src / "c.png").unlink()                                 # removed (test-owned tmp fixture)
    _scan(settings, 5)
    assert len(calls) == 3
    Image.open(src / "b.png").rotate(90).save(src / "b.png")  # changed
    _scan(settings, 6)
    assert len(calls) == 4
    settings.prefs.dedup_profile = "conservative"           # analysis inputs changed
    _scan(settings, 7)
    assert len(calls) == 5
    # An explicit "Find duplicates" job always analyses.
    dedup_jobs.run(NullJobContext(settings.db_path, {}, kind="dedup"))
    assert len(calls) == 6
    with closing(connect(settings.db_path)) as conn:
        assert conn.execute("SELECT count(*) FROM dup_groups").fetchone()[0] >= groups


def test_bulk_review_keeps_low_confidence_resized_copy(lib):
    """Resolves the v0.3.0 ui-bulk discrepancy: the half-size web copy is a redundant derivative, but its
    redundancy confidence (identity x (1 - variation), D-17) is below the 0.90 bulk-review threshold, so the
    confidence guard keeps it (it is not a keep-role trade-off). The applied keep set equals the preview's."""
    settings, src, p, ids, before = lib
    with _client() as c:
        member = {m["content_id"]: m for m in _group_of(c, ids["master"])["members"]}[ids["webp_small"]]
        assert member["redundant"] and member["role"] != "keep"
        assert member["classification_confidence"] < 0.9
        preview = c.post("/api/duplicates/bulk-review/preview", json={}).json()
        group = next(g for g in preview["groups"] if g["master_content_id"] == ids["master"])
        assert ids["webp_small"] in group["keep_content_ids"] and preview["skipped_low_confidence"] >= 1
        lower = c.post("/api/duplicates/bulk-review/preview",
                       json={"min_confidence": round(member["classification_confidence"] - 0.01, 3)}).json()
        lowered = next(g for g in lower["groups"] if g["master_content_id"] == ids["master"])
        assert ids["webp_small"] in {e["content_id"] for e in lowered["exclude"]}
        c.post("/api/duplicates/bulk-review/apply", json={"token": preview["token"], "confirm": True})
        kept = sorted(m["content_id"] for m in _group_of(c, ids["master"])["members"] if m["user_keep"])
        assert kept == group["keep_content_ids"]
    assert _snapshot(src) == before


def test_review_queue_category_items(small_library):
    settings, src = small_library
    _scan(settings, 1)
    now = utcnow()
    with closing(connect(settings.db_path)) as conn:
        a, b, c3 = (r[0] for r in conn.execute("SELECT id FROM contents ORDER BY id LIMIT 3"))
        for cat_id, name, digest in ((81, "Shirts", "d1"), (82, "Logos", "d2")):
            conn.execute("""INSERT INTO categories(id,name,kind,created_at,rules_digest)
                            VALUES (?,?,'custom',?,?)""", (cat_id, name, now, digest))
        evidence = [
            (a, 81, "d1", "review", "[]"),                        # ambiguous (counted)
            (b, 81, "d1", "review", "[]"),                        # ambiguous but manually decided below
            (c3, 81, "old", "review", "[]"),                      # stale digest: ignored
            (a, 82, "d2", "rejected", '[{"rule": "people.max"}]'),  # conflict with manual positive (counted)
            (b, 82, "d2", "strong", "[]"),                        # manual positive, no hard reasons
            (c3, 82, "d2", "rejected", '[{"rule": "exclude"}]'),  # AI assignment only: not a conflict
        ]
        conn.executemany("""INSERT INTO category_evidence(content_id,category_id,model,rules_digest,decision,score,
                            hard_reasons_json,signals_json,updated_at) VALUES (?,?,'m',?,?,0.5,?,'[]',?)""",
                         [(*row, now) for row in evidence])
        conn.executemany("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                            VALUES (?,?,0.5,?,?,?)""",
                         [(b, 81, "user", "rejected", now), (a, 82, "user", "confirmed", now),
                          (b, 82, "user", "confirmed", now), (c3, 82, "ai", "auto", now)])
    with _client() as client:
        queue = client.get("/api/workflow/review-queue").json()
    assert queue["ambiguous_categories"] == 1 and queue["category_conflicts"] == 1
    items = {item["kind"]: item for item in queue["items"]}
    assert items["ambiguous_categories"]["categories"] == [
        {"category_id": 81, "name": "Shirts", "count": 1, "link": "/categories?category=81&tier=review"}]
    assert items["category_conflicts"]["categories"] == [
        {"category_id": 82, "name": "Logos", "count": 1, "link": "/categories?category=82&view=conflicts"}]
    assert items["ambiguous_categories"]["link"] == "/categories?tier=review"
    assert items["uncertain_duplicates"]["link"] == "/duplicates?status=uncertain"


def test_release_version_is_040(small_library):
    import imagevault
    assert imagevault.__version__ == "0.4.0"
    with _client() as client:
        assert client.get("/api/health").json()["version"] == "0.4.0"
