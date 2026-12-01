"""Regression coverage for library-scoped v0.3.0 workflows."""
import json
import os
import time
from contextlib import closing
from pathlib import Path

import pytest
from blake3 import blake3
from fastapi.testclient import TestClient

from imagevault.api.app import create_app
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import SCHEMA_VERSION, connect, init_db, transaction
from imagevault.export.service import execute_export, plan_export
from imagevault.api.schemas import ExportRequest
from imagevault.jobs.context import NullJobContext
from imagevault.jobs.registry import register
from imagevault.safety import SafetyError, forbidden_scan_roots, norm, validate_destination_root
from test_dedup_pipeline import library  # noqa: F401
from test_export_service import _make_junction


@pytest.fixture
def configured(tmp_path):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "application", models_root=tmp_path / "shared-models", port=8775)
    settings.models_dir.mkdir()
    set_settings(settings)
    try:
        yield settings
    finally:
        set_settings(previous)


def _client():
    return TestClient(create_app(), client=("127.0.0.1", 52121))


def _call(client, method, route, **kwargs):
    response = client.request(method, f"/api{route}", **kwargs)
    assert response.is_success, response.text
    return response.json()


def _wait_job(client, job):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        job = _call(client, "GET", f"/jobs/{job['id']}")
        if job["state"] == "completed":
            return
        assert job["state"] not in ("failed", "cancelled", "interrupted"), job
        time.sleep(0.03)
    pytest.fail(f"Job did not finish: {job}")


def test_v2_migration_preserves_manual_decisions(configured):
    settings = configured
    init_db(settings.db_path)
    with closing(connect(settings.db_path)) as conn, transaction(conn):
        conn.execute("DROP TABLE archive_verification_items")
        for table in ("archive_verifications", "saved_searches", "search_fts", "content_text"):
            conn.execute(f"DROP TABLE {table}")
        conn.execute("ALTER TABLE categories DROP COLUMN negative_prompts_json")
        conn.execute("ALTER TABLE faces DROP COLUMN ignored")
        conn.execute("ALTER TABLE faces DROP COLUMN det_scale")
        conn.execute("PRAGMA user_version=2")
        conn.execute("INSERT INTO contents(id,blake3,size,created_at) VALUES (3,'a',1,'now')")
        conn.execute("""INSERT INTO dup_groups(id,kind,status,confidence,anchor_content_id,recommended_content_id,
                        user_keep_json,algo_version,created_at) VALUES (1,'visual','reviewed',1,3,3,'[3]',1,'now')""")
        conn.execute("INSERT INTO categories(id,name,kind,created_at) VALUES (7,'Manual','custom','now')")
        conn.execute("INSERT INTO content_categories VALUES (3,7,1,'user','confirmed','now')")
        conn.execute("INSERT INTO settings VALUES ('preferences', ?)",
                     (json.dumps({"prefs": {"auto_classify": True, "auto_detect_duplicates": False}}),))
    with _client() as client:
        stages = _call(client, "GET", "/workflow")["stages"]
        assert stages["classify"] and not stages["dedup"]
        backups = _call(client, "GET", "/backups")
        assert [(row["kind"], row["schema_version"]) for row in backups] == [("pre-migration", 2)]
        with closing(connect(settings.db_path)) as conn:
            assert conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
            assert tuple(conn.execute("SELECT status,user_keep_json FROM dup_groups").fetchone()) == ("reviewed", "[3]")
            assert tuple(conn.execute("SELECT source,state FROM content_categories").fetchone()) == ("user", "confirmed")


def test_backup_restore_round_trip(configured):
    with _client() as client:
        keep = _call(client, "POST", "/saved-searches", json={"name": "Before", "query": {"q": "trees"}})
        _call(client, "PUT", "/settings", json={"theme": "light"})
        backup = _call(client, "POST", "/backups", json={"label": "Before experiments"})
        _call(client, "PATCH", f"/saved-searches/{keep['id']}", json={"name": "After", "pinned": True})
        _call(client, "PUT", "/settings", json={"theme": "dark"})
        route = f"/backups/{backup['name']}/restore"
        assert client.post(f"/api{route}", json={"confirm": "wrong"}).status_code == 422
        result = _call(client, "POST", route, json={"confirm": backup["name"]})
        assert result["restored"] == backup["name"]
        assert _call(client, "GET", "/saved-searches") == [keep]
        assert _call(client, "GET", "/settings")["theme"] == "light"
        names = {item["name"]: item["kind"] for item in _call(client, "GET", "/backups")}
        assert names == {backup["name"]: "manual", result["pre_restore_backup"]: "pre-restore"}
        with closing(connect(configured.backups_dir / backup["name"])) as conn:
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
        assert client.post(f"/api{route}", json={"confirm": backup["name"]}).status_code == 422
        assert _call(client, "GET", "/saved-searches") == [keep]


def test_library_switch_isolates_settings_jobs_and_models(configured, tmp_path):
    shared_file = configured.models_dir / "weights.bin"
    shared_file.write_bytes(b"shared")
    with _client() as client:
        _call(client, "PUT", "/settings", json={"theme": "light"})
        _call(client, "POST", "/saved-searches", json={"name": "Legacy preset", "query": {}})
        second = _call(client, "POST", "/libraries", json={"name": "Second"})
        route = f"/libraries/{second['id']}/activate"

        @register("test_v030_wait")
        def blocking_job(ctx):
            while True:
                ctx.check()
                time.sleep(0.01)

        from imagevault.jobs.runner import get_runner
        runner = get_runner()
        busy = runner.submit("test_v030_wait")
        assert client.post(f"/api{route}").status_code == 409
        assert any(job["id"] == busy for job in _call(client, "GET", "/system")["active_jobs"])
        _call(client, "POST", f"/jobs/{busy}/cancel")
        deadline = time.monotonic() + 5
        while runner.get_job(busy).state != "cancelled" and time.monotonic() < deadline:
            time.sleep(0.01)

        assert _call(client, "POST", route) == {"active": second["id"]}
        current = _call(client, "GET", "/settings")
        assert current["theme"] == "dark"
        assert current["data_dir"] == second["path"]
        assert current["models_dir"] == str(configured.models_dir)
        assert _call(client, "GET", "/saved-searches") == []
        assert _call(client, "GET", "/jobs") == []
        with closing(connect(get_settings().db_path)) as conn:
            roots = forbidden_scan_roots(conn, get_settings().data_dir)
            assert {norm(second["path"]), norm(configured.app_dir), norm(configured.models_dir)} <= set(roots)
        with pytest.raises(SafetyError):
            validate_destination_root(configured.models_dir / "archive", sources=[], data_dir=get_settings().data_dir)
        _call(client, "POST", "/system/reset", json={"confirm": "RESET", "backup": False})
        assert shared_file.read_bytes() == b"shared"
        old_destination = tmp_path / "second-archive"
        with closing(connect(get_settings().db_path)) as conn:
            conn.execute("""INSERT INTO exports(dest_root,layout,state,created_at)
                            VALUES (?,'original','completed','now')""", (str(old_destination),))
    with _client() as client:
        assert _call(client, "GET", "/libraries")["active"] == second["id"]
        _call(client, "POST", "/libraries/default/activate")
        assert _call(client, "GET", "/settings")["theme"] == "light"
        assert _call(client, "GET", "/saved-searches")[0]["name"] == "Legacy preset"
        _call(client, "DELETE", f"/libraries/{second['id']}")
        assert (Path(second["path"]) / "imagevault.db").is_file()
        with closing(connect(configured.db_path)) as conn:
            assert norm(old_destination) in forbidden_scan_roots(conn, configured.data_dir)


def _indexed(conn, root, label, payload, phash=0, excluded=False):
    root.mkdir(exist_ok=True)
    path = root / label
    path.write_bytes(payload)
    conn.execute("INSERT OR IGNORE INTO sources(path,created_at) VALUES (?,'now')", (str(root),))
    source_id = conn.execute("SELECT id FROM sources WHERE path=?", (str(root),)).fetchone()[0]
    digest = blake3(payload).hexdigest()
    conn.execute("""INSERT OR IGNORE INTO contents(blake3,size,phash,decode_status,created_at)
                    VALUES (?,?,?,'ok','now')""", (digest, len(payload), phash))
    cid = conn.execute("SELECT id FROM contents WHERE blake3=?", (digest,)).fetchone()[0]
    conn.execute("""INSERT INTO files(source_id,path,path_lc,rel_path,dir_path,name,size,mtime_ns,content_id,
                          status,origin,excluded,first_seen_at,last_seen_at)
                    VALUES (?,?,?,?,?,?,?,?,?,'analyzed','user',?,'now','now')""",
                 (source_id, str(path), str(path).casefold(), label, str(root), label, len(payload),
                  path.stat().st_mtime_ns, cid, excluded))
    return cid, path


def test_cross_library_exact_and_visual(configured, tmp_path):
    with _client() as client:
        second = _call(client, "POST", "/libraries", json={"name": "Comparison"})
        _call(client, "POST", f"/libraries/{second['id']}/activate")
        with closing(connect(get_settings().db_path)) as conn:
            exact, exact_path = _indexed(conn, tmp_path / "other", "exact.jpg", b"same")
            visual, visual_path = _indexed(conn, tmp_path / "other", "similar.jpg", b"other", phash=3)
            _indexed(conn, tmp_path / "other", "excluded.jpg", b"exclude", excluded=True)
        other_db = get_settings().db_path
        _call(client, "POST", "/libraries/default/activate")
        before = other_db.read_bytes()
        with closing(connect(configured.db_path)) as conn:
            own, _ = _indexed(conn, tmp_path / "own", "copy.jpg", b"same")
        for mode, expected in (("exact", [(exact, exact_path, "exact", 0)]),
                               ("visual", [(exact, exact_path, "exact", 0),
                                           (visual, visual_path, "visual", 2)])):
            job = _call(client, "POST", "/libraries/cross-duplicates",
                        json={"library_ids": [second["id"]], "mode": mode})
            _wait_job(client, job)
            rows = _call(client, "GET", f"/libraries/cross-duplicates/{job['id']}")["items"]
            assert rows == [dict(content_id=own, other_library_id=second["id"], other_content_id=key,
                                 other_path=str(path), kind=kind, distance=distance)
                            for key, path, kind, distance in expected]
        assert other_db.read_bytes() == before


def test_archive_reports_missing_changed_outside_and_unconsolidated(library, tmp_path):
    conn, settings, source_root, *_ = library
    root = tmp_path / "archive"
    export = plan_export(conn, ExportRequest(dest_root=str(root), layout="original", dry_run=False), settings)
    result = execute_export(conn, export, NullJobContext(), settings)
    assert result["state"] == "completed"
    paths = [row[0] for row in conn.execute("""SELECT dest_path FROM export_items
                     WHERE export_id=? AND status='verified' ORDER BY id LIMIT 2""", (export,))]
    Path(paths[0]).unlink()
    Path(paths[1]).write_bytes(b"replacement")
    old_count = conn.execute("SELECT count(*) FROM contents").fetchone()[0]
    _indexed(conn, source_root, "new.jpg", b"new")
    _indexed(conn, source_root, "excluded.jpg", b"excluded", excluded=True)
    assert conn.execute("SELECT count(*) FROM contents").fetchone()[0] == old_count + 2
    outside = tmp_path / "outside"
    outside.mkdir()
    sensitive = outside / "test.jpg"
    sensitive.write_bytes(b"outside")
    _make_junction(root / "link", outside)
    manifest = settings.manifests_dir / "extra.jsonl"
    manifest.write_text(json.dumps({"event": "verified", "dest_path": str(root / "link" / sensitive.name),
                                    "blake3": blake3(b"outside").hexdigest()}) + "\n", encoding="utf-8")
    previous = get_settings()
    set_settings(settings)
    try:
        with _client() as client:
            job = _call(client, "POST", "/archive/verify", json={"export_id": export, "manifest_path": str(manifest)})
            _wait_job(client, job)
            report = _call(client, "GET", "/archive/verifications")[0]
            assert report["totals"]["missing"] == report["totals"]["changed"] == report["totals"]["unreadable"] == 1
            assert report["totals"]["not_consolidated"] == 1
            rows = _call(client, "GET", f"/archive/verifications/{report['id']}/items?status=unreadable")
            assert rows["items"][0]["actual"] is None
            response = client.get(f"/api/archive/verifications/{report['id']}/report.csv")
            assert response.is_success and "not_consolidated" in response.text
    finally:
        set_settings(previous)
    assert sensitive.read_bytes() == b"outside"
    assert not os.path.exists(paths[0])
    assert Path(paths[1]).read_bytes() == b"replacement"


def test_cache_clear_only_removes_library_owned_files(configured, tmp_path):
    with _client() as client:
        settings = get_settings()
        shard = settings.thumbs_dir / "ab"
        shard.mkdir()
        own = shard / ("ab" * 32 + ".webp")
        own.write_bytes(b"cached")
        foreign = shard / "holiday.webp"
        foreign.write_bytes(b"precious")
        outside = tmp_path / "outside"
        outside.mkdir()
        protected = outside / ("aa" * 32 + ".webp")
        protected.write_bytes(b"outside")
        link = settings.thumbs_dir / "aa"
        _make_junction(link, outside)
        hard_link = shard / ("ab" + "01" * 31 + ".webp")
        os.link(protected, hard_link)
        assert _call(client, "POST", "/storage/clear", json={"target": "thumbs"}) == {"freed_bytes": 6}
        assert not own.exists() and foreign.read_bytes() == b"precious"
        assert protected.read_bytes() == hard_link.read_bytes() == b"outside"
        assert _call(client, "GET", "/storage/summary")["library"]["thumbs"] >= len(b"precious")


def test_workflow_dispatches_enabled_stages_and_prunes_only_auto(configured, monkeypatch):
    from imagevault import workflow
    from imagevault.backup import create_backup

    handled = []

    def handler_for(kind):
        if kind == "ai_ocr":
            raise KeyError(kind)

        def handler(ctx):
            assert ctx.kind == kind
            handled.append(kind)

        return handler

    monkeypatch.setattr(workflow, "get_handler", handler_for)
    with _client() as client:
        _call(client, "PUT", "/settings", json={"prefs": {"backup_keep": 1}})
        stages = dict.fromkeys(workflow.STAGES, True) | {"scan": False}
        assert _call(client, "PUT", "/workflow", json={"stages": stages}) == {"stages": stages}
        prefs = _call(client, "GET", "/settings")["prefs"]
        assert prefs["auto_detect_duplicates"] and prefs["auto_classify"]
        manual = _call(client, "POST", "/backups")["name"]
        with closing(connect(configured.db_path)) as conn:
            create_backup(get_settings(), conn, "auto")
            create_backup(get_settings(), conn, "auto")
        _wait_job(client, _call(client, "POST", "/workflow/run"))
        assert handled == ["dedup", "ai", "workflow_faces", "ai_captions", "search_index"]
        rows = _call(client, "GET", "/backups")
        assert set(row["kind"] for row in rows) == {"auto", "manual"} and len(rows) == 2
        assert any(row["name"] == manual for row in rows)
