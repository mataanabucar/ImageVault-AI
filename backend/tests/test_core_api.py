from __future__ import annotations

import io
import time
from contextlib import closing
from threading import Event

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from imagevault.api.app import create_app
from imagevault.api.schemas import Job
from imagevault.config import Settings, get_settings, set_settings
from imagevault.db.database import connect, utcnow
from imagevault.jobs.registry import register
from imagevault.jobs.runner import JobRunner


def _wait(test, timeout=10):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        if value := test():
            return value
        time.sleep(0.025)
    raise AssertionError("Timed out waiting for a job")


def test_jobs_pause_cancel_and_restart_checkpoint(tmp_path):
    entered, checkpointed = Event(), Event()
    recovered = []

    @register("core-test-control")
    def handler(ctx):
        entered.set()
        if ctx.get_checkpoint():
            recovered.append(ctx.get_checkpoint())
            return
        ctx.checkpoint({"directory": "Pictures"})
        ctx.progress(add_done=5, add_bytes=120, stage="processing")
        checkpointed.set()
        while True:
            ctx.check()
            time.sleep(0.02)

    db_path = tmp_path / "jobs.db"
    first = JobRunner(db_path)
    try:
        cancelled = first.submit("core-test-control", {})
        assert entered.wait(5)
        assert checkpointed.wait(5)
        assert first.control(cancelled, "pause")["state"] == "paused"
        assert first.control(cancelled, "resume")["state"] == "running"
        assert first.control(cancelled, "cancel")["state"] == "cancelling"
        _wait(lambda: first.get_job(cancelled).state == "cancelled")
        result = first.get_job(cancelled)
        assert isinstance(result, Job)
        assert result.bytes_done == 120
        checkpointed.clear()
        interrupted = first.submit("core-test-control", {})
        assert checkpointed.wait(5)
    finally:
        first.shutdown()

    second = JobRunner(db_path)
    try:
        assert second.get_job(interrupted).state == "interrupted"
        assert second.control(interrupted, "resume")["state"] == "queued"
        _wait(lambda: second.get_job(interrupted).state == "completed")
        assert recovered == [{"directory": "Pictures"}]
    finally:
        second.shutdown()


@pytest.fixture
def api(tmp_path):
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "data", port=8899)
    set_settings(settings)
    try:
        yield create_app()
    finally:
        set_settings(previous)


def test_api_requires_loopback_client_and_matching_mutation_origin(api):
    with TestClient(api, client=("192.0.2.10", 50000)) as remote:
        assert remote.get("/api/health").status_code == 403
        assert remote.put("/api/settings", json={}, headers={"Origin": "http://localhost:8899"}).status_code == 403
    with TestClient(api, client=("::1", 50000)) as client:
        assert client.get("/api/health", headers={"Origin": "https://example.test"}).status_code == 200
        assert client.get("/api/settings").json()["theme"] == "dark"
        for method, path in (("POST", "/api/scan"), ("PUT", "/api/settings"),
                             ("PATCH", "/api/sources/1"), ("DELETE", "/api/sources/1")):
            assert client.request(method, path, headers={"Origin": "https://example.test"}).status_code == 403
        for origin in ("null", "", "http://localhost:8898", "http://localhost:8899.example.test",
                       "http://[::1]:8899", "https://127.0.0.1:8899"):
            assert client.put("/api/settings", json={"theme": "light"}, headers={"Origin": origin}).status_code == 403
        assert client.get("/api/settings").json()["theme"] == "dark"
        for host in ("localhost", "127.0.0.1"):
            for port in (5173, 8899):
                response = client.put("/api/settings", json={"theme": "light"},
                                      headers={"Origin": f"http://{host}:{port}"})
                assert response.status_code == 200
        assert client.put("/api/settings", json={"theme": "dark"}).status_code == 200


def test_settings_clamp_read_retries(api):
    with TestClient(api, client=("127.0.0.1", 50000)) as client:
        for requested, expected in ((100_000, 1), (-100_000, 0)):
            response = client.put("/api/settings", json={"prefs": {"read_retry_limit": requested}})
            assert response.status_code == 200
            assert response.json()["prefs"]["read_retry_limit"] == expected
            assert client.get("/api/settings").json()["prefs"]["read_retry_limit"] == expected


@pytest.mark.parametrize("reuse_path", [False, True])
def test_queued_scan_rejects_reused_source_id(api, tmp_path, reuse_path):
    original = tmp_path / "source"
    original.mkdir()
    replacement = original if reuse_path else tmp_path / "replacement"
    with TestClient(api, client=("127.0.0.1", 50000)) as client:
        registered = client.post("/api/sources", json={"path": str(original)}).json()
        entered, release = Event(), Event()

        @register("core-test-scan-barrier")
        def handler(ctx):
            entered.set()
            while not release.wait(0.02):
                ctx.check()

        from imagevault.jobs.runner import get_runner

        get_runner().submit("core-test-scan-barrier")
        try:
            assert entered.wait(5)
            scan = client.post("/api/scan", json={"run_dedup": False}).json()
            snapshot, = scan["params"]["sources"]
            assert snapshot["path"] == str(original)
            assert snapshot["identity"]
            assert client.delete(f"/api/sources/{registered['id']}").status_code == 200
            if reuse_path:
                original.rename(tmp_path / "former-source")
            replacement.mkdir()
            Image.new("RGB", (52, 36), "red").save(replacement / "photo.png")
            new_source = client.post("/api/sources", json={"path": str(replacement)}).json()
            assert new_source["id"] == registered["id"]
        finally:
            release.set()
        url = f"/api/jobs/{scan['id']}"
        _wait(lambda: client.get(url).json()["state"] == "completed")
        error, = client.get(f"{url}/errors").json()
        assert "no longer matches" in error["error"]
        assert client.get("/api/stats").json()["files_discovered"] == 0


def test_api_scan_filters_overrides_and_previews(tmp_path, monkeypatch):
    from imagevault.scanner import pipeline
    previous = get_settings()
    settings = Settings(data_dir=tmp_path / "data")
    set_settings(settings)

    def unavailable(decoded):
        raise NotImplementedError

    monkeypatch.setattr(pipeline.analysis, "analyze", unavailable)
    source = tmp_path / "source"
    pictures = source / "Pictures"
    pictures.mkdir(parents=True)
    good = pictures / "IMG_001.jpg"
    Image.new("RGB", (52, 36), "red").save(good, "JPEG")
    duplicate = source / "copy.jpg"
    duplicate.write_bytes(good.read_bytes())
    excluded = source / "Thumbs.db"
    excluded.write_bytes(good.read_bytes())
    try:
        with TestClient(create_app(), client=("127.0.0.1", 50000)) as client:
            assert client.get("/api/health").json()["status"] == "ok"
            assert client.get("/api/system").status_code == 200
            assert client.get("/api/settings").status_code == 200
            assert client.put("/api/settings", json={"theme": "light"}).json()["theme"] == "light"
            assert client.get("/api/activity").json() == []
            assert client.get("/api/fs/browse", params={"path": str(source)}).json()["entries"][0]["name"] == "Pictures"
            preflight = client.options("/api/health", headers={
                "Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET",
            })
            assert preflight.headers["access-control-allow-origin"] == "http://localhost:5173"
            assert client.post("/api/sources", json={"path": str(tmp_path / "missing")}).status_code == 404
            refused = client.post("/api/sources", json={"path": str(settings.data_dir)})
            assert refused.status_code == 409 and refused.json()["detail"].startswith("SAFETY:")
            source_id = client.post("/api/sources", json={"path": str(source)}).json()["id"]
            assert client.patch(f"/api/sources/{source_id}", json={"drive_type": "ssd"}).json()["online"]
            assert client.get("/api/sources").json()[0]["drive_type"] == "ssd"
            rules = client.get("/api/rules").json()
            assert rules
            assert client.patch(f"/api/rules/{rules[0]['id']}", json={"pattern": "changed"}).status_code == 409
            exercise = client.post("/api/rules", json={
                "kind": "name_regex", "pattern": "^IMG_", "action": "boost", "weight": 0.1,
                "description": "Test camera filenames",
            }).json()
            assert client.patch(f"/api/rules/{exercise['id']}", json={"weight": 0.15}).json()["weight"] == 0.15
            assert client.delete(f"/api/rules/{exercise['id']}").status_code == 200
            rule_test = client.post("/api/rules/test", json={"path": str(excluded)}).json()
            assert rule_test["excluded"]
            override = client.post("/api/overrides", json={"path": str(pictures), "action": "include"}).json()
            assert client.get("/api/overrides").json()[0]["id"] == override["id"]
            assert client.delete(f"/api/overrides/{override['id']}").status_code == 204

            job = client.post("/api/scan", json={"source_ids": [source_id], "run_dedup": False}).json()
            job_url = f"/api/jobs/{job['id']}"

            def terminal():
                current = client.get(job_url).json()
                return current if current["state"] in ("completed", "failed") else None

            result = _wait(terminal)
            assert result["state"] == "completed", result
            assert client.get(f"{job_url}/errors").json() == []
            assert client.get("/api/jobs").json()[0]["id"] == job["id"]
            assert client.get("/api/exclusions/dirs").json()["total"] == 0
            excluded_page = client.get("/api/exclusions/files").json()
            assert excluded_page["items"][0]["name"] == "Thumbs.db"
            assert client.get(f"/api/contents/{excluded_page['items'][0]['content_id']}").status_code == 200

            def query(**filters):
                response = client.post("/api/images/query", json=filters)
                assert response.status_code == 200, response.text
                return response.json()

            page = query(dup_status="exact_dup", min_width=50, max_height=40, formats=["jpeg"],
                         decode_status=["ok"], source_ids=[source_id], path_prefix=str(source), sort="name_asc")
            assert page["total"] == 1
            item = page["items"][0]
            assert item["name"] == good.name and item["file_count"] == 2
            assert query(text="copy.jpg")["items"][0]["name"] == duplicate.name
            assert query(dup_status="unique")["total"] == 0
            content_id = item["content_id"]
            with closing(connect(settings.db_path)) as conn:
                now = utcnow()
                conn.execute("UPDATE contents SET quality_score=91,people_count=2,capture_time=? WHERE id=?",
                             ("2025-01-02T10:00:00", content_id))
                conn.execute("INSERT INTO categories(id,name,created_at) VALUES (100,'Core Test',?)", (now,))
                conn.execute("INSERT INTO content_categories VALUES (?,100,0.9,'user','confirmed',?)",
                             (content_id, now))
                conn.execute("INSERT INTO face_clusters(id,created_at) VALUES (100,?)", (now,))
                conn.execute("INSERT INTO faces(content_id,bbox_json,score,cluster_id) VALUES (?,'[]',1,100)",
                             (content_id,))
                conn.execute("INSERT INTO dup_groups(id,kind,status,confidence,algo_version,created_at) "
                             "VALUES (100,'visual','confirmed',1,'test',?)", (now,))
                conn.execute("INSERT INTO dup_members VALUES (100,?,'anchor',1,'keep')", (content_id,))

            assert query(categories_all=[100, 100], categories_any=[100], categories_none=[101],
                         face_cluster_ids=[100], people_min=2, people_max=2, min_quality=90,
                         origin=["user"], min_origin_score=0.8, date_from="2025-01-02", date_to="2025-01-02",
                         dup_status="visual_dup")["items"][0]["dup_group_id"] == 100
            assert query(categories_none=[100])["total"] == 0
            assert query(face_cluster_ids=[101])["total"] == 0
            assert query(offset=1, limit=1)["items"] == []
            assert client.get("/api/stats").json()["exact_duplicate_files"] == 1
            detail = client.get(f"/api/contents/{content_id}").json()
            assert len(detail["files"]) == 2 and detail["categories"][0]["category_id"] == 100
            assert client.get(item["thumb_url"]).headers["content-type"] == "image/webp"
            response = client.get(detail["preview_url"], params={"max": 20})
            assert response.headers["content-type"] == "image/jpeg"
            with Image.open(io.BytesIO(response.content)) as rendered:
                assert max(rendered.size) == 20
            assert client.post("/api/files/override", json={
                "file_ids": [item["file_id"]], "action": "exclude",
            }).json()["updated"] == 1
            assert query()["items"][0]["name"] == duplicate.name
            before_delete = good.read_bytes()
            assert client.delete(f"/api/sources/{source_id}").status_code == 200
            assert client.get("/api/sources").json() == []
            assert good.read_bytes() == before_delete
        set_settings(Settings(data_dir=settings.data_dir))
        with TestClient(create_app(), client=("127.0.0.1", 50000)) as restarted:
            assert restarted.get("/api/settings").json()["theme"] == "light"
            assert restarted.get(job_url).json()["state"] == "completed"
    finally:
        set_settings(previous)
