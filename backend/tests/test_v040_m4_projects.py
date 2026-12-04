"""v0.4.0 M4: guided organization projects (CRUD, presets, step machine, run chaining, resumable status)."""
import json
import time

import pytest

from imagevault import workflow
from imagevault.archive import managed
from imagevault.config import get_settings
from imagevault.db.database import transaction
from imagevault.jobs import registry
from test_v040_m4_review import (EXPECTED_S1, NOW, call, client, configured, db, seed,  # noqa: F401
                                 snapshot)

STEP_IDS = ["sources", "criteria", "processing", "run", "review", "organize", "preview", "archive", "verify", "done"]


def steps(c, pid):
    status = call(c, "GET", f"/projects/{pid}/status")
    assert [s["id"] for s in status["steps"]] == STEP_IDS
    assert all(s["state"] in ("todo", "active", "done", "blocked") for s in status["steps"])
    return status, {s["id"]: s["state"] for s in status["steps"]}


@pytest.fixture
def fake_scan(monkeypatch):
    """A 'scan' job that records its params and runs the real workflow follow-up chain with recording handlers."""
    calls, followups = [], []

    def scan(ctx):
        calls.append(dict(ctx.params))
        from contextlib import closing
        from imagevault.db.database import connect
        with closing(connect(ctx.db_path)) as conn:
            workflow.run_followups(ctx, conn, get_settings())

    def handler_for(kind):
        def handler(ctx):
            followups.append((kind, dict(ctx.params)))
        return handler

    monkeypatch.setattr(workflow, "get_handler", handler_for)

    def install():
        monkeypatch.setitem(registry._HANDLERS, "scan", scan)
    return install, calls, followups


def wait_run(c, pid):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status, states = steps(c, pid)
        if states["run"] in ("done", "blocked"):
            return status, states
        time.sleep(0.03)
    pytest.fail("project run did not finish")


def test_presets(configured):
    with client() as c:
        presets = call(c, "GET", "/projects/presets")
        assert [p["id"] for p in presets] == ["quick_tidy", "full_organize", "product_catalog"]
        assert [p["name"] for p in presets] == ["Quick tidy", "Full organize", "Product catalog"]
        by_id = {p["id"]: p for p in presets}
        for p in presets:
            assert p["description"] and set(p["processing"]) == {"mode", "dedup", "classify", "faces", "ocr",
                                                                  "captions"}
            assert set(p["criteria"]) == {"formats", "min_width", "min_height", "include_folders", "exclude_folders"}
        assert by_id["quick_tidy"]["processing"]["mode"] == "fast" and not by_id["quick_tidy"]["processing"]["classify"]
        assert by_id["full_organize"]["processing"]["faces"] and by_id["full_organize"]["processing"]["classify"]
        assert by_id["product_catalog"]["criteria"]["min_width"] == 800
        assert "jpeg" in by_id["product_catalog"]["criteria"]["formats"]
        assert by_id["product_catalog"]["processing"]["mode"] == "advanced"
        project = call(c, "POST", "/projects", json={"name": "Catalog", "preset": "product_catalog"})
        assert project["state"]["criteria"] == by_id["product_catalog"]["criteria"]
        assert project["state"]["processing"] == by_id["product_catalog"]["processing"]
        default = call(c, "POST", "/projects", json={"name": "Default"})
        assert default["state"]["processing"] == by_id["full_organize"]["processing"]
        call(c, "POST", "/projects", 422, json={"name": "X", "preset": "nope"})


def test_project_crud_and_step_validation(configured, tmp_path):
    with client() as c:
        seed(tmp_path)
        call(c, "POST", "/projects", 422, json={"name": "  "})
        p = call(c, "POST", "/projects", json={"name": " Tidy ", "preset": "quick_tidy"})
        pid = p["id"]
        assert (p["name"], p["step"], p["status"], p["archive_id"]) == ("Tidy", "sources", "active", None)
        assert [x["id"] for x in call(c, "GET", "/projects")] == [pid]
        # can't move forward or run without sources
        call(c, "PATCH", f"/projects/{pid}", 409, json={"step": "criteria"})
        call(c, "POST", f"/projects/{pid}/run", 409)
        _, states = steps(c, pid)
        assert states["sources"] == "active" and states["run"] == "todo"
        # validation of state fields
        call(c, "PATCH", f"/projects/{pid}", 422, json={"state": {"source_ids": [99]}})
        call(c, "PATCH", f"/projects/{pid}", 422, json={"state": {"jobs": [1]}})
        call(c, "PATCH", f"/projects/{pid}", 422, json={"state": {"processing": {"mode": "turbo"}}})
        call(c, "PATCH", f"/projects/{pid}", 422, json={"state": {"criteria": {"min_width": -1}}})
        call(c, "PATCH", f"/projects/{pid}", 422, json={"status": "weird"})
        call(c, "PATCH", f"/projects/{pid}", 422, json={"step": "nowhere"})
        call(c, "PATCH", f"/projects/{pid}", 422, json={"archive_id": 999})
        p = call(c, "PATCH", f"/projects/{pid}", json={"name": "Tidy 2", "state": {"source_ids": [1, 1]},
                                                        "step": "criteria"})
        assert (p["name"], p["step"], p["state"]["source_ids"]) == ("Tidy 2", "criteria", [1])
        assert p["archive_scope"] == {"source_ids": [1], "filter": {"min_width": 200, "min_height": 200}}
        outside = str(tmp_path / "s2" / "sub")
        call(c, "PATCH", f"/projects/{pid}", 422, json={"state": {"criteria": {"exclude_folders": [outside]}}})
        call(c, "PATCH", f"/projects/{pid}", 422, json={"state": {"criteria": {"exclude_folders": ["relative"]}}})
        status, states = steps(c, pid)
        assert states["sources"] == "done" and states["criteria"] == "active" and status["next_step"] == "criteria"
        assert "S1" in status["steps"][0]["summary"]
        # forward past run requires a completed run; past preview requires an archive
        call(c, "PATCH", f"/projects/{pid}", 409, json={"step": "review"})
        p = call(c, "PATCH", f"/projects/{pid}", json={"step": "run"})
        _, states = steps(c, pid)
        assert states["criteria"] == "done" and states["processing"] == "done" and states["run"] == "active"
        # moving back is always allowed
        assert call(c, "PATCH", f"/projects/{pid}", json={"step": "sources"})["step"] == "sources"
        # status / archive link / delete
        call(c, "PATCH", f"/projects/{pid}", json={"status": "paused"})
        assert call(c, "GET", f"/projects/{pid}")["status"] == "paused"
        before = snapshot()
        assert call(c, "DELETE", f"/projects/{pid}") == {"id": pid, "deleted": True}
        call(c, "GET", f"/projects/{pid}", 404)
        call(c, "GET", f"/projects/{pid}/status", 404)
        call(c, "DELETE", f"/projects/{pid}", 404)
        assert snapshot() == before
        evil = {"Origin": "http://evil.example"}
        call(c, "POST", "/projects", 403, json={"name": "x"}, headers=evil)
        call(c, "POST", f"/projects/{pid}/run", 403, headers=evil)


def test_run_chains_workflow_jobs_and_status_is_resumable(configured, tmp_path, fake_scan):
    install, calls, followups = fake_scan
    with client() as c:
        install()
        seed(tmp_path)
        excluded = tmp_path / "s1" / "skip"
        excluded.mkdir()
        with db() as conn, transaction(conn):   # an existing override on another folder is never changed
            conn.execute("INSERT INTO folder_overrides(path,action,note,created_at) VALUES (?,?,?,?)",
                         (str(tmp_path / "s1" / "keep"), "include", "user", NOW))
        pid = call(c, "POST", "/projects", json={"name": "Quick", "preset": "quick_tidy"})["id"]
        call(c, "PATCH", f"/projects/{pid}", json={"state": {
            "source_ids": [1], "criteria": {"exclude_folders": [str(excluded)],
                                            "include_folders": [str(tmp_path / "s1" / "keep")]}}})
        before = snapshot()
        status = call(c, "POST", f"/projects/{pid}/run")
        assert status["step"] == "run" and len(status["jobs"]) == 1
        status, states = wait_run(c, pid)
        assert states["run"] == "done", status
        assert calls[0]["source_ids"] == [1] and calls[0]["project_id"] == pid
        assert calls[0]["workflow"] == {"scan": True, "dedup": True, "classify": False, "faces": False,
                                        "ocr": False, "captions": False, "index": False}
        assert followups == [("dedup", {"skip_if_unchanged": True})]
        project = call(c, "GET", f"/projects/{pid}")
        job_id = status["jobs"][0]["id"]
        assert project["state"]["jobs"] == [job_id] and project["state"]["run"]["job_ids"] == [job_id]
        with db() as conn:
            overrides = conn.execute("SELECT path,action,note FROM folder_overrides ORDER BY id").fetchall()
        assert [tuple(o) for o in overrides] == [(str(tmp_path / "s1" / "keep"), "include", "user"),
                                                (str(excluded), "exclude", f"Organization project #{pid}")]
        # review step: counts scoped to the project's sources
        assert {k: status["review_counts"][k] for k in EXPECTED_S1} == EXPECTED_S1
        assert status["review_counts"]["total"] == sum(EXPECTED_S1.values())
        assert states["review"] == "todo"
        call(c, "PATCH", f"/projects/{pid}", json={"step": "review"})
        _, states = steps(c, pid)
        assert states["review"] == "active"
        # the run never decides duplicates or touches archives
        after = snapshot()
        assert {t: after[t] for t in after if t != "folder_overrides"} == \
               {t: before[t] for t in before if t != "folder_overrides"}
        # changing sources makes the run stale
        call(c, "PATCH", f"/projects/{pid}", json={"step": "sources"})
        call(c, "PATCH", f"/projects/{pid}", json={"state": {"source_ids": [1, 2]}})
        _, states = steps(c, pid)
        assert states["run"] == "todo"
        call(c, "PATCH", f"/projects/{pid}", json={"state": {"source_ids": [1]}, "step": "review"})
        first = call(c, "GET", f"/projects/{pid}/status")
    # a new app instance (restart) computes the same status from the database
    with client() as c:
        assert call(c, "GET", f"/projects/{pid}/status") == first


def test_interrupted_run_is_blocked_after_restart_and_rerun(configured, tmp_path, fake_scan):
    install, calls, _ = fake_scan
    with client() as c:
        seed(tmp_path)
        pid = call(c, "POST", "/projects", json={"name": "P", "preset": "quick_tidy"})["id"]
        call(c, "PATCH", f"/projects/{pid}", json={"state": {"source_ids": [2]}})
        with db() as conn, transaction(conn):   # a job that was running when the app stopped
            job = conn.execute("INSERT INTO jobs(kind,state,params_json,created_at) VALUES ('scan','running','{}',?)",
                               (NOW,)).lastrowid
            state = json.loads(conn.execute("SELECT state_json FROM organization_projects WHERE id=?",
                                            (pid,)).fetchone()[0])
            state |= {"jobs": [job], "run": {"job_ids": [job], "source_ids": [2]}}
            conn.execute("UPDATE organization_projects SET state_json=?,step='run' WHERE id=?",
                         (json.dumps(state), pid))
        _, states = steps(c, pid)
        assert states["run"] == "active"
        call(c, "POST", f"/projects/{pid}/run", 409)        # still running
    with client() as c:                                      # restart: runner marks it interrupted
        install()
        status, states = steps(c, pid)
        assert states["run"] == "blocked" and "interrupted" in status["steps"][3]["summary"]
        call(c, "POST", f"/projects/{pid}/run")
        status, states = wait_run(c, pid)
        assert states["run"] == "done" and calls[-1]["source_ids"] == [2]
        assert [j["id"] for j in status["jobs"]][0] == job and len(status["jobs"]) == 2


def test_processing_mode_and_scope_are_saved_with_run(configured, tmp_path, fake_scan):
    install, calls, followups = fake_scan
    with client() as c:
        install()
        seed(tmp_path)
        pid = call(c, "POST", "/projects", json={"name": "Cat", "preset": "product_catalog"})["id"]
        call(c, "PATCH", f"/projects/{pid}", json={"state": {"source_ids": [1, 2]}})
        call(c, "POST", f"/projects/{pid}/run")
        _, states = wait_run(c, pid)
        assert states["run"] == "done"
        assert call(c, "GET", "/settings")["prefs"]["ai_mode"] == "balanced"
        scope = calls[0]["project_scope"]
        assert scope["source_ids"] == [1, 2] and scope["filter"]["min_width"] == 800
        assert calls[0]["workflow"] | {} == {"scan": True, "dedup": True, "classify": True, "faces": False,
                                             "ocr": True, "captions": True, "index": True}
        assert [kind for kind, _ in followups] == ["dedup", "ai", "ai_ocr", "ai_captions", "search_index"]
        assert all(params["project_scope"] == scope and params["ai_mode"] == "advanced"
                   for _, params in followups[1:])
        call(c, "PATCH", f"/projects/{pid}", json={"state": {"processing": {"mode": "fast"}}})
        _, states = steps(c, pid)
        assert states["run"] == "active"
        call(c, "PATCH", f"/projects/{pid}", 409, json={"step": "review"})


def test_project_index_indexes_only_selected_source_format_and_dimensions(configured, tmp_path):
    from imagevault.ai.text import update_index

    with client():
        seed(tmp_path)
        with db() as conn, transaction(conn):
            conn.execute("UPDATE contents SET width=640,height=480 WHERE id IN (1,2,4)")
            conn.execute("UPDATE contents SET format='png' WHERE id=2")
        with db() as conn:
            scope = {"source_ids": [1], "filter": {"formats": ["jpeg"], "min_width": 600}}
            assert update_index(conn, project_scope=scope) == 1
            assert [r[0] for r in conn.execute("SELECT rowid FROM search_fts")] == [1]


def test_preview_archive_verify_follow_the_linked_archive(configured, tmp_path, fake_scan):
    install, _, _ = fake_scan
    with client() as c:
        install()
        seed(tmp_path)
        vault = tmp_path / "vault"
        vault.mkdir()
        pid = call(c, "POST", "/projects", json={"name": "Full"})["id"]
        call(c, "PATCH", f"/projects/{pid}", json={"state": {"source_ids": [1]}})
        call(c, "POST", f"/projects/{pid}/run")
        wait_run(c, pid)
        call(c, "PATCH", f"/projects/{pid}", 409, json={"step": "archive"})   # no archive yet
        call(c, "PATCH", f"/projects/{pid}", json={"step": "preview"})
        status, states = steps(c, pid)
        assert states["review"] == "done" and states["organize"] == "done"
        assert states["preview"] == "active" and status["archive"] is None
        scope = call(c, "GET", f"/projects/{pid}")["archive_scope"]
        with db() as conn:
            aid = managed.create_archive(conn, get_settings(), name="Vault", root=str(vault), scope=scope)
        call(c, "PATCH", f"/projects/{pid}", json={"archive_id": aid})
        status, states = steps(c, pid)
        assert status["archive"]["id"] == aid and status["archive"]["latest_plan_id"] is None
        assert states["preview"] == "active"
        call(c, "PATCH", f"/projects/{pid}", 409, json={"step": "archive"})
        call(c, "PATCH", f"/projects/{pid}", 409, json={"status": "completed"})
        # a previewed plan with pending changes: preview done, archive awaits approval (never auto-executed)
        with db() as conn, transaction(conn):
            archive = conn.execute("SELECT * FROM managed_archives WHERE id=?", (aid,)).fetchone()
            digest = managed.library_digest(conn, archive)
            conn.execute("""INSERT INTO archive_sync_plans(id,archive_id,state,token,state_digest,created_at)
                            VALUES (10,?,'previewed','t',?,?)""", (aid, digest, NOW))
            conn.execute("""INSERT INTO archive_sync_ops(plan_id,seq,op,content_id,to_rel,reason,size,status)
                            VALUES (10,1,'copy',1,'x/one.jpg','new',5,'pending')""")
        call(c, "PATCH", f"/projects/{pid}", json={"step": "archive"})
        status, states = steps(c, pid)
        assert states["preview"] == "done" and states["archive"] == "active"
        assert status["archive"]["pending_actions"] == 1 and "approve 1 change" in status["steps"][7]["summary"]
        assert status["review_counts"]["archive_changes"] == 2      # seeded archive op + this plan's op (scope s1)
        with db() as conn:
            assert conn.execute("SELECT state FROM archive_sync_plans WHERE id=10").fetchone()[0] == "previewed"
            assert conn.execute("SELECT status FROM archive_sync_ops WHERE plan_id=10").fetchone()[0] == "pending"
        call(c, "PATCH", f"/projects/{pid}", 409, json={"step": "verify"})
        call(c, "PATCH", f"/projects/{pid}", 409, json={"step": "done"})
        # executed (by the user, elsewhere) and up to date -> archive done; verified afterwards -> verify done
        with db() as conn, transaction(conn):
            archive = conn.execute("SELECT * FROM managed_archives WHERE id=?", (aid,)).fetchone()
            digest = managed.library_digest(conn, archive)
            conn.execute("UPDATE archive_sync_plans SET state='completed',state_digest=?,executed_at=? WHERE id=10",
                         (digest, NOW))
            conn.execute("UPDATE archive_sync_ops SET status='done' WHERE plan_id=10")
            conn.execute("UPDATE managed_archives SET last_sync_at=? WHERE id=?", (NOW, aid))
        status, states = steps(c, pid)
        assert status["archive"]["status"] == "up_to_date", status["archive"]
        assert states["archive"] == "done" and states["verify"] == "todo"
        call(c, "PATCH", f"/projects/{pid}", 409, json={"step": "done"})
        call(c, "PATCH", f"/projects/{pid}", json={"step": "verify"})
        with db() as conn, transaction(conn):
            # The verification job creates a new preview with zero actionable operations.
            conn.execute("""INSERT INTO archive_sync_plans(id,archive_id,state,token,state_digest,created_at)
                            VALUES (11,?,'previewed','v',?,?)""", (aid, digest, NOW))
            conn.execute("UPDATE managed_archives SET last_verified_at=? WHERE id=?",
                         ("2026-12-02T10:00:00+00:00", aid))
        call(c, "PATCH", f"/projects/{pid}", json={"step": "done", "status": "completed"})
        status, states = steps(c, pid)
        assert states["verify"] == "done" and states["done"] == "done" and status["next_step"] == "done"
        # unlinking keeps the archive (DB only)
        call(c, "PATCH", f"/projects/{pid}", json={"archive_id": None})
        assert call(c, "GET", f"/archives/{aid}")["id"] == aid
