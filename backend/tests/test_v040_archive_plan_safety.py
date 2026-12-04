"""v0.4.0 M2 review fixes (planner / adoption / registry / API): B2, B3, B4, B6, S1, S4, S5, names/paths."""
from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import PurePosixPath

import pytest

from imagevault import safety
from imagevault.archive import adopt, desired, managed, planner
from imagevault.db.database import connect, transaction
from imagevault.jobs.context import NullJobContext
from test_v040_archive_plan_core import ZERO, counts, env, unique_content  # noqa: F401
from test_v040_archive_plan_adopt import snapshot
from test_dedup_pipeline import library  # noqa: F401


def _replace_with_identical_bytes(path):
    """Same bytes, different file (new identity): what a sync tool or a user copy-back produces."""
    data = path.read_bytes()
    path.unlink()
    path.write_bytes(data)


# =============================================================================== B2 ownership
def test_identical_replacement_is_a_conflict_and_never_quarantined(env):
    env.export("category")
    archive_id, _, _ = env.adopt()
    entry = env.entries(archive_id)[0]
    target = env.path(entry["rel_path"])
    _replace_with_identical_bytes(target)
    with safety.open_source_readonly(target) as handle:
        assert list(safety.file_identity(handle)) != json.loads(entry["identity_json"])
    for verify in (False, True):
        _, summary, ops = env.plan(archive_id, verify=verify)
        assert counts(summary) == ZERO | {"conflict": 1}
        assert (ops[0]["entry_id"], ops[0]["reason"]) == (entry["id"], planner.REPLACED_REASON)
        after = next(e for e in env.entries(archive_id) if e["id"] == entry["id"])
        assert after["identity_json"] == entry["identity_json"] and after["state"] == "conflict"
    # No longer eligible: still a conflict, never a quarantine of a file we do not own.
    env.exclude(entry["content_id"])
    plan_id, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"conflict": 1} and not any(op["op"] == "quarantine" for op in ops)
    assert planner.REPLACED_REASON in ops[0]["reason"]
    before = snapshot(env.root)
    env.simulate(archive_id, plan_id)
    assert snapshot(env.root) == before and target.is_file()
    assert not (env.root / ".imagevault-quarantine").exists()


def test_intact_entries_record_mtime_but_never_rewrite_identity(env):
    env.export("category")
    archive_id, _, _ = env.adopt()
    with transaction(env.conn):
        env.conn.execute("UPDATE archive_entries SET mtime_ns=NULL WHERE archive_id=?", (archive_id,))
    entries = env.entries(archive_id)
    _, summary, _ = env.plan(archive_id)
    assert summary["hashed"] == len(entries)                 # unknown mtime: hashed once, then recorded
    after = env.entries(archive_id)
    assert all(e["mtime_ns"] for e in after)
    assert [e["identity_json"] for e in after] == [e["identity_json"] for e in entries]
    _, summary, _ = env.plan(archive_id)
    assert summary["hashed"] == 0


# =============================================================================== B3 adoption claims
def _scan(env):
    return adopt.scan(env.conn, NullJobContext(), env.settings, {"root": str(env.root)})


def test_adoption_with_empty_claims_claims_nothing(env):
    env.export("category")
    path = _scan(env)
    verified = adopt.summarize(path)["totals"]["verified"]
    archive_id, report = adopt.apply_results(env.conn, path, env.settings)
    assert report["entries"] == report["claimed"] == report["missing"] == 0
    assert report["unclaimed_verified"] == verified and not report["claim_all_verified"]
    assert env.entries(archive_id) == []
    untracked = env.conn.execute("SELECT count(*) FROM archive_untracked WHERE archive_id=?", (archive_id,)).fetchone()[0]
    assert untracked == verified
    # Unowned files are never targets of an action: every desired path is a conflict.
    _, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"conflict": verified}
    assert {op["reason"] for op in ops} == {"untracked file at target"}


def test_claim_all_verified_claims_verified_only(env):
    content, _ = unique_content(env)
    env.export("category")
    src = env.conn.execute("SELECT path FROM files WHERE content_id=?", (content,)).fetchone()[0]
    (env.root / "extra").mkdir()
    shutil.copyfile(src, env.root / "extra" / "copy.jpg")
    path = _scan(env)
    totals = adopt.summarize(path)["totals"]
    assert totals["matched_untracked"] == 1
    archive_id, report = adopt.apply_results(env.conn, path, env.settings, claim_all_verified=True)
    assert report["entries"] == totals["verified"] and report["claimed"] == 0
    assert "extra/copy.jpg" not in {e["rel_path"] for e in env.entries(archive_id)}
    assert all(e["origin"] == "export" and e["identity_json"] and e["mtime_ns"] for e in env.entries(archive_id))


def test_selected_claims_only(env):
    env.export("category")
    path = _scan(env)
    chosen = adopt.summarize(path)["verified"][0]["rel_path"]
    archive_id, report = adopt.apply_results(env.conn, path, env.settings, claim_rel_paths=[chosen])
    assert report["entries"] == 1 and [e["rel_path"] for e in env.entries(archive_id)] == [chosen]


def test_files_changed_between_scan_and_apply_are_skipped(env):
    env.export("category")
    path = _scan(env)
    verified = adopt.summarize(path)["verified"]
    edited, swapped = verified[0]["rel_path"], verified[1]["rel_path"]
    data = env.path(edited).read_bytes()
    env.path(edited).write_bytes(bytes([data[0] ^ 1]) + data[1:])      # same size, same identity, new bytes
    _replace_with_identical_bytes(env.path(swapped))                    # same bytes, new identity
    before = snapshot(env.root)
    archive_id, report = adopt.apply_results(env.conn, path, env.settings, claim_all_verified=True)
    assert snapshot(env.root) == before
    skipped = {s["rel_path"]: s["reason"] for s in report["skipped_claims"]}
    assert set(skipped) == {edited, swapped}
    assert all(reason.startswith("changed since the scan") for reason in skipped.values())
    assert report["entries"] == len(verified) - 2
    owned = {e["rel_path"] for e in env.entries(archive_id)}
    assert edited not in owned and swapped not in owned


def test_historical_export_identity_is_checked_at_scan(env):
    env.export("category")
    first = env.conn.execute("SELECT dest_path FROM export_items WHERE status='verified' ORDER BY id").fetchone()[0]
    rel = managed.to_rel(env.root, first)
    _replace_with_identical_bytes(env.path(rel))     # bytes still match the export record, the file does not
    path = _scan(env)
    result = adopt.summarize(path)
    assert rel not in {v["rel_path"] for v in result["verified"]}
    (row,) = [m for m in result["matched_untracked"] if m["rel_path"] == rel]
    assert "different file" in row["reason"]
    assert all(v["identity_verified"] for v in result["verified"])
    archive_id, report = adopt.apply_results(env.conn, path, env.settings, claim_all_verified=True)
    assert rel not in {e["rel_path"] for e in env.entries(archive_id)}    # needs an explicit claim
    assert report["entries"] == len(result["verified"])


# =============================================================================== B6 registration race
def test_archive_and_source_registration_are_serialized(env):
    env.root.mkdir()
    errors, done = [], threading.Event()

    def register_archive():
        with closing(connect(env.settings.db_path)) as conn:
            try:
                managed.create_archive(conn, env.settings, name="Late", root=str(env.root))
            except Exception as exc:   # noqa: BLE001
                errors.append(exc)
            finally:
                done.set()

    with safety.boundary_lock:          # a source registration holds the boundary lock ...
        worker = threading.Thread(target=register_archive)
        worker.start()
        time.sleep(0.4)
        assert not done.is_set()        # ... so archive registration waits for it
        with transaction(env.conn):     # the source registered meanwhile covers the archive folder
            env.conn.execute("INSERT INTO sources(path,created_at) VALUES (?,?)", (str(env.root), "now"))
    worker.join(30)
    assert done.is_set() and len(errors) == 1 and isinstance(errors[0], safety.SafetyError)
    assert not env.conn.execute("SELECT 1 FROM managed_archives").fetchone()


def test_archive_refuses_any_source_overlap_and_sources_refuse_archives(env):
    from fastapi.testclient import TestClient
    from imagevault.api.app import create_app
    (env.root / "inner").mkdir(parents=True)
    for bad in (env.source, env.source / "sub", env.tmp):
        bad.mkdir(exist_ok=True)
        with pytest.raises(safety.SafetyError):
            managed.create_archive(env.conn, env.settings, name="bad", root=str(bad))
    managed.create_archive(env.conn, env.settings, name="A", root=str(env.root))
    env.conn.close()
    with TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 52123)) as client:
        for path in (env.root, env.root / "inner"):
            response = client.post("/api/sources", json={"path": str(path)})
            assert response.status_code >= 400, response.text


# =============================================================================== S1 recovery
def test_unresolved_journal_intents_refuse_planning(env, monkeypatch):
    from imagevault.archive import sync
    env.export("category")
    archive_id, _, _ = env.adopt()
    monkeypatch.setattr(sync, "recover", lambda conn, aid, settings: {"archive_id": aid, "unresolved": 2})
    with pytest.raises(managed.ArchiveConflict, match="could not be reconciled"):
        env.plan(archive_id)
    assert not env.conn.execute("SELECT 1 FROM archive_sync_plans").fetchone()
    assert managed.view(env.conn, env.archive(archive_id))["status"] == "conflicts"
    reports = managed.recover_all(env.conn, env.settings)
    assert [r["unresolved"] for r in reports] == [2]
    monkeypatch.setattr(sync, "recover", lambda conn, aid, settings: {"archive_id": aid, "unresolved": 0})
    env.plan(archive_id)
    assert managed.view(env.conn, env.archive(archive_id))["status"] == "up_to_date"


def test_recover_all_backfills_uuids(env):
    env.root.mkdir()
    archive_id = managed.create_archive(env.conn, env.settings, name="A", root=str(env.root))
    assert env.archive(archive_id)["uuid"]
    with transaction(env.conn):
        env.conn.execute("UPDATE managed_archives SET uuid=NULL")
    reports = managed.recover_all(env.conn, env.settings)
    assert env.archive(archive_id)["uuid"] and reports[0]["archive_id"] == archive_id


# =============================================================================== S5 name digests
def test_name_digest_flows_to_ops_and_kept_names_are_marked(env):
    env.export("category")
    archive_id, _, _ = env.adopt()
    env.plan(archive_id)
    entries = env.entries(archive_id)
    assert all(e["name_digest"] and not e["name_digest"].startswith(desired.KEPT) for e in entries)
    managed.patch_archive(env.conn, archive_id, naming={"enabled": True, "template": "custom",
                                                        "custom_template": "{short_hash}"})
    plan_id, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"rename": len(entries)}
    digests = {op["name_digest"] for op in ops}
    assert len(digests) == len(ops) and all(d and not d.startswith(desired.KEPT) for d in digests)
    env.simulate(archive_id, plan_id)
    by_entry = {e["id"]: e for e in env.entries(archive_id)}
    assert all(by_entry[op["entry_id"]]["name_digest"] == op["name_digest"] for op in ops)
    _, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO and not ops


def test_sticky_names_not_produced_by_the_inputs_are_marked_kept(env):
    env.export("category")
    archive_id, _, _ = env.adopt()          # adopted entries carry no digest yet
    managed.patch_archive(env.conn, archive_id, naming={"enabled": True, "template": "custom",
                                                        "custom_template": "{short_hash}"})
    _, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO           # sticky: an adopted name is kept ...
    assert all(e["name_digest"].startswith(desired.KEPT) for e in env.entries(archive_id))   # ... and marked so
    managed.patch_archive(env.conn, archive_id, naming={"enabled": True, "template": "custom",
                                                        "custom_template": "{short_hash}-x"})
    _, summary, ops = env.plan(archive_id)   # inputs changed: now the names are computed
    assert summary["rename"] == len(env.entries(archive_id))
    assert all(op["name_digest"] and not op["name_digest"].startswith(desired.KEPT) for op in ops)


# =============================================================================== names / paths
def test_reserved_names_are_refused():
    root = "C:\\A"
    for bad in (".ivpart-0123abcd", "x/.IVPART-1.jpg", ".imagevault-quarantine/1/a.jpg",
                ".imagevault-quarantine-old/a.jpg", "CON.jpg", "dir/nul", "a./b.jpg", "a/b. ", "a/b?.jpg"):
        assert desired.path_problem(root, bad), bad
    assert desired.path_problem(root, "2020/01/photo.jpg") is None
    from imagevault import organization as org
    assert org.safe_component(".ivpart-x.jpg") == "_.ivpart-x.jpg"
    assert org.safe_component(".imagevault-quarantine") == "_.imagevault-quarantine"
    assert org.safe_component("photo.jpg") == "photo.jpg"


@pytest.mark.parametrize("template", [".ivpart-{name}", ".imagevault-quarantine-x/{name}", "{category}/LPT1/{name}"])
def test_templates_never_produce_reserved_targets(env, template):
    env.root.mkdir()
    archive_id = managed.create_archive(env.conn, env.settings, name="A", root=str(env.root),
                                        organization={"layout": "custom", "template": template})
    _, summary, ops = env.plan(archive_id)
    assert summary["copy"] == summary["eligible"] > 0 and summary["conflict"] == 0
    assert all(desired.path_problem(env.root, op["to_rel"]) is None for op in ops)


def test_long_names_are_shortened_deterministically(env):
    env.root.mkdir()
    budget = desired.rel_budget(env.root)
    assert 40 < budget < 175
    pad = "y" * (budget - 10)
    archive_id = managed.create_archive(env.conn, env.settings, name="A", root=str(env.root),
                                        organization={"layout": "custom", "template": "{stem}" + pad + ".{ext}"})
    _, summary, ops = env.plan(archive_id)
    assert summary["copy"] == summary["eligible"] > 0 and summary["conflict"] == 0
    for op in ops:
        assert len(op["to_rel"]) <= budget and "~" in op["to_rel"]
        assert desired.path_problem(env.root, op["to_rel"]) is None
        quarantine = f"{env.root}\\.imagevault-quarantine\\{'9' * desired.QUARANTINE_TAG_MAX}\\{op['to_rel']}"
        assert len(quarantine) <= desired.MAX_PATH
    _, _, again = env.plan(archive_id)
    assert [op["to_rel"] for op in again] == [op["to_rel"] for op in ops]          # deterministic
    assert desired.fit_name(env.root, "", "a" * 300 + ".jpg") == desired.fit_name(env.root, "", "a" * 300 + ".jpg")


def test_too_deep_folders_are_conflicts(env):
    env.root.mkdir()
    budget = desired.rel_budget(env.root)
    folder = "x" * min(185, budget + 5)
    archive_id = managed.create_archive(env.conn, env.settings, name="A", root=str(env.root),
                                        organization={"layout": "custom", "template": folder + "/{name}"})
    _, summary, ops = env.plan(archive_id)
    assert summary["conflict"] == summary["eligible"] > 0 and summary["copy"] == 0
    assert all("too long" in op["reason"] or "too deep" in op["reason"] for op in ops)
    assert all(op["selected"] == 0 for op in ops)


# =============================================================================== API: B4 / S4 / S1
def _api(env):
    from fastapi.testclient import TestClient
    from imagevault.api.app import create_app
    return TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 52123))


def _call(client, method, route, status=200, **kwargs):
    response = client.request(method, f"/api{route}", **kwargs)
    assert response.status_code == status, response.text
    return response.json()


def _wait(client, job):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job = _call(client, "GET", f"/jobs/{job['id']}")
        if job["state"] == "completed":
            return job
        assert job["state"] not in ("failed", "cancelled", "interrupted"), job
        time.sleep(0.05)
    pytest.fail(f"Job did not finish: {job}")


def test_api_approval_freeze_confirmations_and_recovery(env, monkeypatch):
    env.export("category")
    aid, _, _ = env.adopt()
    managed.patch_archive(env.conn, aid, organization={"layout": "date"})
    content = env.entries(aid)[0]["content_id"]
    db_path = env.settings.db_path
    env.conn.close()
    with _api(env) as client:
        _wait(client, _call(client, "POST", f"/archives/{aid}/plan"))
        pid = _call(client, "GET", f"/archives/{aid}")["latest_plan_id"]
        plan = _call(client, "GET", f"/archives/{aid}/plans/{pid}")
        assert plan["ops"] and all("name_digest" in op for op in plan["ops"])
        first = plan["ops"][0]["id"]
        patched = _call(client, "PATCH", f"/archives/{aid}/plans/{pid}/ops", json={"op_ids": [first], "selected": False})
        assert patched["token"] != plan["token"]
        assert _call(client, "GET", f"/archives/{aid}/plans/{pid}")["token"] == patched["token"]
        refused = _call(client, "POST", f"/archives/{aid}/plans/{pid}/execute", 409,
                        json={"token": plan["token"], "confirm": True})
        assert refused["detail"]["code"] == "plan_token"

        # Stale: the library changed after the preview.
        with closing(sqlite3.connect(db_path)) as raw:
            raw.execute("UPDATE files SET excluded=1 WHERE content_id=?", (content,))
            raw.commit()
        refused = _call(client, "POST", f"/archives/{aid}/plans/{pid}/execute", 409,
                        json={"token": patched["token"], "confirm": True})
        assert refused["detail"]["code"] == "plan_stale"
        assert _call(client, "GET", f"/archives/{aid}/plans/{pid}")["stale"]
        with closing(sqlite3.connect(db_path)) as raw:
            raw.execute("UPDATE files SET excluded=0 WHERE content_id=?", (content,))
            raw.commit()

        # While a sync job for the archive is queued, the selection is frozen.
        with closing(sqlite3.connect(db_path)) as raw:
            fake = raw.execute("INSERT INTO jobs(kind,state,params_json,created_at) VALUES ('archive_sync','paused',?,"
                               "'now')", (json.dumps({"archive_id": aid, "plan_id": pid}),)).lastrowid
            raw.commit()
        refused = _call(client, "PATCH", f"/archives/{aid}/plans/{pid}/ops", 409, json={"op_ids": [first], "selected": True})
        assert refused["detail"]["code"] == "plan_frozen"
        _call(client, "POST", f"/archives/{aid}/plans/{pid}/execute", 409, json={"token": patched["token"], "confirm": True})
        with closing(sqlite3.connect(db_path)) as raw:
            raw.execute("UPDATE jobs SET state='cancelled' WHERE id=?", (fake,))
            raw.commit()

        job = _call(client, "POST", f"/archives/{aid}/plans/{pid}/execute", json={"token": patched["token"], "confirm": True})
        assert job["params"]["token"] == patched["token"] and job["params"]["state_digest"] == plan["state_digest"]
        assert first not in job["params"]["op_ids"] and len(job["params"]["op_ids"]) == len(plan["ops"]) - 1
        _wait(client, job)
        refused = _call(client, "PATCH", f"/archives/{aid}/plans/{pid}/ops", 409, json={"op_ids": [first], "selected": True})
        assert refused["detail"]["code"] == "plan_frozen"

        # S4: undo and restore need confirm: true.
        _call(client, "POST", f"/archives/{aid}/plans/{pid}/undo", 422)
        _call(client, "POST", f"/archives/{aid}/plans/{pid}/undo", 422, json={})
        _call(client, "POST", f"/archives/{aid}/plans/{pid}/undo", 422, json={"confirm": False})
        _call(client, "POST", f"/archives/{aid}/quarantine/1/restore", 422)
        _call(client, "POST", f"/archives/{aid}/quarantine/1/restore", 422, json={"confirm": False})
        _wait(client, _call(client, "POST", f"/archives/{aid}/plans/{pid}/undo", json={"confirm": True}))

        # S1: unresolved journal intents refuse planning with a clear 409.
        from imagevault.archive import sync
        monkeypatch.setattr(sync, "recover", lambda conn, archive_id, settings: {"archive_id": archive_id,
                                                                                  "unresolved": 1})
        refused = _call(client, "POST", f"/archives/{aid}/plan", 409)
        assert "could not be reconciled" in refused["detail"]
        assert _call(client, "GET", f"/archives/{aid}")["status"] == "conflicts"
