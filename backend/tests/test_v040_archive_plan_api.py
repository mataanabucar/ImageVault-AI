"""v0.4.0 M2 (Agent P): /api/archives end to end through the job runner, incl. library isolation."""
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from imagevault.api.app import create_app
from test_v040_archive_plan_core import env  # noqa: F401
from test_dedup_pipeline import library  # noqa: F401


def _client():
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


def test_archive_api_adopt_plan_execute_and_isolation(env):
    env.export("category")
    env.conn.close()                       # the app owns the database from here on
    root = str(env.root)
    with _client() as client:
        assert _call(client, "GET", "/archives") == []
        _call(client, "POST", "/archives/adopt/preview", 409, json={"root": str(env.source)})
        _call(client, "POST", "/archives/adopt/preview", 403, json={"root": root},
              headers={"Origin": "http://evil.example"})
        job = _wait(client, _call(client, "POST", "/archives/adopt/preview", json={"root": root, "name": "R1"}))
        scan = _call(client, "GET", f"/archives/adopt/{job['id']}")
        assert scan["totals"]["verified"] > 3 and scan["root"] == root
        assert len(_call(client, "GET", f"/archives/adopt/{job['id']}?class=verified&limit=2")["verified"]) == 2
        _call(client, "POST", f"/archives/adopt/{job['id']}/apply", 422, json={"claim_rel_paths": []})
        archive = _call(client, "POST", f"/archives/adopt/{job['id']}/apply",
                        json={"confirm": True, "claim_all_verified": True})
        aid = archive["id"]
        assert archive["online"] and archive["dirty"] and archive["adoption"]["entries"] == scan["totals"]["verified"]
        listed = _call(client, "GET", "/archives")
        assert [a["id"] for a in listed] == [aid] and listed[0]["counts"]["active"] == scan["totals"]["verified"]

        _wait(client, _call(client, "POST", f"/archives/{aid}/plan"))
        archive = _call(client, "GET", f"/archives/{aid}")
        assert archive["status"] == "up_to_date" and not archive["dirty"]
        plan = _call(client, "GET", f"/archives/{aid}/plans/{archive['latest_plan_id']}")
        assert plan["summary"]["unchanged"] == scan["totals"]["verified"] and plan["ops"] == []

        _call(client, "PATCH", f"/archives/{aid}", json={"organization": {"layout": "date"}})
        assert _call(client, "GET", "/archives")[0]["status"] == "out_of_sync"
        _wait(client, _call(client, "POST", f"/archives/{aid}/plan", json={"verify": True}))
        archive = _call(client, "GET", f"/archives/{aid}")
        assert archive["status"] == "awaiting_review"
        pid = archive["latest_plan_id"]
        plan = _call(client, "GET", f"/archives/{aid}/plans/{pid}?op=move&limit=1")
        assert plan["summary"]["move"] == plan["total"] > 1 and len(plan["ops"]) == 1 and plan["token"]
        first = plan["ops"][0]["id"]
        patched = _call(client, "PATCH", f"/archives/{aid}/plans/{pid}/ops", json={"op_ids": [first], "postponed": True})
        assert patched["selected"]["move"] == plan["total"] - 1
        assert patched["token"] and patched["token"] != plan["token"]          # every edit rotates the token
        _call(client, "PATCH", f"/archives/{aid}/plans/{pid}/ops", 404, json={"op_ids": [999999], "selected": False})
        _call(client, "POST", f"/archives/{aid}/plans/{pid}/execute", 409, json={"token": plan["token"], "confirm": True})
        body = {"token": patched["token"], "confirm": True}
        _call(client, "POST", f"/archives/{aid}/plans/{pid}/execute", 422, json={"token": patched["token"]})
        _call(client, "POST", f"/archives/{aid}/plans/{pid}/execute", 409, json={"token": "wrong", "confirm": True})
        _wait(client, _call(client, "POST", f"/archives/{aid}/plans/{pid}/execute", json=body))
        _call(client, "POST", f"/archives/{aid}/plans/{pid}/execute", 409, json=body)      # not previewed anymore
        plan = _call(client, "GET", f"/archives/{aid}/plans/{pid}")
        assert plan["status_counts"] == {"done": plan["total"] - 1, "postponed": 1}
        history = _call(client, "GET", f"/archives/{aid}/history")
        assert history["plans"][0]["id"] == pid and history["plans"][0]["undoable"]

        # A superseded preview can never be executed.
        _wait(client, _call(client, "POST", f"/archives/{aid}/plan"))
        old = _call(client, "GET", f"/archives/{aid}")["latest_plan_id"]
        old_token = _call(client, "GET", f"/archives/{aid}/plans/{old}")["token"]
        _wait(client, _call(client, "POST", f"/archives/{aid}/plan"))
        _call(client, "POST", f"/archives/{aid}/plans/{old}/execute", 409, json={"token": old_token, "confirm": True})

        # Library isolation: another library sees no archives and cannot claim this folder.
        second = _call(client, "POST", "/libraries", json={"name": "Second"})
        _call(client, "POST", f"/libraries/{second['id']}/activate")
        try:
            assert _call(client, "GET", "/archives") == []
            refused = _call(client, "POST", "/archives", 409, json={"name": "Steal", "root": root})
            assert "SAFETY" in refused["detail"] and "another library" in refused["detail"], refused
            _call(client, "POST", "/archives", 409, json={"name": "Inside", "root": str(env.root / "2020")})
        finally:
            _call(client, "POST", "/libraries/default/activate")
        assert [a["id"] for a in _call(client, "GET", "/archives")] == [aid]

        before = sorted(p.name for p in env.root.rglob("*"))
        assert _call(client, "DELETE", f"/archives/{aid}")["files_touched"] == 0
        assert sorted(p.name for p in env.root.rglob("*")) == before
        assert _call(client, "GET", "/archives") == []
