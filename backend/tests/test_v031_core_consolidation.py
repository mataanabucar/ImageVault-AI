"""v0.3.1 consolidation (contract C5): exact stored plans, stale rejection, scopes, manual decisions,
meaningful variants, export scope and detectable naming failures. Uses the derivative fixture library
from test_derivatives (tmp_path only; sources are never modified)."""
from __future__ import annotations

import json
from contextlib import closing

import pytest

from imagevault.db.database import connect, utcnow

from test_derivatives import _client, _group_of, _snapshot, lib  # noqa: F401  (pytest fixture)


def _preview(c, **body):
    response = c.post("/api/duplicates/auto-decide/preview", json=body)
    assert response.status_code == 200, response.text
    plan = response.json()
    assert plan["plan_id"] and len(plan["token"]) == 32
    return plan


def _apply(c, plan, **extra):
    return c.post("/api/duplicates/auto-decide/apply",
                  json={"plan_id": plan["plan_id"], "token": plan["token"], "confirm": True} | extra)


def _groups(plan):
    return {g["group_id"]: g for g in plan["groups"]}


def _db(settings):
    return closing(connect(settings.db_path))


def test_apply_uses_exactly_the_stored_plan(lib, monkeypatch):
    settings, src, p, ids, before = lib
    with _client() as c:
        plan = _preview(c)
        with _db(settings) as conn:
            row = conn.execute("SELECT * FROM decision_plans WHERE id=?", (plan["plan_id"],)).fetchone()
            stored = json.loads(row["plan_json"])
        assert row["kind"] == "auto_decide" and row["state"] == "previewed" and row["state_digest"]
        assert {g["group_id"]: g["keep"] for g in stored["groups"]} == \
            {g["group_id"]: g["keep_content_ids"] for g in plan["groups"]}
        # Apply never regenerates the decisions.
        from imagevault.api.routes import duplicates
        monkeypatch.setattr(duplicates, "_auto_plan", lambda *a, **k: pytest.fail("apply regenerated the plan"))
        assert _apply(c, plan, token="0" * 32).status_code == 409
        result = _apply(c, plan)
        assert result.status_code == 200, result.text
        assert result.json()["items_excluded"] == plan["total_items"]
        for gid, decision in _groups(plan).items():
            group = c.get(f"/api/duplicates/groups/{gid}").json()
            assert group["status"] == "reviewed"
            assert sorted(m["content_id"] for m in group["members"] if m["user_keep"]) == decision["keep_content_ids"]
        with _db(settings) as conn:
            assert conn.execute("SELECT state,applied_at IS NOT NULL FROM decision_plans WHERE id=?",
                                (plan["plan_id"],)).fetchone()[:] == ("applied", 1)
        again = _apply(c, plan)
        assert again.status_code == 409 and again.json()["detail"]["code"] == "plan_applied"
        # still an undoable batch
        assert c.post("/api/duplicates/bulk-review/undo", json={"batch_id": result.json()["batch_id"]}).json()["restored"] \
            == result.json()["groups_updated"]
    assert _snapshot(src) == before


def test_stale_plan_is_rejected_with_changed_groups(lib):
    settings, src, p, ids, before = lib
    with _client() as c:
        dress = _group_of(c, ids["master"])
        camera = _group_of(c, ids["camera"])
        plan = _preview(c)
        assert {dress["id"], camera["id"]} <= set(_groups(plan))
        # The user decides the dress group manually after the preview.
        c.post(f"/api/duplicates/groups/{dress['id']}/decision",
               json={"action": "override", "keep_content_ids": [ids["master"], ids["jpeg"]]})
        stale = _apply(c, plan)
        assert stale.status_code == 409
        assert stale.json()["detail"]["code"] == "plan_stale"
        assert stale.json()["detail"]["changed_groups"] == [dress["id"]]
        # nothing was applied: the untouched group keeps its automatic status
        assert _group_of(c, ids["camera"])["status"] == camera["status"]
        with _db(settings) as conn:
            assert conn.execute("SELECT state FROM decision_plans WHERE id=?", (plan["plan_id"],)).fetchone()[0] == "stale"
        # A member losing its available file also makes the plan stale.
        plan = _preview(c)
        with _db(settings) as conn:
            conn.execute("UPDATE files SET status='missing' WHERE content_id=?", (ids["converted_png"],))
        stale = _apply(c, plan)
        assert stale.status_code == 409 and stale.json()["detail"]["changed_groups"] == [camera["id"]]
        # A newer preview supersedes an older one.
        older, newer = _preview(c), _preview(c)
        assert _apply(c, older).json()["detail"]["code"] == "plan_superseded"
        assert _apply(c, newer).status_code == 200
    assert _snapshot(src) == before


def test_scopes(lib):
    settings, src, p, ids, before = lib
    with _client() as c:
        dress, camera = _group_of(c, ids["master"])["id"], _group_of(c, ids["camera"])["id"]
        whole = set(_groups(_preview(c)))
        assert {dress, camera} <= whole
        assert set(_groups(_preview(c, scope={}))) == whole
        assert set(_groups(_preview(c, scope={"content_ids": [ids["camera"]]}))) == {camera}
        with _db(settings) as conn:
            now = utcnow()
            conn.execute("INSERT INTO categories(id,name,kind,created_at) VALUES (70,'Dresses','custom',?)", (now,))
            conn.execute("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                            VALUES (?,70,0.9,'ai','auto',?)""", (ids["jpeg"], now))
            source_id = conn.execute("SELECT id FROM sources").fetchone()[0]
        assert set(_groups(_preview(c, scope={"category_ids": [70]}))) == {dress}
        assert set(_groups(_preview(c, scope={"source_ids": [source_id]}))) == whole
        assert _preview(c, scope={"source_ids": [source_id + 99]})["groups"] == []
        assert set(_groups(_preview(c, scope={"filter": {"text": "dcim"}}))) == {camera}
        # criteria are ANDed
        assert _preview(c, scope={"category_ids": [70], "filter": {"text": "dcim"}})["groups"] == []
        scoped = _preview(c, scope={"content_ids": [ids["camera"]]})
        assert scoped["scope"] == {"content_ids": [ids["camera"]]}
        assert _apply(c, scoped).status_code == 200
        assert _group_of(c, ids["camera"])["status"] == "reviewed"
        assert _group_of(c, ids["master"])["status"] != "reviewed"   # outside the scope: untouched
    assert _snapshot(src) == before


def test_manual_decisions_preserved_and_variants_kept(lib):
    settings, src, p, ids, before = lib
    with _client() as c:
        dress = _group_of(c, ids["master"])["id"]
        c.post(f"/api/duplicates/groups/{dress}/decision",
               json={"action": "override", "keep_content_ids": [ids["master"], ids["webp_small"]]})
        plan = _preview(c, mode="one_per_group")
        assert dress not in _groups(plan) and plan["skipped_decided_groups"] >= 1
        assert _apply(c, plan).status_code == 200
        kept = {m["content_id"] for m in _group_of(c, ids["master"])["members"] if m["user_keep"]}
        assert kept == {ids["master"], ids["webp_small"]}               # manual decision untouched
        replaced = _preview(c, mode="one_per_group", replace_manual=True)
        group = _groups(replaced)[dress]
        assert ids["edited"] in group["keep_content_ids"]               # meaningful variant never excluded
        assert ids["edited"] not in {e["content_id"] for e in group["exclude"]}
        assert _apply(c, replaced).status_code == 200
        kept = {m["content_id"] for m in _group_of(c, ids["master"])["members"] if m["user_keep"]}
        assert kept == {ids["master"], ids["edited"]}
    assert _snapshot(src) == before


def test_export_scope_and_naming_failure_state(lib, tmp_path, monkeypatch):
    settings, src, p, ids, before = lib
    with _client() as c:
        plan = c.post("/api/exports/plan", json={"dest_root": str(tmp_path / "out1"),
                                                 "scope": {"content_ids": [ids["camera"], ids["converted_png"]]}})
        assert plan.status_code == 200, plan.text
        body = plan.json()
        assert body["scope"] == {"content_ids": [ids["camera"], ids["converted_png"]]} and body["plan_error"] is None
        items = c.get(f"/api/exports/{body['id']}/items?limit=500").json()["items"]
        assert {i["content_id"] for i in items} <= {ids["camera"], ids["converted_png"]} and items
        whole = c.post("/api/exports/plan", json={"dest_root": str(tmp_path / "out2")}).json()
        assert whole["files_planned"] > body["files_planned"]
        by_source = c.post("/api/exports/plan", json={"dest_root": str(tmp_path / "out3"),
                                                      "scope": {"filter": {"text": "dcim"}}}).json()
        planned = c.get(f"/api/exports/{by_source['id']}/items?limit=500").json()["items"]
        assert {i["content_id"] for i in planned} == {ids["camera"]}
        # A filename-planning failure leaves a detectable error state on the plan.
        from imagevault.naming import service as naming

        def broken(*_a, **_k):
            raise RuntimeError("naming exploded")
        monkeypatch.setattr(naming, "apply_names", broken)
        failed = c.post("/api/exports/plan", json={"dest_root": str(tmp_path / "out4"),
                                                   "naming": {"enabled": True}})
        assert failed.status_code == 200, failed.text
        assert failed.json()["plan_error"]["stage"] == "naming"
        assert "naming exploded" in failed.json()["plan_error"]["message"]
        assert c.get(f"/api/exports/{failed.json()['id']}").json()["plan_error"]["stage"] == "naming"
        # Plan failures (invalid destination) are HTTP errors with a detail message.
        bad = c.post("/api/exports/plan", json={"dest_root": str(src / "inside-source")})
        assert bad.status_code >= 400 and bad.json()["detail"]
    assert _snapshot(src) == before
