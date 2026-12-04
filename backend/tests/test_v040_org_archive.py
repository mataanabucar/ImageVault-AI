"""v0.4.0 M3: the ``organized`` layout in managed archives (desired state, sync plan moves, lazy dirty digest)
and organized export planning. Real fixtures + real planner/executor (archive/sync.py)."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from imagevault import organization as org
from imagevault.api.app import create_app
from imagevault.api.schemas import ExportRequest
from imagevault.archive import managed
from imagevault.db.database import transaction, utcnow
from imagevault.export.service import plan_export
from test_dedup_pipeline import library  # noqa: F401
from test_v040_archive_plan_core import counts, env, unique_content  # noqa: F401


def _category(conn, name, priority=0, parent=None, organizational=1):
    with transaction(conn):
        return conn.execute("""INSERT INTO categories(name,kind,created_at,priority,parent_id,organizational)
                               VALUES (?,'custom',?,?,?,?)""", (name, utcnow(), priority, parent,
                                                                organizational)).lastrowid


def _assign(conn, content_id, category_id):
    with transaction(conn):
        conn.execute("""INSERT OR REPLACE INTO content_categories(content_id,category_id,score,source,state,updated_at)
                        VALUES (?,?,0.9,'user','confirmed',?)""", (content_id, category_id, utcnow()))


def _organized_archive(env, **organization):
    env.root.mkdir()
    return managed.create_archive(env.conn, env.settings, name="Organized", root=str(env.root),
                                  organization={"layout": "organized", **organization})


def _dirty(env, archive_id):
    return managed.evaluate(env.conn, env.archive(archive_id), write=False)["dirty"]


def test_organized_archive_moves_when_primary_changes_without_recopy(env):
    target, name = unique_content(env)
    products = _category(env.conn, "Diamond Dyes Products", priority=5)
    shirts = _category(env.conn, "Shirts", parent=products)
    _assign(env.conn, target, products)
    _assign(env.conn, target, shirts)
    aid = _organized_archive(env, fallback="Unsorted")
    plan_id, summary, ops = env.plan(aid)
    assert summary["copy"] > 3 and summary["move"] == 0
    copy = next(op for op in ops if op["content_id"] == target)
    assert copy["to_rel"].startswith("Diamond Dyes Products/Shirts/")
    others = {op["to_rel"].split("/")[0] for op in ops if op["content_id"] != target}
    assert others == {"Unsorted"}
    env.simulate(aid, plan_id)
    _, summary, _ = env.plan(aid)
    assert counts(summary) == dict.fromkeys(counts(summary), 0)          # no churn on an unchanged library
    assert not _dirty(env, aid)

    # A manual primary override moves the file: one move op, nothing copied again.
    clients = _category(env.conn, "Client work", priority=0)
    org.set_override(env.conn, [target], clients, None)
    assert _dirty(env, aid)
    plan_id, summary, ops = env.plan(aid)
    assert summary["move"] == 1 and summary["copy"] == 0 and summary["replace"] == 0
    move = next(op for op in ops if op["op"] == "move")
    assert move["content_id"] == target and move["from_rel"].startswith("Diamond Dyes Products/Shirts/")
    assert move["to_rel"].startswith("Client work/")
    env.simulate(aid, plan_id)
    assert env.path(move["to_rel"]).is_file() and not env.path(move["from_rel"]).exists()
    entry = next(e for e in env.entries(aid, "active") if e["content_id"] == target)
    assert entry["rel_path"] == move["to_rel"]
    _, summary, _ = env.plan(aid)
    assert counts(summary) == dict.fromkeys(counts(summary), 0)


def test_dirty_digest_covers_overrides_tags_mappings_priorities(env):
    target, _ = unique_content(env)
    products = _category(env.conn, "Products", priority=1)
    elsewhere = _category(env.conn, "Elsewhere")
    _assign(env.conn, target, products)
    aid = _organized_archive(env)
    env.root.parent.joinpath("dated").mkdir()
    dated = managed.create_archive(env.conn, env.settings, name="Dated", root=str(env.root.parent / "dated"),
                                   organization={"layout": "date"})
    env.plan(aid)
    env.plan(dated)
    assert not _dirty(env, aid) and not _dirty(env, dated)

    def changed(step):
        step()
        assert _dirty(env, aid), step
        env.plan(aid)
        assert not _dirty(env, aid)

    changed(lambda: org.add_tags(env.conn, [target], ["blue"]))
    changed(lambda: org.remove_tags(env.conn, [target], ["BLUE"]))
    changed(lambda: org.set_override(env.conn, [target], products, None))
    changed(lambda: org.put_mappings(env.conn, None, [{"category_id": products, "template": "Shop/{primary}"}]))
    changed(lambda: org.put_mappings(env.conn, aid, [{"category_id": products, "template": "{primary}/{year}"}]))
    changed(lambda: env.conn.execute("UPDATE categories SET priority=9 WHERE id=?", (products,)))
    changed(lambda: env.conn.execute("UPDATE categories SET organizational=0 WHERE id=?", (products,)))
    # Mappings of another archive never dirty this one.
    env.root.parent.joinpath("third").mkdir()
    third = managed.create_archive(env.conn, env.settings, name="Third", root=str(env.root.parent / "third"),
                                   organization={"layout": "organized"})
    org.put_mappings(env.conn, third, [{"category_id": elsewhere, "template": "X"}])
    assert not _dirty(env, aid)
    # The date layout does not depend on the organization model (tags / overrides / mappings).
    assert not _dirty(env, dated)


def test_api_routes_mark_archive_dirty_and_show_destinations(env):
    target, _ = unique_content(env)
    products = _category(env.conn, "Products", priority=1)
    aid = _organized_archive(env)
    env.plan(aid)
    env.conn.close()
    with TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 52123)) as client:
        r = client.put(f"/api/organization/{target}", json={"primary_category_id": products},
                       headers={"Origin": "http://evil.example"})
        assert r.status_code == 403                                     # same origin protection as other routes
        r = client.put(f"/api/organization/{target}", json={"primary_category_id": products})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["rel_dir"] == "Products"
        assert body["archives"][0]["archive_id"] == aid and body["archives"][0]["planned_dir"] == "Products"
        assert body["archives"][0]["current_rel_path"] is None          # not synced yet
        archive = client.get(f"/api/archives/{aid}").json()
        assert archive["dirty"] is True
        preview = client.get(f"/api/organization/preview?archive_id={aid}").json()
        assert {"rel_dir": "Products", "count": 1} in preview["destinations"]
        assert preview["unsorted"] == preview["total"] - 1


def test_organized_export_layout_uses_primary_destinations(env):
    target, name = unique_content(env)
    products = _category(env.conn, "Diamond Dyes Products", priority=5)
    _assign(env.conn, target, products)
    # ExportRequest.layout is a lead-owned Literal; model_construct stands in until "organized" is added there.
    req = ExportRequest.model_construct(**{**ExportRequest(dest_root=str(env.root)).__dict__, "layout": "organized"})
    export_id = plan_export(env.conn, req, env.settings)
    rows = env.conn.execute("SELECT content_id,dest_path FROM export_items WHERE export_id=? AND status='planned'",
                            (export_id,)).fetchall()
    dirs = {r["content_id"]: Path(r["dest_path"]).parent.relative_to(env.root).as_posix() for r in rows}
    assert dirs[target] == "Diamond Dyes Products"
    assert {d for cid, d in dirs.items() if cid != target} == {"Unsorted"}
