"""v0.5.0 Phase 1: owner edits of the AI organization, neutral private names, plan regeneration, and the
'ai_organized' layout in managed archives (incremental moves/renames, no recopy). No vision provider is called."""
import json

import pytest

from imagevault.ai import external as X
from imagevault.archive import managed
from imagevault.db.database import transaction, utcnow
from imagevault.export.service import executable_export
from test_dedup_pipeline import library  # noqa: F401
from test_v040_archive_plan_core import counts, env  # noqa: F401


def _seed(conn, lib, *, private_id=None):
    """Prepare the manifest and store one AI record per prepared content (as an import would)."""
    X.prepare(conn, lib, first_batch=50, batch_size=50)
    man = X.load_manifest(lib)
    ids = sorted(int(k) for k, v in man["items"].items() if v["status"] == "pending")
    with transaction(conn):
        for n, cid in enumerate(ids):
            sens = "medical" if cid == private_id else None
            rec = {"content_id": cid, "description": "desc", "primary_subject": "thing", "image_type": "photo",
                   "category": "Projects" if n % 2 else "Family", "subcategory": None, "tags": ["t"],
                   "objects": [], "context": None, "suggested_filename": f"clinic-visit-{cid}" if sens else f"thing-{cid}",
                   "alternatives": [], "uncertainty": "low", "uncertainty_note": None, "sensitivity": sens,
                   "provider": "test", "model": "m", "prompt_version": X.PROMPT_VERSION}
            conn.execute("""INSERT INTO external_analyses(content_id,content_hash,provider,model,prompt_version,
                            resolution,image_type,category,subcategory,description,tags_json,suggested_name,
                            uncertainty,record_json,imported_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                         (cid, man["items"][str(cid)]["hash"], "test", "m", X.PROMPT_VERSION, 1024, "photo",
                          rec["category"], None, "desc", "[]", rec["suggested_filename"], "low", json.dumps(rec),
                          utcnow()))
    (X.work_dir(lib) / "taxonomy.json").write_text(json.dumps(
        {"version": "t1", "map": {"Projects|*": "Maker/Projects", "Family|*": "Family"}}), encoding="utf-8")
    return ids


def test_owner_edits_private_names_and_regenerate(library, tmp_path):
    conn, settings, source, expected, ids_ = library
    lib = settings.data_dir
    ids = _seed(conn, lib, private_id=None)
    private = ids[0]
    rec = json.loads(conn.execute("SELECT record_json FROM external_analyses WHERE content_id=?", (private,)).fetchone()[0])
    rec["sensitivity"] = "medical"
    conn.execute("UPDATE external_analyses SET record_json=? WHERE content_id=?", (json.dumps(rec), private))
    before = conn.execute("SELECT count(*), group_concat(record_json) FROM external_analyses").fetchone()
    X.assign(conn, lib)
    folder, stem = X.destination(conn, private)
    assert folder == "Private" and "private-" in stem and "clinic" not in stem       # neutral name

    a, b = ids[1], ids[2]
    X.set_destination(conn, [a, b], "Keep/Favourites")                              # group move
    X.set_name(conn, a, "My Best Photo.JPG")
    X.rename_folder(conn, "Maker", "Workshop")
    X.rename_folder(conn, "Keep", "Best")                                             # moves owner edits too
    X.rename_folder(conn, "Workshop", "Garage")                                       # chained rename collapses
    X.assign(conn, lib)
    assert X.destination(conn, a) == ("Best/Favourites", "My Best Photo")
    assert X.destination(conn, b)[0] == "Best/Favourites"
    projects = next(c for c in ids[3:] if X.destination(conn, c)[0].startswith("Garage"))
    assert X.destination(conn, projects)[0] == "Garage/Projects"
    assert dict(conn.execute("SELECT from_path,to_path FROM external_folder_renames").fetchall()) == {
        "Maker": "Garage", "Keep": "Best", "Workshop": "Garage"}
    with pytest.raises(ValueError):
        X.set_destination(conn, [a], "bad/CON/name")
    with pytest.raises(ValueError):
        X.rename_folder(conn, "Best", "Best/inner")
    X.set_destination(conn, [b], None)                                                # restore the proposal
    X.assign(conn, lib)
    assert X.destination(conn, b)[0] != "Best/Favourites"

    # regeneration: new plan, the old one is superseded and can no longer run; AI records are untouched
    dest = tmp_path / "organized"
    first = X.regenerate(conn, lib, settings, dest_root=str(dest))["plan"]
    second = X.regenerate(conn, lib, settings)["plan"]
    assert second["id"] != first["id"] and second["dest_root"] == first["dest_root"]
    assert conn.execute("SELECT state FROM exports WHERE id=?", (first["id"],)).fetchone()[0] == "superseded"
    with pytest.raises(ValueError, match="superseded"):
        executable_export(conn, first["id"])
    item = conn.execute("SELECT dest_path FROM export_items WHERE export_id=? AND content_id=?",
                        (second["id"], a)).fetchone()[0]
    assert item.endswith("Best\\Favourites\\My Best Photo" + item[item.rfind("."):]) or "Best/Favourites" in item
    assert tuple(conn.execute("SELECT count(*), group_concat(record_json) FROM external_analyses").fetchone()) == tuple(before)
    assert not dest.exists()


def test_managed_archive_ai_layout_moves_without_recopy(env):
    conn, lib = env.conn, env.settings.data_dir
    ids = _seed(conn, lib)
    X.assign(conn, lib)
    env.root.mkdir()
    aid = managed.create_archive(conn, env.settings, name="AI", root=str(env.root),
                                 organization={"layout": "ai_organized"})
    plan_id, summary, ops = env.plan(aid)
    assert summary["copy"] >= len(ids) // 2 and summary["move"] == 0
    target = next(op for op in ops if op["op"] == "copy" and op["content_id"] in ids)
    env.simulate(aid, plan_id)
    _, summary, _ = env.plan(aid)
    assert counts(summary) == dict.fromkeys(counts(summary), 0)                       # nothing to do when unchanged

    # owner reorganizes: a folder rename + a single move + a filename edit -> moves/renames only
    X.rename_folder(conn, "Family", "Family & Kids")
    X.set_destination(conn, [target["content_id"]], "Favourites")
    X.set_name(conn, target["content_id"], "renamed-photo")
    X.assign(conn, lib)
    assert managed.evaluate(conn, env.archive(aid), write=False)["dirty"]
    plan_id, summary, ops = env.plan(aid)
    assert summary["copy"] == 0 and summary["replace"] == 0 and summary["move"] + summary["rename"] >= 1
    moved = next(op for op in ops if op["content_id"] == target["content_id"])
    assert moved["to_rel"].startswith("Favourites/renamed-photo")
    env.simulate(aid, plan_id)
    assert env.path(moved["to_rel"]).is_file()
    _, summary, _ = env.plan(aid)
    assert counts(summary) == dict.fromkeys(counts(summary), 0)
