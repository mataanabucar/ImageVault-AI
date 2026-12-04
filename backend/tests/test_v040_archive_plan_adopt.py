"""v0.4.0 M2 (Agent P): adopting a previous export as a managed archive (read-only scan, DB-only apply)."""
from __future__ import annotations

import json
import shutil

import pytest
from blake3 import blake3

from imagevault import safety
from imagevault.archive import adopt, managed
from imagevault.jobs.context import NullJobContext
from test_export_service import _make_junction
from test_v040_archive_plan_core import ZERO, counts, env, unique_content  # noqa: F401
from test_dedup_pipeline import library  # noqa: F401


def snapshot(root):
    out = {}
    for path in root.rglob("*"):
        if path.is_file() and not path.is_symlink():
            with safety.open_source_readonly(path) as handle:
                out[path] = (blake3(handle.read()).hexdigest(), path.stat().st_mtime_ns)
    return out


def test_adopt_classifies_a_previous_export(env):
    unique, _ = unique_content(env)
    env.exclude(unique)
    export_id = env.export("category")
    items = [dict(r) for r in env.conn.execute(
        "SELECT * FROM export_items WHERE export_id=? AND status='verified' ORDER BY id", (export_id,))]
    root = env.root
    gone, edited = items[0], items[1]
    (root / managed.to_rel(root, gone["dest_path"])).unlink()
    (root / managed.to_rel(root, edited["dest_path"])).write_bytes(b"edited elsewhere")
    (root / "notes").mkdir()
    (root / "notes" / "readme.txt").write_bytes(b"user notes")
    (root / "extra").mkdir()
    src = env.conn.execute("SELECT path FROM files WHERE content_id=?", (unique,)).fetchone()[0]
    shutil.copyfile(src, root / "extra" / "u.jpg")
    shutil.copyfile(src, root / "extra" / "u2.jpg")
    (root / ".imagevault-quarantine" / "7").mkdir(parents=True)
    (root / ".imagevault-quarantine" / "7" / "old.jpg").write_bytes(b"quarantined earlier")
    (root / ".ivpart-0123").write_bytes(b"stale stage")
    _make_junction(root / "link", env.source)
    before = snapshot(root)

    path = adopt.scan(env.conn, NullJobContext(), env.settings, {"root": str(root), "name": "Round 1"})
    result = adopt.summarize(path)
    totals = result["totals"]
    assert totals["verified"] == len(items) - 2
    assert (totals["missing"], totals["changed"], totals["untracked"], totals["matched_untracked"]) == (1, 1, 1, 2)
    assert totals["conflicts"] == 0 and totals["skipped_links"] == 1 and totals["skipped_staging"] == 1
    assert result["missing"][0]["rel_path"] == managed.to_rel(root, gone["dest_path"])
    assert result["changed"][0]["expected_blake3"] == edited["blake3"]
    assert result["untracked"][0]["rel_path"] == "notes/readme.txt"
    assert {m["rel_path"] for m in result["matched_untracked"]} == {"extra/u.jpg", "extra/u2.jpg"}
    assert all(m["content_id"] == unique for m in result["matched_untracked"])
    assert all(v["identity"] and v["content_id"] for v in result["verified"])
    assert not any(".imagevault-quarantine" in v["rel_path"] or v["rel_path"].startswith("link/")
                   for cls in adopt.CLASSES for v in result[cls])
    assert snapshot(root) == before                                         # scan is read-only

    archive_id, report = adopt.apply_results(env.conn, path, env.settings, claim_rel_paths=["extra/u.jpg", "nope.jpg"],
                                             claim_all_verified=True)
    assert snapshot(root) == before                                         # apply is DB only
    assert report["entries"] == len(items) - 2 and report["missing"] == 1 and report["claimed"] == 1
    assert report["untracked"] == 3
    assert report["skipped_claims"] == [{"rel_path": "nope.jpg", "reason": "not a claimable file in this scan"}]
    archive = env.archive(archive_id)
    assert archive["name"] == "Round 1" and archive["adopted_from_export_id"] == export_id
    assert json.loads(archive["organization_json"])["layout"] == "category"
    origins = {r[0]: r[1] for r in env.conn.execute(
        "SELECT origin,count(*) FROM archive_entries WHERE archive_id=? GROUP BY origin", (archive_id,))}
    assert origins == {"export": len(items) - 1, "adopted": 1}
    untracked = {r["rel_path"]: r["matched_content_id"] for r in env.conn.execute(
        "SELECT * FROM archive_untracked WHERE archive_id=?", (archive_id,))}
    assert untracked == {"notes/readme.txt": None, "extra/u2.jpg": unique,
                         managed.to_rel(root, edited["dest_path"]): None}   # edited bytes match nothing

    env.exclude(unique, 0)
    _, summary, ops = env.plan(archive_id)
    by_reason = {(op["op"], op["reason"]) for op in ops}
    assert ("copy", "restore missing") in by_reason                       # missing -> copy from source
    assert ("conflict", "untracked file at target") in by_reason          # the edited file is not ours
    assert ("move", "organization changed") in by_reason                  # claimed copy joins the layout
    assert counts(summary) == ZERO | {"copy": 1, "conflict": 1, "move": 1}


def test_adopt_from_manifest_and_conflicting_records(env):
    export_id = env.export("date")
    export = env.conn.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone()
    item = env.conn.execute("SELECT * FROM export_items WHERE export_id=? AND status='verified' ORDER BY id LIMIT 1",
                            (export_id,)).fetchone()
    other = env.tmp / "older-journal.jsonl"
    other.write_text(json.dumps({"event": "verified", "dest_path": item["dest_path"], "blake3": "0" * 64,
                                 "size": 1}) + "\n", encoding="utf-8")
    path = adopt.scan(env.conn, NullJobContext(), env.settings,
                      {"root": str(env.root), "export_ids": [], "manifest_paths": [export["manifest_path"], str(other)]})
    totals = adopt.summarize(path)["totals"]
    verified = env.conn.execute("SELECT count(*) FROM export_items WHERE export_id=? AND status='verified'",
                                (export_id,)).fetchone()[0]
    assert totals["export_records"] == 0 and totals["manifest_records"] == verified + 1
    assert totals["verified"] == verified - 1 and totals["conflicts"] == 1
    archive_id, report = adopt.apply_results(env.conn, path, env.settings, name="From journal",
                                             claim_all_verified=True)
    assert json.loads(env.archive(archive_id)["organization_json"])["layout"] == "original"   # no export record
    managed.patch_archive(env.conn, archive_id, organization={"layout": "date"})
    _, summary, _ = env.plan(archive_id)
    assert summary["conflict"] == 1 and summary["copy"] == summary["move"] == summary["rename"] == 0


def test_adopt_refusals(env):
    with pytest.raises(safety.SafetyError):
        adopt.scan(env.conn, NullJobContext(), env.settings, {"root": str(env.source / "Pictures")})
    env.export("category")
    path = adopt.scan(env.conn, NullJobContext(), env.settings, {"root": str(env.root)})
    moved = env.tmp / "elsewhere"
    env.root.rename(moved)
    env.root.mkdir()                     # a different folder now answers to the scanned path
    with pytest.raises(safety.SafetyError):
        adopt.apply_results(env.conn, path, env.settings)
    assert not env.conn.execute("SELECT 1 FROM managed_archives").fetchone()
    env.root.rmdir()
    moved.rename(env.root)
    archive_id, _ = adopt.apply_results(env.conn, path, env.settings, claim_all_verified=True)
    with pytest.raises(safety.SafetyError):      # already registered
        adopt.apply_results(env.conn, path, env.settings, claim_all_verified=True)
    with pytest.raises(safety.SafetyError):
        adopt.scan(env.conn, NullJobContext(), env.settings, {"root": str(env.root)})
    assert managed.get_archive(env.conn, archive_id)


def test_adoption_results_never_create_a_directory_through_data_junction(env):
    env.root.mkdir()
    outside = env.tmp / "protected"
    outside.mkdir()
    _make_junction(env.settings.data_dir / "archives", outside)
    with pytest.raises((safety.SafetyError, OSError)):
        adopt.scan(env.conn, NullJobContext(), env.settings, {"root": str(env.root)})
    assert not list(outside.iterdir())
