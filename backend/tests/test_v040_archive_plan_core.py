"""v0.4.0 M2 (Agent P): managed archive registry, desired state and sync planning.

Archives are built from a real export (export planner + executor on the synthetic fixtures) adopted with the
adoption scan. Plans are
re-run after execution with the real executor (archive/sync.py).
"""
from __future__ import annotations

import json
from pathlib import Path, PurePosixPath

import pytest

from imagevault import safety
from imagevault.api.schemas import ExportRequest
from imagevault.archive import adopt, desired, managed, planner
from imagevault.config import get_settings, set_settings
from imagevault.db.database import transaction, utcnow
from imagevault.dedup.engine import run_dedup
from imagevault.export.service import execute_export, plan_export
from imagevault.jobs.context import NullJobContext
from test_dedup_pipeline import library  # noqa: F401


class Env:
    def __init__(self, conn, settings, source, expected, ids, tmp_path):
        self.conn, self.settings, self.source, self.expected, self.ids = conn, settings, source, expected, ids
        self.tmp = tmp_path
        self.root = tmp_path / "archive"

    # --- library --------------------------------------------------------------------------------------
    def exclude(self, content_id, value=1):
        with transaction(self.conn):
            self.conn.execute("UPDATE files SET excluded=? WHERE content_id=?", (value, content_id))

    def categorize(self, content_id, name):
        with transaction(self.conn):
            row = self.conn.execute("SELECT id FROM categories WHERE name=?", (name,)).fetchone()
            key = row[0] if row else self.conn.execute(
                "INSERT INTO categories(name,created_at) VALUES(?,'now')", (name,)).lastrowid
            self.conn.execute("""INSERT OR REPLACE INTO content_categories(content_id,category_id,source,score,state,
                                 updated_at) VALUES (?,?,'user',1,'confirmed','now')""", (content_id, key))

    # --- archive --------------------------------------------------------------------------------------
    def export(self, layout="category", **extra):
        export_id = plan_export(self.conn, ExportRequest(dest_root=str(self.root), layout=layout, dry_run=False,
                                                         **extra), self.settings)
        execute_export(self.conn, export_id, NullJobContext(), self.settings)
        return export_id

    def adopt(self, claims=(), claim_all_verified=True, **params):
        path = adopt.scan(self.conn, NullJobContext(), self.settings, {"root": str(self.root), **params})
        archive_id, report = adopt.apply_results(self.conn, path, self.settings, name="Archive",
                                                 claim_rel_paths=claims, claim_all_verified=claim_all_verified)
        return archive_id, report, path

    def archive(self, archive_id):
        return managed.get_archive(self.conn, archive_id)

    def plan(self, archive_id, **kw):
        plan_id = planner.plan_archive(self.conn, archive_id, NullJobContext(), self.settings, **kw)
        row = self.conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
        ops = [dict(r) for r in self.conn.execute("SELECT * FROM archive_sync_ops WHERE plan_id=? ORDER BY seq",
                                                   (plan_id,))]
        return plan_id, json.loads(row["summary_json"]), ops

    def entries(self, archive_id, state=None):
        sql = "SELECT * FROM archive_entries WHERE archive_id=?" + (" AND state=?" if state else "")
        return [dict(r) for r in self.conn.execute(sql + " ORDER BY id", (archive_id, *((state,) if state else ())))]

    def path(self, rel):
        return self.root.joinpath(*PurePosixPath(rel).parts)

    def simulate(self, archive_id, plan_id):
        """Execute the plan with the real sync engine (archive.sync, Agent X)."""
        from imagevault.archive import sync
        result = sync.execute_plan(self.conn, plan_id, NullJobContext(), self.settings,
                                   sync.freeze_approval(self.conn, plan_id))
        failed = self.conn.execute("SELECT op,error FROM archive_sync_ops WHERE plan_id=? AND status='failed'",
                                   (plan_id,)).fetchall()
        assert not failed, [tuple(r) for r in failed]
        return result


def unique_content(env):
    """A content in no duplicate group (its eligibility never changes a representative)."""
    row = env.conn.execute("""SELECT c.id,min(f.name) FROM contents c JOIN files f ON f.content_id=c.id
                              WHERE f.excluded=0 AND c.decode_status='ok' AND f.origin<>'system'
                              AND NOT EXISTS (SELECT 1 FROM dup_members m WHERE m.content_id=c.id)
                              GROUP BY c.id HAVING count(*)=1 ORDER BY c.id LIMIT 1""").fetchone()
    return row[0], row[1]


ZERO = dict.fromkeys(("copy", "move", "rename", "replace", "quarantine", "restore", "conflict"), 0)


def counts(summary):
    return {key: summary[key] for key in ZERO}


@pytest.fixture
def env(library, tmp_path):
    conn, settings, source, expected, ids = library
    previous = get_settings()
    set_settings(settings)
    run_dedup(conn, NullJobContext(), settings)
    with transaction(conn):   # the user accepted every confirmed visual group (review-first export, D-8)
        conn.execute("UPDATE dup_groups SET status='reviewed',reviewed_at='2026-01-01T00:00:00+00:00' "
                     "WHERE kind='visual' AND status='confirmed'")
    try:
        yield Env(conn, settings, source, expected, ids, tmp_path)
    finally:
        set_settings(previous)


@pytest.fixture
def adopted(env):
    env.export("category")
    archive_id, report, _ = env.adopt()
    assert report["entries"] > 3 and not report["skipped_claims"]
    return env, archive_id


# =============================================================================== registry
def test_create_validates_root_and_overlaps(env):
    s = env.settings
    env.root.mkdir()
    for bad in (env.source, env.source / "Pictures", env.tmp, s.data_dir, s.data_dir / "x"):
        if not bad.exists():
            bad.mkdir()
        with pytest.raises(safety.SafetyError):
            managed.create_archive(env.conn, s, name="bad", root=str(bad))
    with pytest.raises(managed.ArchiveError):
        managed.create_archive(env.conn, s, name="missing", root=str(env.tmp / "does-not-exist"))
    with pytest.raises(managed.ArchiveError):
        managed.create_archive(env.conn, s, name="", root=str(env.root))
    with pytest.raises(managed.ArchiveError):
        managed.create_archive(env.conn, s, name="x", root=str(env.root), organization={"layout": "nope"})
    archive_id = managed.create_archive(env.conn, s, name="Main", root=str(env.root),
                                        organization={"layout": "date"})
    row = env.archive(archive_id)
    assert json.loads(row["root_identity_json"]) == list(safety.directory_identity(env.root))
    assert str(env.root) in safety.reserved_export_roots(env.conn)          # scanner prunes it
    (env.root / "nested").mkdir()
    (env.tmp / "outer").mkdir()
    for overlapping in (env.root, env.root / "nested"):
        with pytest.raises(safety.SafetyError):
            managed.create_archive(env.conn, s, name="again", root=str(overlapping))
    managed.create_archive(env.conn, s, name="Sibling", root=str(env.tmp / "outer"))
    with pytest.raises(safety.SafetyError):                                     # containing another archive
        managed.create_archive(env.conn, s, name="parent", root=str(env.tmp))
    view = managed.view(env.conn, env.archive(archive_id))
    assert view["online"] and view["status"] == "out_of_sync" and view["dirty"]
    # Unregister is DB only.
    marker = env.root / "keep.txt"
    marker.write_bytes(b"user file")
    managed.unregister(env.conn, archive_id)
    assert marker.read_bytes() == b"user file" and (env.root / "nested").is_dir()
    assert str(env.root) not in safety.reserved_export_roots(env.conn)


def test_patch_marks_dirty_and_validates(adopted):
    env, archive_id = adopted
    env.plan(archive_id)
    state = managed.evaluate(env.conn, env.archive(archive_id))
    assert not state["dirty"] and state["status"] == "up_to_date"
    managed.patch_archive(env.conn, archive_id, name="Renamed")
    assert env.archive(archive_id)["name"] == "Renamed"
    with pytest.raises(managed.ArchiveError):
        managed.patch_archive(env.conn, archive_id, organization={"layout": "custom", "template": "../{name}"})
    managed.patch_archive(env.conn, archive_id, organization={"layout": "date"})
    state = managed.evaluate(env.conn, env.archive(archive_id))
    assert state["dirty"] and state["status"] == "out_of_sync"


def test_lazy_dirty_tracks_library_changes(adopted):
    env, archive_id = adopted
    env.plan(archive_id)
    assert not managed.evaluate(env.conn, env.archive(archive_id))["dirty"]
    content = env.entries(archive_id)[0]["content_id"]
    env.categorize(content, "Travel")
    assert managed.evaluate(env.conn, env.archive(archive_id))["dirty"]
    env.plan(archive_id)
    assert not managed.evaluate(env.conn, env.archive(archive_id))["dirty"]
    env.exclude(content)
    assert managed.evaluate(env.conn, env.archive(archive_id))["dirty"]


# =============================================================================== planning
def test_unchanged_library_plans_zero_ops(adopted):
    env, archive_id = adopted
    entries = env.entries(archive_id)
    plan_id, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO and not ops
    assert summary["unchanged"] == len(entries) == summary["eligible"]
    assert all(e["name_digest"] for e in env.entries(archive_id))          # sticky digests recorded
    second_id, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO and not ops
    states = dict(env.conn.execute("SELECT id,state FROM archive_sync_plans WHERE archive_id=?", (archive_id,)).fetchall())
    assert states == {plan_id: "superseded", second_id: "previewed"}


def test_category_change_moves_and_sticky_names(adopted):
    env, archive_id = adopted
    env.plan(archive_id)
    entry = next(e for e in env.entries(archive_id) if e["rel_path"].startswith("Uncategorized/"))
    env.categorize(entry["content_id"], "Travel")
    plan_id, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"move": 1}
    (op,) = ops
    name = PurePosixPath(entry["rel_path"]).name
    assert (op["op"], op["from_rel"], op["to_rel"], op["entry_id"]) == ("move", entry["rel_path"], f"Travel/{name}", entry["id"])
    env.simulate(archive_id, plan_id)
    assert env.path(f"Travel/{name}").is_file() and not env.path(entry["rel_path"]).exists()
    _, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO and not ops


def test_collision_suffixed_names_stay_sticky(env):
    env.root.mkdir()
    (env.root / "Uncategorized").mkdir()
    taken = env.root / "Uncategorized" / "original.jpg"
    taken.write_bytes(b"user's own file")
    env.export("category")
    archive_id, _, _ = env.adopt()
    suffixed = [e for e in env.entries(archive_id) if PurePosixPath(e["rel_path"]).name == "original-1.jpg"]
    assert suffixed
    taken.unlink()                                       # the user removes their file: the name is free now
    _, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO and not ops            # no churn back to original.jpg


def test_naming_change_renames_then_converges(adopted):
    env, archive_id = adopted
    env.plan(archive_id)
    entries = env.entries(archive_id)
    managed.patch_archive(env.conn, archive_id, naming={"enabled": True, "template": "custom",
                                                        "custom_template": "{short_hash}"})
    plan_id, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"rename": len(entries)}
    for op in ops:
        entry = next(e for e in entries if e["id"] == op["entry_id"])
        assert PurePosixPath(op["to_rel"]).parent == PurePosixPath(entry["rel_path"]).parent
        assert PurePosixPath(op["to_rel"]).stem == entry["blake3"][:8]
        assert PurePosixPath(op["to_rel"]).suffix == PurePosixPath(entry["rel_path"]).suffix
    env.simulate(archive_id, plan_id)
    _, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO and not ops


def test_layout_change_moves_everything(adopted):
    env, archive_id = adopted
    entries = env.entries(archive_id)
    managed.patch_archive(env.conn, archive_id, organization={"layout": "date"})
    plan_id, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"move": len(entries)}
    assert all(PurePosixPath(op["to_rel"]).parts[0].isdigit() for op in ops)
    env.simulate(archive_id, plan_id)
    _, summary, _ = env.plan(archive_id)
    assert counts(summary) == ZERO


def test_exclusion_quarantines_and_restores(adopted):
    env, archive_id = adopted
    entry = env.entries(archive_id)[0]
    env.exclude(entry["content_id"])
    plan_id, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"quarantine": 1}
    assert (ops[0]["op"], ops[0]["entry_id"], ops[0]["reason"]) == ("quarantine", entry["id"], "no longer eligible")
    assert summary["bytes_to_quarantine"] == entry["size"]
    env.simulate(archive_id, plan_id)
    quarantined = env.entries(archive_id, "quarantined")
    assert [e["id"] for e in quarantined] == [entry["id"]]
    env.exclude(entry["content_id"], 0)
    _, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"restore": 1}
    assert (ops[0]["from_rel"], ops[0]["to_rel"]) == (quarantined[0]["rel_path"], entry["rel_path"])


def test_scope_limits_the_archive(adopted):
    env, archive_id = adopted
    entries = env.entries(archive_id)
    keep = sorted(e["content_id"] for e in entries)[:2]
    managed.patch_archive(env.conn, archive_id, scope={"content_ids": keep})
    _, summary, ops = env.plan(archive_id)
    assert summary["eligible"] == 2 and summary["unchanged"] == 2
    assert counts(summary) == ZERO | {"quarantine": len(entries) - 2}
    assert {op["content_id"] for op in ops}.isdisjoint(keep)


def test_new_content_copies_and_foreign_files_conflict(env):
    content, _ = unique_content(env)
    env.exclude(content)
    env.export("category")
    archive_id, _, _ = env.adopt()
    env.exclude(content, 0)
    _, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"copy": 1}
    (op,) = ops
    assert (op["content_id"], op["reason"], op["from_rel"]) == (content, "new", None)
    assert summary["bytes_to_copy"] == op["size"]
    # A file nobody recorded appears at exactly that target: never renumbered around, never overwritten.
    env.path(op["to_rel"]).write_bytes(b"someone else's file")
    _, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"conflict": 1}
    assert ops[0]["reason"] == "unknown file at target" and ops[0]["selected"] == 0
    assert env.path(op["to_rel"]).read_bytes() == b"someone else's file"


def test_untracked_file_at_target_is_a_conflict(env):
    content, name = unique_content(env)
    env.exclude(content)
    env.export("category")
    (env.root / "Uncategorized" / name).write_bytes(b"untracked bytes")
    archive_id, report, _ = env.adopt()
    assert report["untracked"] == 1
    env.exclude(content, 0)
    _, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"conflict": 1}
    assert (ops[0]["to_rel"], ops[0]["reason"]) == (f"Uncategorized/{name}", "untracked file at target")


def test_external_modification_and_missing(adopted):
    env, archive_id = adopted
    first, second, third = env.entries(archive_id)[:3]
    env.path(first["rel_path"]).write_bytes(b"edited by another program")       # size differs
    env.path(second["rel_path"]).unlink()                                         # deleted by the user
    data = env.path(third["rel_path"]).read_bytes()
    env.path(third["rel_path"]).write_bytes(bytes([data[0] ^ 1]) + data[1:])     # same size, in place
    _, summary, ops = env.plan(archive_id)
    # The same-size in-place edit changes the mtime recorded at adoption: caught without a full verify.
    assert counts(summary) == ZERO | {"conflict": 2, "copy": 1}
    by_entry = {op["entry_id"]: op for op in ops}
    assert by_entry[first["id"]]["op"] == "conflict" and by_entry[first["id"]]["reason"] == "modified externally"
    assert (by_entry[second["id"]]["op"], by_entry[second["id"]]["reason"]) == ("copy", "restore missing")
    assert by_entry[second["id"]]["to_rel"] == second["rel_path"]
    states = {e["id"]: e["state"] for e in env.entries(archive_id)}
    assert states[first["id"]] == "modified" and states[second["id"]] == "missing"
    assert managed.evaluate(env.conn, env.archive(archive_id))["status"] == "conflicts"
    # Full verification also catches the same-size in-place edit.
    _, summary, ops = env.plan(archive_id, verify=True)
    assert summary["conflict"] == 2 and summary["hashed"] >= 1
    assert {op["entry_id"] for op in ops if op["op"] == "conflict"} == {first["id"], third["id"]}
    assert env.archive(archive_id)["last_verified_at"]


def test_duplicate_representative_change_replaces(adopted):
    env, archive_id = adopted
    group = env.conn.execute("""
        SELECT g.* FROM dup_groups g WHERE g.kind='visual' AND g.status='reviewed'
        AND EXISTS (SELECT 1 FROM archive_entries e WHERE e.archive_id=? AND e.content_id=g.recommended_content_id)
        ORDER BY g.id LIMIT 1""", (archive_id,)).fetchone()
    assert group is not None
    kept = group["recommended_content_id"]
    other = env.conn.execute("""SELECT m.content_id FROM dup_members m WHERE m.group_id=? AND m.content_id<>?
                                AND m.role='duplicate' AND NOT EXISTS (SELECT 1 FROM archive_entries e
                                WHERE e.archive_id=? AND e.content_id=m.content_id) ORDER BY m.content_id LIMIT 1""",
                             (group["id"], kept, archive_id)).fetchone()[0]
    with transaction(env.conn):
        env.conn.execute("UPDATE dup_groups SET user_keep_json=? WHERE id=?", (json.dumps([other]), group["id"]))
    plan_id, summary, ops = env.plan(archive_id)
    assert counts(summary) == ZERO | {"replace": 1}
    (op,) = ops
    old = next(e for e in env.entries(archive_id) if e["id"] == op["entry_id"])
    members = {r[0] for r in env.conn.execute("SELECT content_id FROM dup_members WHERE group_id=?", (group["id"],))}
    assert old["content_id"] in members and old["content_id"] != other
    assert (op["content_id"], op["from_rel"], op["file_id"]) == (other, old["rel_path"], op["file_id"])
    assert op["reason"] == "duplicate representative changed"
    env.simulate(archive_id, plan_id)
    _, summary, _ = env.plan(archive_id)
    assert counts(summary) == ZERO


def test_offline_root_is_refused(adopted):
    env, archive_id = adopted
    moved = env.tmp / "moved-away"
    env.root.rename(moved)
    with pytest.raises(managed.ArchiveConflict):
        env.plan(archive_id)
    assert managed.view(env.conn, env.archive(archive_id))["status"] == "offline"
    env.root.mkdir()                                   # same path, different folder: identity mismatch
    assert not managed.is_online(env.archive(archive_id))
    with pytest.raises(managed.ArchiveConflict):
        env.plan(archive_id)
    env.root.rmdir()
    moved.rename(env.root)
    assert managed.is_online(env.archive(archive_id))


def test_desired_state_contract_iterator(adopted):
    env, archive_id = adopted
    items = list(desired.desired_state(env.conn, env.archive(archive_id)))
    entries = {e["content_id"]: e["rel_path"] for e in env.entries(archive_id)}
    assert {i.content_id: i.rel_path for i in items} == entries
    assert all(len(i.blake3) == 64 and i.size > 0 and i.file_id for i in items)


def test_windows_names_and_quarantine_folder_are_never_targets(env):
    env.root.mkdir()
    archive_id = managed.create_archive(env.conn, env.settings, name="A", root=str(env.root),
                                        organization={"layout": "custom",
                                                      "template": ".imagevault-quarantine/{category}/CON {name}"})
    _, summary, ops = env.plan(archive_id)
    assert summary["copy"] == summary["eligible"] > 0
    for op in ops:
        parts = PurePosixPath(op["to_rel"]).parts
        assert parts[0].casefold() != desired.QUARANTINE_DIR
        assert all(p == p.strip() and not any(c in p for c in '<>:"|?*') for p in parts)
    assert len({managed.rel_key(op["to_rel"]) for op in ops}) == len(ops)


def test_manual_filename_override_is_archive_scoped_and_requires_new_approval(adopted):
    env, archive_id = adopted
    _, baseline, _ = env.plan(archive_id)
    assert baseline["unchanged"] > 1
    entry = env.conn.execute(
        "SELECT content_id,rel_path FROM archive_entries WHERE archive_id=? AND state='active' ORDER BY id LIMIT 1",
        (archive_id,),
    ).fetchone()
    archive = managed.get_archive(env.conn, archive_id)
    before = managed.library_digest(env.conn, archive)
    managed.save_filename_override(env.conn, archive_id, entry["content_id"], "Corrected filename")
    assert managed.library_digest(env.conn, archive) != before
    _, summary, ops = env.plan(archive_id)
    assert summary["rename"] == 1 and summary["copy"] == 0
    assert ops[0]["from_rel"] == entry["rel_path"]
    assert str(ops[0]["to_rel"]).split("/")[-1].startswith("Corrected filename.")
    assert env.path(entry["rel_path"]).is_file()
    assert not env.path(ops[0]["to_rel"]).exists()
    with pytest.raises(managed.ArchiveError):
        managed.save_filename_override(env.conn, archive_id, entry["content_id"], "../Original")


def test_archive_planner_refuses_changed_snapshot(adopted, monkeypatch):
    from contextlib import closing
    from imagevault.db.database import connect

    env, archive_id = adopted
    build = planner.build_desired

    def edit_after_snapshot(conn, archive, **kwargs):
        with closing(connect(env.settings.db_path)) as writer:
            writer.execute("UPDATE managed_archives SET organization_json=? WHERE id=?",
                           (json.dumps({"layout": "date"}), archive_id))
        return build(conn, archive, **kwargs)

    monkeypatch.setattr(planner, "build_desired", edit_after_snapshot)
    with pytest.raises(managed.ArchiveConflict, match="inputs changed"):
        env.plan(archive_id)
    assert not env.conn.execute("SELECT 1 FROM archive_sync_plans WHERE archive_id=?", (archive_id,)).fetchone()
