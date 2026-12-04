"""v0.4.0 managed-archive review fixes S1 S2 M1 M2 M3 (executor outcome after errors, export overlap, worker
digest re-check, unregister vs. unresolved intents, leftover staging files).

Same harness as test_v040_archive_sync_executor (real archive on tmp_path, sources checked at teardown)."""
import json
import os

import pytest

from imagevault import safety
from imagevault.archive import managed, sync
from imagevault.db.database import utcnow

from test_v040_archive_sync_executor import QDIR, Crash, Env, ident_of, stages  # noqa: F401

pytestmark = pytest.mark.skipif(os.name != "nt", reason="managed archives require Windows handle protections")


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    e.check_sources()
    e.conn.close()


def txn_events(env, aid):
    out = {}
    for event in env.journal(aid):
        if event.get("txn"):
            out.setdefault(event["txn"], []).append(event["event"])
    return out


def _raise_after_first(monkeypatch, target, name, message="Managed file did not arrive at the destination"):
    """Wrap ``target.name``: the first call really happens, then raises (failed post-check after the change)."""
    real = getattr(target, name)
    calls = []

    def wrapper(*a, **k):
        result = real(*a, **k)
        if not calls:
            calls.append(1)
            raise safety.SafetyError(message)
        return result
    monkeypatch.setattr(target, name, wrapper)
    return calls


# --------------------------------------------------------------------- S1 outcome after a raising action
def test_arrival_check_failure_after_quarantine_records_true_location(env, monkeypatch):
    aid, root = env.archive()
    e = env.entry(aid, "a.jpg", data=b"payload")
    ident = ident_of(root / "a.jpg")
    pid, (op,) = env.plan(aid, [{"op": "quarantine", "entry_id": e, "from_rel": "a.jpg"}])
    calls = _raise_after_first(monkeypatch, sync, "move_managed_file")
    env.run(pid)
    assert calls
    qrel = sync.quarantine_rel(pid, "a.jpg")
    assert (root / QDIR / str(pid) / "a.jpg").read_bytes() == b"payload" and not (root / "a.jpg").exists()
    assert env.ent(e)["state"] == "quarantined" and env.ent(e)["rel_path"] == qrel     # ownership kept
    assert json.loads(env.ent(e)["identity_json"]) == ident and env.op(op)["status"] == "done"
    assert all("committed" in ev for ev in txn_events(env, aid).values())
    assert sync.recover(env.conn, aid, env.settings)["unresolved"] == 0


def test_replace_arrival_failure_after_quarantine_never_loses_old_file(env, monkeypatch):
    aid, root = env.archive()
    old, new = env.source("old.jpg", b"old-bytes"), env.source("new.jpg", b"new-bytes!")
    e = env.entry(aid, "p.jpg", src=old)
    pid, (op,) = env.plan(aid, [{"op": "replace", "entry_id": e, "src": new, "to_rel": "p.jpg"}])
    _raise_after_first(monkeypatch, sync, "move_managed_file")          # old -> quarantine, then "failed"
    env.run(pid)
    # Outcome determined like recovery: old file located in quarantine by identity + hash and moved back.
    assert (root / "p.jpg").read_bytes() == old.data and not any((root / QDIR).rglob("*.jpg"))
    assert env.ent(e)["state"] == "active" and env.ent(e)["rel_path"] == "p.jpg"
    assert env.op(op)["status"] == "failed" and not stages(root)
    assert sync.recover(env.conn, aid, env.settings)["unresolved"] == 0


def test_replace_publish_verification_failure_after_publish_records_both(env, monkeypatch):
    aid, root = env.archive()
    old, new = env.source("old.jpg", b"old-bytes"), env.source("new.jpg", b"new-bytes!")
    e = env.entry(aid, "p.jpg", src=old)
    pid, (op,) = env.plan(aid, [{"op": "replace", "entry_id": e, "src": new, "to_rel": "p.jpg"}])
    _raise_after_first(monkeypatch, sync._Run, "publish", "Published copy did not arrive")
    env.run(pid)
    qrel = sync.quarantine_rel(pid, "p.jpg")
    assert (root / "p.jpg").read_bytes() == new.data and (root / QDIR / str(pid) / "p.jpg").read_bytes() == old.data
    assert env.ent(e)["state"] == "quarantined" and env.ent(e)["rel_path"] == qrel
    fresh = env.conn.execute("SELECT * FROM archive_entries WHERE archive_id=? AND rel_path='p.jpg'", (aid,)).fetchone()
    assert fresh["state"] == "active" and json.loads(fresh["identity_json"]) == ident_of(root / "p.jpg")
    assert env.op(op)["status"] == "done" and not stages(root)


def test_copy_publish_verification_failure_after_publish_records_entry(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload-bytes")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "d/a.jpg"}])
    _raise_after_first(monkeypatch, sync._Run, "publish", "Published copy did not arrive")
    env.run(pid)
    row = env.conn.execute("SELECT * FROM archive_entries WHERE archive_id=?", (aid,)).fetchone()
    assert row["rel_path"] == "d/a.jpg" and row["state"] == "active" and env.op(op)["status"] == "done"
    assert json.loads(row["identity_json"]) == ident_of(root / "d/a.jpg") and not stages(root)


def test_done_journal_write_failure_leaves_intent_unresolved_then_recover(env, monkeypatch):
    aid, root = env.archive()
    e = env.entry(aid, "a.jpg", data=b"payload")
    pid, (op,) = env.plan(aid, [{"op": "move", "entry_id": e, "from_rel": "a.jpg", "to_rel": "x/a.jpg"}])
    real = sync._Run.log

    def failing(self, event):
        if event.get("event") == "done":
            raise OSError(5, "journal device error")
        return real(self, event)
    monkeypatch.setattr(sync._Run, "log", failing)
    with pytest.raises(sync.SyncRefused, match="journal"):
        env.run(pid)
    monkeypatch.undo()
    assert (root / "x/a.jpg").read_bytes() == b"payload"
    assert env.op(op)["status"] == "pending" and env.ent(e)["rel_path"] == "a.jpg"      # never recorded failed
    (events,) = txn_events(env, aid).values()
    assert "committed" not in events and "failed" not in events
    assert env.plan_state(pid) == "interrupted"
    report = sync.recover(env.conn, aid, env.settings)
    assert report["unresolved"] == 0 and report["reconciled"][0]["outcome"] == "completed"
    assert env.ent(e)["rel_path"] == "x/a.jpg" and env.op(op)["status"] == "done"


def test_failed_journal_write_after_failed_step_is_not_retired(env, monkeypatch):
    aid, root = env.archive()
    e = env.entry(aid, "a.jpg", data=b"payload")
    (root / "b.jpg").write_bytes(b"user file")                         # destination taken: step fails
    pid, (op,) = env.plan(aid, [{"op": "rename", "entry_id": e, "from_rel": "a.jpg", "to_rel": "b.jpg"}])
    real = sync._Run.log

    def failing(self, event):
        if event.get("event") == "failed":
            raise OSError(5, "journal device error")
        return real(self, event)
    monkeypatch.setattr(sync._Run, "fs_free", lambda self, path: None)   # let the no-replace rename refuse
    monkeypatch.setattr(sync._Run, "log", failing)
    with pytest.raises(sync.SyncRefused):
        env.run(pid)
    monkeypatch.undo()
    assert env.op(op)["status"] == "pending" and (root / "b.jpg").read_bytes() == b"user file"
    report = sync.recover(env.conn, aid, env.settings)
    assert report["unresolved"] == 0 and report["reconciled"][0]["outcome"] == "rolled_back"
    assert (root / "a.jpg").read_bytes() == b"payload" and env.ent(e)["rel_path"] == "a.jpg"


# ------------------------------------------------------------------------------- S2 active export overlap
def test_register_archive_overlapping_queued_or_running_export_refused(env):
    dest = env.tmp / "dest"
    (dest / "sub").mkdir(parents=True)
    now = utcnow()
    job = env.conn.execute("INSERT INTO jobs(kind,state,params_json,created_at) VALUES ('export','queued','{}',?)",
                           (now,)).lastrowid
    export = env.conn.execute("""INSERT INTO exports(job_id,dest_root,layout,dry_run,state,created_at)
                                 VALUES (?,?,'original',0,'planned',?)""", (job, str(dest), now)).lastrowid
    env.conn.execute("UPDATE jobs SET params_json=? WHERE id=?", (json.dumps({"export_id": export}), job))
    for root in (dest, dest / "sub"):
        with pytest.raises(safety.SafetyError, match="queued or running"):
            managed.create_archive(env.conn, env.settings, name="A", root=str(root))
    assert env.conn.execute("SELECT count(*) FROM managed_archives").fetchone()[0] == 0
    env.conn.execute("UPDATE jobs SET state='completed' WHERE id=?", (job,))
    env.conn.execute("UPDATE exports SET state='completed' WHERE id=?", (export,))
    other = env.tmp / "other"
    other.mkdir()
    env.conn.execute("""INSERT INTO exports(dest_root,layout,dry_run,state,created_at)
                        VALUES (?,'original',0,'running',?)""", (str(other), now))
    with pytest.raises(safety.SafetyError):
        managed.create_archive(env.conn, env.settings, name="B", root=str(other))
    assert managed.create_archive(env.conn, env.settings, name="A", root=str(dest / "sub"))


# ------------------------------------------------------------------------- M1 worker re-checks the digest
def test_library_change_between_enqueue_and_run_refused(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    approval = sync.freeze_approval(env.conn, pid)                     # approved + enqueued
    now = utcnow()
    cat = env.conn.execute("INSERT INTO categories(name,kind,created_at) VALUES ('M1 test','custom',?)",
                           (now,)).lastrowid
    env.conn.execute("INSERT INTO content_categories(content_id,category_id,source,state,updated_at) "
                     "VALUES (?,?,'user','confirmed',?)", (s.content_id, cat, now))
    with pytest.raises(sync.SyncRefused, match="plan_stale"):
        env.run(pid, approval=approval)
    assert list(root.iterdir()) == [] and env.op(op)["status"] == "pending" and env.plan_state(pid) == "previewed"
    env.conn.execute("DELETE FROM content_categories WHERE category_id=?", (cat,))
    env.conn.execute("DELETE FROM categories WHERE id=?", (cat,))
    assert env.run(pid, approval=approval)["done"] == 1                # unchanged library: runs


# --------------------------------------------------------------------- M2 unregister vs. unresolved intents
def test_unregister_refused_while_intents_unresolved(env, monkeypatch):
    aid, root = env.archive()
    e = env.entry(aid, "a.jpg", data=b"payload")
    pid, (op,) = env.plan(aid, [{"op": "rename", "entry_id": e, "from_rel": "a.jpg", "to_rel": "b.jpg"}])

    def crash(*a, **k):
        raise Crash()
    monkeypatch.setattr(sync, "move_managed_file", crash)
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    with open(root / "a.jpg", "rb"):                                   # recovery cannot examine the file
        with pytest.raises(managed.ArchiveConflict, match="not resolved"):
            managed.unregister(env.conn, aid, env.settings)
    assert env.conn.execute("SELECT 1 FROM managed_archives WHERE id=?", (aid,)).fetchone()
    assert sync.recover(env.conn, aid, env.settings)["unresolved"] == 0
    managed.unregister(env.conn, aid)
    assert env.conn.execute("SELECT 1 FROM managed_archives WHERE id=?", (aid,)).fetchone() is None
    assert (root / "a.jpg").read_bytes() == b"payload"


# --------------------------------------------------------------------------- M3 leftover staging files
def test_unknown_identity_stage_is_unresolved_until_removed(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload-bytes")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    real = sync._Run.log

    def crash_before_staged(self, event):
        if event.get("event") == "staged":
            raise Crash()                                  # stage created, its identity never journaled
        return real(self, event)
    monkeypatch.setattr(sync._Run, "log", crash_before_staged)
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    (stage,) = stages(root)
    for _ in range(2):
        report = sync.recover(env.conn, aid, env.settings)
        assert report["unresolved"] == 1 and stage.exists()           # never deleted without identity proof
        assert [p["path"] for p in report["pending"]] == [str(stage)]
        assert report["uncertain"][0]["path"] == str(stage)
    assert env.op(op)["status"] == "failed"
    with pytest.raises(managed.ArchiveConflict):
        managed.require_recovered(env.conn, aid, env.settings)         # planning refuses
    with pytest.raises(managed.ArchiveConflict):
        managed.unregister(env.conn, aid, env.settings)
    stage.unlink()                                                     # the user removed it by hand
    report = sync.recover(env.conn, aid, env.settings)
    assert report["unresolved"] == 0 and all("committed" in ev for ev in txn_events(env, aid).values())


def test_failed_stage_removal_in_recovery_is_unresolved(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload-bytes")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])

    def crash(conn, ctx, item, src, dst, info, chunk, changed):
        dst.write(b"partial")
        raise Crash()
    monkeypatch.setattr(sync, "_stage_bytes", crash)
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    monkeypatch.setattr(sync._Run, "remove_stage", lambda self, stage, identity: False)
    report = sync.recover(env.conn, aid, env.settings)
    (stage,) = stages(root)
    assert report["unresolved"] == 1 and report["pending"][0]["path"] == str(stage)
    monkeypatch.undo()
    report = sync.recover(env.conn, aid, env.settings)
    assert report["unresolved"] == 0 and report["stages_removed"] == [str(stage)] and not stages(root)


def test_failed_stage_cleanup_during_run_keeps_intent_open(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload-bytes")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])

    def failing(conn, ctx, item, src, dst, info, chunk, changed):
        dst.write(b"partial")
        raise OSError(28, "disk full")

    def cannot_remove(handle, path):
        raise PermissionError(13, "Access is denied")
    monkeypatch.setattr(sync, "_stage_bytes", failing)
    monkeypatch.setattr(sync, "remove_export_stage", cannot_remove)
    env.run(pid)
    monkeypatch.undo()
    (stage,) = stages(root)
    assert env.op(op)["status"] == "failed"
    (events,) = txn_events(env, aid).values()
    assert "stage_blocked" in events and "committed" not in events
    report = sync.recover(env.conn, aid, env.settings)                # identity known: removed via its handle
    assert report["unresolved"] == 0 and report["stages_removed"] == [str(stage)] and not stages(root)
    assert env.op(op)["status"] == "failed"


def test_unexpected_replace_publication_keeps_intent_and_both_files(env, monkeypatch):
    aid, root = env.archive()
    old = env.source("old.jpg", b"old content")
    new = env.source("new.jpg", b"new content")
    entry = env.entry(aid, "approved.jpg", src=old)
    plan, _ = env.plan(aid, [{"op": "replace", "entry_id": entry, "src": new, "to_rel": "approved.jpg"}])
    native = sync.publish_export_stage

    def wrong_path(handle, stage, target):
        native(handle, stage, target.with_name("unexpected.jpg"))

    monkeypatch.setattr(sync, "publish_export_stage", wrong_path)
    with pytest.raises(sync.SyncRefused, match="outcome could not be determined"):
        env.run(plan)
    report = sync.recover(env.conn, aid, env.settings)
    assert report["unresolved"] == 1
    assert (root / "unexpected.jpg").read_bytes() == new.data
    assert (root / QDIR / str(plan) / "approved.jpg").read_bytes() == old.data
    with pytest.raises(managed.ArchiveConflict):
        managed.unregister(env.conn, aid, env.settings)


def test_replace_undo_checks_old_location_before_rollback(env, monkeypatch):
    aid, root = env.archive()
    old = env.source("old.jpg", b"old content")
    new = env.source("new.jpg", b"new content")
    old_id = env.entry(aid, "photo.jpg", src=old)
    plan, (op,) = env.plan(aid, [{"op": "replace", "entry_id": old_id, "src": new, "to_rel": "photo.jpg"}])
    env.run(plan)
    new_id = json.loads(env.op(op)["result_json"])["new"]["entry_id"]
    move = sync._Run.move

    def fail_after_return(self, src, dst, identity, digest):
        result = move(self, src, dst, identity, digest)
        if dst == root / "photo.jpg":
            raise safety.SafetyError("verification failed after restoring original archive entry")
        return result

    monkeypatch.setattr(sync._Run, "move", fail_after_return)
    env.undo(plan)
    assert env.ent(old_id)["rel_path"] == "photo.jpg"
    assert env.ent(old_id)["state"] == "active"
    assert env.ent(new_id)["state"] == "quarantined"
    assert (root / "photo.jpg").read_bytes() == old.data
    assert (root / env.ent(new_id)["rel_path"]).read_bytes() == new.data


def test_recent_committed_move_lost_on_archive_disk_keeps_ownership(env):
    aid, root = env.archive()
    entry = env.entry(aid, "before.jpg", data=b"payload")
    plan, _ = env.plan(aid, [{"op": "move", "entry_id": entry, "to_rel": "after.jpg"}])
    env.run(plan)
    (root / "after.jpg").rename(root / "before.jpg")  # simulated disk rollback, DB and journal survive
    report = managed.recover_all(env.conn, env.settings)[0]
    assert report["conflicts"][0]["entry_id"] == entry
    assert env.ent(entry)["state"] == "active"
    assert env.ent(entry)["rel_path"] == "before.jpg"
    view = managed.view(env.conn, managed.get_archive(env.conn, aid))
    assert view["dirty"] and view["status"] == "out_of_sync"
    assert (root / "before.jpg").read_bytes() == b"payload"
    assert not (root / "after.jpg").exists()


@pytest.mark.parametrize("kind", ["ocr", "caption"])
def test_same_length_text_change_invalidates_approved_plan(env, kind):
    aid, root = env.archive()
    source = env.source("input.jpg", b"photo")
    env.conn.execute("UPDATE managed_archives SET naming_json=? WHERE id=?",
                     (json.dumps({"mode": "detailed"}), aid))
    env.conn.execute("INSERT INTO content_text VALUES (?,?,?,?,?)",
                     (source.content_id, kind, "model", "ABCD", utcnow()))
    plan, _ = env.plan(aid, [{"op": "copy", "src": source, "to_rel": "input.jpg"}])
    approved = sync.freeze_approval(env.conn, plan)
    env.conn.execute("UPDATE content_text SET text='WXYZ'")
    with pytest.raises(sync.SyncRefused, match="changed"):
        env.run(plan, approval=approved)
    assert not list(root.iterdir())


def test_unregister_holds_archive_exclusion_through_recovery(env, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from imagevault.db.database import connect

    aid, root = env.archive()
    qrel = sync.quarantine_rel(999, "copy.jpg")
    entry = env.entry(aid, qrel, data=b"held", state="quarantined")
    entered, release = Event(), Event()
    recover = sync.pending_journal_changes

    def paused(*args):
        entered.set()
        assert release.wait(10)
        return recover(*args)

    def unregister():
        conn = connect(env.settings.db_path)
        try:
            managed.unregister(conn, aid, env.settings)
        finally:
            conn.close()

    monkeypatch.setattr(sync, "pending_journal_changes", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        submitted = pool.submit(unregister)
        try:
            assert entered.wait(10)
            with pytest.raises(sync.SyncRefused, match="Another"):
                sync.restore_entry(env.conn, entry, env.settings)
        finally:
            release.set()
        submitted.result(timeout=10)
    assert (root / qrel).read_bytes() == b"held"
    assert not (root / "copy.jpg").exists()


def test_archive_and_export_overlap_detected_across_directory_id_aliases(env, monkeypatch):
    from imagevault.export import paths

    active_root = env.tmp / "share-a"
    alias_root = env.tmp / "share-b"
    active_root.mkdir()
    alias_root.mkdir()
    identify = paths.directory_identity
    monkeypatch.setattr(paths, "directory_identity",
                        lambda path: identify(active_root if path == alias_root else path))
    export = env.conn.execute(
        """INSERT INTO exports(dest_root,layout,dry_run,state,created_at)
           VALUES (?,'flat',0,'running',?)""", (str(active_root), utcnow()),
    ).lastrowid
    with pytest.raises(safety.SafetyError, match="filesystem alias"):
        managed.create_archive(env.conn, env.settings, name="Alias", root=alias_root)
    env.conn.execute("DELETE FROM exports WHERE id=?", (export,))
    managed.create_archive(env.conn, env.settings, name="Owner", root=active_root)
    with pytest.raises(safety.SafetyError, match="managed archive"):
        paths.validate_root(env.conn, alias_root, env.settings)


def test_same_length_source_name_change_invalidates_approved_plan(env):
    aid, root = env.archive()
    source = env.source("cat.jpg", b"photo")
    plan, _ = env.plan(aid, [{"op": "copy", "src": source, "to_rel": "cat.jpg"}])
    approved = sync.freeze_approval(env.conn, plan)
    env.conn.execute("UPDATE files SET rel_path='dog.jpg',name='dog.jpg' WHERE id=?", (source.file_id,))
    with pytest.raises(sync.SyncRefused, match="changed"):
        env.run(plan, approval=approved)
    assert not list(root.iterdir())


def test_reappearing_missing_entry_refuses_copy_to_new_path(env):
    aid, root = env.archive()
    source = env.source("src.jpg", b"photo")
    entry = env.entry(aid, "old.jpg", src=source, state="missing", write=False)
    plan, (op,) = env.plan(aid, [{"op": "restore", "entry_id": entry, "src": source, "to_rel": "new.jpg"}])
    (root / "old.jpg").write_bytes(b"previous copy reappeared")
    env.run(plan)
    assert env.op(op)["status"] == "failed"
    assert env.ent(entry)["rel_path"] == "old.jpg"
    assert (root / "old.jpg").read_bytes() == b"previous copy reappeared"
    assert not (root / "new.jpg").exists()


def test_unreadable_quarantine_does_not_lose_restore_eligibility(env):
    aid, root = env.archive()
    entry = env.entry(aid, "photo.jpg", data=b"photo")
    plan, _ = env.plan(aid, [{"op": "quarantine", "entry_id": entry, "from_rel": "photo.jpg"}])
    env.run(plan)
    quarantine = root / env.ent(entry)["rel_path"]
    with safety.open_export_stage(quarantine):
        report = managed.recover_all(env.conn, env.settings)[0]
        assert report["conflicts"][0]["entry_id"] == entry
        assert managed.counts(env.conn, aid)["conflicts"] == 1
    assert env.ent(entry)["state"] == "quarantined"
    assert not managed.recover_all(env.conn, env.settings)[0]["conflicts"]
    sync.restore_entry(env.conn, entry, env.settings)
    assert (root / "photo.jpg").read_bytes() == b"photo"


def test_lost_undo_quarantine_rename_preserves_copy_ownership(env):
    aid, root = env.archive()
    source = env.source("original.jpg", b"photo")
    plan, (op,) = env.plan(aid, [{"op": "copy", "src": source, "to_rel": "photo.jpg"}])
    env.run(plan)
    entry = json.loads(env.op(op)["result_json"])["entry_id"]
    env.undo(plan)
    (root / env.ent(entry)["rel_path"]).rename(root / "photo.jpg")
    managed.recover_all(env.conn, env.settings)
    assert env.ent(entry)["rel_path"] == "photo.jpg"
    assert env.ent(entry)["state"] == "active"
    assert (root / "photo.jpg").read_bytes() == source.data
