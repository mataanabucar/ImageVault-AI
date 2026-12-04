"""v0.4.0 M2 safety-review regressions for the managed-archive sync executor (B1 B4 B5 S1 S2 S3 S5 + paths).

Same harness as test_v040_archive_sync_executor (real archive on tmp_path, sources checked at teardown)."""
import json
import os
import shutil
import sqlite3

import pytest

from imagevault.archive import sync
from imagevault.db.database import utcnow
from imagevault.jobs.context import NullJobContext

from test_v040_archive_sync_executor import QDIR, Crash, Env, b3, ident_of, stages  # noqa: F401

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


# ------------------------------------------------------------------------------------ B1 pinning / root swap
def test_junction_swap_attempt_during_copy_is_blocked(env, monkeypatch):
    aid, root = env.archive()
    (root / "d").mkdir()
    s = env.source("a.jpg", b"payload-bytes")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "d/a.jpg"}])
    real = sync._stage_bytes
    attempts = []

    def swap(conn, ctx, item, src, dst, info, chunk, changed):
        for a, b in ((root / "d", root / "d-moved"), (root, root.with_name("arch-moved"))):
            try:
                os.rename(a, b)
                attempts.append("renamed")
            except OSError:
                attempts.append("blocked")
        return real(conn, ctx, item, src, dst, info, chunk, changed)
    monkeypatch.setattr(sync, "_stage_bytes", swap)
    env.run(pid)
    assert attempts == ["blocked", "blocked"]
    assert env.op(op)["status"] == "done" and (root / "d" / "a.jpg").read_bytes() == s.data
    assert not (root / "d-moved").exists() and not root.with_name("arch-moved").exists()


def test_root_swapped_between_ops_stops_run_and_writes_nothing(env):
    aid, root = env.archive()
    srcs = [env.source(f"{i}.jpg", f"data-{i}".encode()) for i in range(2)]
    pid, ops = env.plan(aid, [{"op": "copy", "src": s, "to_rel": f"{i}.jpg"} for i, s in enumerate(srcs)])
    moved = root.with_name("arch-real")

    class Ctx(NullJobContext):
        def check(self):
            if (root / "0.jpg").exists() and not moved.exists():
                root.rename(moved)
                root.mkdir()                       # same path, different folder
    with pytest.raises(sync.SyncRefused):
        env.run(pid, Ctx())
    assert list(root.iterdir()) == []
    assert (moved / "0.jpg").read_bytes() == b"data-0" and not (moved / "1.jpg").exists()
    assert [env.op(o)["status"] for o in ops] == ["done", "pending"]
    assert env.plan_state(pid) == "interrupted"


def test_pinned_tree_refuses_root_identity_mismatch(env, monkeypatch):
    """Even if the cheap root check were bypassed, every mutation verifies the registered root identity."""
    aid, root = env.archive()
    srcs = [env.source(f"{i}.jpg", f"data-{i}".encode()) for i in range(2)]
    pid, ops = env.plan(aid, [{"op": "copy", "src": s, "to_rel": f"{i}.jpg"} for i, s in enumerate(srcs)])
    moved = root.with_name("arch-real")
    monkeypatch.setattr(sync._Run, "root_intact", lambda self: True)

    class Ctx(NullJobContext):
        def check(self):
            if (root / "0.jpg").exists() and not moved.exists():
                root.rename(moved)
                root.mkdir()
    env.run(pid, Ctx())
    assert env.op(ops[1])["status"] == "failed" and "identity" in env.op(ops[1])["error"]
    assert list(root.iterdir()) == []


def test_root_inside_protected_folder_refused_at_execution(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"x")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    env.conn.execute("INSERT INTO sources(path,created_at) VALUES (?,?)", (str(env.tmp), utcnow()))
    with pytest.raises(sync.SyncRefused, match="protected"):
        env.run(pid)
    assert not (root / "a.jpg").exists() and env.op(op)["status"] == "pending"


# ---------------------------------------------------------------------------------------- B4 approval freeze
def test_stale_token_or_digest_refused(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"x")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    approval = sync.freeze_approval(env.conn, pid)
    for bad in ({**approval, "token": "other"}, {**approval, "state_digest": "other"}, None,
                {"token": approval["token"], "state_digest": approval["state_digest"]}):
        with pytest.raises(sync.SyncRefused):
            env.run(pid, approval=bad) if bad is not None else sync.execute_plan(
                env.conn, pid, NullJobContext(), env.settings, None)
    env.conn.execute("UPDATE archive_sync_plans SET token='rotated' WHERE id=?", (pid,))   # re-previewed meanwhile
    with pytest.raises(sync.SyncRefused, match="token"):
        env.run(pid, approval=approval)
    assert not (root / "a.jpg").exists() and env.op(op)["status"] == "pending" and env.plan_state(pid) == "previewed"


def test_ops_changed_after_enqueue_not_executed(env):
    aid, root = env.archive()
    a, b, c = env.source("a.jpg", b"aa"), env.source("b.jpg", b"bb"), env.source("c.jpg", b"cc")
    pid, (oa, ob, oc) = env.plan(aid, [{"op": "copy", "src": a, "to_rel": "a.jpg"},
                                       {"op": "copy", "src": b, "to_rel": "b.jpg"},
                                       {"op": "copy", "src": c, "to_rel": "c.jpg", "selected": 0}])
    approval = sync.freeze_approval(env.conn, pid)
    assert approval["op_ids"] == [oa, ob]
    for change, undo in (("UPDATE archive_sync_ops SET selected=1 WHERE id=?", oc),       # added after approval
                         ("UPDATE archive_sync_ops SET selected=0 WHERE id=?", ob),       # removed after approval
                         ("UPDATE archive_sync_ops SET status='postponed' WHERE id=?", ob)):
        env.conn.execute(change, (undo,))
        with pytest.raises(sync.SyncRefused, match="changed"):
            env.run(pid, approval=approval)
        env.conn.execute("UPDATE archive_sync_ops SET selected=?,status='pending' WHERE id=?",
                         (0 if undo == oc else 1, undo))
    pid2, (other,) = env.plan(aid, [{"op": "copy", "src": c, "to_rel": "c.jpg"}])
    with pytest.raises(sync.SyncRefused):              # an op of another plan smuggled into the approval
        env.run(pid, approval={**approval, "op_ids": [oa, ob, other]})
    assert list(root.iterdir()) == []

    class Ctx(NullJobContext):                         # live selection changes during the run are ignored
        def check(self):
            env.conn.execute("UPDATE archive_sync_ops SET selected=1 WHERE id=?", (oc,))
    result = env.run(pid, Ctx(), approval=approval)
    assert result["done"] == 2 and env.op(oc)["status"] == "pending" and not (root / "c.jpg").exists()


def test_job_without_frozen_params_refused(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"x")
    pid, _ = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])

    ctx = NullJobContext()
    ctx.params, ctx.db_path = {"plan_id": pid, "archive_id": aid}, env.settings.db_path
    monkey = pytest.MonkeyPatch()
    monkey.setattr(sync, "get_settings", lambda: env.settings)
    try:
        with pytest.raises(sync.SyncRefused):
            sync._job_sync(ctx)
    finally:
        monkey.undo()
    assert not (root / "a.jpg").exists()


# ------------------------------------------------------------------------------------------- B5 durability
def test_db_failure_after_fs_step_keeps_intent_then_recover_applies(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload")
    e = env.entry(aid, "a.jpg", src=s)
    pid, (op,) = env.plan(aid, [{"op": "move", "entry_id": e, "from_rel": "a.jpg", "to_rel": "x/a.jpg"}])
    real = sync._apply

    def db_down(conn, effect):
        if effect and effect.get("op") and effect["op"][1] == "done":
            raise sqlite3.OperationalError("disk I/O error")
        return real(conn, effect)
    monkeypatch.setattr(sync, "_apply", db_down)
    with pytest.raises(sync.SyncRefused, match="database"):
        env.run(pid)
    monkeypatch.undo()
    assert (root / "x/a.jpg").exists() and env.ent(e)["rel_path"] == "a.jpg"
    (events,) = txn_events(env, aid).values()
    assert "done" in events and "db_error" in events and "committed" not in events      # not retired
    report = sync.recover(env.conn, aid, env.settings)
    assert report["reconciled"][0]["outcome"] == "completed" and report["unresolved"] == 0
    assert env.ent(e)["rel_path"] == "x/a.jpg" and env.op(op)["status"] == "done"
    assert json.loads(env.op(op)["result_json"])["entry_id"] == e
    assert sync.recover(env.conn, aid, env.settings)["reconciled"] == []


def test_crash_after_db_commit_before_marker_replays_idempotently(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    real = sync._Run.log

    def crash_on_commit(self, event):
        if event.get("event") == "committed":
            raise Crash()
        return real(self, event)
    monkeypatch.setattr(sync._Run, "log", crash_on_commit)
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    assert env.op(op)["status"] == "done"
    report = sync.recover(env.conn, aid, env.settings)
    assert report["reconciled"][0]["outcome"] == "completed"
    assert env.conn.execute("SELECT count(*) FROM archive_entries").fetchone()[0] == 1     # no double insert
    assert all("committed" in ev for ev in txn_events(env, aid).values())


def test_run_uses_full_synchronous(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"x")
    pid, _ = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    seen = []

    class Ctx(NullJobContext):
        def check(self):
            seen.append(env.conn.execute("PRAGMA synchronous").fetchone()[0])
    before = env.conn.execute("PRAGMA synchronous").fetchone()[0]
    env.run(pid, Ctx())
    assert seen and set(seen) == {2}
    assert env.conn.execute("PRAGMA synchronous").fetchone()[0] == before


# ------------------------------------------------------------------------------------------ S1 recovery I/O
def _crash_before_move(env, monkeypatch, aid, e):
    pid, (op,) = env.plan(aid, [{"op": "rename", "entry_id": e, "from_rel": "a.jpg", "to_rel": "b.jpg"}])

    def crash(*a, **k):
        raise Crash()
    monkeypatch.setattr(sync, "move_managed_file", crash)
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    return pid, op


def test_locked_file_during_recovery_leaves_intent_unresolved(env, monkeypatch):
    aid, root = env.archive()
    e = env.entry(aid, "a.jpg", data=b"payload")
    pid, op = _crash_before_move(env, monkeypatch, aid, e)
    s = env.source("n.jpg", b"new")
    with open(root / "a.jpg", "rb"):                    # another program holds the file (no delete sharing)
        report = sync.recover(env.conn, aid, env.settings)
        assert report["unresolved"] == 1 and report["reconciled"] == [] and report["conflicts"] == []
        assert env.op(op)["status"] == "pending" and env.ent(e)["state"] == "active"
        pid2, (op2,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "n.jpg"}])
        with pytest.raises(sync.SyncRefused, match="resolved"):
            env.run(pid2)
        assert not (root / "n.jpg").exists()
    (events,) = [ev for ev in txn_events(env, aid).values()]
    assert "committed" not in events
    report = sync.recover(env.conn, aid, env.settings)
    assert report["unresolved"] == 0 and report["reconciled"][0]["outcome"] == "rolled_back"
    assert env.op(op)["status"] == "failed" and (root / "a.jpg").read_bytes() == b"payload"


def test_unreadable_journal_reports_unresolved(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"x")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])

    def denied(*a, **k):
        raise PermissionError(13, "Access is denied")
    monkeypatch.setattr(sync, "_open_manifest", denied)
    assert sync.recover(env.conn, aid, env.settings)["unresolved"] >= 1
    with pytest.raises(OSError):
        env.run(pid)
    assert not (root / "a.jpg").exists() and env.op(op)["status"] == "pending"


def test_offline_archive_counts_pending_intents(env, monkeypatch):
    aid, root = env.archive()
    e = env.entry(aid, "a.jpg", data=b"payload")
    _crash_before_move(env, monkeypatch, aid, e)
    root.rename(root.with_name("unplugged"))
    report = sync.recover(env.conn, aid, env.settings)
    assert report["offline"] and report["unresolved"] == 1


def test_malformed_interior_journal_record_refused(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"x1")
    pid, _ = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    env.run(pid)
    path = env.journal_path(aid)
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:2]) + b'{"txn": "x", "garbage\n' + b"".join(lines[2:]))
    report = sync.recover(env.conn, aid, env.settings)
    assert report["unresolved"] == 1 and "malformed" in report["error"]
    s2 = env.source("b.jpg", b"x2")
    pid2, (op2,) = env.plan(aid, [{"op": "copy", "src": s2, "to_rel": "b.jpg"}])
    with pytest.raises(sync.SyncRefused, match="malformed"):
        env.run(pid2)
    assert not (root / "b.jpg").exists() and env.op(op2)["status"] == "pending"


# ----------------------------------------------------------------------------------------- S2 exact undo
def test_undo_after_later_plan_recreated_same_path_leaves_later_file(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"same-bytes")
    pid1, (c1,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    env.run(pid1)
    e1 = json.loads(env.op(c1)["result_json"])["entry_id"]
    pid2, _ = env.plan(aid, [{"op": "quarantine", "entry_id": e1, "from_rel": "a.jpg"}])
    env.run(pid2)
    pid3, (c3,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    env.run(pid3)
    e3 = json.loads(env.op(c3)["result_json"])["entry_id"]
    later = ident_of(root / "a.jpg")
    result = env.undo(pid1)
    assert result["rolled_back"] == 0 and result["skipped"][0]["op_id"] == c1
    assert ident_of(root / "a.jpg") == later and env.ent(e3)["state"] == "active"
    assert not (root / QDIR / f"{pid1}-undo").exists()


def test_result_json_records_exact_outcome(env):
    aid, root = env.archive()
    old, new = env.source("old.jpg", b"old-rep"), env.source("new.jpg", b"new-rep!")
    m = env.source("m.jpg", b"moved")
    eo, em = env.entry(aid, "rep.jpg", src=old), env.entry(aid, "m.jpg", src=m)
    pid, (orp, omv) = env.plan(aid, [{"op": "replace", "entry_id": eo, "src": new, "to_rel": "rep.jpg"},
                                     {"op": "move", "entry_id": em, "from_rel": "m.jpg", "to_rel": "s/m.jpg"}])
    env.run(pid)
    rep = json.loads(env.op(orp)["result_json"])
    fresh = env.conn.execute("SELECT id FROM archive_entries WHERE rel_path='rep.jpg' AND state='active'").fetchone()[0]
    assert rep["old"]["entry_id"] == eo and rep["new"]["entry_id"] == fresh
    assert rep["new"]["identity"] == ident_of(root / "rep.jpg") and rep["new"]["blake3"] == new.blake3
    assert rep["old"]["identity"] == ident_of(root / QDIR / str(pid) / "rep.jpg")
    mv = json.loads(env.op(omv)["result_json"])
    assert (mv["entry_id"], mv["from_rel"], mv["to_rel"]) == (em, "m.jpg", "s/m.jpg")
    assert mv["identity"] == ident_of(root / "s/m.jpg")


def test_undo_without_exact_record_is_skipped(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"aaa")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    env.run(pid)
    env.conn.execute("UPDATE archive_sync_ops SET result_json=NULL WHERE id=?", (op,))
    result = env.undo(pid)
    assert result["rolled_back"] == 0 and "exact record" in result["skipped"][0]["reason"]
    assert (root / "a.jpg").read_bytes() == b"aaa"


def _replaced(env):
    aid, root = env.archive()
    old, new = env.source("old.jpg", b"old-rep"), env.source("new.jpg", b"new-rep!")
    eo = env.entry(aid, "rep.jpg", src=old)
    pid, (op,) = env.plan(aid, [{"op": "replace", "entry_id": eo, "src": new, "to_rel": "rep.jpg"}])
    env.run(pid)
    return aid, root, pid, op, eo


def test_replace_undo_with_missing_old_file_is_safe(env):
    aid, root, pid, op, eo = _replaced(env)
    q = root / QDIR / str(pid) / "rep.jpg"
    q.rename(env.tmp / "user-took-old.jpg")
    new_ident = ident_of(root / "rep.jpg")
    result = env.undo(pid)
    assert result["rolled_back"] == 0 and "quarantine" in result["skipped"][0]["reason"]
    assert (root / "rep.jpg").read_bytes() == b"new-rep!" and ident_of(root / "rep.jpg") == new_ident
    assert not (root / QDIR / f"{pid}-undo").exists() or not any((root / QDIR / f"{pid}-undo").rglob("*.jpg"))
    assert env.op(op)["status"] == "done"


def test_replace_undo_crash_between_moves_recovers(env, monkeypatch):
    aid, root, pid, op, eo = _replaced(env)
    real = sync._Run.move
    calls = []

    def crash_second(self, src, dst, identity, digest):
        calls.append(dst)
        if len(calls) == 2:
            raise Crash()
        return real(self, src, dst, identity, digest)
    monkeypatch.setattr(sync._Run, "move", crash_second)
    with pytest.raises(Crash):
        env.undo(pid)
    monkeypatch.undo()
    assert not (root / "rep.jpg").exists()               # new already in undo quarantine, old still quarantined
    report = sync.recover(env.conn, aid, env.settings)
    assert report["reconciled"][0] == {**report["reconciled"][0], "kind": "replace_undo", "outcome": "rolled_back"}
    assert (root / "rep.jpg").read_bytes() == b"new-rep!" and (root / QDIR / str(pid) / "rep.jpg").exists()
    assert env.op(op)["status"] == "done"
    result = env.undo(pid)                               # a clean retry now works
    assert result["rolled_back"] == 1 and (root / "rep.jpg").read_bytes() == b"old-rep"
    assert env.ent(eo)["state"] == "active"


# ------------------------------------------------------------------------------------------ S3 journal binding
def test_journal_of_reregistered_archive_not_replayed(env, monkeypatch):
    aid, root = env.archive()
    e = env.entry(aid, "a.jpg", data=b"payload")
    _crash_before_move(env, monkeypatch, aid, e)
    old_journal = env.journal_path(aid)
    old_uuid = old_journal.parent.name
    assert old_journal.exists()
    env.conn.execute("DELETE FROM archive_sync_plans WHERE archive_id=?", (aid,))
    env.conn.execute("DELETE FROM archive_entries WHERE archive_id=?", (aid,))
    env.conn.execute("DELETE FROM managed_archives WHERE id=?", (aid,))
    bid = env.conn.execute("INSERT INTO managed_archives(name,root,root_identity_json,created_at) VALUES (?,?,?,?)",
                           ("again", str(root), json.dumps(list(sync.directory_identity(root))), utcnow())).lastrowid
    report = sync.recover(env.conn, bid, env.settings)
    new_uuid = env.conn.execute("SELECT uuid FROM managed_archives WHERE id=?", (bid,)).fetchone()[0]
    assert new_uuid and new_uuid != old_uuid                     # NULL uuid generated and stored
    assert report["reconciled"] == report["conflicts"] == [] and report["unresolved"] == 0
    assert (root / "a.jpg").read_bytes() == b"payload"
    # even if the old journal is planted under the new registration, its records are not replayed
    new_journal = env.journal_path(bid)
    with open(new_journal, "ab") as f:
        f.write(old_journal.read_bytes())
    report = sync.recover(env.conn, bid, env.settings)
    assert report["ignored"] >= 2 and report["reconciled"] == report["conflicts"] == [] and report["unresolved"] == 0
    assert (root / "a.jpg").read_bytes() == b"payload" and not (root / "b.jpg").exists()


# ------------------------------------------------------------------------------------------ S5 name digests
def test_name_digest_persisted_for_copy_rename_replace(env):
    aid, root = env.archive()
    c, r = env.source("c.jpg", b"copied"), env.source("r.jpg", b"renamed")
    old, new = env.source("old.jpg", b"old-rep"), env.source("new.jpg", b"new-rep!")
    er, eo = env.entry(aid, "r.jpg", src=r), env.entry(aid, "rep.jpg", src=old)
    pid, (oc, orn, orp) = env.plan(aid, [{"op": "copy", "src": c, "to_rel": "c.jpg"},
                                         {"op": "rename", "entry_id": er, "from_rel": "r.jpg", "to_rel": "r2.jpg"},
                                         {"op": "replace", "entry_id": eo, "src": new, "to_rel": "rep.jpg"}])
    for op_id, digest in ((oc, "nd-c"), (orn, "nd-r"), (orp, "nd-p")):
        env.conn.execute("UPDATE archive_sync_ops SET name_digest=? WHERE id=?", (digest, op_id))
    env.run(pid)
    digests = {row["rel_path"]: row["name_digest"] for row in env.conn.execute(
        "SELECT rel_path,name_digest FROM archive_entries WHERE state='active'")}
    assert digests == {"c.jpg": "nd-c", "r2.jpg": "nd-r", "rep.jpg": "nd-p"}


# --------------------------------------------------------------------------------- reserved / overlong paths
def test_reserved_and_overlong_paths_fail_op(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload")
    deep = "d" * max(1, 259 - len(str(root)) - 1 - len("x.jpg") - 1) + "/x.jpg"   # target fits, stage does not
    assert len(str(root / deep)) <= 259
    near = "n" * (250 - len(str(root)) - 1 - len("q.jpg") - 1) + "/q.jpg"           # quarantine path would not fit
    e = env.entry(aid, near, data=b"near-limit")
    pid, ops = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "x/.ivpart-abc/a.jpg"},
                              {"op": "copy", "src": s, "to_rel": f"x/{QDIR}/a.jpg"},
                              {"op": "copy", "src": s, "to_rel": "y/" + "z" * 300 + ".jpg"},
                              {"op": "copy", "src": s, "to_rel": deep},
                              {"op": "quarantine", "entry_id": e, "from_rel": near}])
    env.run(pid)
    errors = [env.op(o)["error"] for o in ops]
    assert all(env.op(o)["status"] == "failed" for o in ops)
    assert "Reserved" in errors[0] and "Reserved" in errors[1]
    assert all("MAX_PATH" in err for err in errors[2:])
    assert sorted(p.name for p in root.iterdir()) == [near.split("/")[0]]
    assert (root / near).read_bytes() == b"near-limit"
