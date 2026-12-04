"""v0.4.0 M2 (Agent X): managed-archive sync executor — op happy paths, adversarial refusals, undo, recovery.

Every test builds a real archive on tmp_path, rows directly in a fresh DB, and checks at teardown that every
source file is byte-identical (BLAKE3) to what it was at creation.
"""
import json
import os
import subprocess
from types import SimpleNamespace

import blake3
import pytest

from imagevault import safety
from imagevault.archive import sync
from imagevault.config import Settings
from imagevault.db.database import connect, init_db, utcnow
from imagevault.jobs.context import JobCancelled, NullJobContext

QDIR = sync.QUARANTINE_DIR


def b3(data):
    return blake3.blake3(data).hexdigest()


def ident_of(path):
    with safety.open_managed_file(path) as h:
        return list(safety.check_managed_file(h, path))


class Crash(BaseException):
    """Simulates a process crash: not an Exception, so no cleanup/DB handler runs."""


class Env:
    def __init__(self, tmp_path):
        self.tmp = tmp_path
        (tmp_path / "data").mkdir()
        self.settings = Settings(data_dir=tmp_path / "data")
        init_db(self.settings.db_path, backup=False)
        self.conn = connect(self.settings.db_path)
        self.src_root = tmp_path / "src"
        self.src_root.mkdir()
        self.source_id = self.conn.execute("INSERT INTO sources(path,created_at) VALUES (?,?)",
                                           (str(self.src_root), utcnow())).lastrowid
        self.sources = {}

    # -- library
    def source(self, name, data):
        path = self.src_root / name
        path.write_bytes(data)
        digest = b3(data)
        row = self.conn.execute("SELECT id FROM contents WHERE blake3=?", (digest,)).fetchone()
        content_id = row[0] if row else self.conn.execute(
            "INSERT INTO contents(blake3,size,created_at) VALUES (?,?,?)", (digest, len(data), utcnow())).lastrowid
        now = utcnow()
        file_id = self.conn.execute("""
            INSERT INTO files(source_id,path,path_lc,rel_path,dir_path,name,size,mtime_ns,content_id,status,
                              first_seen_at,last_seen_at) VALUES (?,?,?,?,?,?,?,?,?,'hashed',?,?)
        """, (self.source_id, str(path), str(path).lower(), name, str(path.parent), name, len(data),
              path.stat().st_mtime_ns, content_id, now, now)).lastrowid
        self.sources[path] = digest
        return SimpleNamespace(file_id=file_id, content_id=content_id, path=path, blake3=digest, size=len(data),
                               data=data)

    # -- archive
    def archive(self, name="arch", parent=None):
        root = (parent or self.tmp) / name
        root.mkdir()
        archive_id = self.conn.execute("""
            INSERT INTO managed_archives(name,root,root_identity_json,created_at) VALUES (?,?,?,?)
        """, (name, str(root), json.dumps(list(safety.directory_identity(root))), utcnow())).lastrowid
        return archive_id, root

    def entry(self, archive_id, rel, data=None, src=None, state="active", write=True):
        root = self.root(archive_id)
        data = src.data if src else data
        ident = None
        if write:
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            ident = ident_of(path)
        return self.conn.execute("""
            INSERT INTO archive_entries(archive_id,content_id,file_id,rel_path,rel_key,blake3,size,identity_json,
                                        state,origin,updated_at) VALUES (?,?,?,?,?,?,?,?,?,'export',?)
        """, (archive_id, src.content_id if src else None, src.file_id if src else None, rel, sync.rel_key(rel),
              b3(data), len(data), json.dumps(ident) if ident else None, state, utcnow())).lastrowid

    def root(self, archive_id):
        return __import__("pathlib").Path(
            self.conn.execute("SELECT root FROM managed_archives WHERE id=?", (archive_id,)).fetchone()[0])

    def digest(self, archive_id):
        from imagevault.archive import managed
        return managed.library_digest(self.conn, managed.get_archive(self.conn, archive_id))

    def plan(self, archive_id, ops, state="previewed"):
        digest = self.digest(archive_id)            # as the planner records it (M1: the worker re-checks it)
        plan_id = self.conn.execute("""
            INSERT INTO archive_sync_plans(archive_id,state,token,state_digest,summary_json,created_at)
            VALUES (?,?,?,?,?,?)
        """, (archive_id, state, "tok", digest, json.dumps({"library_digest": digest}), utcnow())).lastrowid
        ids = []
        for seq, op in enumerate(ops):
            src = op.get("src")
            ids.append(self.conn.execute("""
                INSERT INTO archive_sync_ops(plan_id,seq,op,content_id,entry_id,file_id,from_rel,to_rel,reason,blake3,
                                             size,selected,status) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (plan_id, op.get("seq", seq), op["op"], src.content_id if src else op.get("content_id"),
                  op.get("entry_id"), src.file_id if src else op.get("file_id"), op.get("from_rel"),
                  op.get("to_rel"), "test", src.blake3 if src else op.get("blake3"), src.size if src else op.get("size"),
                  op.get("selected", 1), op.get("status", "pending"))).lastrowid)
        return plan_id, ids

    def run(self, plan_id, ctx=None, approval=None):
        approval = approval or sync.freeze_approval(self.conn, plan_id)
        return sync.execute_plan(self.conn, plan_id, ctx or NullJobContext(), self.settings, approval)

    def undo(self, plan_id):
        return sync.undo_plan(self.conn, plan_id, NullJobContext(), self.settings)

    def op(self, op_id):
        return self.conn.execute("SELECT * FROM archive_sync_ops WHERE id=?", (op_id,)).fetchone()

    def ent(self, entry_id):
        return self.conn.execute("SELECT * FROM archive_entries WHERE id=?", (entry_id,)).fetchone()

    def plan_state(self, plan_id):
        return self.conn.execute("SELECT state FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()[0]

    def journal_path(self, archive_id):
        uuid = self.conn.execute("SELECT uuid FROM managed_archives WHERE id=?", (archive_id,)).fetchone()[0]
        return sync.journal_path(self.settings, uuid)

    def journal(self, archive_id):
        path = self.journal_path(archive_id)
        events = []
        for line in path.read_bytes().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
        return events

    def check_sources(self):
        for path, digest in self.sources.items():
            assert b3(path.read_bytes()) == digest, f"source modified: {path}"


def stages(root):
    return [p for p in root.rglob(f"{sync.STAGE_PREFIX}*")]


@pytest.fixture
def env(tmp_path):
    e = Env(tmp_path)
    yield e
    e.check_sources()
    e.conn.close()


# --------------------------------------------------------------------------------------------- happy paths
def test_copy_publishes_verified_copy_and_records_entry(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"alpha-bytes")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "2024/a.jpg"}])
    result = env.run(pid)
    assert result["state"] == "completed" and result["done"] == 1 and result["bytes_copied"] == s.size
    assert (root / "2024" / "a.jpg").read_bytes() == s.data
    row = env.conn.execute("SELECT * FROM archive_entries WHERE archive_id=?", (aid,)).fetchone()
    assert (row["state"], row["origin"], row["rel_path"], row["blake3"]) == ("active", "sync", "2024/a.jpg", s.blake3)
    assert json.loads(row["identity_json"]) == ident_of(root / "2024" / "a.jpg")
    assert env.op(op)["status"] == "done" and env.plan_state(pid) == "completed"
    assert env.conn.execute("SELECT status,last_sync_at FROM managed_archives").fetchone()[0] == "up_to_date"
    assert not stages(root)
    events = [(e.get("kind"), e["event"]) for e in env.journal(aid) if e.get("txn")]
    assert ("copy", "intent") in events and (None, "done") in events and (None, "committed") in events


def test_move_rename_quarantine_restore_ops(env):
    aid, root = env.archive()
    s1, s2, s3 = env.source("1.jpg", b"one"), env.source("2.jpg", b"two"), env.source("3.jpg", b"three")
    e1, e2, e3 = env.entry(aid, "a/1.jpg", src=s1), env.entry(aid, "a/2.jpg", src=s2), env.entry(aid, "a/3.jpg", src=s3)
    id1 = ident_of(root / "a/1.jpg")
    pid, ops = env.plan(aid, [
        {"op": "move", "entry_id": e1, "from_rel": "a/1.jpg", "to_rel": "b/c/1.jpg"},
        {"op": "rename", "entry_id": e2, "from_rel": "a/2.jpg", "to_rel": "a/two.jpg"},
        {"op": "quarantine", "entry_id": e3, "from_rel": "a/3.jpg"},
    ])
    result = env.run(pid)
    assert result["done"] == 3 and result["failed"] == 0
    assert (root / "b/c/1.jpg").read_bytes() == b"one" and not (root / "a/1.jpg").exists()
    assert ident_of(root / "b/c/1.jpg") == id1          # same file, moved (not copied)
    assert (root / "a/two.jpg").read_bytes() == b"two"
    q = root / QDIR / str(pid) / "a" / "3.jpg"
    assert q.read_bytes() == b"three" and not (root / "a/3.jpg").exists()
    assert env.ent(e1)["rel_path"] == "b/c/1.jpg" and env.ent(e2)["rel_path"] == "a/two.jpg"
    assert env.ent(e3)["state"] == "quarantined" and env.ent(e3)["rel_path"] == sync.quarantine_rel(pid, "a/3.jpg")

    # restore op from quarantine in a later plan
    pid2, (rop,) = env.plan(aid, [{"op": "restore", "entry_id": e3, "from_rel": env.ent(e3)["rel_path"],
                                   "to_rel": "a/3.jpg"}])
    env.run(pid2)
    assert env.op(rop)["status"] == "done" and (root / "a/3.jpg").read_bytes() == b"three"
    assert env.ent(e3)["state"] == "active" and env.ent(e3)["rel_path"] == "a/3.jpg"


def test_replace_quarantines_old_and_publishes_new(env):
    aid, root = env.archive()
    old = env.source("old.jpg", b"old-representative")
    new = env.source("new.jpg", b"new-better-representative")
    e = env.entry(aid, "x/photo.jpg", src=old)
    pid, (op,) = env.plan(aid, [{"op": "replace", "entry_id": e, "src": new, "from_rel": "x/photo.jpg",
                                 "to_rel": "x/photo.jpg"}])
    env.run(pid)
    assert env.op(op)["status"] == "done"
    assert (root / "x/photo.jpg").read_bytes() == new.data
    assert (root / QDIR / str(pid) / "x" / "photo.jpg").read_bytes() == old.data
    assert env.ent(e)["state"] == "quarantined"
    fresh = env.conn.execute("SELECT * FROM archive_entries WHERE archive_id=? AND state='active'", (aid,)).fetchone()
    assert fresh["blake3"] == new.blake3 and fresh["rel_path"] == "x/photo.jpg"
    assert not stages(root)


def test_restore_missing_entry_copies_from_source(env):
    aid, root = env.archive()
    s = env.source("m.jpg", b"missing-one")
    e = env.entry(aid, "m.jpg", src=s, state="missing", write=False)
    pid, (op,) = env.plan(aid, [{"op": "restore", "entry_id": e, "src": s, "to_rel": "m.jpg"}])
    env.run(pid)
    assert env.op(op)["status"] == "done" and (root / "m.jpg").read_bytes() == s.data
    assert env.ent(e)["state"] == "active" and json.loads(env.ent(e)["identity_json"]) == ident_of(root / "m.jpg")


def test_unchanged_entries_untouched_and_unselected_postponed_ops_skipped(env):
    aid, root = env.archive()
    keep = env.source("k.jpg", b"keep")
    e = env.entry(aid, "k.jpg", src=keep)
    before = (ident_of(root / "k.jpg"), (root / "k.jpg").stat().st_mtime_ns)
    s1, s2 = env.source("p.jpg", b"postponed"), env.source("u.jpg", b"unselected")
    pid, (o1, o2) = env.plan(aid, [{"op": "copy", "src": s1, "to_rel": "p.jpg", "status": "postponed"},
                                   {"op": "copy", "src": s2, "to_rel": "u.jpg", "selected": 0}])
    result = env.run(pid)
    assert result["done"] == 0
    assert not (root / "p.jpg").exists() and not (root / "u.jpg").exists()
    assert env.op(o1)["status"] == "postponed" and env.op(o2)["status"] == "pending"
    assert (ident_of(root / "k.jpg"), (root / "k.jpg").stat().st_mtime_ns) == before
    assert env.ent(e)["updated_at"] is not None and env.ent(e)["state"] == "active"
    assert env.conn.execute("SELECT status FROM managed_archives").fetchone()[0] == "out_of_sync"


# ------------------------------------------------------------------------------------- adversarial checks
def test_copy_never_overwrites_untracked_file(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"ours")
    (root / "a.jpg").write_bytes(b"someone else's file")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    result = env.run(pid)
    assert env.op(op)["status"] == "failed" and "not overwritten" in env.op(op)["error"]
    assert (root / "a.jpg").read_bytes() == b"someone else's file"
    assert result["state"] == "failed" and not stages(root)
    assert env.conn.execute("SELECT count(*) FROM archive_entries").fetchone()[0] == 0


def test_copy_refuses_changed_source(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"original")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    s.path.write_bytes(b"tampered")                 # same size, different bytes
    env.sources[s.path] = b3(b"tampered")
    env.run(pid)
    assert env.op(op)["status"] == "failed" and "checksum" in env.op(op)["error"]
    assert not (root / "a.jpg").exists() and not stages(root)


def test_copy_verifies_published_bytes(env, monkeypatch):
    """A corrupted write is caught by re-reading the stage; nothing is published."""
    aid, root = env.archive()
    s = env.source("a.jpg", b"good-bytes")
    real = sync._stage_bytes

    def corrupt(conn, ctx, item, src, dst, info, chunk, changed):
        dst.write(b"X")             # a stray byte the copy loop did not write
        return real(conn, ctx, item, src, dst, info, chunk, changed)
    monkeypatch.setattr(sync, "_stage_bytes", corrupt)
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    env.run(pid)
    assert env.op(op)["status"] == "failed" and not (root / "a.jpg").exists() and not stages(root)


def test_external_modification_fails_op_and_leaves_file(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"archived")
    e = env.entry(aid, "a.jpg", src=s)
    pid, (op, op2) = env.plan(aid, [{"op": "move", "entry_id": e, "from_rel": "a.jpg", "to_rel": "b/a.jpg"},
                                    {"op": "quarantine", "entry_id": e, "from_rel": "a.jpg"}])
    with open(root / "a.jpg", "r+b") as f:       # user edits the archived file in place (same identity)
        f.write(b"EDITED!!")
    edited = (root / "a.jpg").read_bytes()
    env.run(pid)
    assert env.op(op)["status"] == env.op(op2)["status"] == "failed"
    assert (root / "a.jpg").read_bytes() == edited
    # safety.move_managed_file may pre-create the (empty) destination folder; no file ever arrives there
    assert not (root / "b").exists() or not any((root / "b").iterdir())
    assert env.ent(e)["state"] == "modified"
    assert not (root / QDIR).exists() or not any((root / QDIR).rglob("*.jpg"))


def test_replaced_file_with_new_identity_is_conflict(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"archived")
    e = env.entry(aid, "a.jpg", src=s)
    (root / "a.jpg").rename(root / "tmp.jpg")
    (root / "a.jpg").write_bytes(b"archived")        # same bytes, different file (identity changed)
    pid, (op,) = env.plan(aid, [{"op": "rename", "entry_id": e, "from_rel": "a.jpg", "to_rel": "z.jpg"}])
    env.run(pid)
    assert env.op(op)["status"] == "failed" and env.ent(e)["state"] == "modified"
    assert (root / "a.jpg").exists() and not (root / "z.jpg").exists()


def test_move_never_overwrites_untracked_target(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"ours")
    e = env.entry(aid, "a.jpg", src=s)
    (root / "b.jpg").write_bytes(b"untracked")
    pid, (op,) = env.plan(aid, [{"op": "rename", "entry_id": e, "from_rel": "a.jpg", "to_rel": "B.JPG"}])
    env.run(pid)
    assert env.op(op)["status"] == "failed"
    assert (root / "a.jpg").read_bytes() == b"ours" and (root / "b.jpg").read_bytes() == b"untracked"
    assert env.ent(e)["state"] == "active" and env.ent(e)["rel_path"] == "a.jpg"


@pytest.mark.skipif(os.name != "nt", reason="junctions are Windows-only")
def test_junction_inside_archive_refused(env):
    aid, root = env.archive()
    outside = env.tmp / "outside"
    outside.mkdir()
    subprocess.run(["cmd", "/c", "mklink", "/J", str(root / "J"), str(outside)], check=True, capture_output=True)
    s = env.source("a.jpg", b"copy-me")
    m = env.source("m.jpg", b"move-me")
    e = env.entry(aid, "m.jpg", src=m)
    (outside / "inside.jpg").write_bytes(b"outside-file")
    e2 = env.entry(aid, "J/inside.jpg", data=b"outside-file", write=False)
    pid, ops = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "J/a.jpg"},
                              {"op": "move", "entry_id": e, "from_rel": "m.jpg", "to_rel": "J/sub/m.jpg"},
                              {"op": "quarantine", "entry_id": e2, "from_rel": "J/inside.jpg"}])
    env.run(pid)
    assert [env.op(o)["status"] for o in ops] == ["failed", "failed", "failed"]
    assert sorted(p.name for p in outside.iterdir()) == ["inside.jpg"]
    assert (outside / "inside.jpg").read_bytes() == b"outside-file"
    assert (root / "m.jpg").read_bytes() == b"move-me"


def test_cross_archive_and_escaping_paths_refused(env):
    aid, root = env.archive("A")
    bid, broot = env.archive("B")
    nid, nroot = env.archive("N", parent=root)        # an archive nested inside A
    s = env.source("a.jpg", b"payload")
    eb = env.entry(bid, "b.jpg", data=b"in-B")
    ea = env.entry(aid, "a.jpg", data=b"in-A")
    pid, ops = env.plan(aid, [
        {"op": "copy", "src": s, "to_rel": "..\\B\\x.jpg"},
        {"op": "copy", "src": s, "to_rel": "../B/y.jpg"},
        {"op": "copy", "src": s, "to_rel": str(broot / "z.jpg")},
        {"op": "copy", "src": s, "to_rel": "N/n.jpg"},
        {"op": "quarantine", "entry_id": eb, "from_rel": "b.jpg"},
        {"op": "move", "entry_id": ea, "from_rel": "a.jpg", "to_rel": "C:\\elsewhere\\a.jpg"},
        {"op": "copy", "src": s, "to_rel": f"{QDIR}\\1\\sneaky.jpg"},
        {"op": "copy", "src": s, "to_rel": "a.jpg:stream"},
    ])
    env.run(pid)
    assert all(env.op(o)["status"] == "failed" for o in ops)
    assert sorted(p.name for p in broot.iterdir()) == ["b.jpg"] and (broot / "b.jpg").read_bytes() == b"in-B"
    assert not any(nroot.iterdir())
    assert (root / "a.jpg").read_bytes() == b"in-A" and not (root / QDIR).exists()


def test_offline_root_and_identity_mismatch_refused(env):
    aid, root = env.archive("A")
    s = env.source("a.jpg", b"x")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    env.conn.execute("UPDATE managed_archives SET root_identity_json='[1, 2]' WHERE id=?", (aid,))
    with pytest.raises(sync.SyncRefused):
        env.run(pid)
    assert not (root / "a.jpg").exists() and env.op(op)["status"] == "pending"
    assert env.conn.execute("SELECT status FROM managed_archives").fetchone()[0] == "offline"
    assert env.plan_state(pid) == "previewed"

    env.conn.execute("UPDATE managed_archives SET root_identity_json=? WHERE id=?",
                     (json.dumps(list(safety.directory_identity(root))), aid))
    root.rename(root.with_name("A-unplugged"))
    with pytest.raises(sync.SyncRefused):
        env.run(pid)
    assert not (root.with_name("A-unplugged") / "a.jpg").exists()
    # same path, different folder (e.g. another drive mounted at the same letter)
    root.mkdir()
    with pytest.raises(sync.SyncRefused):
        env.run(pid)
    assert not (root / "a.jpg").exists()


def test_plan_state_and_concurrency_refusals(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"x")
    for state in ("completed", "superseded", "failed"):
        pid, _ = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}], state=state)
        with pytest.raises(sync.SyncRefused):
            env.run(pid)
    pid, _ = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    with sync._archive_lock(aid):                    # another sync/undo in progress in this process
        with pytest.raises(sync.SyncRefused):
            env.run(pid)
    assert not (root / "a.jpg").exists()
    env.run(pid)
    with pytest.raises(sync.SyncRefused):            # cannot run twice
        env.run(pid)


def test_cancellation_interrupts_and_leaves_rest_pending(env):
    aid, root = env.archive()
    srcs = [env.source(f"{i}.jpg", f"data-{i}".encode()) for i in range(3)]
    pid, ops = env.plan(aid, [{"op": "copy", "src": s, "to_rel": f"{i}.jpg"} for i, s in enumerate(srcs)])

    class Ctx(NullJobContext):
        calls = 0

        def check(self):
            Ctx.calls += 1
            if (root / "0.jpg").exists():
                raise JobCancelled()
    with pytest.raises(JobCancelled):
        env.run(pid, Ctx())
    assert env.plan_state(pid) == "interrupted"
    assert [env.op(o)["status"] for o in ops] == ["done", "pending", "pending"]
    assert not stages(root) and not (root / "1.jpg").exists()


# ----------------------------------------------------------------------------------------- replace failure
def test_replace_publish_failure_moves_old_back(env, monkeypatch):
    aid, root = env.archive()
    old, new = env.source("old.jpg", b"old-bytes"), env.source("new.jpg", b"new-bytes!")
    e = env.entry(aid, "p.jpg", src=old)
    ident = ident_of(root / "p.jpg")

    def broken(self, holder, target):
        raise OSError("disk full")
    monkeypatch.setattr(sync._Run, "publish", broken)
    pid, (op,) = env.plan(aid, [{"op": "replace", "entry_id": e, "src": new, "to_rel": "p.jpg"}])
    env.run(pid)
    assert env.op(op)["status"] == "failed" and "old file restored" in env.op(op)["error"]
    assert (root / "p.jpg").read_bytes() == old.data and ident_of(root / "p.jpg") == ident
    assert env.ent(e)["state"] == "active" and env.ent(e)["rel_path"] == "p.jpg"
    assert not stages(root) and not any((root / QDIR).rglob("*.jpg"))


def test_replace_keeps_both_when_old_cannot_go_back(env, monkeypatch):
    aid, root = env.archive()
    old, new = env.source("old.jpg", b"old-bytes"), env.source("new.jpg", b"new-bytes!")
    e = env.entry(aid, "p.jpg", src=old)

    def racing(self, holder, target):
        target.write_bytes(b"a user's file appeared")   # someone takes the name between quarantine and publish
        raise FileExistsError(target)
    monkeypatch.setattr(sync._Run, "publish", racing)
    pid, (op,) = env.plan(aid, [{"op": "replace", "entry_id": e, "src": new, "to_rel": "p.jpg"}])
    env.run(pid)
    assert env.op(op)["status"] == "failed" and "both copies kept" in env.op(op)["error"]
    q = root / QDIR / str(pid) / "p.jpg"
    assert q.read_bytes() == old.data                               # old kept (quarantine)
    assert (root / "p.jpg").read_bytes() == b"a user's file appeared"  # foreign file untouched
    kept = stages(root)
    assert len(kept) == 1 and kept[0].read_bytes() == new.data      # new kept (stage)
    assert env.ent(e)["state"] == "conflict" and env.ent(e)["rel_path"] == sync.quarantine_rel(pid, "p.jpg")


# ------------------------------------------------------------------------------------ quarantine + restore
def test_quarantine_restore_round_trip_byte_identical(env):
    aid, root = env.archive()
    data = os.urandom(300_000)
    e = env.entry(aid, "deep/dir/q.jpg", data=data)
    ident = ident_of(root / "deep/dir/q.jpg")
    pid, _ = env.plan(aid, [{"op": "quarantine", "entry_id": e, "from_rel": "deep/dir/q.jpg"}])
    env.run(pid)
    assert not (root / "deep/dir/q.jpg").exists()
    result = sync.restore_entry(env.conn, e, env.settings)
    assert result["status"] == "restored"
    assert (root / "deep/dir/q.jpg").read_bytes() == data and ident_of(root / "deep/dir/q.jpg") == ident
    assert env.ent(e)["state"] == "active" and env.ent(e)["rel_path"] == "deep/dir/q.jpg"


def test_restore_entry_conflict_when_name_taken(env):
    aid, root = env.archive()
    e = env.entry(aid, "q.jpg", data=b"quarantined-one")
    pid, _ = env.plan(aid, [{"op": "quarantine", "entry_id": e, "from_rel": "q.jpg"}])
    env.run(pid)
    (root / "q.jpg").write_bytes(b"new untracked file")
    result = sync.restore_entry(env.conn, e, env.settings)
    assert result["status"] == "conflict"
    assert (root / "q.jpg").read_bytes() == b"new untracked file"
    assert (root / QDIR / str(pid) / "q.jpg").read_bytes() == b"quarantined-one"
    assert env.ent(e)["state"] == "quarantined"


# ------------------------------------------------------------------------------------------------- undo
def test_undo_mixed_plan(env):
    aid, root = env.archive()
    c = env.source("c.jpg", b"copied")
    m, r, q = env.source("m.jpg", b"moved"), env.source("r.jpg", b"renamed"), env.source("q.jpg", b"quarantined")
    old, new = env.source("old.jpg", b"old-rep"), env.source("new.jpg", b"new-rep!")
    em, er, eq = env.entry(aid, "m.jpg", src=m), env.entry(aid, "r.jpg", src=r), env.entry(aid, "q.jpg", src=q)
    eo = env.entry(aid, "rep.jpg", src=old)
    pid, ops = env.plan(aid, [
        {"op": "move", "entry_id": em, "from_rel": "m.jpg", "to_rel": "sub/m.jpg"},
        {"op": "copy", "src": c, "to_rel": "m.jpg"},        # reuses the name freed by the move
        {"op": "rename", "entry_id": er, "from_rel": "r.jpg", "to_rel": "r2.jpg"},
        {"op": "quarantine", "entry_id": eq, "from_rel": "q.jpg"},
        {"op": "replace", "entry_id": eo, "src": new, "from_rel": "rep.jpg", "to_rel": "rep.jpg"},
    ])
    assert env.run(pid)["done"] == 5
    result = env.undo(pid)
    assert result["rolled_back"] == 5 and result["skipped"] == []
    assert all(env.op(o)["status"] == "rolled_back" for o in ops)
    assert (root / "m.jpg").read_bytes() == b"moved" and not (root / "sub/m.jpg").exists()
    assert (root / "r.jpg").read_bytes() == b"renamed" and (root / "q.jpg").read_bytes() == b"quarantined"
    assert (root / "rep.jpg").read_bytes() == b"old-rep"
    # copies and the new representative are quarantined, never deleted
    undo_q = root / QDIR / f"{pid}-undo"
    assert (undo_q / "m.jpg").read_bytes() == b"copied" and (undo_q / "rep.jpg").read_bytes() == b"new-rep!"
    states = {row["rel_path"]: row["state"] for row in env.conn.execute("SELECT * FROM archive_entries")}
    assert states["m.jpg"] == states["r.jpg"] == states["q.jpg"] == states["rep.jpg"] == "active"
    assert sum(1 for s in states.values() if s == "quarantined") == 2


def test_undo_skips_ops_whose_state_changed(env):
    aid, root = env.archive()
    a, b = env.source("a.jpg", b"aaa"), env.source("b.jpg", b"bbb")
    ea, eb = env.entry(aid, "a.jpg", src=a), env.entry(aid, "b.jpg", src=b)
    pid, (oa, ob) = env.plan(aid, [{"op": "rename", "entry_id": ea, "from_rel": "a.jpg", "to_rel": "a2.jpg"},
                                   {"op": "rename", "entry_id": eb, "from_rel": "b.jpg", "to_rel": "b2.jpg"}])
    env.run(pid)
    (root / "a2.jpg").write_bytes(b"user edit")          # externally modified after the sync
    (root / "b.jpg").write_bytes(b"new file at old name")  # old name re-used by someone
    result = env.undo(pid)
    assert result["rolled_back"] == 0 and {s["op_id"] for s in result["skipped"]} == {oa, ob}
    assert (root / "a2.jpg").read_bytes() == b"user edit" and (root / "b2.jpg").read_bytes() == b"bbb"
    assert (root / "b.jpg").read_bytes() == b"new file at old name"
    assert env.op(oa)["status"] == "done" and "Undo skipped" in env.op(oa)["error"]


def test_undo_refused_for_unexecuted_plan(env):
    aid, _ = env.archive()
    pid, _ = env.plan(aid, [])
    with pytest.raises(sync.SyncRefused):
        env.undo(pid)


# -------------------------------------------------------------------------------------------- recovery
def test_crash_after_intent_before_move(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload")
    e = env.entry(aid, "a.jpg", src=s)
    pid, (op,) = env.plan(aid, [{"op": "rename", "entry_id": e, "from_rel": "a.jpg", "to_rel": "b.jpg"}])

    def crash(*a, **k):
        raise Crash()
    monkeypatch.setattr(sync, "move_managed_file", crash)
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    assert env.plan_state(pid) == "running"
    report = sync.recover(env.conn, aid, env.settings)
    assert report["interrupted_plans"] == [pid] and report["reconciled"][0]["outcome"] == "rolled_back"
    assert env.plan_state(pid) == "interrupted"
    assert env.op(op)["status"] == "failed" and (root / "a.jpg").read_bytes() == b"payload"
    assert env.ent(e)["rel_path"] == "a.jpg" and env.ent(e)["state"] == "active"
    assert sync.recover(env.conn, aid, env.settings)["reconciled"] == []      # idempotent


def test_crash_after_move_before_db_update(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload")
    e = env.entry(aid, "a.jpg", src=s)
    pid, (op,) = env.plan(aid, [{"op": "move", "entry_id": e, "from_rel": "a.jpg", "to_rel": "x/a.jpg"}])
    real = sync._apply

    def crash_on_done(conn, effect):
        if effect and effect.get("op") and effect["op"][1] == "done":
            raise Crash()
        return real(conn, effect)
    monkeypatch.setattr(sync, "_apply", crash_on_done)
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    assert (root / "x/a.jpg").exists() and env.ent(e)["rel_path"] == "a.jpg"      # FS changed, DB not
    report = sync.recover(env.conn, aid, env.settings)
    assert report["reconciled"][0]["outcome"] == "completed"
    assert env.ent(e)["rel_path"] == "x/a.jpg" and env.op(op)["status"] == "done"


def test_crash_during_copy_staging_removes_owned_stage(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload-bytes")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "d/a.jpg"}])

    def crash(conn, ctx, item, src, dst, info, chunk, changed):
        dst.write(b"partial")
        raise Crash()
    monkeypatch.setattr(sync, "_stage_bytes", crash)
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    assert len(stages(root)) == 1
    report = sync.recover(env.conn, aid, env.settings)
    assert len(report["stages_removed"]) == 1 and not stages(root)
    assert env.op(op)["status"] == "failed" and not (root / "d/a.jpg").exists()


def test_crash_after_copy_publish_before_db(env, monkeypatch):
    aid, root = env.archive()
    s = env.source("a.jpg", b"payload-bytes")
    pid, (op,) = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    real = sync._apply

    def crash_on_done(conn, effect):
        if effect and effect.get("op") and effect["op"][1] == "done":
            raise Crash()
        return real(conn, effect)
    monkeypatch.setattr(sync, "_apply", crash_on_done)
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    sync.recover(env.conn, aid, env.settings)
    row = env.conn.execute("SELECT * FROM archive_entries WHERE archive_id=?", (aid,)).fetchone()
    assert row["rel_path"] == "a.jpg" and row["state"] == "active" and env.op(op)["status"] == "done"
    assert json.loads(row["identity_json"]) == ident_of(root / "a.jpg")


def test_crash_in_replace_after_quarantine_rolls_back(env, monkeypatch):
    aid, root = env.archive()
    old, new = env.source("old.jpg", b"old-bytes"), env.source("new.jpg", b"new-bytes!")
    e = env.entry(aid, "p.jpg", src=old)
    ident = ident_of(root / "p.jpg")

    def crash(self, holder, target):
        raise Crash()
    monkeypatch.setattr(sync._Run, "publish", crash)
    pid, (op,) = env.plan(aid, [{"op": "replace", "entry_id": e, "src": new, "to_rel": "p.jpg"}])
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    assert not (root / "p.jpg").exists() and (root / QDIR / str(pid) / "p.jpg").exists() and stages(root)
    report = sync.recover(env.conn, aid, env.settings)
    assert report["reconciled"][0]["outcome"] == "rolled_back"
    assert (root / "p.jpg").read_bytes() == old.data and ident_of(root / "p.jpg") == ident
    assert not stages(root) and env.ent(e)["state"] == "active" and env.op(op)["status"] == "failed"


def test_recovery_marks_conflict_when_file_vanished(env, monkeypatch):
    aid, root = env.archive()
    e = env.entry(aid, "a.jpg", data=b"payload")
    pid, (op,) = env.plan(aid, [{"op": "rename", "entry_id": e, "from_rel": "a.jpg", "to_rel": "b.jpg"}])

    def crash(*a, **k):
        raise Crash()
    monkeypatch.setattr(sync, "move_managed_file", crash)
    with pytest.raises(Crash):
        env.run(pid)
    monkeypatch.undo()
    (root / "a.jpg").rename(env.tmp / "user-took-it.jpg")
    report = sync.recover(env.conn, aid, env.settings)
    assert report["conflicts"] and env.ent(e)["state"] == "conflict" and env.op(op)["status"] == "failed"
    assert (env.tmp / "user-took-it.jpg").read_bytes() == b"payload"


def test_torn_journal_line_is_tolerated(env):
    aid, root = env.archive()
    s = env.source("a.jpg", b"x1")
    pid, _ = env.plan(aid, [{"op": "copy", "src": s, "to_rel": "a.jpg"}])
    env.run(pid)
    path = env.journal_path(aid)
    with open(path, "ab") as f:
        f.write(b'{"txn": "torn", "event": "inte')
    report = sync.recover(env.conn, aid, env.settings)
    assert report["conflicts"] == [] and report["reconciled"] == []
    s2 = env.source("b.jpg", b"x2")
    pid2, (op2,) = env.plan(aid, [{"op": "copy", "src": s2, "to_rel": "b.jpg"}])
    env.run(pid2)
    assert env.op(op2)["status"] == "done"
    assert any(e.get("event") == "committed" for e in env.journal(aid)[-3:])
