"""Managed-archive sync executor (v0.4.0 M2, Agent X).

This is the ONLY code allowed to change files inside a managed archive. Every change is:

* limited to the archive root (resolved, containment-checked, no reparse-point components, never inside a
  nested archive / source / the app data dir);
* preceded by a re-verification against reality (identity + full BLAKE3 of the archive file through the open
  handle; BLAKE3 of the source bytes while they are staged);
* journaled durably in ``<data_dir>/archives/<archive_id>/journal.jsonl``: ``intent`` (fsync) -> filesystem
  step -> verify -> ``done``/``failed`` -> DB transaction -> ``committed``;
* non-destructive: copies are exclusive-create + publish-without-replace, moves are identity-pinned
  ``safety.move_managed_file`` (ReplaceIfExists=FALSE), "removal" is a move into
  ``<root>/.imagevault-quarantine/<tag>/<rel_path>``. Nothing is ever deleted except this module's own
  verified ``.ivpart-<uuid>`` staging files (through their exclusive handle, ``safety.remove_export_stage``).

Rel-path conventions (shared with archive/planner.py):
* ``archive_entries.rel_path`` of a quarantined entry is the full root-relative path, i.e.
  ``.imagevault-quarantine/<tag>/<original rel_path>`` (``tag`` = plan id, ``<plan id>-undo`` for undo).
* ``rel_key`` = ``os.path.normcase(rel_path).casefold()`` (``rel_key()`` below).
* ``restore`` op: entry state ``quarantined`` -> move back; entry state ``missing`` -> copy from source.
  ``copy`` op with ``entry_id`` of a ``missing`` entry re-creates that entry.
"""
from __future__ import annotations

import json
import os
import sqlite3
import stat
import threading
from contextlib import closing, contextmanager
from pathlib import Path, PurePosixPath, PureWindowsPath
from uuid import UUID, uuid4

from ..config import get_settings
from ..db.database import connect, transaction, utcnow
from ..export.paths import guarded_directory
from ..export.service import _journal, _open_manifest, _stage_bytes
from ..jobs.context import JobCancelled
from ..jobs.registry import register
from ..safety import (SafetyError, assert_app_owned, check_managed_file, create_new_file, directory_identity,
                      ensure_managed_dir, file_final_path, file_identity, is_reparse, is_within,
                      move_managed_file, norm, open_export_stage, open_managed_file, open_source_readonly,
                      publish_export_stage, remove_export_stage)

QUARANTINE_DIR = ".imagevault-quarantine"
STAGE_PREFIX = ".ivpart-"
_ERRORS_KEPT = 200
_PURE = PureWindowsPath if os.name == "nt" else PurePosixPath
_ENTRY_COLUMNS = {"rel_path", "state", "blake3", "size", "identity_json", "content_id", "file_id", "origin"}


class SyncRefused(ValueError):
    """The whole run/undo/restore is refused (plan state, offline root, identity mismatch, busy archive)."""


class _Precondition(SafetyError):
    """An op's precondition does not hold; nothing was touched. Optionally marks the entry's state."""

    def __init__(self, message, entry_id=None, entry_state=None):
        super().__init__(message)
        self.entry_id, self.entry_state = entry_id, entry_state


class _StepFailure(SafetyError):
    """A journaled step failed after starting; ``effect`` describes the resulting DB state."""

    def __init__(self, message, effect):
        super().__init__(message)
        self.effect = effect


# ----------------------------------------------------------------------------------------------- helpers
def rel_key(rel) -> str:
    return os.path.normcase(str(rel)).casefold()


def _rel(value) -> PureWindowsPath | PurePosixPath:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise SafetyError(f"Missing or invalid archive-relative path: {value!r}")
    rel = _PURE(value)
    if rel.is_absolute() or rel.drive or rel.root or not rel.parts:
        raise SafetyError(f"Archive path must be relative to the archive root: {value!r}")
    for part in rel.parts:
        if part in (".", "..") or ":" in part or part != part.rstrip(" .") or not part.strip():
            raise SafetyError(f"Unsafe archive path component {part!r} in {value!r}")
    return rel


def _sep(like: str) -> str:
    """Keep the separator style of the planner's rel paths ('/' stays '/')."""
    return "/" if "/" in like and "\\" not in like else os.sep


def quarantine_rel(tag, rel) -> str:
    return _sep(rel).join((QUARANTINE_DIR, str(tag), *_rel(rel).parts))


def original_rel(qrel) -> str:
    parts = _rel(qrel).parts
    if len(parts) < 3 or parts[0].casefold() != QUARANTINE_DIR:
        raise SafetyError(f"Not a quarantine path: {qrel!r}")
    return _sep(qrel).join(parts[2:])


def _identity(entry):
    value = json.loads(entry["identity_json"]) if entry["identity_json"] else None
    return list(value) if isinstance(value, list) and len(value) == 2 else None


def _probe(path, identity=None, blake3_hex=None):
    """('ok', identity) | ('missing', None) | ('mismatch', None) | ('error', None). Never modifies anything."""
    try:
        with open_managed_file(path) as handle:
            return "ok", list(check_managed_file(handle, path, identity=identity, blake3_hex=blake3_hex))
    except FileNotFoundError:
        return "missing", None
    except SafetyError:
        return "mismatch", None
    except OSError:
        return "error", None


def _check_components(root: Path, path: Path) -> None:
    """Every existing directory between root and ``path`` must be a plain directory (no junction/symlink)."""
    current = root
    for part in path.relative_to(root).parts[:-1]:
        current = current / part
        info = current.lstat()
        if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
            raise SafetyError(f"Unsafe directory inside the managed archive: {current}")


def _fill(effect, identity):
    if effect is None:
        return None
    text = json.dumps(effect).replace('"@identity"', json.dumps(identity))
    return json.loads(text)


def _apply(conn, effect) -> bool:
    """Apply a DB effect atomically. Guards make it idempotent (recovery may replay it)."""
    if not effect:
        return True
    with transaction(conn):
        for entry_id, state, rel in effect.get("guard_entries", []):
            row = conn.execute("SELECT state,rel_path FROM archive_entries WHERE id=?", (entry_id,)).fetchone()
            if row is None or row["state"] != state or rel_key(row["rel_path"]) != rel_key(rel):
                return False
        guard = effect.get("guard_op")
        if guard:
            row = conn.execute("SELECT status FROM archive_sync_ops WHERE id=?", (guard[0],)).fetchone()
            if row is None or row["status"] != guard[1]:
                return False
        now = utcnow()
        for update in effect.get("entries", []):
            fields = dict(update["set"])
            if "identity" in fields:
                ident = fields.pop("identity")
                fields["identity_json"] = json.dumps(ident) if ident else None
            if set(fields) - _ENTRY_COLUMNS:
                raise SafetyError("Unexpected entry column in sync effect")
            if "rel_path" in fields:
                fields["rel_key"] = rel_key(fields["rel_path"])
            fields["updated_at"] = now
            conn.execute(f"UPDATE archive_entries SET {','.join(f'{k}=?' for k in fields)} WHERE id=?",
                         (*fields.values(), update["id"]))
        for item in effect.get("insert", []):
            ident = item.get("identity")
            conn.execute("""
                INSERT INTO archive_entries(archive_id,content_id,file_id,rel_path,rel_key,blake3,size,identity_json,
                                            state,origin,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """, (item["archive_id"], item.get("content_id"), item.get("file_id"), item["rel_path"],
                  rel_key(item["rel_path"]), item["blake3"], item["size"], json.dumps(ident) if ident else None,
                  item.get("state", "active"), item.get("origin", "sync"), now))
        op = effect.get("op")
        if op:
            conn.execute("UPDATE archive_sync_ops SET status=?,error=?,updated_at=? WHERE id=?",
                         (op[1], op[2], now, op[0]))
    return True


# ----------------------------------------------------------------------------------------------- locking
_busy: set[int] = set()
_busy_lock = threading.Lock()


@contextmanager
def _archive_lock(archive_id):
    with _busy_lock:
        if archive_id in _busy:
            raise SyncRefused("Another sync, undo, restore or recovery is running for this archive")
        _busy.add(archive_id)
    try:
        yield
    finally:
        with _busy_lock:
            _busy.discard(archive_id)


def _check_root(row) -> Path:
    stored = Path(row["root"])
    if not stored.is_absolute():
        raise SafetyError("Archive root is not absolute")
    info = stored.lstat()
    if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise SafetyError("Archive root is a link or not a directory")
    root = Path(os.path.realpath(stored))
    expected = json.loads(row["root_identity_json"] or "null")
    if not isinstance(expected, list) or list(directory_identity(root)) != expected:
        raise SafetyError("Archive root identity differs from the registered archive (different drive or folder)")
    return root


def _archive(conn, archive_id):
    row = conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()
    if row is None:
        raise KeyError(archive_id)
    try:
        return row, _check_root(row)
    except (OSError, SafetyError, ValueError) as exc:
        with transaction(conn):
            conn.execute("UPDATE managed_archives SET status='offline' WHERE id=?", (archive_id,))
        raise SyncRefused(f"Archive is offline or its root changed: {exc}") from exc


class _Journal:
    def __init__(self, handle, archive_id):
        self.handle, self.archive_id = handle, archive_id

    def write(self, event):
        _journal(self.handle, {"archive_id": self.archive_id, "at": utcnow()} | event)

    def records(self):
        handle = self.handle
        handle.seek(0)
        buffer = b""
        while chunk := handle.read(1 << 20):
            buffer += chunk
            *lines, buffer = buffer.split(b"\n")
            for line in lines:
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if isinstance(event, dict):
                    yield event
        handle.seek(0, os.SEEK_END)
        if buffer:   # torn final record (crash mid-write): ignore it, keep later records parseable
            handle.write(b"\n")


@contextmanager
def _open_journal(settings, archive_id):
    data = Path(settings.data_dir)
    directory = data / "archives" / str(int(archive_id))
    assert_app_owned(directory, data)
    with guarded_directory(directory, create=True):
        with _open_manifest(directory / "journal.jsonl", directory, allow_append=True) as handle:
            yield _Journal(handle, archive_id)


# ------------------------------------------------------------------------------------------- run state
class _Run:
    def __init__(self, conn, ctx, settings, archive, root, journal, plan_id=None):
        self.conn, self.ctx, self.settings = conn, ctx, settings
        self.archive, self.archive_id, self.root, self.journal = archive, archive["id"], root, journal
        self.plan_id = plan_id
        self.chunk = max(64 * 1024, min(8 * 1024 * 1024, settings.prefs.hash_chunk_bytes))
        self.errors: list[dict] = []
        self.bytes = 0
        forbidden = [settings.data_dir]
        forbidden += [os.path.realpath(r[0]) for r in conn.execute(
            "SELECT root FROM managed_archives WHERE id<>?", (self.archive_id,))]
        forbidden += [os.path.realpath(r[0]) for r in conn.execute("SELECT path FROM sources")]
        self.forbidden = [p for p in forbidden if is_within(p, root) and norm(p) != norm(root)]

    def log(self, event):
        self.journal.write(({"plan_id": self.plan_id} if self.plan_id else {}) | event)

    def report(self, op_id, path, message):
        if len(self.errors) < _ERRORS_KEPT:
            self.errors.append({"op_id": op_id, "path": path, "error": message})
        if self.ctx is not None:
            self.ctx.error(path, "archive_sync", message)

    def path(self, rel, *, quarantine=False) -> Path:
        relative = _rel(rel)
        reserved = relative.parts[0].casefold() == QUARANTINE_DIR
        if reserved != quarantine or relative.name.casefold().startswith(STAGE_PREFIX):
            raise SafetyError(f"Reserved archive path not allowed here: {rel!r}")
        path = Path(os.path.abspath(self.root / relative))
        self.inside(path)
        return path

    def inside(self, path) -> None:
        if norm(path) == norm(self.root) or not is_within(path, self.root):
            raise SafetyError(f"Path is outside the managed archive root: {path}")
        for other in self.forbidden:
            if is_within(path, other):
                raise SafetyError(f"Path is inside another archive, a source or app storage: {path}")

    def db_free(self, rel, own_entry_id=None):
        row = self.conn.execute("""
            SELECT id FROM archive_entries WHERE archive_id=? AND rel_key=? AND state<>'quarantined'
            AND id IS NOT ? LIMIT 1
        """, (self.archive_id, rel_key(rel), own_entry_id)).fetchone()
        if row:
            raise _Precondition(f"Destination is used by another archive entry ({row['id']}): {rel}")

    def fs_free(self, path):
        if os.path.lexists(path):
            raise _Precondition(f"Destination already exists and is not overwritten (untracked or unknown file): {path}")

    def entry(self, entry_id):
        row = self.conn.execute("SELECT * FROM archive_entries WHERE id=?", (entry_id,)).fetchone()
        if row is None or row["archive_id"] != self.archive_id:
            raise SafetyError(f"Archive entry {entry_id} does not belong to this archive")
        return row

    def pin_entry(self, entry, path):
        """Cheap pre-check (identity, plain single-link file, final path); full BLAKE3 happens in the move."""
        try:
            _check_components(self.root, path)
            with open_managed_file(path) as handle:
                return list(check_managed_file(handle, path, identity=_identity(entry)))
        except FileNotFoundError:
            raise _Precondition(f"Archive file is missing: {path}", entry["id"], "missing") from None
        except SafetyError as exc:
            if "Unsafe directory" in str(exc):
                raise
            raise _Precondition(f"Archive file changed outside the app: {exc}", entry["id"], "modified") from None

    def classify(self, entry, path, identity):
        status, _ = _probe(path, identity, entry["blake3"])
        return {"missing": "missing", "mismatch": "modified"}.get(status)

    def source(self, op):
        ids = [op["file_id"]] if op["file_id"] else [r[0] for r in self.conn.execute(
            "SELECT id FROM files WHERE content_id=? AND status<>'missing' ORDER BY id LIMIT 16", (op["content_id"],))]
        for file_id in ids:
            row = self.conn.execute("""
                SELECT f.path,f.content_id,f.size,f.status,s.path AS root,c.blake3
                FROM files f JOIN sources s ON s.id=f.source_id JOIN contents c ON c.id=f.content_id WHERE f.id=?
            """, (file_id,)).fetchone()
            if (row is None or row["status"] == "missing" or row["blake3"] != op["blake3"]
                    or (op["content_id"] and row["content_id"] != op["content_id"]) or row["size"] != op["size"]):
                continue
            path = Path(row["path"])
            if is_within(path, self.root) or not is_within(path, row["root"]):
                continue
            return path, Path(row["root"])
        raise _Precondition("No indexed source file with the planned content is available")

    # ---------------------------------------------------------------------------------------- steps
    def step(self, kind, intent, action, done, abort, on_error):
        txn = uuid4().hex
        self.log({"txn": txn, "event": "intent", "kind": kind, **intent, "done_effect": done, "abort_effect": abort})
        try:
            identity = action(txn)
        except JobCancelled:
            self.log({"txn": txn, "event": "failed", "error": "cancelled"})
            self.log({"txn": txn, "event": "committed"})
            raise
        except (OSError, SafetyError, ValueError) as exc:
            self.log({"txn": txn, "event": "failed", "error": str(exc)})
            effect = exc.effect if isinstance(exc, _StepFailure) else on_error(exc)
            _apply(self.conn, effect)
            self.log({"txn": txn, "event": "committed"})
            return False, str(exc)
        self.log({"txn": txn, "event": "done", "identity": identity})
        try:
            _apply(self.conn, _fill(done, identity))
        except sqlite3.Error as exc:
            message = f"File change verified but the database update failed ({exc}); run verify"
            if abort and abort.get("op"):
                _apply(self.conn, {"op": [abort["op"][0], "failed", message]})
            self.log({"txn": txn, "event": "db_error", "error": str(exc)})
            self.log({"txn": txn, "event": "committed"})
            return False, message
        self.log({"txn": txn, "event": "committed"})
        return True, None

    def move_entry(self, entry, src, dst, new_rel, new_state, *, op_id=None, op_from=None, op_to=None,
                   fail_status="failed", fail_prefix=""):
        """Journaled identity-pinned, hash-verified, no-replace move of one owned entry file."""
        identity = self.pin_entry(entry, src)
        self.fs_free(dst)
        guard_op = [op_id, op_from] if op_id else None
        done = {"guard_entries": [[entry["id"], entry["state"], entry["rel_path"]]], "guard_op": guard_op,
                "entries": [{"id": entry["id"], "set": {"rel_path": new_rel, "state": new_state, "identity": identity}}],
                "op": [op_id, op_to, None] if op_id else None}
        abort = {"guard_op": guard_op,
                 "op": [op_id, fail_status, fail_prefix + "Interrupted before the change; file untouched"]
                 if op_id else None}

        def on_error(exc):
            message = (f"Destination already exists and was not overwritten: {dst}"
                       if isinstance(exc, FileExistsError) else str(exc))
            effect = {"guard_op": guard_op, "op": [op_id, fail_status, fail_prefix + message] if op_id else None}
            state = self.classify(entry, src, identity) if not isinstance(exc, FileExistsError) else None
            if state:
                effect["entries"] = [{"id": entry["id"], "set": {"state": state}}]
            return effect

        def action(_txn):
            return list(move_managed_file(self.root, src, dst, identity=identity, blake3_hex=entry["blake3"]))

        intent = {"op_id": op_id, "entry_id": entry["id"], "src": str(src), "dst": str(dst),
                  "identity": identity, "blake3": entry["blake3"]}
        return self.step("move", intent, action, done, abort, on_error)

    @contextmanager
    def staged_copy(self, txn, source, source_root, target_dir, blake3_hex, size):
        """Exclusive staged copy of a verified source into ``target_dir`` (BLAKE3 checked while copying and
        re-read from the stage). Yields the open stage; removes it on failure unless published or kept."""
        ensure_managed_dir(self.root, target_dir)
        self.inside(target_dir / "x")
        with guarded_directory(target_dir):
            stage = target_dir / f"{STAGE_PREFIX}{uuid4().hex}"
            with open_source_readonly(source) as src:
                actual = file_final_path(src)
                info = os.fstat(src.fileno())
                if (norm(actual) != norm(source) or not is_within(actual, source_root) or is_within(actual, self.root)
                        or not stat.S_ISREG(info.st_mode) or is_reparse(info)):
                    raise SafetyError("Source file resolves outside its registered path or into the archive")
                if info.st_size != size:
                    raise SafetyError("Source size changed since planning")
                if self.ctx is not None:
                    self.ctx.check()
                self.log({"txn": txn, "event": "stage", "stage": str(stage)})
                with create_new_file(stage, staged=True) as dst:
                    holder = _Stage(dst, stage)
                    try:
                        if norm(file_final_path(dst)) != norm(stage):
                            raise SafetyError("Staging file resolved to an unexpected location")
                        holder.identity = list(file_identity(dst))
                        self.log({"txn": txn, "event": "staged", "stage": str(stage), "identity": holder.identity})
                        _stage_bytes(None, self.ctx or _NoCtx(), {"blake3": blake3_hex}, src, dst, info, self.chunk,
                                     False)
                        yield holder
                    except Exception:
                        holder.cleanup(self)
                        raise
                    holder.cleanup(self)

    def publish(self, holder, target):
        if os.path.lexists(target):
            raise FileExistsError(target)
        publish_export_stage(holder.handle, holder.path, target)
        holder.published = True
        if norm(file_final_path(holder.handle)) != norm(target) or list(file_identity(holder.handle)) != holder.identity:
            raise SafetyError(f"Published copy did not arrive at {target}")

    def remove_stage(self, stage, identity):
        """Remove an orphaned app staging file left by a crash, only if its identity matches the journal."""
        stage = Path(stage)
        try:
            UUID(hex=stage.name.removeprefix(STAGE_PREFIX))
        except ValueError:
            return False
        if not stage.name.startswith(STAGE_PREFIX):
            return False
        self.inside(stage)
        try:
            _check_components(self.root, stage)
            with guarded_directory(stage.parent), open_export_stage(stage) as handle:
                if list(file_identity(handle)) != list(identity or []):
                    return False
                remove_export_stage(handle, stage)
                return True
        except (FileNotFoundError, SafetyError, OSError):
            return False


class _NoCtx:
    def check(self):
        pass


class _Stage:
    def __init__(self, handle, path):
        self.handle, self.path, self.identity = handle, path, None
        self.published = self.keep = False

    def cleanup(self, run):
        if self.published or self.keep:
            return
        try:
            remove_export_stage(self.handle, self.path)
        except (OSError, SafetyError) as exc:
            run.report(None, str(self.path), f"Could not remove staging file: {exc}")


# ----------------------------------------------------------------------------------------- op handlers
def _do_copy(run: _Run, op, entry, target_rel):
    target = run.path(target_rel)
    run.db_free(target_rel, entry["id"] if entry else None)
    run.fs_free(target)
    source, source_root = run.source(op)
    guard_op = [op["id"], "pending"]
    if entry is not None:
        done = {"guard_op": guard_op, "guard_entries": [[entry["id"], entry["state"], entry["rel_path"]]],
                "entries": [{"id": entry["id"], "set": {
                    "rel_path": target_rel, "state": "active", "blake3": op["blake3"], "size": op["size"],
                    "identity": "@identity", "content_id": op["content_id"], "file_id": op["file_id"]}}]}
    else:
        done = {"guard_op": guard_op, "insert": [{
            "archive_id": run.archive_id, "content_id": op["content_id"], "file_id": op["file_id"],
            "rel_path": target_rel, "blake3": op["blake3"], "size": op["size"], "identity": "@identity",
            "state": "active", "origin": "sync"}]}
    done["op"] = [op["id"], "done", None]
    abort = {"guard_op": guard_op, "op": [op["id"], "failed", "Interrupted before the copy was published"]}

    def action(txn):
        with run.staged_copy(txn, source, source_root, target.parent, op["blake3"], op["size"]) as holder:
            run.publish(holder, target)
            run.bytes += op["size"]
            return holder.identity

    def on_error(exc):
        message = (f"Destination already exists and was not overwritten: {target}"
                   if isinstance(exc, FileExistsError) else str(exc))
        return {"guard_op": guard_op, "op": [op["id"], "failed", message]}

    intent = {"op_id": op["id"], "entry_id": entry["id"] if entry else None, "target": str(target),
              "source": str(source), "blake3": op["blake3"], "size": op["size"]}
    return run.step("copy", intent, action, done, abort, on_error)


def _do_replace(run: _Run, op, entry):
    if entry["state"] != "active":
        raise _Precondition(f"Entry is {entry['state']}, not active")
    old_rel = entry["rel_path"]
    target_rel = op["to_rel"] or old_rel
    old, target = run.path(old_rel), run.path(target_rel)
    qrel = quarantine_rel(run.plan_id, old_rel)
    qpath = run.path(qrel, quarantine=True)
    if rel_key(target_rel) != rel_key(old_rel):
        run.db_free(target_rel, entry["id"])
        run.fs_free(target)
    identity = run.pin_entry(entry, old)
    run.fs_free(qpath)
    source, source_root = run.source(op)
    guard_op = [op["id"], "pending"]
    old_quarantined = {"id": entry["id"], "set": {"rel_path": qrel, "state": "quarantined", "identity": identity}}
    done = {"guard_op": guard_op, "guard_entries": [[entry["id"], "active", old_rel]],
            "entries": [old_quarantined],
            "insert": [{"archive_id": run.archive_id, "content_id": op["content_id"], "file_id": op["file_id"],
                        "rel_path": target_rel, "blake3": op["blake3"], "size": op["size"], "identity": "@identity",
                        "state": "active", "origin": "sync"}],
            "op": [op["id"], "done", None]}
    abort = {"guard_op": guard_op, "op": [op["id"], "failed", "Interrupted before the replacement; old file kept"]}

    def action(txn):
        with run.staged_copy(txn, source, source_root, target.parent, op["blake3"], op["size"]) as holder:
            move_managed_file(run.root, old, qpath, identity=identity, blake3_hex=entry["blake3"])
            run.log({"txn": txn, "event": "quarantined", "qpath": str(qpath)})
            try:
                run.publish(holder, target)
            except (OSError, SafetyError) as exc:
                try:
                    move_managed_file(run.root, qpath, old, identity=identity, blake3_hex=entry["blake3"])
                except (OSError, SafetyError) as exc2:
                    holder.keep = not holder.published
                    message = (f"Replace failed ({exc}) and the old file could not be moved back ({exc2}); "
                               f"both copies kept: old at {qpath}, new at {holder.path if holder.keep else target}")
                    run.log({"txn": txn, "event": "keep_both", "error": message})
                    raise _StepFailure(message, {
                        "guard_op": guard_op,
                        "entries": [{"id": entry["id"], "set": {"rel_path": qrel, "state": "conflict"}}],
                        "op": [op["id"], "failed", message]}) from exc
                run.log({"txn": txn, "event": "rolled_back"})
                raise _StepFailure(f"Replace failed ({exc}); the old file was moved back unchanged",
                                   {"guard_op": guard_op, "op": [op["id"], "failed",
                                                                 f"Replace failed ({exc}); old file restored"]}) from exc
            run.bytes += op["size"]
            return holder.identity

    def on_error(exc):
        effect = {"guard_op": guard_op, "op": [op["id"], "failed", str(exc)]}
        state = run.classify(entry, old, identity)
        if state:
            effect["entries"] = [{"id": entry["id"], "set": {"state": state}}]
        return effect

    intent = {"op_id": op["id"], "entry_id": entry["id"], "old": str(old), "target": str(target), "qpath": str(qpath),
              "qrel": qrel, "identity": identity, "blake3": entry["blake3"], "new_blake3": op["blake3"],
              "size": op["size"], "source": str(source)}
    return run.step("replace", intent, action, done, abort, on_error)


def _execute_op(run: _Run, op):
    kind = op["op"]
    entry = run.entry(op["entry_id"]) if op["entry_id"] else None
    if kind in ("conflict", "noop"):
        _apply(run.conn, {"guard_op": [op["id"], "pending"],
                          "op": [op["id"], "skipped", "Conflict: needs review; nothing changed" if kind == "conflict"
                                 else None]})
        return None
    if kind == "copy":
        if entry is not None and entry["state"] != "missing":
            raise _Precondition(f"Copy targets entry {entry['id']} which is {entry['state']}, not missing")
        return _do_copy(run, op, entry, op["to_rel"])
    if entry is None:
        raise _Precondition(f"{kind} op without an archive entry")
    if op["from_rel"] and kind != "restore" and rel_key(op["from_rel"]) != rel_key(entry["rel_path"]):
        raise _Precondition("Entry path changed since planning")
    if kind in ("move", "rename"):
        if entry["state"] != "active":
            raise _Precondition(f"Entry is {entry['state']}, not active")
        src, dst = run.path(entry["rel_path"]), run.path(op["to_rel"])
        run.db_free(op["to_rel"], entry["id"])
        return run.move_entry(entry, src, dst, op["to_rel"], "active", op_id=op["id"], op_from="pending", op_to="done")
    if kind == "quarantine":
        if entry["state"] not in ("active",):
            raise _Precondition(f"Entry is {entry['state']}, not active")
        qrel = quarantine_rel(run.plan_id, entry["rel_path"])
        src, dst = run.path(entry["rel_path"]), run.path(qrel, quarantine=True)
        return run.move_entry(entry, src, dst, qrel, "quarantined", op_id=op["id"], op_from="pending", op_to="done")
    if kind == "restore":
        if entry["state"] == "missing":
            return _do_copy(run, op, entry, op["to_rel"] or entry["rel_path"])
        if entry["state"] != "quarantined":
            raise _Precondition(f"Entry is {entry['state']}, not quarantined or missing")
        target_rel = op["to_rel"] or original_rel(entry["rel_path"])
        src, dst = run.path(entry["rel_path"], quarantine=True), run.path(target_rel)
        run.db_free(target_rel, entry["id"])
        return run.move_entry(entry, src, dst, target_rel, "active", op_id=op["id"], op_from="pending", op_to="done")
    if kind == "replace":
        return _do_replace(run, op, entry)
    raise _Precondition(f"Unknown op kind {kind!r}")


def _fail_op(run: _Run, op, message, entry_id=None, entry_state=None, status="failed"):
    effect = {"guard_op": [op["id"], op["status"]], "op": [op["id"], status, message]}
    if entry_id and entry_state:
        effect["entries"] = [{"id": entry_id, "set": {"state": entry_state}}]
    try:
        _apply(run.conn, effect)
    except sqlite3.Error:
        _apply(run.conn, {"op": [op["id"], status, message]})
    run.report(op["id"], op["to_rel"] or op["from_rel"], message)


# --------------------------------------------------------------------------------------------- execute
def _archive_status(conn, archive_id, plan_id, interrupted=False):
    if interrupted:
        return "out_of_sync"
    problems = conn.execute("""
        SELECT (SELECT count(*) FROM archive_sync_ops WHERE plan_id=? AND status='failed')
             + (SELECT count(*) FROM archive_entries WHERE archive_id=? AND state IN ('conflict','modified','missing'))
    """, (plan_id, archive_id)).fetchone()[0]
    if problems:
        return "conflicts"
    remaining = conn.execute("""
        SELECT 1 FROM archive_sync_ops WHERE plan_id=? AND status IN ('pending','postponed') AND op<>'noop' LIMIT 1
    """, (plan_id,)).fetchone()
    return "out_of_sync" if remaining else "up_to_date"


def _summary(conn, plan_id, run, state):
    counts = {row["status"]: row["n"] for row in conn.execute(
        "SELECT status,count(*) AS n FROM archive_sync_ops WHERE plan_id=? GROUP BY status", (plan_id,))}
    return {"plan_id": plan_id, "archive_id": run.archive_id, "state": state, "done": counts.get("done", 0),
            "failed": counts.get("failed", 0), "skipped": counts.get("skipped", 0),
            "pending": counts.get("pending", 0), "postponed": counts.get("postponed", 0),
            "rolled_back": counts.get("rolled_back", 0), "bytes_copied": run.bytes, "errors": run.errors}


def _finish(run: _Run, plan_id, state):
    with transaction(run.conn):
        if state == "completed" and run.conn.execute(
                "SELECT 1 FROM archive_sync_ops WHERE plan_id=? AND status='failed' LIMIT 1", (plan_id,)).fetchone():
            state = "failed"
        run.conn.execute("UPDATE archive_sync_plans SET state=? WHERE id=?", (state, plan_id))
        status = _archive_status(run.conn, run.archive_id, plan_id, interrupted=state == "interrupted")
        run.conn.execute("UPDATE managed_archives SET status=?,last_sync_at=? WHERE id=?",
                         (status, utcnow(), run.archive_id))
    return state


def execute_plan(conn, plan_id, ctx, settings) -> dict:
    """Execute exactly the plan's selected pending ops in seq order (job kind ``archive_sync``)."""
    plan = conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
    if plan is None:
        raise KeyError(plan_id)
    archive_id = plan["archive_id"]
    job_id = getattr(ctx, "job_id", 0) or None
    with _archive_lock(archive_id):
        archive, root = _archive(conn, archive_id)
        with _open_journal(settings, archive_id) as journal:
            _recover_locked(conn, archive, root, journal, settings)
            with transaction(conn):
                plan = conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
                resumable = job_id and plan["job_id"] == job_id and plan["state"] in ("running", "interrupted")
                if plan["state"] != "previewed" and not resumable:
                    raise SyncRefused(f"Plan {plan_id} is {plan['state']}; only a previewed plan can be executed")
                if conn.execute("SELECT 1 FROM archive_sync_plans WHERE archive_id=? AND id<>? AND state='running'",
                                (archive_id, plan_id)).fetchone():
                    raise SyncRefused("Another plan is running for this archive")
                conn.execute("UPDATE archive_sync_plans SET state='running',job_id=?,executed_at=? WHERE id=?",
                             (job_id, utcnow(), plan_id))
                conn.execute("UPDATE managed_archives SET status='processing' WHERE id=?", (archive_id,))
            run = _Run(conn, ctx, settings, archive, root, journal, plan_id)
            try:
                run.log({"event": "run", "kind": "sync", "root": str(root), "job_id": job_id})
                total = conn.execute("SELECT count(*) FROM archive_sync_ops WHERE plan_id=? AND selected=1 "
                                     "AND status='pending'", (plan_id,)).fetchone()[0]
                ctx.progress(done=0, total=total, stage="sync")
                last = (-(1 << 62), 0)
                while True:
                    rows = conn.execute("""
                        SELECT * FROM archive_sync_ops WHERE plan_id=? AND selected=1 AND status='pending'
                        AND (seq>? OR (seq=? AND id>?)) ORDER BY seq,id LIMIT 64
                    """, (plan_id, last[0], last[0], last[1])).fetchall()
                    if not rows:
                        break
                    for op in rows:
                        ctx.check()
                        before = run.bytes
                        try:
                            result = _execute_op(run, op)
                            if result and not result[0]:
                                run.report(op["id"], op["to_rel"] or op["from_rel"], result[1])
                        except _Precondition as exc:
                            _fail_op(run, op, str(exc), exc.entry_id, exc.entry_state)
                        except (OSError, SafetyError, ValueError) as exc:
                            _fail_op(run, op, str(exc))
                        last = (op["seq"], op["id"])
                        ctx.progress(add_done=1, add_bytes=run.bytes - before, stage="sync")
                    ctx.checkpoint({"plan_id": plan_id, "seq": last[0], "op_id": last[1]})
            except JobCancelled:
                _finish(run, plan_id, "interrupted")
                raise
            except Exception:
                _finish(run, plan_id, "failed")
                raise
            state = _finish(run, plan_id, "completed")
            run.log({"event": "run_end", "kind": "sync", "state": state})
            return _summary(conn, plan_id, run, state)


# ------------------------------------------------------------------------------------------------ undo
def _undo_tag(plan_id):
    return f"{plan_id}-undo"


def _undo_op(run: _Run, op):
    """Reverse one completed op. Returns (ok, reason)."""
    kind = op["op"]
    guard = dict(op_id=op["id"], op_from="done", op_to="rolled_back", fail_status="done", fail_prefix="Undo skipped: ")
    if kind in ("move", "rename"):
        entry = run.entry(op["entry_id"])
        if entry["state"] != "active" or rel_key(entry["rel_path"]) != rel_key(op["to_rel"]):
            raise _Precondition("Entry is no longer where this op put it")
        src, dst = run.path(entry["rel_path"]), run.path(op["from_rel"])
        run.db_free(op["from_rel"], entry["id"])
        return run.move_entry(entry, src, dst, op["from_rel"], "active", **guard)
    if kind == "quarantine":
        entry = run.entry(op["entry_id"])
        if entry["state"] != "quarantined":
            raise _Precondition("Entry is no longer quarantined")
        back = op["from_rel"] or original_rel(entry["rel_path"])
        src, dst = run.path(entry["rel_path"], quarantine=True), run.path(back)
        run.db_free(back, entry["id"])
        return run.move_entry(entry, src, dst, back, "active", **guard)
    if kind in ("copy", "restore"):
        entry = run.entry(op["entry_id"]) if op["entry_id"] else _created_entry(run, op)
        if entry is None or entry["state"] != "active":
            raise _Precondition("The entry this op created/restored is no longer active")
        qrel = quarantine_rel(_undo_tag(run.plan_id), entry["rel_path"])
        src, dst = run.path(entry["rel_path"]), run.path(qrel, quarantine=True)
        return run.move_entry(entry, src, dst, qrel, "quarantined", **guard)
    if kind == "replace":
        old = run.entry(op["entry_id"])
        new = _created_entry(run, op)
        if old["state"] != "quarantined" or new is None or new["state"] != "active":
            raise _Precondition("Replaced files are no longer in the state this op left them")
        back = op["from_rel"] or original_rel(old["rel_path"])
        if rel_key(back) != rel_key(new["rel_path"]):
            run.db_free(back, old["id"])
            run.fs_free(run.path(back))
        new_rel = new["rel_path"]
        qrel = quarantine_rel(_undo_tag(run.plan_id), new_rel)
        ok, reason = run.move_entry(new, run.path(new_rel), run.path(qrel, quarantine=True), qrel, "quarantined")
        if not ok:
            return ok, reason
        ok, reason = run.move_entry(old, run.path(old["rel_path"], quarantine=True), run.path(back), back,
                                    "active", **guard)
        if not ok:   # put the new representative back so the archive is as before the undo attempt
            moved = run.entry(new["id"])
            run.move_entry(moved, run.path(qrel, quarantine=True), run.path(new_rel), new_rel, "active")
        return ok, reason
    raise _Precondition(f"{kind} ops are not reversible")


def _created_entry(run: _Run, op):
    return run.conn.execute("""
        SELECT * FROM archive_entries WHERE archive_id=? AND rel_key=? AND blake3=? AND state='active'
        ORDER BY id DESC LIMIT 1
    """, (run.archive_id, rel_key(op["to_rel"] or ""), op["blake3"])).fetchone()


def undo_plan(conn, plan_id, ctx, settings) -> dict:
    """Reverse the plan's completed reversible ops in reverse seq order (job kind ``archive_undo``)."""
    plan = conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
    if plan is None:
        raise KeyError(plan_id)
    archive_id = plan["archive_id"]
    with _archive_lock(archive_id):
        archive, root = _archive(conn, archive_id)
        with _open_journal(settings, archive_id) as journal:
            _recover_locked(conn, archive, root, journal, settings)
            plan = conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
            if plan["state"] not in ("completed", "failed", "interrupted"):
                raise SyncRefused(f"Plan {plan_id} is {plan['state']}; only an executed plan can be undone")
            if conn.execute("SELECT 1 FROM archive_sync_plans WHERE archive_id=? AND state='running'",
                            (archive_id,)).fetchone():
                raise SyncRefused("Another plan is running for this archive")
            run = _Run(conn, ctx, settings, archive, root, journal, plan_id)
            run.log({"event": "run", "kind": "undo"})
            with transaction(conn):
                conn.execute("UPDATE managed_archives SET status='processing' WHERE id=?", (archive_id,))
            total = conn.execute("SELECT count(*) FROM archive_sync_ops WHERE plan_id=? AND status='done'",
                                 (plan_id,)).fetchone()[0]
            ctx.progress(done=0, total=total, stage="undo")
            rolled, skipped = 0, []
            cursor = ((1 << 62), 1 << 62)
            try:
                while True:
                    rows = conn.execute("""
                        SELECT * FROM archive_sync_ops WHERE plan_id=? AND status='done'
                        AND (seq<? OR (seq=? AND id<?)) ORDER BY seq DESC,id DESC LIMIT 64
                    """, (plan_id, cursor[0], cursor[0], cursor[1])).fetchall()
                    if not rows:
                        break
                    for op in rows:
                        ctx.check()
                        cursor = (op["seq"], op["id"])
                        try:
                            ok, reason = _undo_op(run, op)
                        except _Precondition as exc:
                            ok, reason = False, str(exc)
                            if exc.entry_id and exc.entry_state:
                                _apply(conn, {"entries": [{"id": exc.entry_id, "set": {"state": exc.entry_state}}]})
                        except (OSError, SafetyError, ValueError) as exc:
                            ok, reason = False, str(exc)
                        if ok:
                            rolled += 1
                        else:
                            skipped.append({"op_id": op["id"], "op": op["op"], "reason": reason})
                            _apply(conn, {"guard_op": [op["id"], "done"],
                                          "op": [op["id"], "done", f"Undo skipped: {reason}"]})
                            run.report(op["id"], op["to_rel"] or op["from_rel"], f"Undo skipped: {reason}")
                        ctx.progress(add_done=1, stage="undo")
            finally:
                with transaction(conn):
                    summary = json.loads(plan["summary_json"] or "{}")
                    summary["undo"] = {"at": utcnow(), "rolled_back": rolled, "skipped": len(skipped)}
                    conn.execute("UPDATE archive_sync_plans SET summary_json=? WHERE id=?",
                                 (json.dumps(summary), plan_id))
                    problems = conn.execute("SELECT 1 FROM archive_entries WHERE archive_id=? AND state IN "
                                            "('conflict','modified','missing') LIMIT 1", (archive_id,)).fetchone()
                    conn.execute("UPDATE managed_archives SET status=?,last_sync_at=? WHERE id=?",
                                 ("conflicts" if problems or skipped else "out_of_sync", utcnow(), archive_id))
            run.log({"event": "run_end", "kind": "undo", "rolled_back": rolled, "skipped": len(skipped)})
            return {"plan_id": plan_id, "archive_id": archive_id, "rolled_back": rolled, "skipped": skipped,
                    "errors": run.errors}


# ------------------------------------------------------------------------------------- restore entry
def restore_entry(conn, entry_id, settings) -> dict:
    """Move one quarantined entry back to its original rel_path if that name is free (else: conflict)."""
    row = conn.execute("SELECT * FROM archive_entries WHERE id=?", (entry_id,)).fetchone()
    if row is None:
        raise KeyError(entry_id)
    archive_id = row["archive_id"]
    with _archive_lock(archive_id):
        archive, root = _archive(conn, archive_id)
        with _open_journal(settings, archive_id) as journal:
            _recover_locked(conn, archive, root, journal, settings)
            run = _Run(conn, None, settings, archive, root, journal)
            entry = run.entry(entry_id)
            if entry["state"] != "quarantined":
                return {"status": "refused", "entry_id": entry_id, "error": f"Entry is {entry['state']}, not quarantined"}
            try:
                target_rel = original_rel(entry["rel_path"])
                src, dst = run.path(entry["rel_path"], quarantine=True), run.path(target_rel)
                run.db_free(target_rel, entry_id)
                run.fs_free(dst)
            except _Precondition as exc:
                return {"status": "conflict", "entry_id": entry_id, "error": str(exc)}
            except SafetyError as exc:
                return {"status": "refused", "entry_id": entry_id, "error": str(exc)}
            try:
                ok, reason = run.move_entry(entry, src, dst, target_rel, "active")
            except _Precondition as exc:
                if exc.entry_state:
                    _apply(conn, {"entries": [{"id": entry_id, "set": {"state": exc.entry_state}}]})
                return {"status": "failed", "entry_id": entry_id, "error": str(exc)}
            except (OSError, SafetyError) as exc:
                return {"status": "failed", "entry_id": entry_id, "error": str(exc)}
            if not ok:
                return {"status": "conflict" if "already exists" in (reason or "") else "failed",
                        "entry_id": entry_id, "error": reason}
            return {"status": "restored", "entry_id": entry_id, "rel_path": target_rel}


# -------------------------------------------------------------------------------------------- recovery
def recover(conn, archive_id, settings) -> dict:
    """Reconcile unfinished journal steps of one archive with reality (identity + BLAKE3); mark stale running
    plans interrupted. Safe at startup and before every execute/undo/restore (they call it themselves)."""
    row = conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()
    if row is None:
        raise KeyError(archive_id)
    with _archive_lock(archive_id):
        stale = _mark_interrupted(conn, archive_id)
        try:
            archive, root = _archive(conn, archive_id)
        except SyncRefused as exc:
            return {"archive_id": archive_id, "offline": True, "error": str(exc), "interrupted_plans": stale,
                    "reconciled": [], "conflicts": [], "stages_removed": [], "uncertain": []}
        with _open_journal(settings, archive_id) as journal:
            report = _recover_locked(conn, archive, root, journal, settings)
        report["interrupted_plans"] = stale + report["interrupted_plans"]
        return report


def _mark_interrupted(conn, archive_id):
    with transaction(conn):
        ids = [r[0] for r in conn.execute(
            "SELECT id FROM archive_sync_plans WHERE archive_id=? AND state='running'", (archive_id,))]
        if ids:
            conn.execute("UPDATE archive_sync_plans SET state='interrupted' WHERE archive_id=? AND state='running'",
                         (archive_id,))
            conn.execute("UPDATE managed_archives SET status='out_of_sync' WHERE id=? AND status='processing'",
                         (archive_id,))
    return ids


def _recover_locked(conn, archive, root, journal, settings):
    report = {"archive_id": archive["id"], "offline": False, "interrupted_plans": _mark_interrupted(conn, archive["id"]),
              "reconciled": [], "conflicts": [], "stages_removed": [], "uncertain": []}
    pending: dict[str, dict] = {}
    for event in journal.records():
        txn = event.get("txn")
        if not isinstance(txn, str):
            continue
        if event.get("event") == "intent":
            pending[txn] = {"intent": event}
        elif txn in pending:
            if event.get("event") == "committed":
                del pending[txn]
            else:
                pending[txn][event.get("event")] = event
    if not pending:
        return report
    run = _Run(conn, None, settings, archive, root, journal)
    for txn, records in pending.items():
        intent = records["intent"]
        run.plan_id = intent.get("plan_id")
        try:
            outcome, effect = _reconcile(run, intent, records, report)
        except (OSError, SafetyError, ValueError) as exc:
            outcome, effect = "conflict", _conflict(intent, f"Recovery could not verify the step: {exc}")
        if outcome == "conflict":
            report["conflicts"].append({"txn": txn, "kind": intent.get("kind"), "op_id": intent.get("op_id"),
                                        "entry_id": intent.get("entry_id"),
                                        "error": (effect.get("op") or [None, None, "conflict"])[2]})
        else:
            report["reconciled"].append({"txn": txn, "kind": intent.get("kind"), "op_id": intent.get("op_id"),
                                         "outcome": outcome})
        try:
            _apply(conn, effect)
        except sqlite3.Error as exc:
            report["conflicts"].append({"txn": txn, "kind": intent.get("kind"), "error": f"database: {exc}"})
        journal.write({"txn": txn, "event": "recovered", "outcome": outcome})
        journal.write({"txn": txn, "event": "committed"})
    if report["conflicts"]:
        with transaction(conn):
            conn.execute("UPDATE managed_archives SET status='conflicts' WHERE id=?", (archive["id"],))
    return report


def _conflict(intent, message):
    abort = intent.get("abort_effect") or {}
    effect = {"guard_op": abort.get("guard_op"), "op": [abort["op"][0], abort["op"][1], message] if abort.get("op") else None}
    if intent.get("entry_id"):
        effect["entries"] = [{"id": intent["entry_id"], "set": {"state": "conflict"}}]
    return effect


def _reconcile(run: _Run, intent, records, report):
    kind = intent.get("kind")
    done, abort = intent.get("done_effect"), intent.get("abort_effect")
    if kind == "move":
        src, dst = Path(intent["src"]), Path(intent["dst"])
        for path in (src, dst):
            run.inside(path)
        identity, digest = intent.get("identity"), intent.get("blake3")
        if _probe(dst, identity, digest)[0] == "ok":
            return "completed", _fill(done, identity)
        if _probe(src, identity, digest)[0] == "ok":
            return "rolled_back", abort
        return "conflict", _conflict(intent, f"Recovery found the file neither at {src} nor at {dst}")
    if kind == "copy":
        target = Path(intent["target"])
        run.inside(target)
        staged = records.get("staged")
        if staged and _probe(target, staged.get("identity"), intent.get("blake3"))[0] == "ok":
            return "completed", _fill(done, staged["identity"])
        _drop_stage(run, records, report)
        return "rolled_back", abort
    if kind == "replace":
        old, target, qpath = Path(intent["old"]), Path(intent["target"]), Path(intent["qpath"])
        for path in (old, target, qpath):
            run.inside(path)
        identity, digest = intent.get("identity"), intent.get("blake3")
        staged = records.get("staged")
        new_ok = bool(staged) and _probe(target, staged.get("identity"), intent.get("new_blake3"))[0] == "ok"
        in_q = _probe(qpath, identity, digest)[0] == "ok"
        if new_ok and in_q:
            return "completed", _fill(done, staged["identity"])
        if _probe(old, identity, digest)[0] == "ok":
            _drop_stage(run, records, report)
            return "rolled_back", abort
        if in_q and not os.path.lexists(old):
            move_managed_file(run.root, qpath, old, identity=identity, blake3_hex=digest)
            _drop_stage(run, records, report)
            return "rolled_back", abort
        if in_q:
            effect = _conflict(intent, f"Replace interrupted; old file kept in quarantine at {qpath}, "
                                       f"its original path is occupied")
            effect["entries"] = [{"id": intent["entry_id"], "set": {"rel_path": intent["qrel"], "state": "conflict"}}]
            return "conflict", effect
        return "conflict", _conflict(intent, "Recovery could not locate the replaced file")
    return "conflict", _conflict(intent, f"Unknown journal step {kind!r}")


def _drop_stage(run, records, report):
    staged, stage = records.get("staged"), records.get("stage")
    if staged:
        if run.remove_stage(staged["stage"], staged.get("identity")):
            report["stages_removed"].append(staged["stage"])
        elif os.path.lexists(staged["stage"]):
            report["uncertain"].append({"path": staged["stage"], "reason": "staging file changed; left in place"})
    elif stage and os.path.lexists(stage["stage"]):
        report["uncertain"].append({"path": stage["stage"], "reason": "staging file of unknown identity; left in place"})


# ------------------------------------------------------------------------------------------------- jobs
@register("archive_sync")
def _job_sync(ctx):
    with closing(connect(ctx.db_path)) as conn:
        result = execute_plan(conn, int(ctx.params["plan_id"]), ctx, get_settings())
    ctx.log("info", "Archive sync finished", plan_id=result["plan_id"], state=result["state"],
            done=result["done"], failed=result["failed"])


@register("archive_undo")
def _job_undo(ctx):
    with closing(connect(ctx.db_path)) as conn:
        result = undo_plan(conn, int(ctx.params["plan_id"]), ctx, get_settings())
    ctx.log("info", "Archive undo finished", plan_id=result["plan_id"], rolled_back=result["rolled_back"],
            skipped=len(result["skipped"]))
