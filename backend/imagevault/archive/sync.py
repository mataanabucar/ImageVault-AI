"""Managed-archive sync executor (v0.4.0 M2, Agent X).

This is the ONLY code allowed to change files inside a managed archive. Every change is:

* limited to the archive root (resolved, containment-checked, no reparse-point components, never inside a
  nested archive / source / app storage / another library's folders; boundaries re-checked against the
  current DB state at the start of every run);
* performed while the root and every directory on the involved paths are pinned (``safety.pinned_tree``,
  rename/delete denied, root identity verified against the registration);
* preceded by a re-verification against reality (identity + full BLAKE3 of the archive file through the open
  handle; BLAKE3 of the source bytes while they are staged);
* journaled durably in ``<data_dir>/archives/<archive uuid>/journal.jsonl`` (records bound to the archive's
  immutable registration uuid and root identity): ``intent`` (fsync) -> filesystem step -> ``done`` (with the
  exact DB effect) / ``failed`` -> DB transaction (``PRAGMA synchronous=FULL``) -> ``committed``. An intent is
  retired (``committed``) only after its outcome is durably in the DB;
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
* Every completed op stores its exact outcome in ``archive_sync_ops.result_json`` (entry ids, identities,
  paths, hashes); undo uses only that record.

Execution is bound to the approval frozen by the route at enqueue: job params
``{plan_id, token, op_ids, state_digest}`` (see ``freeze_approval``).
"""
from __future__ import annotations

import hmac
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
from ..export.paths import check_alias_overlap
from ..export.service import _journal, _open_manifest, _stage_bytes
from ..jobs.context import JobCancelled
from ..jobs.registry import register
from ..safety import (SafetyError, assert_app_owned, check_managed_file, create_new_file, directory_identity,
                      file_final_path, file_identity, is_reparse, is_within, move_managed_file, norm,
                      open_export_stage, open_managed_file, open_source_readonly, pinned_tree,
                      publish_export_stage, remove_export_stage)
from .. import safety as _safety

QUARANTINE_DIR = ".imagevault-quarantine"
STAGE_PREFIX = ".ivpart-"
MAX_PATH = 259
_STAGE_NAME_LEN = len(STAGE_PREFIX) + 32
_ERRORS_KEPT = 200
_PURE = PureWindowsPath if os.name == "nt" else PurePosixPath
_ENTRY_COLUMNS = {"rel_path", "state", "blake3", "size", "identity_json", "content_id", "file_id", "origin",
                  "name_digest"}


class SyncRefused(ValueError):
    """The whole run/undo/restore is refused (plan state, offline root, identity mismatch, busy archive,
    stale approval, unresolved journal intents)."""


class _RootChanged(SyncRefused):
    """The archive root changed identity / went away during a run: stop without retiring anything."""


class _NotDurable(SyncRefused):
    """A step's outcome could not be recorded in the DB; its intent stays unresolved for recovery."""


class _JournalCorrupt(SyncRefused):
    """An interior journal record is malformed (only a torn last record is tolerated)."""


class _Precondition(SafetyError):
    """An op's precondition does not hold; nothing was touched. Optionally marks the entry's state."""

    def __init__(self, message, entry_id=None, entry_state=None):
        super().__init__(message)
        self.entry_id, self.entry_state = entry_id, entry_state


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


def _is_quarantine(rel) -> bool:
    return _rel(rel).parts[0].casefold() == QUARANTINE_DIR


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
    """('ok', identity) | ('missing', None) | ('mismatch', None) | ('error', None). Never modifies anything.
    'error' = the file could not be examined (locked, access denied, device error): outcome unknown."""
    try:
        with open_managed_file(path) as handle:
            return "ok", list(check_managed_file(handle, path, identity=identity, blake3_hex=blake3_hex))
    except FileNotFoundError:
        return "missing", None
    except SafetyError:
        return "mismatch", None
    except OSError:
        return "error", None


def _exists(path) -> bool:
    """lexists that treats an unexaminable path (access denied, device error) as existing."""
    try:
        os.lstat(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return True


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


def _present(conn, effect) -> bool:
    """True if the DB already reflects ``effect`` (a replayed step whose update did commit)."""
    op = effect.get("op")
    checked = False
    if op:
        row = conn.execute("SELECT status FROM archive_sync_ops WHERE id=?", (op[0],)).fetchone()
        if row is None or row["status"] != op[1]:
            return False
        checked = True
    for update in effect.get("entries", []):
        fields = update["set"]
        row = conn.execute("SELECT state,rel_path FROM archive_entries WHERE id=?", (update["id"],)).fetchone()
        if row is None:
            return False
        if "state" in fields and row["state"] != fields["state"]:
            return False
        if "rel_path" in fields and rel_key(row["rel_path"]) != rel_key(fields["rel_path"]):
            return False
        checked = True
    for item in effect.get("insert", []):
        if not conn.execute("SELECT 1 FROM archive_entries WHERE archive_id=? AND rel_key=? AND blake3=? AND state=?",
                            (item["archive_id"], rel_key(item["rel_path"]), item["blake3"],
                             item.get("state", "active"))).fetchone():
            return False
        checked = True
    return checked


def _apply(conn, effect) -> str:
    """Apply a DB effect atomically. Returns 'applied', 'present' (guards failed but the DB already reflects the
    effect: replay) or 'stale' (guards failed, effect not present: nothing written). Every guarded UPDATE must
    hit exactly one row or the whole transaction is rolled back (SafetyError)."""
    if not effect:
        return "applied"
    with transaction(conn):
        stale = False
        for entry_id, state, rel in effect.get("guard_entries", []):
            row = conn.execute("SELECT state,rel_path FROM archive_entries WHERE id=?", (entry_id,)).fetchone()
            if row is None or row["state"] != state or rel_key(row["rel_path"]) != rel_key(rel):
                stale = True
        guard = effect.get("guard_op")
        if guard:
            row = conn.execute("SELECT status FROM archive_sync_ops WHERE id=?", (guard[0],)).fetchone()
            if row is None or row["status"] != guard[1]:
                stale = True
        if stale:
            return "present" if _present(conn, effect) else "stale"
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
            cur = conn.execute(f"UPDATE archive_entries SET {','.join(f'{k}=?' for k in fields)} WHERE id=?",
                               (*fields.values(), update["id"]))
            if cur.rowcount != 1:
                raise SafetyError(f"Archive entry {update['id']} update hit {cur.rowcount} rows")
        new_ids = []
        for item in effect.get("insert", []):
            ident = item.get("identity")
            new_ids.append(conn.execute("""
                INSERT INTO archive_entries(archive_id,content_id,file_id,rel_path,rel_key,blake3,size,identity_json,
                                            state,origin,name_digest,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            """, (item["archive_id"], item.get("content_id"), item.get("file_id"), item["rel_path"],
                  rel_key(item["rel_path"]), item["blake3"], item["size"], json.dumps(ident) if ident else None,
                  item.get("state", "active"), item.get("origin", "sync"), item.get("name_digest"), now)).lastrowid)
        op = effect.get("op")
        if op:
            result = effect.get("result")
            if result is not None:
                text = json.dumps(result)
                if new_ids:
                    text = text.replace('"@new_id"', str(new_ids[0]))
                cur = conn.execute("UPDATE archive_sync_ops SET status=?,error=?,result_json=?,updated_at=? WHERE id=?",
                                   (op[1], op[2], text, now, op[0]))
            else:
                cur = conn.execute("UPDATE archive_sync_ops SET status=?,error=?,updated_at=? WHERE id=?",
                                   (op[1], op[2], now, op[0]))
            if cur.rowcount != 1:
                raise SafetyError(f"Sync op {op[0]} update hit {cur.rowcount} rows")
    return "applied"


def _stale_effect(effect, message):
    """Unguarded record of a step whose verified file change no longer matches the DB rows it expected."""
    out = {}
    if effect.get("op"):
        out["op"] = [effect["op"][0], "failed", message]
    ids = [g[0] for g in effect.get("guard_entries", [])]
    if ids:
        out["entries"] = [{"id": i, "set": {"state": "conflict"}} for i in ids]
    return out


@contextmanager
def _durable(conn):
    """FULL synchronous commits for the whole run (WAL fsync at every commit)."""
    previous = conn.execute("PRAGMA synchronous").fetchone()[0]
    conn.execute("PRAGMA synchronous=FULL")
    try:
        yield
    finally:
        try:
            conn.execute(f"PRAGMA synchronous={int(previous)}")
        except sqlite3.Error:
            pass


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


def _root_identity(row):
    value = json.loads(row["root_identity_json"] or "null")
    if not isinstance(value, list) or len(value) != 2:
        raise SafetyError("Archive has no recorded root identity")
    return value


def _check_root(row) -> Path:
    stored = Path(row["root"])
    if not stored.is_absolute():
        raise SafetyError("Archive root is not absolute")
    info = stored.lstat()
    if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
        raise SafetyError("Archive root is a link or not a directory")
    root = Path(os.path.realpath(stored))
    if list(directory_identity(root)) != _root_identity(row):
        raise SafetyError("Archive root identity differs from the registered archive (different drive or folder)")
    return root


def _archive_uuid(conn, row) -> str:
    """The archive's immutable registration uuid (journal key); generated once if a legacy row has none."""
    value = row["uuid"]
    if not value:
        with transaction(conn):
            conn.execute("UPDATE managed_archives SET uuid=? WHERE id=? AND uuid IS NULL", (str(uuid4()), row["id"]))
        value = conn.execute("SELECT uuid FROM managed_archives WHERE id=?", (row["id"],)).fetchone()[0]
    try:
        return str(UUID(str(value)))
    except ValueError:
        raise SyncRefused(f"Archive registration id is invalid: {value!r}") from None


def _boundaries(conn, settings, archive_id, root) -> list[str]:
    """Re-check (current DB state) that the archive root does not lie inside app storage, a source, another
    managed archive or a folder reserved by another library; return those boundaries that lie strictly inside
    the root (paths there are off limits)."""
    data_dir = settings.data_dir
    containers = list(_safety._app_roots(data_dir))
    other_reserved, other_sources = _safety._other_library_boundaries(data_dir)
    containers += list(other_reserved) + list(other_sources)
    containers += [os.path.realpath(r[0]) for r in conn.execute("SELECT path FROM sources")]
    containers += [os.path.realpath(r[0]) for r in conn.execute(
        "SELECT root FROM managed_archives WHERE id<>?", (archive_id,))]
    containers.append(os.path.realpath(data_dir))
    for path in containers:
        if is_within(root, path):
            raise SyncRefused(f"Archive root lies inside a protected folder ({path}); refusing to change it")
    try:
        check_alias_overlap(root, [Path(path) for path in containers if not is_within(path, root)])
    except (OSError, SafetyError) as exc:
        raise SyncRefused(f"Cannot establish archive separation from protected folders: {exc}") from exc
    nested = list(containers)
    try:
        nested += [os.path.realpath(p) for p in _safety.reserved_export_roots(conn)]
    except sqlite3.Error:
        pass
    return [p for p in nested if is_within(p, root) and norm(p) != norm(root)]


class _Ctx:
    """Everything a run needs to know about the archive (after root + boundary checks)."""

    def __init__(self, row, root, uuid, root_identity, forbidden):
        self.row, self.root, self.uuid, self.root_identity, self.forbidden = row, root, uuid, root_identity, forbidden


def _archive(conn, archive_id, settings) -> _Ctx:
    row = conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()
    if row is None:
        raise KeyError(archive_id)
    uuid = _archive_uuid(conn, row)
    try:
        root = _check_root(row)
        _safety.require_local_archive_volume(root)
    except (OSError, SafetyError, ValueError) as exc:
        with transaction(conn):
            conn.execute("UPDATE managed_archives SET status='offline' WHERE id=?", (archive_id,))
        raise SyncRefused(f"Archive is offline or its root changed: {exc}") from exc
    forbidden = _boundaries(conn, settings, archive_id, root)
    return _Ctx(row, root, uuid, _root_identity(row), forbidden)


# ----------------------------------------------------------------------------------------------- journal
def _parse_record(line: bytes):
    try:
        event = json.loads(line.decode("utf-8"))
    except (ValueError, UnicodeError):
        return None
    return event if isinstance(event, dict) else None


class _Journal:
    def __init__(self, handle, archive_id, uuid, root_identity):
        self.handle, self.archive_id, self.uuid, self.root_identity = handle, archive_id, uuid, root_identity

    def write(self, event):
        _journal(self.handle, {"archive_id": self.archive_id, "archive_uuid": self.uuid,
                               "root_identity": self.root_identity, "at": utcnow()} | event)

    def bound(self, event) -> bool:
        return event.get("archive_uuid") == self.uuid and event.get("root_identity") == self.root_identity

    def records(self, *, repair=True):
        """Yield every record. A malformed record is tolerated only as the torn LAST line (crash mid-write);
        it is then terminated and marked with a ``torn_repaired`` record so later reads accept it. Any other
        malformed record raises _JournalCorrupt."""
        handle = self.handle
        handle.seek(0)
        buffer = b""
        bad = None
        number = 0
        while chunk := handle.read(1 << 20):
            buffer += chunk
            *lines, buffer = buffer.split(b"\n")
            for line in lines:
                number += 1
                event = _parse_record(line)
                if bad is not None:
                    if event is None or event.get("event") != "torn_repaired":
                        raise _JournalCorrupt(f"Archive journal record {bad} is malformed; refusing to continue")
                    bad = None
                    continue
                if event is None:
                    bad = number
                    continue
                if event.get("event") == "torn_repaired":
                    continue
                yield event
        if bad is not None:
            raise _JournalCorrupt(f"Archive journal record {bad} is malformed; refusing to continue")
        handle.seek(0, os.SEEK_END)
        if buffer:   # torn final record: terminate it and mark it, keeping later records parseable
            if not repair:
                raise _JournalCorrupt("Archive journal has a torn record; recover the archive first")
            marker = json.dumps({"archive_id": self.archive_id, "archive_uuid": self.uuid,
                                 "root_identity": self.root_identity, "at": utcnow(), "event": "torn_repaired",
                                 "bytes": len(buffer)}).encode("utf-8")
            record = b"\n" + marker + b"\n"
            if handle.write(record) != len(record):
                raise OSError("Incomplete write to archive journal")
            handle.flush()
            os.fsync(handle.fileno())


def journal_path(settings, uuid) -> Path:
    return Path(settings.data_dir) / "archives" / str(UUID(str(uuid))) / "journal.jsonl"


@contextmanager
def _open_journal(settings, ctx_or_id, uuid=None, root_identity=None):
    if isinstance(ctx_or_id, _Ctx):
        archive_id, uuid, root_identity = ctx_or_id.row["id"], ctx_or_id.uuid, ctx_or_id.root_identity
    else:
        archive_id = ctx_or_id
    data = Path(settings.data_dir)
    path = journal_path(settings, uuid)
    assert_app_owned(path.parent, data)
    from ..export.paths import guarded_directory
    with guarded_directory(path.parent, create=True):
        with _open_manifest(path, path.parent, allow_append=True) as handle:
            yield _Journal(handle, archive_id, uuid, root_identity)


# ------------------------------------------------------------------------------------------- run state
class _Run:
    def __init__(self, conn, ctx, settings, actx: _Ctx, journal, plan_id=None):
        self.conn, self.ctx, self.settings = conn, ctx, settings
        self.archive, self.archive_id, self.root, self.journal = actx.row, actx.row["id"], actx.root, journal
        self.root_identity = actx.root_identity
        self.forbidden = actx.forbidden
        self.plan_id = plan_id
        self.chunk = max(64 * 1024, min(8 * 1024 * 1024, settings.prefs.hash_chunk_bytes))
        self.errors: list[dict] = []
        self.bytes = 0
        self.open_txn = None                     # intent journaled but not yet resolved (S1)
        self.txn_records: dict[str, dict] = {}   # in-memory copy of a running step's stage/staged records
        self.leftover: dict[str, dict] = {}      # staging files that could not be removed, per txn (M3)

    def log(self, event):
        self.journal.write(({"plan_id": self.plan_id} if self.plan_id else {}) | event)
        txn = event.get("txn")
        if txn and event.get("event") in ("stage", "staged", "publishing", "publish_refused"):
            self.txn_records.setdefault(txn, {})[event["event"]] = event

    def durable_log(self, event):
        """Journal write after a filesystem step may have happened: a failure leaves the intent unresolved."""
        try:
            self.log(event)
        except OSError as exc:
            raise _NotDurable(f"The archive journal could not record a step's outcome ({exc}); the step stays "
                              f"unresolved until recovery reconciles it with the files") from exc

    def guard_open(self, exc):
        """An error escaped while an intent is unresolved: never record it as a plain failure (S1)."""
        if self.open_txn:
            raise _NotDurable(f"A journaled step ended with an error whose outcome was not recorded ({exc}); "
                              f"recovery will reconcile it with the files") from exc

    def report(self, op_id, path, message):
        if len(self.errors) < _ERRORS_KEPT:
            self.errors.append({"op_id": op_id, "path": path, "error": message})
        if self.ctx is not None:
            self.ctx.error(path, "archive_sync", message)

    # -- root
    def root_intact(self) -> bool:
        try:
            info = self.root.lstat()
            return (not is_reparse(info) and stat.S_ISDIR(info.st_mode)
                    and list(directory_identity(self.root)) == list(self.root_identity))
        except OSError:
            return False

    def require_root(self):
        if not self.root_intact():
            raise _RootChanged("The archive root changed or went offline during the run; stopped")

    def pinned(self, *paths, create=False):
        return pinned_tree(self.root, *paths, root_identity=self.root_identity, create=create)

    def move(self, src, dst, identity, blake3_hex):
        return list(move_managed_file(self.root, src, dst, identity=identity, blake3_hex=blake3_hex,
                                      root_identity=self.root_identity))

    # -- paths
    def path(self, rel, *, quarantine=False) -> Path:
        relative = _rel(rel)
        for index, part in enumerate(relative.parts):
            folded = part.casefold()
            if folded.startswith(STAGE_PREFIX) or (folded == QUARANTINE_DIR and not (quarantine and index == 0)):
                raise SafetyError(f"Reserved archive path not allowed here: {rel!r}")
        if quarantine and relative.parts[0].casefold() != QUARANTINE_DIR:
            raise SafetyError(f"Not a quarantine path: {rel!r}")
        path = Path(os.path.abspath(self.root / relative))
        if len(str(path)) > MAX_PATH:
            raise SafetyError(f"Path would exceed the Windows MAX_PATH limit ({MAX_PATH} characters): {path}")
        self.inside(path)
        return path

    def stage_room(self, target: Path):
        if len(str(target.parent)) + 1 + _STAGE_NAME_LEN > MAX_PATH:
            raise SafetyError(f"The staging file for {target} would exceed the Windows MAX_PATH limit ({MAX_PATH})")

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

    def pin_entry(self, entry, path, identity=None):
        """Cheap pre-check (identity, plain single-link file, final path); full BLAKE3 happens in the move."""
        expected = identity if identity is not None else _identity(entry)
        try:
            _check_components(self.root, path)
            with open_managed_file(path) as handle:
                return list(check_managed_file(handle, path, identity=expected))
        except FileNotFoundError:
            self.require_root()
            raise _Precondition(f"Archive file is missing: {path}", entry["id"], "missing") from None
        except SafetyError as exc:
            if "Unsafe directory" in str(exc):
                raise
            raise _Precondition(f"Archive file changed outside the app: {exc}", entry["id"], "modified") from None

    def classify(self, entry, path, identity, blake3_hex=None):
        if not self.root_intact():
            return None
        status, _ = _probe(path, identity, blake3_hex or entry["blake3"])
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
    def commit(self, txn, effect, *, stale_message):
        """Record ``effect`` durably, then retire the intent. A DB failure leaves the intent unresolved."""
        try:
            outcome = _apply(self.conn, effect)
            if outcome == "stale":
                outcome = _apply(self.conn, _stale_effect(effect, stale_message))
        except (sqlite3.Error, SafetyError) as exc:
            try:
                self.log({"txn": txn, "event": "db_error", "error": str(exc)})
            except OSError:
                pass
            raise _NotDurable(f"The database update for a verified file change failed ({exc}); the journal keeps "
                              f"the step for recovery") from exc
        self.retire(txn, outcome)
        return outcome

    def retire(self, txn, outcome):
        """Mark the intent committed (its outcome is durably in the DB). If a staging file of the step could not
        be removed, the intent stays open as ``stage_blocked`` (M3): it counts as unresolved until recovery
        removes the file (identity-verified) or it is gone."""
        leftover = self.leftover.pop(txn, None)
        self.txn_records.pop(txn, None)
        if leftover and not _exists(leftover["stage"]):
            leftover = None
        if leftover:
            self.durable_log({"txn": txn, "event": "stage_blocked", "outcome": outcome, **leftover})
            self.report(None, leftover["stage"], "Staging file could not be removed; the archive stays unresolved "
                                                 "until recovery removes it")
        else:
            self.durable_log({"txn": txn, "event": "committed", "outcome": outcome})
        self.open_txn = None

    def resolve(self, txn, record, exc, on_error):
        """S1: an action raised. The rename/publish may nevertheless have happened (e.g. a failed arrival
        post-check), so determine the outcome exactly like recovery does: locate the file(s) by identity + hash
        at their from/to/stage paths. Returns (outcome, effect); raises _NotDurable if undeterminable."""
        records = {"intent": record, **self.txn_records.get(txn, {})}
        scratch = _empty_report(self.archive_id)
        try:
            outcome, effect = _reconcile(self, record, records, scratch)
        except (_Unresolved, OSError, SafetyError, ValueError, KeyError, TypeError) as exc2:
            try:
                self.log({"txn": txn, "event": "suspended", "error": f"{exc}; outcome undetermined: {exc2}"})
            except OSError:
                pass
            raise _NotDurable(f"A step failed ({exc}) and its outcome could not be determined ({exc2}); the "
                              f"journal keeps it for recovery") from exc
        for item in scratch["uncertain"]:
            self.leftover.setdefault(txn, {"stage": item["path"], "identity": item.get("identity")})
        if outcome == "completed":
            return outcome, effect

        if outcome == "conflict" and record["kind"] != "move":
            return outcome, effect
        if outcome == "rolled_back" and record["kind"] == "replace":
            effect["op"][2] = f"{exc}; old file restored"
            return outcome, effect
        return outcome, on_error(exc)       # nothing moved: the file is where it was (or gone / modified)

    def step(self, kind, intent, action, done, abort, on_error):
        txn = uuid4().hex
        record = {"txn": txn, "event": "intent", "kind": kind, **intent, "done_effect": done, "abort_effect": abort}
        self.log(record)
        self.open_txn = txn
        try:
            identity = action(txn)
        except JobCancelled:              # raised only by ctx.check() while staging, before any change
            self.durable_log({"txn": txn, "event": "failed", "error": "cancelled", "effect": None})
            self.retire(txn, "cancelled")
            raise
        except SyncRefused:
            raise
        except (OSError, SafetyError, ValueError) as exc:
            if not self.root_intact():   # outcome unknown while the root is away: keep the intent for recovery
                try:
                    self.log({"txn": txn, "event": "suspended", "error": str(exc)})
                except OSError:
                    pass
                raise _RootChanged(f"The archive root changed or went offline during a step: {exc}") from exc
            outcome, effect = self.resolve(txn, record, exc, on_error)
            if outcome == "completed":
                self.durable_log({"txn": txn, "event": "done", "effect": effect, "after_error": str(exc)})
                applied = self.commit(txn, effect, stale_message="File change verified but the database rows "
                                                                 "changed meanwhile; run verify")
                if applied in ("applied", "present"):
                    return True, None
                return False, "File change verified but the database rows changed meanwhile; run verify"
            self.durable_log({"txn": txn, "event": "failed", "error": str(exc), "effect": effect})
            self.commit(txn, effect, stale_message=f"Step failed: {exc}")
            return False, str(exc)
        filled = _fill(done, identity)
        self.durable_log({"txn": txn, "event": "done", "identity": identity, "effect": filled})
        outcome = self.commit(txn, filled, stale_message="File change verified but the database rows changed "
                                                         "meanwhile; run verify")
        if outcome == "applied" or outcome == "present":
            return True, None
        return False, "File change verified but the database rows changed meanwhile; run verify"

    def move_entry(self, entry, src, dst, new_rel, new_state, *, op_id=None, op_from=None, op_to=None,
                   fail_status="failed", fail_prefix="", identity=None, blake3_hex=None, extra_set=None,
                   result=None):
        """Journaled identity-pinned, hash-verified, no-replace move of one owned entry file."""
        self.require_root()
        identity = self.pin_entry(entry, src, identity)
        digest = blake3_hex or entry["blake3"]
        self.fs_free(dst)
        guard_op = [op_id, op_from] if op_id else None
        done = {"guard_entries": [[entry["id"], entry["state"], entry["rel_path"]]], "guard_op": guard_op,
                "entries": [{"id": entry["id"], "set": {"rel_path": new_rel, "state": new_state, "identity": identity,
                                                        **(extra_set or {})}}],
                "op": [op_id, op_to, None] if op_id else None}
        if result is not None and op_id:
            done["result"] = result
        abort = {"guard_op": guard_op,
                 "op": [op_id, fail_status, fail_prefix + "Interrupted before the change; file untouched"]
                 if op_id else None}

        def on_error(exc):
            message = (f"Destination already exists and was not overwritten: {dst}"
                       if isinstance(exc, FileExistsError) else str(exc))
            effect = {"guard_op": guard_op, "op": [op_id, fail_status, fail_prefix + message] if op_id else None}
            state = self.classify(entry, src, identity, digest) if not isinstance(exc, FileExistsError) else None
            if state:
                effect["entries"] = [{"id": entry["id"], "set": {"state": state}}]
            return effect

        def action(_txn):
            return self.move(src, dst, identity, digest)

        intent = {"op_id": op_id, "entry_id": entry["id"], "src": str(src), "dst": str(dst),
                  "identity": identity, "blake3": digest}
        return self.step("move", intent, action, done, abort, on_error)

    @contextmanager
    def staged_copy(self, txn, source, source_root, target, blake3_hex, size, *also_pinned):
        """Exclusive staged copy of a verified source next to ``target`` (BLAKE3 checked while copying and
        re-read from the stage), with the root and every directory to the target (and ``also_pinned``) pinned
        for the whole step. Yields the open stage; removes it on failure unless published or kept."""
        target_dir = target.parent
        self.inside(target_dir / "x")
        stage = target_dir / f"{STAGE_PREFIX}{uuid4().hex}"
        with self.pinned(stage, target, *also_pinned, create=True):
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
                    holder = _Stage(dst, stage, txn)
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
        self.log({"txn": holder.txn, "event": "publishing", "target": str(target)})
        try:
            publish_export_stage(holder.handle, holder.path, target)
        except (OSError, SafetyError):
            if norm(file_final_path(holder.handle)) == norm(holder.path):
                self.log({"txn": holder.txn, "event": "publish_refused"})
            raise
        holder.published = True
        if norm(file_final_path(holder.handle)) != norm(target) or list(file_identity(holder.handle)) != holder.identity:
            raise SafetyError(f"Published copy did not arrive at {target}")

    def remove_stage(self, stage, identity):
        """Remove an orphaned app staging file left by a crash, only if its identity matches the journal."""
        stage = Path(stage)
        if not stage.name.startswith(STAGE_PREFIX):
            return False
        try:
            UUID(hex=stage.name.removeprefix(STAGE_PREFIX))
        except ValueError:
            return False
        self.inside(stage)
        try:
            _check_components(self.root, stage)
            with self.pinned(stage), open_export_stage(stage) as handle:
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
    def __init__(self, handle, path, txn=None):
        self.handle, self.path, self.identity, self.txn = handle, path, None, txn
        self.published = self.keep = False

    def cleanup(self, run):
        if self.published or self.keep:
            return
        try:
            remove_export_stage(self.handle, self.path)
        except (OSError, SafetyError) as exc:
            run.report(None, str(self.path), f"Could not remove staging file: {exc}")
            if self.txn:                  # M3: the step's intent stays open until the stage is gone
                run.leftover.setdefault(self.txn, {"stage": str(self.path), "identity": self.identity})


def _name_set(op):
    digest = op["name_digest"] if "name_digest" in op.keys() else None
    return {"name_digest": digest} if digest is not None else {}


# ----------------------------------------------------------------------------------------- op handlers
def _do_copy(run: _Run, op, entry, target_rel):
    target = run.path(target_rel)
    run.stage_room(target)
    run.db_free(target_rel, entry["id"] if entry else None)
    run.fs_free(target)
    source, source_root = run.source(op)
    guard_op = [op["id"], "pending"]
    names = _name_set(op)
    if entry is not None:
        done = {"guard_op": guard_op, "guard_entries": [[entry["id"], entry["state"], entry["rel_path"]]],
                "entries": [{"id": entry["id"], "set": {
                    "rel_path": target_rel, "state": "active", "blake3": op["blake3"], "size": op["size"],
                    "identity": "@identity", "content_id": op["content_id"], "file_id": op["file_id"], **names}}]}
    else:
        done = {"guard_op": guard_op, "insert": [{
            "archive_id": run.archive_id, "content_id": op["content_id"], "file_id": op["file_id"],
            "rel_path": target_rel, "blake3": op["blake3"], "size": op["size"], "identity": "@identity",
            "state": "active", "origin": "sync", "name_digest": names.get("name_digest")}]}
    done["op"] = [op["id"], "done", None]
    done["result"] = {"kind": "copy", "entry_id": entry["id"] if entry is not None else "@new_id",
                      "to_rel": target_rel, "identity": "@identity", "blake3": op["blake3"]}
    abort = {"guard_op": guard_op, "op": [op["id"], "failed", "Interrupted before the copy was published"]}

    prior = run.path(entry["rel_path"]) if entry is not None else None

    def action(txn):
        with run.staged_copy(txn, source, source_root, target, op["blake3"], op["size"]) as holder:
            if prior is not None and prior != target:
                run.fs_free(prior)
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
    run.stage_room(target)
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
                        "state": "active", "origin": "sync", "name_digest": _name_set(op).get("name_digest")}],
            "op": [op["id"], "done", None],
            "result": {"kind": "replace",
                       "old": {"entry_id": entry["id"], "from_rel": old_rel, "to_rel": qrel, "identity": identity,
                               "blake3": entry["blake3"]},
                       "new": {"entry_id": "@new_id", "to_rel": target_rel, "identity": "@identity",
                               "blake3": op["blake3"]}}}
    abort = {"guard_op": guard_op, "op": [op["id"], "failed", "Interrupted before the replacement; old file kept"]}

    def action(txn):
        with run.staged_copy(txn, source, source_root, target, op["blake3"], op["size"], old, qpath) as holder:
            try:
                run.move(old, qpath, identity, entry["blake3"])
                run.log({"txn": txn, "event": "quarantined", "qpath": str(qpath)})
                run.publish(holder, target)
            except (OSError, SafetyError):
                holder.keep = True
                raise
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


def _move_result(entry, new_rel):
    return {"kind": "move", "entry_id": entry["id"], "from_rel": entry["rel_path"], "to_rel": new_rel,
            "identity": "@identity", "blake3": entry["blake3"]}


def _execute_op(run: _Run, op):
    run.require_root()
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
    common = dict(op_id=op["id"], op_from="pending", op_to="done")
    if kind in ("move", "rename"):
        if entry["state"] != "active":
            raise _Precondition(f"Entry is {entry['state']}, not active")
        src, dst = run.path(entry["rel_path"]), run.path(op["to_rel"])
        run.db_free(op["to_rel"], entry["id"])
        return run.move_entry(entry, src, dst, op["to_rel"], "active", extra_set=_name_set(op),
                              result=_move_result(entry, op["to_rel"]), **common)
    if kind == "quarantine":
        if entry["state"] not in ("active",):
            raise _Precondition(f"Entry is {entry['state']}, not active")
        qrel = quarantine_rel(run.plan_id, entry["rel_path"])
        src, dst = run.path(entry["rel_path"]), run.path(qrel, quarantine=True)
        return run.move_entry(entry, src, dst, qrel, "quarantined", result=_move_result(entry, qrel), **common)
    if kind == "restore":
        if entry["state"] == "missing":
            return _do_copy(run, op, entry, op["to_rel"] or entry["rel_path"])
        if entry["state"] != "quarantined":
            raise _Precondition(f"Entry is {entry['state']}, not quarantined or missing")
        target_rel = op["to_rel"] or original_rel(entry["rel_path"])
        src, dst = run.path(entry["rel_path"], quarantine=True), run.path(target_rel)
        run.db_free(target_rel, entry["id"])
        return run.move_entry(entry, src, dst, target_rel, "active", extra_set=_name_set(op),
                              result=_move_result(entry, target_rel), **common)
    if kind == "replace":
        return _do_replace(run, op, entry)
    raise _Precondition(f"Unknown op kind {kind!r}")


def _fail_op(run: _Run, op, message, entry_id=None, entry_state=None, status="failed"):
    effect = {"guard_op": [op["id"], op["status"]], "op": [op["id"], status, message]}
    if entry_id and entry_state:
        effect["entries"] = [{"id": entry_id, "set": {"state": entry_state}}]
    try:
        _apply(run.conn, effect)
    except (sqlite3.Error, SafetyError):
        _apply(run.conn, {"op": [op["id"], status, message]})
    run.report(op["id"], op["to_rel"] or op["from_rel"], message)


# ------------------------------------------------------------------------------------------- approval
def freeze_approval(conn, plan_id) -> dict:
    """Job params for executing ``plan_id`` exactly as currently previewed: token, state digest and the ids
    of the selected pending ops. The worker executes only these ids and refuses if anything changed."""
    plan = conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
    if plan is None:
        raise KeyError(plan_id)
    ids = [r[0] for r in conn.execute("SELECT id FROM archive_sync_ops WHERE plan_id=? AND selected=1 "
                                      "AND status='pending' ORDER BY seq,id", (plan_id,))]
    return {"plan_id": plan_id, "token": plan["token"], "state_digest": plan["state_digest"], "op_ids": ids}


def _check_library_digest(conn, plan, archive_id) -> None:
    """M1: inside the worker's BEGIN IMMEDIATE, recompute the archive's library digest and refuse (plan_stale)
    if the library or the archive settings changed after the plan was previewed/approved (e.g. a category
    assignment edited between enqueue and run). The approved digest is the plan's ``library_digest`` (its
    ``state_digest``, which the approval freezes and ``_check_approval`` already pinned)."""
    from .managed import library_digest
    try:
        expected = json.loads(plan["summary_json"] or "{}").get("library_digest")
    except (TypeError, ValueError, AttributeError):
        expected = None
    expected = expected or plan["state_digest"]
    archive = conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()
    if archive is None or library_digest(conn, archive) != expected:
        raise SyncRefused("plan_stale: the library or the archive settings changed since this plan was approved; "
                          "nothing was changed - create a new preview")


def _check_approval(conn, plan, approval) -> list[int]:
    if not isinstance(approval, dict):
        raise SyncRefused("The sync job carries no frozen approval (token, op ids, state digest)")
    token, digest, op_ids = approval.get("token"), approval.get("state_digest"), approval.get("op_ids")
    if not isinstance(token, str) or not hmac.compare_digest(token.encode(), str(plan["token"]).encode()):
        raise SyncRefused("The plan token no longer matches the approved one")
    if not isinstance(digest, str) or digest != plan["state_digest"]:
        raise SyncRefused("The plan's state digest no longer matches the approved one")
    if not isinstance(op_ids, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in op_ids):
        raise SyncRefused("The approved op list is missing or invalid")
    frozen = set(op_ids)
    rows = {r["id"]: r for r in conn.execute(
        "SELECT id,selected,status FROM archive_sync_ops WHERE plan_id=? AND id IN (SELECT value FROM json_each(?))",
        (plan["id"], json.dumps(sorted(frozen))))}
    if set(rows) != frozen:
        raise SyncRefused("The approved ops do not all belong to this plan")
    live = {r[0] for r in conn.execute(
        "SELECT id FROM archive_sync_ops WHERE plan_id=? AND selected=1 AND status='pending'", (plan["id"],))}
    frozen_pending = {i for i, r in rows.items() if r["status"] == "pending"}
    if any(r["status"] == "postponed" or not r["selected"] for r in rows.values()) or live != frozen_pending:
        raise SyncRefused("The plan's op selection changed after it was approved; review and approve again")
    if plan["state"] == "previewed" and frozen_pending != frozen:
        raise SyncRefused("Approved ops are no longer pending; review and approve again")
    return sorted(frozen_pending)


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


def _require_resolved(report):
    if report["unresolved"]:
        raise SyncRefused(f"{report['unresolved']} journaled archive step(s) could not be resolved yet "
                          f"({report.get('error') or 'files locked or unreadable'}); nothing was changed")


def execute_plan(conn, plan_id, ctx, settings, approval=None) -> dict:
    """Execute exactly the approved (frozen) pending ops of the plan in seq order (job kind ``archive_sync``).
    ``approval`` = ``{token, state_digest, op_ids}`` as frozen at enqueue (``freeze_approval``)."""
    plan = conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
    if plan is None:
        raise KeyError(plan_id)
    archive_id = plan["archive_id"]
    job_id = getattr(ctx, "job_id", 0) or None
    with _archive_lock(archive_id), _durable(conn):
        actx = _archive(conn, archive_id, settings)
        with _open_journal(settings, actx) as journal:
            _require_resolved(_recover_locked(conn, actx, journal, settings))
            with transaction(conn):
                plan = conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
                resumable = job_id and plan["job_id"] == job_id and plan["state"] in ("running", "interrupted")
                if plan["state"] != "previewed" and not resumable:
                    raise SyncRefused(f"Plan {plan_id} is {plan['state']}; only a previewed plan can be executed")
                if conn.execute("SELECT 1 FROM archive_sync_plans WHERE archive_id=? AND id<>? AND state='running'",
                                (archive_id, plan_id)).fetchone():
                    raise SyncRefused("Another plan is running for this archive")
                op_ids = _check_approval(conn, plan, approval)
                _check_library_digest(conn, plan, archive_id)
                conn.execute("UPDATE archive_sync_plans SET state='running',job_id=?,executed_at=? WHERE id=?",
                             (job_id, utcnow(), plan_id))
                conn.execute("UPDATE managed_archives SET status='processing' WHERE id=?", (archive_id,))
            run = _Run(conn, ctx, settings, actx, journal, plan_id)
            frozen = json.dumps(op_ids)
            try:
                run.log({"event": "run", "kind": "sync", "root": str(run.root), "job_id": job_id, "ops": len(op_ids)})
                ctx.progress(done=0, total=len(op_ids), stage="sync")
                last = (-(1 << 62), 0)
                while True:
                    rows = conn.execute("""
                        SELECT * FROM archive_sync_ops WHERE plan_id=? AND status='pending'
                        AND id IN (SELECT value FROM json_each(?))
                        AND (seq>? OR (seq=? AND id>?)) ORDER BY seq,id LIMIT 64
                    """, (plan_id, frozen, last[0], last[0], last[1])).fetchall()
                    if not rows:
                        break
                    for op in rows:
                        ctx.check()
                        before = run.bytes
                        try:
                            result = _execute_op(run, op)
                            if result and not result[0]:
                                run.report(op["id"], op["to_rel"] or op["from_rel"], result[1])
                        except SyncRefused:
                            raise
                        except _Precondition as exc:
                            _fail_op(run, op, str(exc), exc.entry_id, exc.entry_state)
                        except (OSError, SafetyError, ValueError) as exc:
                            run.require_root()
                            run.guard_open(exc)
                            _fail_op(run, op, str(exc))
                        last = (op["seq"], op["id"])
                        ctx.progress(add_done=1, add_bytes=run.bytes - before, stage="sync")
                    ctx.checkpoint({"plan_id": plan_id, "seq": last[0], "op_id": last[1]})
            except (JobCancelled, SyncRefused):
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


def _expect(entry, rel, state, identity, blake3_hex):
    if (entry["state"] != state or rel_key(entry["rel_path"]) != rel_key(rel) or entry["blake3"] != blake3_hex
            or (identity is not None and _identity(entry) is not None and _identity(entry) != list(identity))):
        raise _Precondition(f"Entry {entry['id']} is no longer exactly where/what this op left it")


def _result(op):
    try:
        value = json.loads(op["result_json"]) if op["result_json"] else None
    except ValueError:
        value = None
    if not isinstance(value, dict) or "kind" not in value:
        raise _Precondition("No exact record of this op's outcome; it is not undone automatically")
    return value


def _undo_op(run: _Run, op):
    """Reverse one completed op using only its recorded exact outcome. Returns (ok, reason)."""
    run.require_root()
    result = _result(op)
    guard = dict(op_id=op["id"], op_from="done", op_to="rolled_back", fail_status="done", fail_prefix="Undo skipped: ")
    kind = result["kind"]
    if kind == "move":
        entry = run.entry(result["entry_id"])
        to_q, from_q = _is_quarantine(result["to_rel"]), _is_quarantine(result["from_rel"])
        _expect(entry, result["to_rel"], "quarantined" if to_q else "active", result["identity"], result["blake3"])
        src, dst = run.path(result["to_rel"], quarantine=to_q), run.path(result["from_rel"], quarantine=from_q)
        if not from_q:
            run.db_free(result["from_rel"], entry["id"])
        return run.move_entry(entry, src, dst, result["from_rel"], "quarantined" if from_q else "active",
                              identity=result["identity"], blake3_hex=result["blake3"], **guard)
    if kind == "copy":
        entry = run.entry(result["entry_id"])
        _expect(entry, result["to_rel"], "active", result["identity"], result["blake3"])
        qrel = quarantine_rel(_undo_tag(run.plan_id), result["to_rel"])
        src, dst = run.path(result["to_rel"]), run.path(qrel, quarantine=True)
        return run.move_entry(entry, src, dst, qrel, "quarantined", identity=result["identity"],
                              blake3_hex=result["blake3"], **guard)
    if kind == "replace":
        return _undo_replace(run, op, result)
    raise _Precondition(f"{op['op']} ops are not reversible")


def _undo_replace(run: _Run, op, result):
    """One journaled, recoverable step: new representative -> undo quarantine, old file -> back. The old file
    is verified intact in quarantine (identity + BLAKE3) before the new one is touched."""
    old_r, new_r = result["old"], result["new"]
    old, new = run.entry(old_r["entry_id"]), run.entry(new_r["entry_id"])
    _expect(old, old_r["to_rel"], "quarantined", old_r["identity"], old_r["blake3"])
    _expect(new, new_r["to_rel"], "active", new_r["identity"], new_r["blake3"])
    back = old_r["from_rel"]
    old_q, new_path, back_path = (run.path(old_r["to_rel"], quarantine=True), run.path(new_r["to_rel"]),
                                  run.path(back))
    undo_qrel = quarantine_rel(_undo_tag(run.plan_id), new_r["to_rel"])
    undo_q = run.path(undo_qrel, quarantine=True)
    if rel_key(back) != rel_key(new_r["to_rel"]):
        run.db_free(back, old["id"])
        run.fs_free(back_path)
    run.fs_free(undo_q)
    status, _ = _probe(old_q, old_r["identity"], old_r["blake3"])
    if status != "ok":
        raise _Precondition(f"The replaced file is no longer intact in quarantine ({status}); nothing changed")
    new_ident = run.pin_entry(new, new_path, new_r["identity"])
    guard_op = [op["id"], "done"]
    done = {"guard_op": guard_op,
            "guard_entries": [[new["id"], "active", new["rel_path"]], [old["id"], "quarantined", old["rel_path"]]],
            "entries": [{"id": new["id"], "set": {"rel_path": undo_qrel, "state": "quarantined"}},
                        {"id": old["id"], "set": {"rel_path": back, "state": "active"}}],
            "op": [op["id"], "rolled_back", None]}
    abort = {"guard_op": guard_op, "op": [op["id"], "done", "Undo skipped: interrupted; nothing changed"]}

    def action(txn):
        run.move(new_path, undo_q, new_ident, new_r["blake3"])
        run.log({"txn": txn, "event": "new_moved"})
        run.move(old_q, back_path, old_r["identity"], old_r["blake3"])
        return None

    def on_error(exc):
        return {"guard_op": guard_op, "op": [op["id"], "done", f"Undo skipped: {exc}"]}

    intent = {"op_id": op["id"], "new_id": new["id"], "old_id": old["id"], "new_path": str(new_path),
              "undo_q": str(undo_q), "undo_qrel": undo_qrel, "old_q": str(old_q), "old_qrel": old["rel_path"],
              "back": str(back_path), "back_rel": back, "new_identity": new_ident, "new_blake3": new_r["blake3"],
              "old_identity": old_r["identity"], "old_blake3": old_r["blake3"]}
    return run.step("replace_undo", intent, action, done, abort, on_error)


def undo_plan(conn, plan_id, ctx, settings) -> dict:
    """Reverse the plan's completed reversible ops in reverse seq order (job kind ``archive_undo``)."""
    plan = conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
    if plan is None:
        raise KeyError(plan_id)
    archive_id = plan["archive_id"]
    with _archive_lock(archive_id), _durable(conn):
        actx = _archive(conn, archive_id, settings)
        with _open_journal(settings, actx) as journal:
            _require_resolved(_recover_locked(conn, actx, journal, settings))
            plan = conn.execute("SELECT * FROM archive_sync_plans WHERE id=?", (plan_id,)).fetchone()
            if plan["state"] not in ("completed", "failed", "interrupted"):
                raise SyncRefused(f"Plan {plan_id} is {plan['state']}; only an executed plan can be undone")
            if conn.execute("SELECT 1 FROM archive_sync_plans WHERE archive_id=? AND state='running'",
                            (archive_id,)).fetchone():
                raise SyncRefused("Another plan is running for this archive")
            run = _Run(conn, ctx, settings, actx, journal, plan_id)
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
                        except SyncRefused:
                            raise
                        except _Precondition as exc:
                            ok, reason = False, str(exc)
                            if exc.entry_id and exc.entry_state:
                                _apply(conn, {"entries": [{"id": exc.entry_id, "set": {"state": exc.entry_state}}]})
                        except (OSError, SafetyError, ValueError, KeyError, TypeError) as exc:
                            run.require_root()
                            run.guard_open(exc)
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
    with _archive_lock(archive_id), _durable(conn):
        actx = _archive(conn, archive_id, settings)
        with _open_journal(settings, actx) as journal:
            _require_resolved(_recover_locked(conn, actx, journal, settings))
            run = _Run(conn, None, settings, actx, journal)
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
                run.guard_open(exc)
                return {"status": "failed", "entry_id": entry_id, "error": str(exc)}
            if not ok:
                return {"status": "conflict" if "already exists" in (reason or "") else "failed",
                        "entry_id": entry_id, "error": reason}
            return {"status": "restored", "entry_id": entry_id, "rel_path": target_rel}


# -------------------------------------------------------------------------------------------- recovery
def _empty_report(archive_id):
    return {"archive_id": archive_id, "offline": False, "interrupted_plans": [], "reconciled": [], "conflicts": [],
            "stages_removed": [], "uncertain": [], "unresolved": 0, "pending": [], "ignored": 0, "error": None}


def recover(conn, archive_id, settings) -> dict:
    """Reconcile unfinished journal steps of one archive with reality (identity + BLAKE3); mark stale running
    plans interrupted. Safe at startup and before every execute/undo/restore (they call it themselves).

    ``result["unresolved"]`` > 0 means journaled steps could not be resolved (archive offline, files locked or
    unreadable, journal unreadable or corrupt): nothing may be planned or executed for the archive until a
    later ``recover`` resolves them."""
    with _archive_lock(archive_id):
        return _recover_archive_locked(conn, archive_id, settings)


def _recover_archive_locked(conn, archive_id, settings):
    row = conn.execute("SELECT * FROM managed_archives WHERE id=?", (archive_id,)).fetchone()
    if row is None:
        raise KeyError(archive_id)
    with _durable(conn):
        stale = _mark_interrupted(conn, archive_id)
        try:
            actx = _archive(conn, archive_id, settings)
        except SyncRefused as exc:
            report = _empty_report(archive_id)
            report.update(offline=True, error=str(exc), interrupted_plans=stale)
            _count_offline(conn, row, settings, report)
            return report
        try:
            with _open_journal(settings, actx) as journal:
                report = _recover_locked(conn, actx, journal, settings)
                if not report["unresolved"]:
                    _revalidate_recent(conn, actx, report)
        except (OSError, SafetyError, SyncRefused) as exc:
            report = _empty_report(archive_id)
            report.update(unresolved=max(1, report["unresolved"]), error=f"Archive journal unreadable: {exc}")
        report["interrupted_plans"] = stale + report["interrupted_plans"]
        return report


def _previous_location(conn, actx, entry):
    """A rename can be lost on the archive drive after its DB commit survived elsewhere."""
    identity = _identity(entry)
    if identity is None:
        return None
    entry_id = entry["id"]
    records = conn.execute("""
        SELECT o.result_json,o.status,p.id AS plan_id FROM archive_sync_ops o
        JOIN archive_sync_plans p ON p.id=o.plan_id
        WHERE p.archive_id=? AND o.status IN ('done','rolled_back') AND o.result_json IS NOT NULL
          AND (json_extract(o.result_json,'$.entry_id')=? OR json_extract(o.result_json,'$.old.entry_id')=?
               OR json_extract(o.result_json,'$.new.entry_id')=?)
        ORDER BY o.updated_at DESC,o.id DESC
    """, (actx.row["id"], entry_id, entry_id, entry_id))
    for record in records:
        result = json.loads(record["result_json"])
        undo = record["status"] == "rolled_back"
        if result["kind"] == "move":
            previous, recorded = result["from_rel"], result["to_rel"]
            if undo:
                previous, recorded = recorded, previous
        elif result["kind"] == "replace" and result["old"]["entry_id"] == entry_id:
            previous, recorded = result["old"]["from_rel"], result["old"]["to_rel"]
            if undo:
                previous, recorded = recorded, previous
        elif undo and result["kind"] in ("copy", "replace"):
            previous = result["to_rel"] if result["kind"] == "copy" else result["new"]["to_rel"]
            recorded = quarantine_rel(_undo_tag(record["plan_id"]), previous)
        else:
            continue
        current_key = rel_key(entry["rel_path"])
        if rel_key(recorded) != current_key:
            if rel_key(previous) != current_key or not _is_quarantine(recorded) or entry["state"] != "active":
                continue
            previous = recorded
        previous_path = actx.root / _rel(previous)
        if any(is_within(previous_path, root) for root in actx.forbidden):
            continue
        status, _ = _probe(previous_path, identity, entry["blake3"])
        if status == "ok":
            return previous
        if status == "error":
            raise _Unresolved(f"Cannot check previous archive location {previous}")
    return None


def _revalidate_recent(conn, actx, report):
    """Check ownership recorded since the start of the latest executed plan, including later restores."""
    from .planner import check_entry
    latest = conn.execute(
        """SELECT executed_at,id FROM archive_sync_plans WHERE archive_id=? AND executed_at IS NOT NULL
           ORDER BY executed_at DESC,id DESC LIMIT 1""", (actx.row["id"],),
    ).fetchone()
    cutoff = latest[0] if latest else ""
    last_id = 0
    quarantine_errors = 0
    while True:
        entries = conn.execute(
            """SELECT * FROM archive_entries WHERE archive_id=? AND updated_at>=?
               AND state IN ('active','quarantined') AND id>? ORDER BY id LIMIT 128""",
            (actx.row["id"], cutoff, last_id),
        ).fetchall()
        if not entries:
            break
        last_id = entries[-1]["id"]
        changes = []
        recovered_location = False
        with pinned_tree(actx.root, root_identity=actx.root_identity):
            for entry in entries:
                status, *_ = check_entry(actx.root, entry, _NoCtx(), verify=False, mtime=True, cache={})
                if status == "ok":
                    continue
                try:
                    previous = _previous_location(conn, actx, entry) if status == "missing" else None
                except _Unresolved as exc:
                    report["unresolved"] += 1
                    report["pending"].append({"entry_id": entry["id"], "reason": str(exc)})
                    continue
                if previous:
                    occupied = conn.execute(
                        "SELECT 1 FROM archive_entries WHERE archive_id=? AND rel_key=? AND id<>?",
                        (actx.row["id"], rel_key(previous), entry["id"]),
                    ).fetchone()
                    if occupied:
                        report["unresolved"] += 1
                        report["pending"].append({"entry_id": entry["id"], "path": previous,
                                                  "reason": "Verified previous location has another owner record"})
                        continue
                    state = "quarantined" if _is_quarantine(previous) else "active"
                    changes.append((state, previous, rel_key(previous), entry["id"], entry["state"], entry["rel_path"]))
                    status = "verified previous location recovered"
                    recovered_location = True
                elif entry["state"] == "quarantined":
                    quarantine_errors += 1
                else:
                    state = {"missing": "missing", "modified": "modified"}.get(status, "conflict")
                    changes.append((state, entry["rel_path"], entry["rel_key"],
                                    entry["id"], entry["state"], entry["rel_path"]))
                if len(report["conflicts"]) < _ERRORS_KEPT:
                    report["conflicts"].append({"entry_id": entry["id"], "error": f"Archive recheck: {status}"})
        if changes:
            with transaction(conn):
                conn.executemany(
                    "UPDATE archive_entries SET state=?,rel_path=?,rel_key=? WHERE id=? AND state=? AND rel_path=?",
                    changes,
                )
                conn.execute("UPDATE managed_archives SET status='conflicts',dirty=1 WHERE id=?",
                             (actx.row["id"],))
                conn.execute("UPDATE archive_sync_plans SET state='superseded' WHERE archive_id=? "
                             "AND state='previewed'", (actx.row["id"],))
                if latest and recovered_location:
                    conn.execute("UPDATE archive_sync_plans SET state='interrupted' WHERE id=? AND state='completed'",
                                 (latest["id"],))


    from .managed import _quarantine_health_key

    key = _quarantine_health_key(actx.row["id"])
    with transaction(conn):
        if quarantine_errors:
            conn.execute("INSERT OR REPLACE INTO settings(key,value_json) VALUES (?,?)",
                         (key, json.dumps(quarantine_errors)))
        else:
            conn.execute("DELETE FROM settings WHERE key=?", (key,))


def pending_journal_changes(row, settings):
    """Read-only check for unregister. The caller holds the archive exclusion."""
    if not row["uuid"]:
        return 0
    from ..export.paths import guarded_directory

    path = journal_path(settings, row["uuid"])
    try:
        with guarded_directory(path.parent):
            with open_source_readonly(path) as handle:
                info = os.fstat(handle.fileno())
                if not stat.S_ISREG(info.st_mode) or is_reparse(info) or norm(file_final_path(handle)) != norm(path):
                    raise SafetyError("Archive journal path is unsafe")
                journal = _Journal(handle, row["id"], row["uuid"], _root_identity(row))
                return len(_scan(journal, _empty_report(row["id"]), repair=False))
    except FileNotFoundError:
        return 0


def _count_offline(conn, row, settings, report):
    """Archive offline: count unresolved intents without touching anything (journal read-only)."""
    try:
        uuid = _archive_uuid(conn, row)
        path = journal_path(settings, uuid)
        if not path.exists():
            return
        with _open_journal(settings, row["id"], uuid, _root_identity(row)) as journal:
            pending = _scan(journal, report)
        report["unresolved"] = len(pending)
        report["pending"] = [{"txn": t, "kind": r["intent"].get("kind"), "op_id": r["intent"].get("op_id")}
                             for t, r in pending.items()]
    except (OSError, SafetyError, SyncRefused, ValueError) as exc:
        report["unresolved"] = max(1, report["unresolved"])
        report["error"] = f"{report['error']}; journal unreadable: {exc}"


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


def _scan(journal, report, *, repair=True) -> dict[str, dict]:
    """Uncommitted steps bound to this registration (uuid + root identity); foreign records are counted."""
    pending: dict[str, dict] = {}
    for event in journal.records(repair=repair):
        if not journal.bound(event):
            report["ignored"] += 1
            continue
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
    return pending


class _Unresolved(Exception):
    """The step's outcome cannot be determined now (file locked / unreadable); keep the intent."""


def _recover_locked(conn, actx: _Ctx, journal, settings):
    report = _empty_report(actx.row["id"])
    report["interrupted_plans"] = _mark_interrupted(conn, actx.row["id"])
    try:
        pending = _scan(journal, report)
    except _JournalCorrupt as exc:
        report.update(unresolved=1, error=str(exc))
        return report
    except OSError as exc:
        report.update(unresolved=1, error=f"Archive journal unreadable: {exc}")
        return report
    if not pending:
        return report
    run = _Run(conn, None, settings, actx, journal)
    for txn, records in pending.items():
        intent = records["intent"]
        run.plan_id = intent.get("plan_id")
        if "stage_blocked" in records:     # outcome already in the DB; only a leftover staging file remains
            _recover_stage(run, txn, intent, records["stage_blocked"], report, journal)
            continue
        uncertain_before = len(report["uncertain"])
        try:
            outcome, effect = _reconcile(run, intent, records, report)
        except _Unresolved as exc:
            report["unresolved"] += 1
            report["pending"].append({"txn": txn, "kind": intent.get("kind"), "op_id": intent.get("op_id"),
                                      "reason": str(exc)})
            continue
        except OSError as exc:
            report["unresolved"] += 1
            report["pending"].append({"txn": txn, "kind": intent.get("kind"), "op_id": intent.get("op_id"),
                                      "reason": str(exc)})
            continue
        except (SafetyError, ValueError, KeyError, TypeError) as exc:
            outcome, effect = "conflict", _conflict(intent, f"Recovery could not verify the step: {exc}")
        try:
            applied = _apply(conn, effect)
            if applied == "stale":
                _apply(conn, _stale_effect(effect or {}, f"Recovered step ({outcome}) no longer matches the database"))
                outcome = "conflict"
        except (sqlite3.Error, SafetyError) as exc:
            report["unresolved"] += 1
            report["pending"].append({"txn": txn, "kind": intent.get("kind"), "op_id": intent.get("op_id"),
                                      "reason": f"database: {exc}"})
            continue
        if outcome == "conflict":
            report["conflicts"].append({"txn": txn, "kind": intent.get("kind"), "op_id": intent.get("op_id"),
                                        "entry_id": intent.get("entry_id"),
                                        "error": ((effect or {}).get("op") or [None, None, "conflict"])[2]})
        else:
            report["reconciled"].append({"txn": txn, "kind": intent.get("kind"), "op_id": intent.get("op_id"),
                                         "outcome": outcome})
        journal.write({"txn": txn, "event": "recovered", "outcome": outcome})
        blocked = report["uncertain"][uncertain_before:]
        if blocked:                        # M3: keep the intent open until the staging file is gone
            journal.write({"txn": txn, "event": "stage_blocked", "outcome": outcome, "stage": blocked[0]["path"],
                           "identity": blocked[0].get("identity")})
            report["unresolved"] += 1
            report["pending"].append({"txn": txn, "kind": intent.get("kind"), "op_id": intent.get("op_id"),
                                      "path": blocked[0]["path"], "reason": blocked[0]["reason"]})
            continue
        journal.write({"txn": txn, "event": "committed", "outcome": outcome})
    if report["conflicts"]:
        with transaction(conn):
            conn.execute("UPDATE managed_archives SET status='conflicts' WHERE id=?", (actx.row["id"],))
    return report


def _conflict(intent, message):
    abort = intent.get("abort_effect") or {}
    effect = {"guard_op": abort.get("guard_op"), "op": [abort["op"][0], abort["op"][1], message] if abort.get("op") else None}
    ids = [intent[k] for k in ("entry_id", "new_id", "old_id") if intent.get(k)]
    if ids:
        effect["entries"] = [{"id": i, "set": {"state": "conflict"}} for i in ids]
    return effect


def _probes(*checks):
    """Probe several (path, identity, digest); any unreadable location makes the step unresolved."""
    out = []
    for path, identity, digest in checks:
        status = _probe(path, identity, digest)[0]
        if status == "error":
            raise _Unresolved(f"Cannot examine {path} (locked, access denied or device error)")
        out.append(status == "ok")
    return out


def _require_known_stage(run, intent, records):
    if "publishing" not in records or "publish_refused" in records or "stage_cleanup" in records:
        return
    staged = records.get("staged", {})
    path = Path(staged["stage"])
    run.inside(path)
    digest = intent.get("new_blake3", intent.get("blake3"))
    if not _probes((path, staged.get("identity"), digest))[0]:
        raise _Unresolved("The verified staging file could not be located at its staging or approved path")


def _reconcile(run: _Run, intent, records, report):
    kind = intent.get("kind")
    done, abort = intent.get("done_effect"), intent.get("abort_effect")
    if not run.root_intact():
        raise _Unresolved("Archive root unavailable")
    if "done" in records:              # the file change completed and was verified: record it
        effect = records["done"].get("effect")
        if effect is None and "effect" not in records["done"]:
            effect = _fill(done, records["done"].get("identity"))
        if effect and _present(run.conn, effect):
            return "completed", effect
        # A journal and the archive may be on different drives. If the DB
        # has yet to record this change, confirm the file outcome again.
    if "failed" in records and "effect" in records["failed"]:
        return "failed", records["failed"]["effect"]
    if kind == "move":
        src, dst = Path(intent["src"]), Path(intent["dst"])
        for path in (src, dst):
            run.inside(path)
        identity, digest = intent.get("identity"), intent.get("blake3")
        at_dst, at_src = _probes((dst, identity, digest), (src, identity, digest))
        if at_dst:
            return "completed", _fill(done, identity)
        if at_src:
            return "rolled_back", abort
        return "conflict", _conflict(intent, f"Recovery found the file neither at {src} nor at {dst}")
    if kind == "copy":
        target = Path(intent["target"])
        run.inside(target)
        staged = records.get("staged")
        if staged and _probes((target, staged.get("identity"), intent.get("blake3")))[0]:
            return "completed", _fill(done, staged["identity"])
        _require_known_stage(run, intent, records)
        _drop_stage(run, records, report)
        return "rolled_back", abort
    if kind == "replace":
        old, target, qpath = Path(intent["old"]), Path(intent["target"]), Path(intent["qpath"])
        for path in (old, target, qpath):
            run.inside(path)
        identity, digest = intent.get("identity"), intent.get("blake3")
        staged = records.get("staged")
        new_ok = bool(staged) and _probes((target, staged.get("identity"), intent.get("new_blake3")))[0]
        in_q, at_old = _probes((qpath, identity, digest), (old, identity, digest))
        if new_ok and in_q and not at_old:
            return "completed", _fill(done, staged["identity"])
        if new_ok:
            raise _Unresolved("The new copy arrived but the replaced file's location cannot be confirmed")
        _require_known_stage(run, intent, records)
        if at_old and not in_q:
            _drop_stage(run, records, report)
            return "rolled_back", abort
        if in_q and not os.path.lexists(old):
            run.move(qpath, old, identity, digest)
            _drop_stage(run, records, report)
            return "rolled_back", abort
        if in_q and not at_old:
            stage = records.get("staged")
            if stage:
                report["uncertain"].append({"path": stage["stage"], "identity": stage["identity"],
                                            "reason": "Replacement stage retained while the original path is occupied"})
            effect = _conflict(intent, f"Replace interrupted; both copies kept. The old file is in quarantine at "
                                       f"{qpath} and its original path is occupied")
            effect["entries"] = [{"id": intent["entry_id"], "set": {"rel_path": intent["qrel"], "state": "conflict"}}]
            return "conflict", effect
        raise _Unresolved("Recovery could not locate the replaced file unambiguously")
    if kind == "replace_undo":
        new_path, undo_q, old_q, back = (Path(intent[k]) for k in ("new_path", "undo_q", "old_q", "back"))
        for path in (new_path, undo_q, old_q, back):
            run.inside(path)
        n_id, n_b3 = intent.get("new_identity"), intent.get("new_blake3")
        o_id, o_b3 = intent.get("old_identity"), intent.get("old_blake3")
        new_home, new_q, old_home, old_in_q = _probes((new_path, n_id, n_b3), (undo_q, n_id, n_b3),
                                                      (back, o_id, o_b3), (old_q, o_id, o_b3))
        if new_q and old_home and not (new_home or old_in_q):
            return "completed", done
        if new_home and old_in_q and not (new_q or old_home):
            return "rolled_back", abort
        if new_q and old_in_q and not os.path.lexists(new_path):
            run.move(undo_q, new_path, n_id, n_b3)
            return "rolled_back", abort
        if new_home == new_q or old_home == old_in_q:
            raise _Unresolved("Undo could not locate both representatives unambiguously")
        effect = {"guard_op": (abort or {}).get("guard_op"),
                  "op": [intent["op_id"], "done", "Undo interrupted; files left where recovery found them, "
                                                  "run verify"] if intent.get("op_id") else None,
                  "entries": [{"id": intent["new_id"], "set": {"state": "conflict"}},
                              {"id": intent["old_id"], "set": {"state": "conflict"}}]}
        if new_q:
            effect["entries"][0]["set"]["rel_path"] = intent["undo_qrel"]
        if old_home:
            effect["entries"][1]["set"]["rel_path"] = intent["back_rel"]
        return "conflict", effect
    return "conflict", _conflict(intent, f"Unknown journal step {kind!r}")


_STAGE_UNKNOWN = ("staging file of unknown identity; left in place (never deleted without identity proof) - "
                  "remove it by hand once you have checked it")
_STAGE_KEPT = "staging file changed, locked or could not be removed; left in place"


def _drop_stage(run, records, report):
    """Remove the step's own staging file, only with identity proof. A stage that stays (unknown identity,
    changed, locked, removal failed) is listed in ``report['uncertain']`` with its path and keeps the step
    unresolved (M3)."""
    staged, stage = records.get("staged"), records.get("stage")
    if staged:
        # Only record safe cleanup after the held stage has been distinguished from
        # a published copy. A crash after removal can then replay the rollback.
        txn = records["intent"]["txn"]
        run.durable_log({"txn": txn, "event": "stage_cleanup", "stage": staged["stage"]})
        if run.remove_stage(staged["stage"], staged.get("identity")):
            report["stages_removed"].append(staged["stage"])
        elif _exists(staged["stage"]):
            report["uncertain"].append({"path": staged["stage"], "identity": staged.get("identity"),
                                        "reason": _STAGE_KEPT})
    elif stage and _exists(stage["stage"]):
        report["uncertain"].append({"path": stage["stage"], "identity": None, "reason": _STAGE_UNKNOWN})


def _recover_stage(run, txn, intent, blocked, report, journal):
    """A step whose DB outcome is recorded but whose staging file could not be removed: retire it once the
    file is gone (removed here only through an identity-verified handle) and otherwise keep it unresolved."""
    path, identity = blocked.get("stage"), blocked.get("identity")
    entry = {"txn": txn, "kind": intent.get("kind"), "op_id": intent.get("op_id"), "path": path}
    if not run.root_intact():
        report["unresolved"] += 1
        report["pending"].append(entry | {"reason": "Archive root unavailable"})
        return
    try:
        removed = bool(path and identity and run.remove_stage(path, identity))
    except SafetyError:
        removed = False
    if removed:
        report["stages_removed"].append(path)
    elif path and _exists(path):
        reason = _STAGE_KEPT if identity else _STAGE_UNKNOWN
        report["uncertain"].append({"path": path, "identity": identity, "reason": reason})
        report["unresolved"] += 1
        report["pending"].append(entry | {"reason": reason})
        return
    journal.write({"txn": txn, "event": "committed", "outcome": blocked.get("outcome") or "stage_removed"})
    report["reconciled"].append({"txn": txn, "kind": intent.get("kind"), "op_id": intent.get("op_id"),
                                 "outcome": "stage_removed"})


# ------------------------------------------------------------------------------------------------- jobs
@register("archive_sync")
def _job_sync(ctx):
    params = ctx.params
    approval = {k: params.get(k) for k in ("token", "op_ids", "state_digest")}
    with closing(connect(ctx.db_path)) as conn:
        plan = conn.execute("SELECT archive_id FROM archive_sync_plans WHERE id=?", (int(params["plan_id"]),)).fetchone()
        if plan is not None and params.get("archive_id") is not None and plan[0] != int(params["archive_id"]):
            raise SyncRefused("The plan does not belong to the approved archive")
        result = execute_plan(conn, int(params["plan_id"]), ctx, get_settings(), approval)
    ctx.log("info", "Archive sync finished", plan_id=result["plan_id"], state=result["state"],
            done=result["done"], failed=result["failed"])


@register("archive_undo")
def _job_undo(ctx):
    with closing(connect(ctx.db_path)) as conn:
        result = undo_plan(conn, int(ctx.params["plan_id"]), ctx, get_settings())
    ctx.log("info", "Archive undo finished", plan_id=result["plan_id"], rolled_back=result["rolled_back"],
            skipped=len(result["skipped"]))
