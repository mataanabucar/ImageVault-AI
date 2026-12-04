"""Sync planning for managed archives (v0.4.0 M2): verify actual state, diff against the desired state, and
store a previewed plan (``archive_sync_plans`` + ``archive_sync_ops``). Planning never changes files; the
only writes are the plan rows and DB bookkeeping of verified entry state (missing / modified / identity).

Ops (executed in ``seq`` order by ``archive.sync``):
  quarantine  active entry no longer eligible (or a second copy of the same content)
  replace     the duplicate representative changed: new content replaces the old entry (old -> quarantine)
  move/rename directory / filename changed (sticky names: only when naming inputs changed)
  restore     eligible again and a quarantined entry exists
  copy        new eligible content, or ``restore missing`` (entry recorded, file absent, source verified)
  conflict    external modification, a link where a file was, an untracked/unknown file at the target, or a
              missing copy whose source is unavailable. No action; ``selected=0``.
Unchanged entries are counted only.
"""
from __future__ import annotations

import json
import os
import secrets
import stat
from contextlib import closing
from pathlib import Path, PurePosixPath

from ..config import get_settings
from ..db.database import connect, transaction, utcnow
from ..export.selection import check_indexed_file
from ..jobs.registry import register
from ..safety import SafetyError, file_final_path, file_identity, is_reparse, norm, open_source_readonly
from .desired import build_desired
from .managed import (ArchiveConflict, active_job, get_archive, library_digest, rel_key, require_online,
                      require_recovered)

OP_ORDER = {"quarantine": 1, "replace": 2, "move": 3, "rename": 3, "restore": 4, "copy": 5, "conflict": 6}
OPS = ("copy", "move", "rename", "replace", "quarantine", "restore", "conflict")
NAMED_OPS = ("copy", "replace", "rename", "move", "restore")
REPLACED_REASON = "replaced by another file \u2014 re-adopt to claim"
_ENTRY_STATE = """CASE a.status WHEN 'ok' THEN 'active' WHEN 'missing' THEN 'missing'
                  WHEN 'modified' THEN 'modified' ELSE 'conflict' END"""
_CHUNK = 500


def _has_mtime_column(conn) -> bool:
    return any(row["name"] == "mtime_ns" for row in conn.execute("PRAGMA table_info(archive_entries)"))


def _hash(handle, ctx, chunk=4 << 20) -> str:
    from blake3 import blake3
    digest = blake3()
    handle.seek(0)
    while True:
        ctx.check()
        block = handle.read(chunk)
        if not block:
            return digest.hexdigest()
        digest.update(block)


def _safe_parents(root: Path, rel: str, cache: dict) -> bool:
    """No directory between the root and the file may be a link/junction (never follow reparse points)."""
    current = root
    for part in PurePosixPath(rel).parts[:-1]:
        current = current / part
        key = norm(current)
        if key not in cache:
            try:
                info = current.lstat()
                cache[key] = not is_reparse(info) and stat.S_ISDIR(info.st_mode)
            except FileNotFoundError:
                cache[key] = True          # absent folder: the file is simply missing
            except OSError:
                cache[key] = False
        if not cache[key]:
            return False
    return True


def check_entry(root: Path, entry, ctx, *, verify: bool, mtime: bool, cache: dict):
    """(status, identity, actual blake3 or None, hashed, mtime_ns or None).

    status: ok | missing | modified | replaced | unsafe. ``replaced`` = a different file (another identity)
    now sits at the entry's path, even with identical bytes: ownership is never transferred silently (B2);
    only an explicit re-adoption can claim it."""
    rel = entry["rel_path"].replace("\\", "/")
    path = root.joinpath(*PurePosixPath(rel).parts)
    if not _safe_parents(root, rel, cache):
        return "unsafe", None, None, False, None
    try:
        info = path.lstat()
    except FileNotFoundError:
        return "missing", None, None, False, None
    except OSError:
        return "unsafe", None, None, False, None
    if is_reparse(info) or not stat.S_ISREG(info.st_mode):
        return "unsafe", None, None, False, None
    try:
        with open_source_readonly(path) as handle:
            opened = os.fstat(handle.fileno())
            if norm(file_final_path(handle)) != norm(path) or not os.path.samestat(info, opened):
                return "unsafe", None, None, False, None
            identity = list(file_identity(handle))
            stored = json.loads(entry["identity_json"]) if entry["identity_json"] else None
            if stored is None or list(stored) != identity:
                return "replaced", identity, None, False, None
            if opened.st_nlink != 1:
                return "unsafe", identity, None, False, None
            if opened.st_size != entry["size"]:
                return "modified", identity, None, False, None
            changed = mtime and (entry["mtime_ns"] is None or entry["mtime_ns"] != opened.st_mtime_ns)
            if not (verify or changed):
                return "ok", identity, None, False, None
            actual = _hash(handle, ctx)
            if actual != entry["blake3"]:
                return "modified", identity, actual, True, None
            return "ok", identity, actual, True, opened.st_mtime_ns
    except FileNotFoundError:
        return "missing", None, None, False, None
    except (OSError, SafetyError):
        return "unsafe", None, None, False, None


def verify_entries(conn, archive, ctx, *, verify: bool = False) -> dict:
    """TEMP arc_actual(entry_id, status, identity_json, actual_blake3, hashed, mtime_ns) for every
    non-quarantined entry."""
    root = Path(archive["root"])
    mtime = _has_mtime_column(conn)
    conn.execute("DROP TABLE IF EXISTS temp.arc_actual")
    conn.execute("""CREATE TEMP TABLE arc_actual(entry_id INTEGER PRIMARY KEY, status TEXT, identity_json TEXT,
                    actual_blake3 TEXT, hashed INTEGER, mtime_ns INTEGER)""")
    total = conn.execute("SELECT count(*) FROM archive_entries WHERE archive_id=? AND state<>'quarantined'",
                         (archive["id"],)).fetchone()[0]
    ctx.progress(0, total, stage="verify")
    cache: dict = {}
    stats = {"checked": 0, "hashed": 0}
    last = 0
    while True:
        rows = conn.execute(f"""SELECT *{'' if mtime else ',NULL AS mtime_ns'} FROM archive_entries
                                WHERE archive_id=? AND state<>'quarantined' AND id>? ORDER BY id LIMIT ?""",
                            (archive["id"], last, _CHUNK)).fetchall()
        if not rows:
            break
        last = rows[-1]["id"]
        out = []
        for entry in rows:
            ctx.check()
            status, identity, actual, hashed, mtime_ns = check_entry(root, entry, ctx, verify=verify, mtime=mtime,
                                                                     cache=cache)
            out.append((entry["id"], status, json.dumps(identity) if identity else None, actual, int(hashed),
                        mtime_ns))
            stats["hashed"] += hashed
            ctx.progress(add_done=1, add_bytes=entry["size"] if hashed else 0, stage="verify")
        conn.executemany("INSERT INTO arc_actual VALUES (?,?,?,?,?,?)", out)
        stats["checked"] += len(out)
    return stats


def _source_ok(row) -> bool:
    return check_indexed_file({"path": row["src_path"], "size": row["file_size"], "mtime_ns": row["mtime_ns"],
                               "source_root": row["source_root"]})


def _parent(rel: str) -> str:
    return str(PurePosixPath(rel.replace("\\", "/")).parent).casefold()


def diff(conn, archive) -> dict:
    """TEMP arc_ops from TEMP arc_desired + arc_actual. Returns summary counters."""
    conn.execute("DROP TABLE IF EXISTS temp.arc_ops")
    conn.execute("""CREATE TEMP TABLE arc_ops(grp INTEGER, op TEXT, content_id INTEGER, entry_id INTEGER,
                    file_id INTEGER, from_rel TEXT, to_rel TEXT, reason TEXT, blake3 TEXT, size INTEGER,
                    selected INTEGER, name_digest TEXT)""")
    conn.execute("DROP TABLE IF EXISTS temp.arc_unchanged")
    conn.execute("CREATE TEMP TABLE arc_unchanged(entry_id INTEGER PRIMARY KEY, name_digest TEXT)")
    summary = dict.fromkeys(OPS, 0) | {"unchanged": 0, "missing": 0, "bytes_to_copy": 0, "bytes_to_quarantine": 0}
    ops: list[tuple] = []

    def add(op, content_id, entry_id, file_id, from_rel, to_rel, reason, blake3, size, name_digest=None):
        # name_digest: the naming-inputs digest the target name stands for; the executor stores it on the
        # entry only when the op succeeds (S5). Conflicts and quarantines carry none.
        ops.append((OP_ORDER[op], op, content_id, entry_id, file_id, from_rel, to_rel, reason, blake3, size,
                    0 if op == "conflict" else 1, name_digest if op in NAMED_OPS else None))
        summary[op] += 1
        if op in ("copy", "replace"):
            summary["bytes_to_copy"] += size or 0
        if op == "quarantine":
            summary["bytes_to_quarantine"] += size or 0

    def flush():
        if ops:
            conn.executemany("INSERT INTO arc_ops VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", ops)
            ops.clear()

    last = -1
    while True:
        rows = conn.execute("""
            SELECT d.*,e.src_path,e.file_size,e.mtime_ns,e.source_root,
                   a.status AS actual,pe.blake3 AS entry_blake3,pe.size AS entry_size,
                   r.rel_path AS replaced_rel,r.blake3 AS replaced_blake3,r.size AS replaced_size
            FROM arc_desired d JOIN arc_elig e ON e.content_id=d.content_id
            LEFT JOIN arc_actual a ON a.entry_id=d.entry_id
            LEFT JOIN archive_entries pe ON pe.id=d.entry_id
            LEFT JOIN archive_entries r ON r.id=d.replaces_entry_id
            WHERE d.content_id>? ORDER BY d.content_id LIMIT ?
        """, (last, _CHUNK)).fetchall()
        if not rows:
            break
        last = rows[-1]["content_id"]
        for d in rows:
            key, target, blocked = d["content_id"], d["rel_path"], d["blocked"]
            digest = d["target_digest"]
            if d["entry_id"] is not None:
                entry_rel = d["entry_rel"]
                if d["actual"] == "ok":
                    if rel_key(target) == rel_key(entry_rel):
                        summary["unchanged"] += 1
                        conn.execute("INSERT OR REPLACE INTO arc_unchanged VALUES (?,?)", (d["entry_id"], digest))
                    elif blocked:
                        add("conflict", key, d["entry_id"], None, entry_rel, target, blocked, d["entry_blake3"], d["entry_size"])
                    elif _parent(target) != _parent(entry_rel):
                        add("move", key, d["entry_id"], None, entry_rel, target, "organization changed",
                            d["entry_blake3"], d["entry_size"], digest)
                    else:
                        add("rename", key, d["entry_id"], None, entry_rel, target, "name changed",
                            d["entry_blake3"], d["entry_size"], digest)
                elif d["actual"] == "missing":
                    summary["missing"] += 1
                    if blocked:
                        add("conflict", key, d["entry_id"], d["file_id"], None, target, blocked, d["blake3"], d["size"])
                    elif _source_ok(d):
                        add("copy", key, d["entry_id"], d["file_id"], None, target, "restore missing", d["blake3"],
                            d["size"], digest)
                    else:
                        add("conflict", key, d["entry_id"], d["file_id"], None, target,
                            "missing; source unavailable or changed", d["blake3"], d["size"])
                elif d["actual"] == "modified":
                    add("conflict", key, d["entry_id"], None, entry_rel, None, "modified externally",
                        d["entry_blake3"], d["entry_size"])
                elif d["actual"] == "replaced":
                    add("conflict", key, d["entry_id"], None, entry_rel, None, REPLACED_REASON,
                        d["entry_blake3"], d["entry_size"])
                else:
                    add("conflict", key, d["entry_id"], None, entry_rel, None, "not a plain file (link or folder)",
                        d["entry_blake3"], d["entry_size"])
            elif d["q_entry_id"] is not None:
                if blocked:
                    add("conflict", key, d["q_entry_id"], d["file_id"], d["q_entry_rel"], target, blocked, d["blake3"], d["size"])
                else:
                    add("restore", key, d["q_entry_id"], d["file_id"], d["q_entry_rel"], target, "eligible again",
                        d["blake3"], d["size"], digest)
            elif d["replaces_entry_id"] is not None:
                if blocked:
                    add("conflict", key, d["replaces_entry_id"], d["file_id"], d["replaced_rel"], target, blocked,
                        d["blake3"], d["size"])
                else:
                    add("replace", key, d["replaces_entry_id"], d["file_id"], d["replaced_rel"], target,
                        "duplicate representative changed", d["blake3"], d["size"], digest)
            elif blocked:
                add("conflict", key, None, d["file_id"], None, target, blocked, d["blake3"], d["size"])
            else:
                add("copy", key, None, d["file_id"], None, target, "new", d["blake3"], d["size"], digest)
        flush()

    # Entries that are not the primary entry of an eligible content (and are not being replaced).
    last = 0
    while True:
        rows = conn.execute("""
            SELECT x.*,a.status AS actual,(x.content_id IN (SELECT content_id FROM arc_desired)) AS wanted
            FROM archive_entries x JOIN arc_actual a ON a.entry_id=x.id
            WHERE x.archive_id=? AND x.id>?
              AND x.id NOT IN (SELECT entry_id FROM arc_desired WHERE entry_id IS NOT NULL)
              AND x.id NOT IN (SELECT replaces_entry_id FROM arc_desired WHERE replaces_entry_id IS NOT NULL)
            ORDER BY x.id LIMIT ?
        """, (archive["id"], last, _CHUNK)).fetchall()
        if not rows:
            break
        last = rows[-1]["id"]
        for x in rows:
            reason = "duplicate copy in archive" if x["wanted"] else "no longer eligible"
            if x["actual"] == "ok":
                add("quarantine", x["content_id"], x["id"], None, x["rel_path"], None, reason, x["blake3"], x["size"])
            elif x["actual"] == "missing":
                summary["missing"] += 1
            elif x["actual"] == "modified":
                add("conflict", x["content_id"], x["id"], None, x["rel_path"], None,
                    f"modified externally ({reason})", x["blake3"], x["size"])
            elif x["actual"] == "replaced":            # never quarantine a file we do not own
                add("conflict", x["content_id"], x["id"], None, x["rel_path"], None,
                    f"{REPLACED_REASON} ({reason})", x["blake3"], x["size"])
            else:
                add("conflict", x["content_id"], x["id"], None, x["rel_path"], None,
                    f"not a plain file (link or folder) ({reason})", x["blake3"], x["size"])
        flush()
    summary["conflicts"] = summary["conflict"]
    summary["bytes_freed_to_quarantine"] = summary["bytes_to_quarantine"]
    return summary


def plan_archive(conn, archive_id: int, ctx, settings=None, *, verify: bool = False) -> int:
    """Build and store a previewed plan; returns the plan id. Older previewed plans become superseded."""
    archive = get_archive(conn, archive_id)
    require_online(archive)
    busy = active_job(conn, archive_id, kinds=("archive_sync", "archive_undo"))
    if busy is not None and busy["id"] != getattr(ctx, "job_id", None):
        raise ArchiveConflict("An archive sync or undo is running for this archive")
    # S1: reconcile interrupted executor steps with reality first; never plan over unresolved intents.
    require_recovered(conn, archive_id, settings or get_settings())
    if conn.execute("SELECT 1 FROM archive_sync_plans WHERE archive_id=? AND state IN ('queued','running')",
                    (archive_id,)).fetchone():
        raise ArchiveConflict("A sync of this archive is queued or running")
    if conn.execute("PRAGMA temp_store").fetchone()[0] != 1:
        conn.execute("PRAGMA temp_store=FILE")
    # Use one snapshot for the inputs, TEMP tables and digest, even when edits occur during verification.
    conn.execute("BEGIN")
    try:
        archive = get_archive(conn, archive_id)
        digest = library_digest(conn, archive)
        checked = verify_entries(conn, archive, ctx, verify=verify)
        ctx.progress(stage="desired")
        ctx.check()
        desired = build_desired(conn, archive, verified=True)
        ctx.check()
        summary = diff(conn, archive)
    except BaseException:
        conn.rollback()
        raise
    else:
        conn.commit()
    summary.update(eligible=desired["eligible"], renumbered=desired["renumbered"], entries_checked=checked["checked"],
                   hashed=checked["hashed"], verify=bool(verify), library_digest=digest)
    actionable = sum(summary[op] for op in OPS if op != "conflict")
    status = "awaiting_review" if actionable else ("conflicts" if summary["conflict"] else "up_to_date")
    now = utcnow()
    with transaction(conn):
        current = get_archive(conn, archive_id)
        if library_digest(conn, current) != digest:
            raise ArchiveConflict("Archive inputs changed while building the preview. Check for changes again.")
        conn.execute("UPDATE archive_sync_plans SET state='superseded' WHERE archive_id=? AND state='previewed'",
                     (archive_id,))
        plan_id = conn.execute("""
            INSERT INTO archive_sync_plans(archive_id,job_id,state,token,state_digest,summary_json,created_at)
            VALUES (?,?,'previewed',?,?,?,?)
        """, (archive_id, getattr(ctx, "job_id", None) or None, secrets.token_urlsafe(24), digest,
              json.dumps(summary), now)).lastrowid
        conn.execute("""
            INSERT INTO archive_sync_ops(plan_id,seq,op,content_id,entry_id,file_id,from_rel,to_rel,reason,blake3,size,
                                         selected,status,name_digest,updated_at)
            SELECT ?,row_number() OVER (ORDER BY grp,coalesce(content_id,0),coalesce(entry_id,0),rowid),op,content_id,
                   entry_id,file_id,from_rel,to_rel,reason,blake3,size,selected,'pending',name_digest,? FROM arc_ops
        """, (plan_id, now))
        # Bookkeeping from verification (DB only): entry state, and the cheap-change mtime of entries whose
        # identity matched the record and whose bytes were just hashed intact. identity_json is NEVER
        # rewritten here (B2): a different file at the path is a conflict until explicitly re-adopted.
        conn.execute(f"""
            UPDATE archive_entries SET
              state=(SELECT {_ENTRY_STATE} FROM arc_actual a WHERE a.entry_id=archive_entries.id),
              updated_at=?
            WHERE archive_id=? AND id IN (SELECT entry_id FROM arc_actual)
              AND state<>(SELECT {_ENTRY_STATE} FROM arc_actual a WHERE a.entry_id=archive_entries.id)
        """, (now, archive_id))
        if _has_mtime_column(conn):
            conn.execute("""
                UPDATE archive_entries SET mtime_ns=(SELECT a.mtime_ns FROM arc_actual a
                                                     WHERE a.entry_id=archive_entries.id)
                WHERE archive_id=? AND id IN (SELECT entry_id FROM arc_actual a WHERE a.status='ok' AND a.hashed=1
                                              AND a.mtime_ns IS NOT NULL)
            """, (archive_id,))
        # Unchanged entries: record the digest their (unchanged) name stands for; desired.py decides whether
        # the name was computed from it or merely kept (``kept:`` prefix), never stamping a digest on a name
        # that was not produced from it (S5).
        conn.execute("""UPDATE archive_entries SET name_digest=(SELECT u.name_digest FROM arc_unchanged u
                        WHERE u.entry_id=archive_entries.id)
                        WHERE id IN (SELECT entry_id FROM arc_unchanged WHERE name_digest IS NOT NULL)
                        AND coalesce(name_digest,'')<>(SELECT u.name_digest FROM arc_unchanged u
                        WHERE u.entry_id=archive_entries.id)""")
        conn.execute(f"""UPDATE managed_archives SET dirty=0,status=?{',last_verified_at=?' if verify else ''}
                         WHERE id=?""", (status, *((now,) if verify else ()), archive_id))
    for table in ("arc_ops", "arc_unchanged", "arc_actual", "arc_desired", "arc_elig", "arc_names", "arc_primary"):
        conn.execute(f"DROP TABLE IF EXISTS temp.{table}")
    ctx.checkpoint({"archive_id": archive_id, "plan_id": plan_id})
    ctx.progress(stage="done", message=f"Plan #{plan_id}")
    return plan_id


@register("archive_plan")
def run(ctx):
    with closing(connect(ctx.db_path)) as conn:
        plan_archive(conn, int(ctx.params["archive_id"]), ctx, get_settings(), verify=bool(ctx.params.get("verify")))
