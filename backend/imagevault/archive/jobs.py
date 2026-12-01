"""Verify archived copies from export records or a JSONL export manifest."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
from contextlib import closing, contextmanager
from io import BufferedReader
from pathlib import Path

from blake3 import blake3

from ..api.schemas import ImageQuery
from ..config import get_settings
from ..db.database import connect, transaction, utcnow
from ..export.selection import apply_groups, matching_files, selection_rows
from ..jobs.context import JobCancelled
from ..jobs.registry import register
from ..safety import SafetyError, file_final_path, is_reparse, is_within, norm, open_source_readonly
from ..scanner.identity import pin_chain, pin_file

STATUSES = ("ok", "missing", "changed", "unreadable", "not_consolidated")
_MAX_RECORD = 1024 * 1024


def absolute_path(value, *, directory=False):
    path = Path(value)
    if not path.is_absolute() or ".." in path.parts or (not directory and path == Path(path.anchor)):
        raise ValueError("An absolute path without parent traversal is required")
    if os.name == "nt" and (str(path).startswith(("\\\\?\\", "\\\\.\\")) or ":" in str(path)[2:]):
        raise ValueError("Unsupported Windows path namespace")
    return path


@contextmanager
def _read_pinned(path):
    with pin_chain(path.parent), pin_file(str(path)):
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or is_reparse(info):
            raise SafetyError("File is a link or is not a regular file")
        with open_source_readonly(path) as stream:
            opened = os.fstat(stream.fileno())
            actual = file_final_path(stream)
            if (actual != path or not stat.S_ISREG(opened.st_mode) or is_reparse(opened)
                    or not os.path.samestat(info, opened)):
                raise SafetyError("Opened file differs from the recorded path")
            yield stream, opened


def _verify(root, value, expected, ctx, chunk_size):
    try:
        path = absolute_path(value)
        if not is_within(path, root) or path == root:
            raise SafetyError("Recorded file is outside the destination root")
        with _read_pinned(path) as (stream, original):
            digest = blake3()
            remaining = original.st_size
            while remaining:
                ctx.check()
                chunk = stream.read(min(chunk_size, remaining))
                if not chunk:
                    raise OSError("File ended during verification")
                digest.update(chunk)
                remaining -= len(chunk)
            after = os.fstat(stream.fileno())
            if (stream.read(1) or after.st_mtime_ns != original.st_mtime_ns
                    or not os.path.samestat(after, path.lstat()) or file_final_path(stream) != path):
                raise OSError("File changed during verification")
        actual = digest.hexdigest()
        return ("ok" if actual == expected else "changed"), actual, None
    except FileNotFoundError as exc:
        return "missing", None, str(exc)
    except (OSError, SafetyError, ValueError) as exc:
        return "unreadable", None, str(exc)


def _manifest_records(path, ctx):
    with _read_pinned(absolute_path(path)) as (stream, _):
        # An export manifest may end in an incomplete record after interruption.
        with BufferedReader(stream) as reader:
            while line := reader.readline(_MAX_RECORD + 1):
                ctx.check()
                if len(line) > _MAX_RECORD:
                    raise ValueError("Export manifest record exceeds the size limit")
                try:
                    record = json.loads(line)
                except (ValueError, UnicodeError):
                    if not line.endswith(b"\n"):
                        break
                    raise ValueError("Invalid JSON record in export manifest") from None
                if isinstance(record, dict):
                    yield record


def request_details(conn, params, ctx):
    export_id = params.get("export_id")
    root, manifest = params.get("dest_root"), params.get("manifest_path")
    if export_id is not None:
        export = conn.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone()
        if export is None:
            raise KeyError(export_id)
        if export["dry_run"] or export["state"] == "planned":
            raise ValueError("A planned export has no archive to verify")
        if root and norm(root) != norm(export["dest_root"]):
            raise ValueError("Destination does not match the export")
        root = export["dest_root"]
        if manifest is None and export["manifest_path"]:
            stored = Path(export["manifest_path"])
            if stored.parent == get_settings().manifests_dir and stored.is_file():
                manifest = str(stored)
    if not root and manifest:
        with closing(_manifest_records(manifest, ctx)) as records:
            for record in records:
                if record.get("event") == "run" and isinstance(record.get("dest_root"), str):
                    root = record["dest_root"]
                    break
    if not root:
        raise ValueError("Provide a destination, export ID, or manifest with a destination")
    return absolute_path(root, directory=True), manifest


def _export_records(conn, root, export_id=None):
    ids = conn.execute("SELECT id,dest_root FROM exports WHERE dry_run=0 AND (? IS NULL OR id=?)",
                       (export_id, export_id))
    for key, destination in ids:
        if norm(root) != norm(destination):
            continue
        yield from conn.execute("""
            SELECT id,content_id,dest_path,blake3 FROM export_items
            WHERE export_id=? AND status IN ('verified','skipped_exists','copied') ORDER BY id
        """, (key,))


def _manifest_items(manifest, root, ctx):
    for record in _manifest_records(manifest, ctx):
        if record.get("event") == "run":
            actual_root = record.get("dest_root")
            if not isinstance(actual_root, str) or norm(root) != norm(actual_root):
                raise ValueError("Destination does not match the export manifest")
        if record.get("event") == "verified":
            digest, path = record.get("blake3"), record.get("dest_path")
            if not isinstance(path, str) or not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError("Invalid verified export manifest entry")
            yield None, None, path, digest


def _coverage_gaps(conn, ctx):
    ctx.check()
    interrupted = False

    def check_sql():
        nonlocal interrupted
        try:
            ctx.check()
        except JobCancelled:
            interrupted = True
            return 1
        return 0

    conn.set_progress_handler(check_sql, 10000)
    try:
        matching_files(conn, ImageQuery())
        apply_groups(conn)
    except sqlite3.OperationalError:
        if interrupted:
            raise JobCancelled() from None
        raise
    finally:
        conn.set_progress_handler(None, 0)
    previous = None
    for row in selection_rows(conn):
        ctx.check()
        if row["content_id"] == previous or row["visual_omit"] or row["exact_omit"]:
            continue
        previous = row["content_id"]
        if not conn.execute("SELECT 1 FROM archive_covered WHERE digest=?", (row["blake3"],)).fetchone():
            yield None, previous, None, "not_consolidated", row["blake3"], None, row["path"]


@register("archive_verify")
def run(ctx):
    with closing(connect(ctx.db_path)) as conn:
        root, manifest = request_details(conn, ctx.params, ctx)
        export_id = ctx.params.get("export_id")
        totals = dict.fromkeys(STATUSES, 0)
        verification_id = conn.execute("""
            INSERT INTO archive_verifications(export_id,dest_root,manifest_path,job_id,state,started_at,totals_json)
            VALUES (?,?,?,?,'running',?,?)
        """, (export_id, str(root), manifest, ctx.job_id or None, utcnow(), json.dumps(totals))).lastrowid
        state = "failed"
        chunk_size = max(64 * 1024, min(4 * 1024 * 1024, get_settings().prefs.hash_chunk_bytes))

        # Results are buffered in a TEMP table while read cursors on `conn` are open: upgrading this
        # connection to a write transaction mid-iteration fails with SQLITE_BUSY (stale WAL snapshot once the
        # job runner commits progress from another connection). One transaction publishes them at the end.
        def flush():
            if (conn.execute("SELECT 1 FROM sqlite_temp_master WHERE name='archive_pending'").fetchone()
                    and conn.execute("SELECT 1 FROM temp.archive_pending LIMIT 1").fetchone()):
                with transaction(conn):
                    conn.execute("""
                        INSERT INTO archive_verification_items
                        (verification_id,export_item_id,content_id,dest_path,status,expected_blake3,actual_blake3,detail)
                        SELECT verification_id,export_item_id,content_id,dest_path,status,expected_blake3,actual_blake3,detail
                        FROM temp.archive_pending ORDER BY rowid
                    """)
                    conn.execute("DELETE FROM temp.archive_pending")
                    conn.execute("UPDATE archive_verifications SET totals_json=? WHERE id=?",
                                 (json.dumps(totals), verification_id))

        def add(item):
            conn.execute("INSERT INTO temp.archive_pending VALUES (?,?,?,?,?,?,?,?)", (verification_id, *item))
            totals[item[3]] += 1
            ctx.progress(add_done=1, stage="archive_verify")

        def verify(records):
            for item_id, content_id, path, digest in records:
                ctx.check()
                if not conn.execute("INSERT OR IGNORE INTO archive_seen VALUES (?,?)",
                                    (norm(path), digest)).rowcount:
                    continue
                status, actual, detail = _verify(root, path, digest, ctx, chunk_size)
                if is_within(path, root) and Path(path).is_absolute():
                    conn.execute("INSERT OR IGNORE INTO archive_covered VALUES (?)", (digest,))
                if content_id is None:
                    match = conn.execute("SELECT id FROM contents WHERE blake3=?", (digest,)).fetchone()
                    content_id = match[0] if match else None
                add((item_id, content_id, path, status, digest, actual, detail))

        try:
            conn.execute("PRAGMA temp_store=FILE")
            conn.execute("CREATE TEMP TABLE archive_seen(path TEXT,digest TEXT,PRIMARY KEY(path,digest)) WITHOUT ROWID")
            conn.execute("CREATE TEMP TABLE archive_covered(digest TEXT PRIMARY KEY) WITHOUT ROWID")
            conn.execute("""CREATE TEMP TABLE archive_pending(verification_id, export_item_id, content_id, dest_path,
                            status, expected_blake3, actual_blake3, detail)""")
            with closing(_export_records(conn, root, export_id)) as records:
                verify(records)
            if manifest:
                with closing(_manifest_items(manifest, root, ctx)) as items:
                    verify(items)
            # Other historical exports to the same destination also count as consolidation.
            if export_id is not None:
                for _, _, path, digest in _export_records(conn, root):
                    ctx.check()
                    if is_within(path, root):
                        conn.execute("INSERT OR IGNORE INTO archive_covered VALUES (?)", (digest,))
            for item in _coverage_gaps(conn, ctx):
                add(item)
            ctx.check()
            state = "completed"
        except JobCancelled:
            state = "cancelled"
            raise
        finally:
            flush()
            conn.execute("UPDATE archive_verifications SET state=?,finished_at=?,totals_json=? WHERE id=?",
                         (state, utcnow(), json.dumps(totals), verification_id))
