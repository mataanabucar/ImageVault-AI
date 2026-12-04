"""Adopt an existing folder (typically a past export) as a managed archive (v0.4.0 M2).

``archive_adopt_scan`` is read-only on the destination: it walks the root (never following reparse points,
skipping ``.imagevault-quarantine`` and export staging files), hashes every file (BLAKE3, streamed) and
classifies it against export records / JSONL export journals:

  verified           recorded + hash matches + content known in the library (+ file identity equals the
                     export journal's identity when the journal recorded one)  -> claimable
  missing            recorded, file absent                                    -> claimable ('missing' entry)
  changed            recorded, hash differs                                   -> untracked (never owned)
  untracked          no record (or recorded content unknown to the library)   -> untracked
  matched_untracked  bytes equal a library content but no record, or the recorded identity differs
                                                                              -> claimable
  conflicts          several records disagree for one path, or unreadable     -> untracked

Results go to ``<library>/archives/adopt/<job>.jsonl``. Applying is DB only (no file changes) and claims
NOTHING implicitly (B3): only rows named in ``claim_rel_paths`` or, with ``claim_all_verified``, the verified
and missing rows. Every claimed file is re-verified at apply time through a handle inside a pinned tree.
"""
from __future__ import annotations

import json
import os
import re
import stat
from contextlib import closing
from pathlib import Path, PurePosixPath
from uuid import uuid4

from ..config import get_settings
from ..db.database import connect, transaction, utcnow
from ..export.paths import guarded_directory
from ..safety import assert_app_owned
from ..jobs.registry import register
from .. import safety
from ..safety import (SafetyError, check_managed_file, file_final_path, file_identity, is_reparse, is_within, norm,
                      open_managed_file, open_manifest_file, open_source_readonly, pinned_tree)
from .jobs import _manifest_records, absolute_path
from .managed import (ArchiveConflict, ArchiveError, insert_archive, prepare_options, rel_key, to_rel,
                      validate_archive_root)
from ..organization import QUARANTINE_DIR

CLASSES = ("verified", "missing", "changed", "untracked", "matched_untracked", "conflicts")
_CHUNK = 500
_HEX = re.compile(r"[a-f0-9]{64}")


def results_dir(settings) -> Path:
    return settings.data_dir / "archives" / "adopt"


def _journal(handle, record):
    data = json.dumps(record, ensure_ascii=False).encode("utf-8") + b"\n"
    if handle.write(data) != len(data):
        raise OSError("Incomplete write to adoption results")


# ----------------------------------------------------------------------------- records
def _load_records(conn, ctx, root: Path, export_ids, manifest_paths) -> dict:
    """TEMP arc_rec: what exports / journals say was copied into ``root``."""
    conn.execute("DROP TABLE IF EXISTS temp.arc_rec")
    conn.execute("""CREATE TEMP TABLE arc_rec(rel_key TEXT, rel_path TEXT, blake3 TEXT, size INTEGER,
                    file_id INTEGER, export_item_id INTEGER, export_id INTEGER, origin TEXT,
                    PRIMARY KEY(rel_key, blake3)) WITHOUT ROWID""")
    conn.execute("DROP TABLE IF EXISTS temp.arc_rec_ids")
    conn.execute("""CREATE TEMP TABLE arc_rec_ids(rel_key TEXT, identity_json TEXT,
                    PRIMARY KEY(rel_key, identity_json)) WITHOUT ROWID""")
    stats = {"export_records": 0, "manifest_records": 0, "outside_root": 0, "exports": [], "identities": 0}

    def identity_of(record):
        ident = record.get("identity")
        if (isinstance(ident, list) and len(ident) == 2 and all(isinstance(v, int) for v in ident)):
            return json.dumps(ident)
        return None

    def remember_identity(path, record):
        ident = identity_of(record)
        if ident is None or not is_within(path, root) or norm(path) == norm(root):
            return
        conn.execute("INSERT OR IGNORE INTO arc_rec_ids VALUES (?,?)", (rel_key(to_rel(root, path)), ident))
        stats["identities"] += 1
    if export_ids is None and not manifest_paths:
        export_ids = [row[0] for row in conn.execute("SELECT id,dest_root FROM exports WHERE dry_run=0 ORDER BY id")
                      if norm(row[1]) == norm(root)]
    for export_id in export_ids or []:
        export = conn.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone()
        if export is None:
            raise ArchiveError(f"Export #{export_id} not found")
        stats["exports"].append(export_id)
        # Historical identities from the export's own journal (best effort: a lost journal = unknown).
        if export["manifest_path"]:
            try:
                with closing(_manifest_records(absolute_path(export["manifest_path"]), ctx)) as records:
                    for record in records:
                        if record.get("event") == "verified" and isinstance(record.get("dest_path"), str):
                            remember_identity(record["dest_path"], record)
            except (OSError, ValueError, SafetyError):
                pass
        for item in conn.execute("""SELECT id,file_id,dest_path,blake3,size FROM export_items WHERE export_id=?
                                    AND status IN ('verified','skipped_exists','copied') ORDER BY id""",
                                 (export_id,)).fetchall():
            ctx.check()
            if not is_within(item["dest_path"], root) or norm(item["dest_path"]) == norm(root):
                stats["outside_root"] += 1
                continue
            rel = to_rel(root, item["dest_path"])
            conn.execute("INSERT OR IGNORE INTO arc_rec VALUES (?,?,?,?,?,?,?,'export')",
                         (rel_key(rel), rel, item["blake3"], item["size"], item["file_id"], item["id"], export_id))
            stats["export_records"] += 1
    for manifest in manifest_paths or []:
        export_id = None
        with closing(_manifest_records(absolute_path(manifest), ctx)) as records:
            for record in records:
                if record.get("event") == "run" and isinstance(record.get("export_id"), int):
                    export_id = record["export_id"]
                if record.get("event") != "verified":
                    continue
                path, digest, size = record.get("dest_path"), record.get("blake3"), record.get("size")
                if not isinstance(path, str) or not isinstance(digest, str) or not _HEX.fullmatch(digest):
                    continue
                if not is_within(path, root) or norm(path) == norm(root):
                    stats["outside_root"] += 1
                    continue
                rel = to_rel(root, path)
                remember_identity(path, record)
                item_id = record.get("item_id")
                if isinstance(item_id, int):
                    row = conn.execute("SELECT id,file_id,dest_path FROM export_items WHERE id=?", (item_id,)).fetchone()
                    item_id = row["id"] if row is not None and norm(row["dest_path"]) == norm(path) else None
                else:
                    item_id = None
                file_id = conn.execute("SELECT file_id FROM export_items WHERE id=?", (item_id,)).fetchone()[0] if item_id else None
                conn.execute("INSERT OR IGNORE INTO arc_rec VALUES (?,?,?,?,?,?,?,'manifest')",
                             (rel_key(rel), rel, digest, size if isinstance(size, int) else None, file_id,
                              item_id, export_id))
                stats["manifest_records"] += 1
    return stats


# ----------------------------------------------------------------------------- walk + hash
def _walk(conn, ctx, root: Path) -> dict:
    """TEMP arc_files: every plain file under root (no links followed, quarantine and staging skipped)."""
    conn.execute("DROP TABLE IF EXISTS temp.arc_files")
    conn.execute("""CREATE TEMP TABLE arc_files(rel_key TEXT PRIMARY KEY, rel_path TEXT, size INTEGER, mtime REAL,
                    blake3 TEXT, identity_json TEXT, error TEXT) WITHOUT ROWID""")
    stats = {"files": 0, "bytes": 0, "skipped_links": 0, "skipped_staging": 0}
    stack = [(root, "")]
    batch = []
    while stack:
        directory, prefix = stack.pop()
        ctx.check()
        try:
            with os.scandir(directory) as entries:
                listing = sorted(entries, key=lambda e: e.name)
        except OSError as exc:
            ctx.error(str(directory), "adopt_scan", f"Cannot list folder: {exc}")
            continue
        for entry in listing:
            rel = f"{prefix}{entry.name}"
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            if is_reparse(info):
                stats["skipped_links"] += 1
                continue
            if stat.S_ISDIR(info.st_mode):
                if not prefix and entry.name.casefold() == QUARANTINE_DIR:
                    continue
                stack.append((Path(entry.path), rel + "/"))
            elif stat.S_ISREG(info.st_mode):
                if entry.name.startswith(".ivpart-"):
                    stats["skipped_staging"] += 1
                    continue
                batch.append((rel_key(rel), rel, info.st_size, info.st_mtime))
                stats["files"] += 1
                stats["bytes"] += info.st_size
                if len(batch) >= _CHUNK:
                    conn.executemany("INSERT OR IGNORE INTO arc_files(rel_key,rel_path,size,mtime) VALUES (?,?,?,?)", batch)
                    batch = []
    if batch:
        conn.executemany("INSERT OR IGNORE INTO arc_files(rel_key,rel_path,size,mtime) VALUES (?,?,?,?)", batch)
    return stats


def _hash_file(path: Path, ctx, chunk: int) -> tuple[str, list[int]]:
    from blake3 import blake3
    info = path.lstat()
    if is_reparse(info) or not stat.S_ISREG(info.st_mode):
        raise SafetyError("File is a link or is not a regular file")
    with open_source_readonly(path) as handle:
        opened = os.fstat(handle.fileno())
        if norm(file_final_path(handle)) != norm(path) or not os.path.samestat(info, opened):
            raise SafetyError("Opened file differs from the listed path")
        identity = list(file_identity(handle))
        digest = blake3()
        while True:
            ctx.check()
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
            ctx.progress(add_bytes=len(block))
        return digest.hexdigest(), identity


def _hash_all(conn, ctx, root: Path, settings, total: int) -> None:
    chunk = max(64 * 1024, min(8 * 1024 * 1024, settings.prefs.hash_chunk_bytes))
    ctx.progress(0, total, stage="hash")
    last = ""
    while True:
        rows = conn.execute("SELECT rel_key,rel_path FROM arc_files WHERE rel_key>? ORDER BY rel_key LIMIT ?",
                            (last, _CHUNK)).fetchall()
        if not rows:
            return
        last = rows[-1]["rel_key"]
        out = []
        for row in rows:
            path = root.joinpath(*PurePosixPath(row["rel_path"]).parts)
            try:
                digest, identity = _hash_file(path, ctx, chunk)
                out.append((digest, json.dumps(identity), None, row["rel_key"]))
            except (OSError, SafetyError) as exc:
                out.append((None, None, str(exc) or type(exc).__name__, row["rel_key"]))
            ctx.progress(add_done=1, stage="hash")
        conn.executemany("UPDATE arc_files SET blake3=?,identity_json=?,error=? WHERE rel_key=?", out)


# ----------------------------------------------------------------------------- classification
def _content(conn, digest):
    if not digest:
        return None
    row = conn.execute("SELECT id FROM contents WHERE blake3=?", (digest,)).fetchone()
    return row[0] if row else None


def _classify(conn, ctx, out) -> dict:
    totals = dict.fromkeys(CLASSES, 0) | {"unreadable": 0}
    claimed_content: set[int] = set()     # one entry per content: first path (rel_key order) wins

    def emit(cls, item):
        totals[cls] += 1
        _journal(out, {"kind": "item", "class": cls, **item})

    last = ""
    while True:
        files = conn.execute("SELECT * FROM arc_files WHERE rel_key>? ORDER BY rel_key LIMIT ?",
                             (last, _CHUNK)).fetchall()
        if not files:
            break
        last = files[-1]["rel_key"]
        for f in files:
            ctx.check()
            recs = conn.execute("SELECT * FROM arc_rec WHERE rel_key=? ORDER BY origin,export_id", (f["rel_key"],)).fetchall()
            base = {"rel_path": f["rel_path"], "size": f["size"], "mtime": f["mtime"], "blake3": f["blake3"],
                    "identity": json.loads(f["identity_json"]) if f["identity_json"] else None}
            if f["error"]:
                totals["unreadable"] += 1
                emit("conflicts", base | {"reason": "unreadable", "detail": f["error"]})
                continue
            content = _content(conn, f["blake3"])
            if len({r["blake3"] for r in recs}) > 1:
                emit("conflicts", base | {"reason": "multiple records disagree for this path",
                                          "expected": sorted({r["blake3"] for r in recs}), "content_id": content})
                continue
            if recs:
                rec = recs[0]
                record = {"expected_blake3": rec["blake3"], "export_id": rec["export_id"],
                          "export_item_id": rec["export_item_id"], "file_id": rec["file_id"], "record": rec["origin"]}
                known = [json.loads(r[0]) for r in conn.execute(
                    "SELECT identity_json FROM arc_rec_ids WHERE rel_key=?", (f["rel_key"],))]
                if f["blake3"] != rec["blake3"]:
                    emit("changed", base | record | {"content_id": content})
                elif content is None:
                    emit("untracked", base | record | {"reason": "recorded content is not in this library"})
                elif known and base["identity"] not in known:
                    emit("matched_untracked", base | record | {
                        "content_id": content, "reason": "bytes match the export record but it is a different "
                                                         "file than the one exported (replaced or copied back)"})
                elif content in claimed_content:
                    emit("matched_untracked", base | record | {"content_id": content,
                                                                "reason": "another copy of this content is adopted"})
                else:
                    claimed_content.add(content)
                    emit("verified", base | record | {"content_id": content, "identity_verified": bool(known)})
                continue
            if content is not None:
                emit("matched_untracked", base | {"content_id": content,
                                                  "reason": "no record; bytes equal a library image"})
            else:
                emit("untracked", base)
    # Records whose file is absent.
    last_key, last_hash = "", ""
    while True:
        recs = conn.execute("""SELECT r.* FROM arc_rec r WHERE (r.rel_key,r.blake3)>(?,?)
                               AND NOT EXISTS (SELECT 1 FROM arc_files f WHERE f.rel_key=r.rel_key)
                               ORDER BY r.rel_key,r.blake3 LIMIT ?""", (last_key, last_hash, _CHUNK)).fetchall()
        if not recs:
            break
        last_key, last_hash = recs[-1]["rel_key"], recs[-1]["blake3"]
        for rec in recs:
            content = _content(conn, rec["blake3"])
            adoptable = content is not None and content not in claimed_content
            if adoptable:
                claimed_content.add(content)
            emit("missing", {"rel_path": rec["rel_path"], "size": rec["size"], "expected_blake3": rec["blake3"],
                             "content_id": content, "export_id": rec["export_id"],
                             "export_item_id": rec["export_item_id"], "file_id": rec["file_id"],
                             "record": rec["origin"], "adoptable": adoptable,
                             "reason": None if adoptable else ("content not in library" if content is None
                                                               else "content present elsewhere in the folder")})
    return totals


def scan(conn, ctx, settings, params) -> Path:
    root_text = params.get("root")
    if not root_text:
        raise ArchiveError("root is required")
    root, identity = validate_archive_root(conn, absolute_path(root_text, directory=True), settings)
    if conn.execute("PRAGMA temp_store").fetchone()[0] != 1:
        conn.execute("PRAGMA temp_store=FILE")
    ctx.progress(stage="records")
    records = _load_records(conn, ctx, root, params.get("export_ids"), params.get("manifest_paths"))
    ctx.progress(stage="walk")
    walk = _walk(conn, ctx, root)
    _hash_all(conn, ctx, root, settings, walk["files"])
    directory = results_dir(settings)
    assert_app_owned(directory, settings.data_dir)
    path = directory / f"adopt-{ctx.job_id or 0}-{uuid4().hex}.jsonl"
    with guarded_directory(directory, create=True), open_manifest_file(path, append=False) as out:
        _journal(out, {"kind": "header", "root": str(root), "root_identity": identity, "name": params.get("name"),
                       "export_ids": records["exports"], "manifest_paths": params.get("manifest_paths") or [],
                       "created_at": utcnow()})
        ctx.progress(stage="classify")
        totals = _classify(conn, ctx, out)
        totals |= {k: walk[k] for k in ("files", "bytes", "skipped_links", "skipped_staging")}
        totals |= {k: records[k] for k in ("export_records", "manifest_records", "outside_root")}
        _journal(out, {"kind": "totals", "totals": totals})
        out.flush()
        os.fsync(out.fileno())
    for table in ("arc_rec", "arc_rec_ids", "arc_files"):
        conn.execute(f"DROP TABLE IF EXISTS temp.{table}")
    ctx.checkpoint({"result_path": str(path), "root": str(root)})
    ctx.progress(stage="done", message=f"{totals['verified']} verified, {totals['untracked'] + totals['matched_untracked']} untracked")
    return path


@register("archive_adopt_scan")
def run(ctx):
    settings = get_settings()
    with closing(connect(ctx.db_path)) as conn:
        scan(conn, ctx, settings, ctx.params)


# ----------------------------------------------------------------------------- results + apply
def result_path(conn, job_id: int, settings) -> Path:
    job = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
    if job is None or job["kind"] != "archive_adopt_scan":
        raise KeyError(job_id)
    if job["state"] != "completed":
        raise ArchiveConflict(f"The adoption scan is {job['state']}")
    checkpoint = json.loads(job["checkpoint_json"] or "{}")
    path = Path(checkpoint.get("result_path") or "")
    if path.parent != results_dir(settings) or path.suffix != ".jsonl" or not path.is_file():
        raise ArchiveConflict("The adoption scan results are not available")
    return path


def read_results(path: Path):
    with open(path, "rb") as stream:
        for line in stream:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                yield record


def summarize(path: Path, *, limit: int = 1000, offset: int = 0, only: str | None = None) -> dict:
    out = {cls: [] for cls in CLASSES}
    header, totals = {}, {}
    seen = dict.fromkeys(CLASSES, 0)
    for record in read_results(path):
        kind = record.get("kind")
        if kind == "header":
            header = record
        elif kind == "totals":
            totals = record.get("totals", {})
        elif kind == "item" and record.get("class") in out:
            cls = record["class"]
            if only and cls != only:
                continue
            index = seen[cls]
            seen[cls] += 1
            if offset <= index < offset + limit:
                out[cls].append({k: v for k, v in record.items() if k not in ("kind", "class")})
    return {"root": header.get("root"), "name": header.get("name"), "export_ids": header.get("export_ids", []),
            "manifest_paths": header.get("manifest_paths", []), **out, "totals": totals,
            "limit": limit, "offset": offset}


def apply(conn, job_id: int, settings, **options) -> tuple[int, dict]:
    """Register the folder scanned by job ``job_id`` as an archive (DB only)."""
    return apply_results(conn, result_path(conn, job_id, settings), settings, **options)


def _recheck(root: Path, root_identity, item) -> tuple[list[int], int]:
    """Re-verify one claimed file against the scan, through a handle inside the pinned archive tree: same
    identity as scanned, plain single-link file at the same final path, full BLAKE3 equal to the scan.
    Returns (identity, mtime_ns); raises SafetyError / OSError when anything changed."""
    rel = str(item.get("rel_path") or "")
    if not rel or "\x00" in rel:
        raise SafetyError("invalid path")
    if any(org_reason(part) for part in PurePosixPath(rel).parts):
        raise SafetyError("reserved or invalid name")
    identity = item.get("identity")
    if not isinstance(identity, list) or not item.get("blake3"):
        raise SafetyError("the scan has no identity for this file")
    path = root.joinpath(*PurePosixPath(rel).parts)
    with pinned_tree(root, path, root_identity=root_identity):
        info = path.lstat()
        if is_reparse(info) or not stat.S_ISREG(info.st_mode):
            raise SafetyError("now a link or not a regular file")
        with open_managed_file(path) as handle:
            current = check_managed_file(handle, path, identity=identity, blake3_hex=item["blake3"])
            return list(current), os.fstat(handle.fileno()).st_mtime_ns


def org_reason(part):
    from ..organization import reserved_component
    return reserved_component(part)


def apply_results(conn, path: Path, settings, *, name: str | None = None, claim_rel_paths=(),
                  claim_all_verified: bool = False, organization=None, naming=None,
                  scope=None) -> tuple[int, dict]:
    """Register a scanned folder as an archive (DB only). Returns (archive_id, adoption report).

    Nothing is owned implicitly: a verified / matched-untracked / missing row becomes an entry only when its
    path is in ``claim_rel_paths``, or (verified and missing rows only) when ``claim_all_verified`` is set.
    Each claimed file is re-verified first (``_recheck``); anything that changed since the scan is skipped
    and reported. Boundary validation + registration + entries are one transaction under
    ``safety.boundary_lock``."""
    header = next((r for r in read_results(path) if r.get("kind") == "header"), None)
    if header is None:
        raise ArchiveConflict("The adoption scan results are incomplete")
    if not any(r.get("kind") == "totals" for r in read_results(path)):
        raise ArchiveConflict("The adoption scan results are incomplete")
    claims = {rel_key(p): p for p in claim_rel_paths or () if isinstance(p, str) and p}
    claim_all_verified = bool(claim_all_verified)
    export_ids = header.get("export_ids") or []
    export = None
    if export_ids:
        export = conn.execute("SELECT * FROM exports WHERE id=?", (min(export_ids),)).fetchone()
    if organization is None:
        organization = ({"layout": export["layout"], "template": export["template"]} if export is not None
                        else {"layout": "original"})
    if naming is None and export is not None and export["naming_json"]:
        naming = json.loads(export["naming_json"])
    archive_name, layout, naming_json, scope_json = prepare_options(
        name=name or header.get("name") or Path(header["root"]).name, organization=organization, naming=naming,
        scope=scope)
    root = Path(header["root"])
    root_identity = header.get("root_identity")
    # Pre-flight (outside the DB transaction: hashing may take long): the folder must still be the scanned one.
    validate_archive_root(conn, root, settings)

    def selected(record) -> bool:
        cls, key = record.get("class"), rel_key(record.get("rel_path") or "")
        if cls == "verified":
            return claim_all_verified or key in claims
        if cls == "matched_untracked":
            return key in claims
        if cls == "missing":
            return bool(record.get("adoptable")) and (claim_all_verified or key in claims)
        return False

    # Pass 1: re-verify every claimed file (bounded memory: results in a TEMP table).
    conn.execute("DROP TABLE IF EXISTS temp.arc_claimcheck")
    conn.execute("""CREATE TEMP TABLE arc_claimcheck(rel_key TEXT PRIMARY KEY, identity_json TEXT, mtime_ns INTEGER,
                    error TEXT) WITHOUT ROWID""")
    batch = []
    for record in read_results(path):
        if record.get("kind") != "item" or record.get("class") not in ("verified", "matched_untracked"):
            continue
        if not selected(record):
            continue
        try:
            identity, mtime_ns = _recheck(root, root_identity, record)
            batch.append((rel_key(record["rel_path"]), json.dumps(identity), mtime_ns, None))
        except (OSError, SafetyError, ValueError) as exc:
            batch.append((rel_key(record["rel_path"]), None, None, str(exc) or type(exc).__name__))
        if len(batch) >= _CHUNK:
            conn.executemany("INSERT OR REPLACE INTO arc_claimcheck VALUES (?,?,?,?)", batch)
            batch = []
    if batch:
        conn.executemany("INSERT OR REPLACE INTO arc_claimcheck VALUES (?,?,?,?)", batch)

    report = {"entries": 0, "missing": 0, "untracked": 0, "claimed": 0, "unclaimed_verified": 0,
              "skipped_claims": [], "claim_all_verified": claim_all_verified}
    used_content: set[int] = set()
    used_keys: set[str] = set()
    now = utcnow()
    with safety.boundary_lock, transaction(conn):     # B6: boundary check + registration are one step
        archive_id = insert_archive(conn, settings, name=archive_name, root=root, layout=layout,
                                    naming_json=naming_json, scope_json=scope_json,
                                    adopted_from_export_id=export["id"] if export is not None else None,
                                    identity=root_identity)

        def file_for(content_id, file_id):
            if file_id and conn.execute("SELECT 1 FROM files WHERE id=? AND content_id=?",
                                        (file_id, content_id)).fetchone():
                return file_id
            row = conn.execute("""SELECT id FROM files WHERE content_id=? AND status NOT IN ('missing','error')
                                  ORDER BY id LIMIT 1""", (content_id,)).fetchone()
            return row[0] if row else None

        def entry(item, state, origin, identity_json=None, mtime_ns=None):
            conn.execute("""
                INSERT INTO archive_entries(archive_id,content_id,file_id,rel_path,rel_key,blake3,size,identity_json,
                                            mtime_ns,state,origin,export_item_id,name_digest,updated_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,NULL,?)
            """, (archive_id, item["content_id"], file_for(item["content_id"], item.get("file_id")),
                  item["rel_path"], rel_key(item["rel_path"]), item.get("blake3") or item.get("expected_blake3"),
                  item.get("size") or 0, identity_json, mtime_ns, state, origin, item.get("export_item_id"), now))
            used_content.add(item["content_id"])
            used_keys.add(rel_key(item["rel_path"]))

        def untracked(item, matched=None):
            conn.execute("""INSERT OR IGNORE INTO archive_untracked(archive_id,rel_path,size,mtime,blake3,
                            matched_content_id,status) VALUES (?,?,?,?,?,?,'untracked')""",
                         (archive_id, item["rel_path"], item.get("size"), item.get("mtime"), item.get("blake3"),
                          matched))
            report["untracked"] += 1

        def checked(item):
            """(identity_json, mtime_ns) when the apply-time re-check passed, else None (reported)."""
            row = conn.execute("SELECT * FROM arc_claimcheck WHERE rel_key=?", (rel_key(item["rel_path"]),)).fetchone()
            if row is None or row["error"]:
                report["skipped_claims"].append({
                    "rel_path": item["rel_path"],
                    "reason": f"changed since the scan: {row['error'] if row else 'not re-verified'}"})
                return None
            return row["identity_json"], row["mtime_ns"]

        deferred = []
        for record in read_results(path):
            if record.get("kind") != "item":
                continue
            cls = record["class"]
            key = rel_key(record.get("rel_path") or "")
            if cls == "verified":
                if not selected(record):
                    report["unclaimed_verified"] += 1
                    untracked(record, record.get("content_id"))
                    continue
                claims.pop(key, None)
                result = checked(record)
                if result is None:
                    untracked(record, record.get("content_id"))
                    continue
                entry(record, "active", "export", *result)
                report["entries"] += 1
            elif cls == "matched_untracked":
                deferred.append(record)          # claims are decided after every verified entry exists
            elif cls == "missing":
                if selected(record) and record.get("content_id") is not None:
                    claims.pop(key, None)
                    deferred.append(record | {"blake3": record.get("expected_blake3")})
            elif cls in ("changed", "untracked", "conflicts"):
                untracked(record, record.get("content_id") if cls != "untracked" else None)
        for record in deferred:
            key = rel_key(record["rel_path"])
            if record["class"] == "missing":
                if record["content_id"] not in used_content and key not in used_keys:
                    entry(record, "missing", "export")
                    report["missing"] += 1
                continue
            if key in claims:
                claims.pop(key)
                if record["content_id"] in used_content:
                    report["skipped_claims"].append({"rel_path": record["rel_path"],
                                                     "reason": "another copy of this content is already adopted"})
                    untracked(record, record["content_id"])
                    continue
                result = checked(record)
                if result is None:
                    untracked(record, record["content_id"])
                    continue
                entry(record, "active", "adopted", *result)
                report["claimed"] += 1
            else:
                untracked(record, record["content_id"])
        for original in claims.values():
            report["skipped_claims"].append({"rel_path": original,
                                             "reason": "not a claimable file in this scan"})
    conn.execute("DROP TABLE IF EXISTS temp.arc_claimcheck")
    return archive_id, report
