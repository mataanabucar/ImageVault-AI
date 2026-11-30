"""Bounded, resumable discovery and indexing."""
from __future__ import annotations

import io
import json
import os
import stat
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from threading import Event, Lock, Semaphore

from blake3 import blake3

from .. import safety
from ..config import get_settings
from ..db.database import connect, to_signed64, transaction, utcnow
from ..jobs.registry import get_handler, register
from ..media import analysis
from ..media.decode import DecodeError, EXTENSIONS, IMAGE_EXTENSIONS, decode_stream, sniff_format
from ..media.thumbs import write_thumbnail
from .discovery import boundary_identities, checked_stat, forbidden, forbidden_roots, walk
from .identity import UnsafePath, directory_identity, identity_key, is_reparse, pin_chain, pin_file
from .rules import RuleEngine, seed_rules
from .volumes import remapped_paths

_MEMORY_LIMIT = 256 * 1024 * 1024
_DECODE_SLOTS = Semaphore(2)
_BATCH_LIMIT = 32
MAX_READ_RETRIES = 1
_RETRY_WINDOW = 5.0
_RETRY_BACKOFF = 0.15
_OFFLINE_WINERRORS = {15, 21, 53, 55, 59, 64, 67, 1112, 1167, 1231, 1232, 2250}


@dataclass
class Outcome:
    digest: str | None = None
    fmt: str | None = None
    bytes_read: int = 0
    content: dict | None = None
    error: str | None = None


def _capture(exif):
    for field in ("DateTimeOriginal", "DateTimeDigitized", "DateTime"):
        value = exif.get(field)
        if isinstance(value, str):
            try:
                return datetime.strptime(value.strip(), "%Y:%m:%d %H:%M:%S").isoformat()
            except ValueError:
                continue
    return None


def _coordinate(gps, axis, negative):
    try:
        degrees, minutes, seconds = gps[axis]
        result = degrees + minutes / 60 + seconds / 3600
        return -result if gps.get(axis + "Ref") == negative else result
    except (ValueError, KeyError, TypeError):
        return None


def _decode(stream, fmt, ext, digest, settings, ctx):
    ctx.check()
    with _DECODE_SLOTS:
        ctx.check()
        try:
            image = decode_stream(stream, ext, detected_format=fmt,
                                  max_pixels=settings.prefs.max_decode_pixels)
        except DecodeError as exc:
            return {"decode_status": "corrupt", "decode_error": str(exc)}
        exif = image.exif
        gps = exif.get("GPSInfo", {})

        def text_tag(key):
            value = exif.get(key)
            return value if isinstance(value, str) else None

        orientation = exif.get("Orientation")
        content = dict(
            decode_status="ok", width=image.width, height=image.height, mode=image.mode,
            bit_depth=image.bit_depth, has_alpha=image.has_alpha, frames=image.frames,
            exif_json=json.dumps(exif, allow_nan=False), capture_time=_capture(exif),
            camera_make=text_tag("Make"), camera_model=text_tag("Model"),
            lens=text_tag("LensModel") or text_tag("LensMake"),
            gps_lat=_coordinate(gps, "GPSLatitude", "S"), gps_lon=_coordinate(gps, "GPSLongitude", "W"),
            orientation=orientation if isinstance(orientation, int) and 1 <= orientation <= 8 else None,
            software=text_tag("Software"), analyzed_at=utcnow(),
        )
        try:
            content["thumb_path"] = write_thumbnail(image, digest, settings)
        except Exception as exc:
            content["thumb_error"] = str(exc)
        ctx.check()
        try:
            signatures = analysis.analyze(image)
            quality = signatures.quality
            content.update(
                phash=to_signed64(int(signatures.phash)), dhash=to_signed64(int(signatures.dhash)),
                pdq=signatures.pdq, pdq_quality=signatures.pdq_quality, color_sig=signatures.color_sig,
                quality_score=quality.quality_score, sharpness=quality.sharpness, noise=quality.noise,
                jpeg_quality_est=quality.jpeg_quality_est, upscale_score=quality.upscale_score,
                watermark_score=quality.watermark_score, quality_json=json.dumps(asdict(quality)),
            )
        except NotImplementedError:
            pass
        except Exception as exc:
            content["analysis_error"] = str(exc)
        return content


def _fingerprint(info):
    return info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino


def _read_file(item, ext, root, identity, roots, blocked, settings, ctx, claim, observe_error):
    path, expected = item.path, item.info
    retries = max(0, min(MAX_READ_RETRIES, settings.prefs.read_retry_limit))
    deadline = time.monotonic() + _RETRY_WINDOW
    for attempt in range(retries + 1):
        ctx.check()
        try:
            with pin_chain(Path(path).parent) as chain:
                if chain.get(root) != identity:
                    raise UnsafePath("Registered directory identity changed")
                if forbidden(path, roots) or blocked.intersection(chain.values()):
                    raise UnsafePath("File is inside a forbidden scan root")
                with pin_file(path):
                    # The retry window bounds waiting between FAILED attempts only; a read that is
                    # making progress (large RAW on a slow HDD/NAS) must never be aborted (S-14).
                    return _read_once(path, expected, ext, settings, ctx, claim, None)
        except OSError as exc:
            online = observe_error(exc)
            remaining = deadline - time.monotonic()
            if isinstance(exc, UnsafePath) or attempt >= retries or not online or remaining <= _RETRY_BACKOFF:
                return Outcome(error=str(exc))
            time.sleep(_RETRY_BACKOFF)
            ctx.check()
            if time.monotonic() >= deadline:
                return Outcome(error=str(exc))
    raise AssertionError("Unreachable retry state")


def _read_once(path, expected, ext, settings, ctx, claim, deadline):
    def check_deadline():
        if deadline is not None and time.monotonic() >= deadline:
            raise OSError("Read deadline reached")

    check_deadline()
    current = os.lstat(path)
    if is_reparse(current):
        raise UnsafePath(f"Reparse point: {path}")
    # Windows DirEntry.stat() intentionally leaves device and inode at zero.
    if _fingerprint(current)[:2] != _fingerprint(expected)[:2] or not stat.S_ISREG(current.st_mode):
        raise OSError("File changed since discovery")
    with safety.open_source_readonly(path) as stream:
        if _fingerprint(os.fstat(stream.fileno())) != _fingerprint(current):
            raise OSError("File changed while opening")
        check_deadline()
        header = stream.read(4096)
        check_deadline()
        fmt = sniff_format(header, ext)
        if fmt is None and ext not in IMAGE_EXTENSIONS:
            return Outcome(bytes_read=len(header))
        digest = blake3(header)
        memory = io.BytesIO(header) if expected.st_size <= _MEMORY_LIMIT and fmt else None
        if memory is not None:
            memory.seek(0, io.SEEK_END)
        length = len(header)
        chunk_bytes = max(1, min(settings.prefs.hash_chunk_bytes, 16 * 1024 * 1024))
        while True:
            check_deadline()
            chunk = stream.read(chunk_bytes)
            if not chunk:
                break
            length += len(chunk)
            if length > expected.st_size:
                raise OSError("File grew during hashing")
            digest.update(chunk)
            if memory is not None:
                memory.write(chunk)
            ctx.check()
        check_deadline()
        if length != expected.st_size or _fingerprint(os.fstat(stream.fileno())) != _fingerprint(current):
            raise OSError("File changed during hashing")
        hexdigest = digest.hexdigest()
        content = None
        if claim(hexdigest):
            if fmt:
                decode_input = memory if memory is not None else stream
                content = _decode(decode_input, fmt, ext, hexdigest, settings, ctx)
                if memory is None and _fingerprint(os.fstat(stream.fileno())) != _fingerprint(current):
                    return Outcome(fmt=fmt, bytes_read=length, error="File changed while decoding")
            else:
                content = {"decode_status": "corrupt", "decode_error": "Unrecognized image signature"}
        return Outcome(hexdigest, fmt, length, content)


def _evaluation(engine, item, override, content, root):
    content = content or {}
    return engine.evaluate(item.path, override=override, width=content.get("width"),
                           height=content.get("height"), exif=json.loads(content.get("exif_json") or "{}"),
                           root=root)


def _existing(conn, path):
    return conn.execute(
        """SELECT f.*, c.width, c.height, c.exif_json
           FROM files f LEFT JOIN contents c ON c.id=f.content_id WHERE f.path=?""",
        (path,),
    ).fetchone()


def _save_content(conn, outcome, size):
    details = {k: v for k, v in outcome.content.items() if k not in ("thumb_error", "analysis_error")}
    data = dict(blake3=outcome.digest, size=size, format=outcome.fmt, created_at=utcnow(), **details)
    conn.execute(
        f"INSERT OR IGNORE INTO contents ({','.join(data)}) VALUES ({','.join('?' for _ in data)})",
        tuple(data.values()),
    )


def _save_file(conn, source_id, root, job_id, item, ext, outcome, engine):
    previous = _existing(conn, item.path)
    evaluation = _evaluation(engine, item, previous["override"] if previous else None, None, root)
    content_id = fmt = error = None
    status = "discovered"
    same_version = (previous is not None and previous["size"] == item.info.st_size
                    and previous["mtime_ns"] == item.info.st_mtime_ns)
    if outcome is None and same_version:
        content_id, fmt = previous["content_id"], previous["detected_format"]
        status, error = previous["status"], previous["error"]
        if status == "missing":
            status = "analyzed" if content_id is not None else "discovered"
        evaluation = _evaluation(engine, item, previous["override"], dict(previous), root)
    elif outcome and outcome.error:
        status, error = "error", outcome.error
        if same_version:
            content_id, fmt = previous["content_id"], previous["detected_format"]
            evaluation = _evaluation(engine, item, previous["override"], dict(previous), root)
    elif outcome and outcome.digest:
        content = conn.execute("SELECT * FROM contents WHERE blake3=?", (outcome.digest,)).fetchone()
        if content is None:
            status, error = "error", "Content could not be indexed from a changing file"
        else:
            content_id, fmt = content["id"], outcome.fmt
            status = "analyzed"
            evaluation = _evaluation(engine, item, previous["override"] if previous else None, dict(content), root)
    elif not evaluation.excluded:
        if previous is not None:
            conn.execute("UPDATE files SET status='missing' WHERE id=?", (previous["id"],))
        return

    now = utcnow()
    data = dict(
        source_id=source_id, path=item.path, path_lc=os.path.normcase(item.path).lower(),
        rel_path=os.path.relpath(item.path, root), dir_path=os.path.dirname(item.path),
        name=os.path.basename(item.path), ext=ext, size=item.info.st_size, mtime_ns=item.info.st_mtime_ns,
        ctime_ns=item.info.st_ctime_ns, attrs=getattr(item.info, "st_file_attributes", 0),
        content_id=content_id, detected_format=fmt, ext_mismatch=bool(fmt and ext not in EXTENSIONS[fmt]),
        status=status, error=error, origin=evaluation.origin, origin_score=evaluation.score,
        origin_reasons=json.dumps(evaluation.reasons), excluded=evaluation.excluded,
        exclusion_rule=evaluation.rule_id, first_seen_at=now, last_seen_at=now, last_scan_job=job_id,
    )
    updates = [key for key in data if key not in ("path", "first_seen_at")]
    conn.execute(
        f"""INSERT INTO files ({','.join(data)}) VALUES ({','.join('?' for _ in data)})
            ON CONFLICT(path) DO UPDATE SET {','.join(f'{k}=excluded.{k}' for k in updates)}""",
        tuple(data.values()),
    )


def _wait(future, ctx):
    while True:
        ctx.check()
        try:
            return future.result(timeout=0.2)
        except TimeoutError:
            if future.done():
                return future.result()


def _scan_batch(conn, lookup, pool, entries, source_id, root, identity, engine, settings, ctx, mode, observe_error):
    roots = forbidden_roots(conn, settings.data_dir)
    blocked = boundary_identities(roots)
    checked = set()
    claim_lock = Lock()

    def claim(digest):
        with claim_lock:
            if digest in checked:
                return False
            checked.add(digest)
            return lookup.execute("SELECT 1 FROM contents WHERE blake3=?", (digest,)).fetchone() is None

    work = []
    for item in entries:
        ctx.check()
        if forbidden(item.path, roots):
            continue
        ext = os.path.splitext(item.path)[1].lower().lstrip(".")
        previous = _existing(conn, item.path)
        evaluation = _evaluation(engine, item, previous["override"] if previous else None, None, root)
        unchanged = (mode == "incremental" and previous and previous["content_id"] is not None
                     and previous["status"] != "error"
                     and previous["size"] == item.info.st_size and previous["mtime_ns"] == item.info.st_mtime_ns)
        future = None if evaluation.excluded or unchanged else pool.submit(
            _read_file, item, ext, root, identity, roots, blocked, settings, ctx, claim, observe_error,
        )
        work.append((item, ext, future))

    results = [(item, ext, _wait(future, ctx) if future else None) for item, ext, future in work]
    ctx.check()
    with transaction(conn):
        for item, _, outcome in results:
            if outcome and outcome.content is not None:
                _save_content(conn, outcome, item.info.st_size)
        for item, ext, outcome in results:
            _save_file(conn, source_id, root, ctx.job_id, item, ext, outcome, engine)
    for item, _, outcome in results:
        if outcome is None:
            ctx.progress(add_done=1)
            continue
        if outcome.error:
            ctx.error(item.path, "read", outcome.error)
        if outcome.content:
            for key, stage in (("decode_error", "decode"), ("thumb_error", "thumbnail"),
                               ("analysis_error", "analysis")):
                if outcome.content.get(key):
                    ctx.error(item.path, stage, outcome.content[key])
        ctx.progress(add_done=int(bool(outcome.digest or outcome.error)), add_bytes=outcome.bytes_read)


def _disconnected(exc):
    return getattr(exc, "winerror", None) in _OFFLINE_WINERRORS


def _source_state(root):
    try:
        return "idle" if stat.S_ISDIR(checked_stat(root).st_mode) else "error"
    except FileNotFoundError:
        return "offline"
    except OSError as exc:
        # Windows can return invalid-drive, not-ready or no-media errors for a disconnected volume.
        return "offline" if _disconnected(exc) else "error"


def _scan_source(conn, target, engine, settings, ctx, mode):
    source_id, root, identity = target["id"], target["path"], target["identity"]
    with transaction(conn):
        source = conn.execute(
            """SELECT sources.*,value_json FROM sources
               LEFT JOIN settings ON key=? WHERE id=?""", (identity_key(source_id), source_id),
        ).fetchone()
        current = json.loads(source["value_json"])["identity"] if source and source["value_json"] else None
        matches = source and source["path"] == root and current == identity
        if matches and source["enabled"]:
            conn.execute("UPDATE sources SET status='scanning' WHERE id=?", (source_id,))
    if not matches:
        ctx.error(root, "discovery", "Queued source path or identity no longer matches the registration")
        return
    if not source["enabled"]:
        return

    state = "error"
    try:
        if identity is None:
            ctx.error(root, "discovery", "Source has no recorded directory identity. Remove and re-add it to scan.")
            return
        state = _source_state(root)
        if state != "idle":
            alternatives = remapped_paths(root, source["volume_serial"]) if (
                state == "offline" and source["volume_serial"]
            ) else []
            message = f"Source is {state}"
            if alternatives:
                message += ": matching volume serial mounted at " + ", ".join(alternatives)
            ctx.error(root, "discovery", message)
            return
        state = "error"
        with pin_chain(root) as root_chain:
            if root_chain.get(root) != identity:
                raise UnsafePath("Registered directory identity changed")
            state = _scan_tree(conn, source, root_chain, engine, settings, ctx, mode)
    except OSError as exc:
        state = "offline" if _disconnected(exc) else "error"
        ctx.error(root, "discovery", str(exc))
    finally:
        conn.execute("UPDATE sources SET status=? WHERE id=?", (state, source_id))


def _scan_tree(conn, source, root_chain, engine, settings, ctx, mode):
    source_id, root = source["id"], source["path"]
    identity = root_chain[root]
    roots = forbidden_roots(conn, settings.data_dir)
    blocked = boundary_identities(roots)
    if forbidden(root, roots) or blocked.intersection(root_chain.values()):
        raise UnsafePath("Source is inside an application data or export directory")

    nested, nested_ids = [], set()
    for row in conn.execute(
        """SELECT path,value_json FROM sources
           LEFT JOIN settings ON key='source-directory:' || id WHERE id<>?""", (source_id,)
    ):
        nested.append(row["path"])
        if row["value_json"]:
            nested_ids.add(json.loads(row["value_json"])["identity"])
        else:
            nested_ids.update(boundary_identities([row["path"]]))
    if forbidden(root, nested) or nested_ids.intersection(root_chain.values()):
        raise UnsafePath("Source is covered by another source")

    conn.execute("CREATE TEMP TABLE IF NOT EXISTS scan_skipped(prefix TEXT PRIMARY KEY, rule_id TEXT, reason TEXT)")
    conn.execute("DELETE FROM scan_skipped")
    with transaction(conn):
        conn.execute("UPDATE files SET last_scan_job=NULL WHERE source_id=? AND last_scan_job=?",
                     (source_id, ctx.job_id))
        conn.execute("DELETE FROM excluded_dirs WHERE source_id=?", (source_id,))
    ctx.progress(stage="scan", message=root)
    pruned = []
    skipped = []
    incomplete = Event()  # coverage gap: skip missing-file reconciliation, keep walking
    stop = Event()        # source offline/changed: stop walking this source

    def source_state():
        state = _source_state(root)
        if state == "idle":
            try:
                if directory_identity(root) != identity:
                    return "error"
            except OSError as exc:
                return "offline" if _disconnected(exc) or isinstance(exc, FileNotFoundError) else "error"
        return state

    def observe_error(exc):
        online = not _disconnected(exc) and source_state() == "idle"
        if not online:
            stop.set()
        if not online or isinstance(exc, FileNotFoundError):
            incomplete.set()
        return online

    def flush_coverage():
        with transaction(conn):
            conn.executemany("INSERT OR REPLACE INTO scan_skipped VALUES (?, ?, ?)", skipped)
            conn.executemany(
                """INSERT INTO excluded_dirs(source_id,path,rule_id,reason,scan_job,created_at)
                   VALUES (?,?,?,?,?,?) ON CONFLICT(path) DO UPDATE SET source_id=excluded.source_id,
                   rule_id=excluded.rule_id,reason=excluded.reason,scan_job=excluded.scan_job""",
                pruned,
            )
        skipped.clear()
        pruned.clear()

    def skip(path, rule_id=None, reason=None):
        prefix = os.path.normcase(path).lower().rstrip("\\/") + os.sep
        skipped.append((prefix, rule_id, reason))
        if rule_id:
            pruned.append((source_id, path, rule_id, reason, ctx.job_id, utcnow()))
        if len(skipped) >= _BATCH_LIMIT:
            flush_coverage()

    def should_prune(path, ancestors):
        if forbidden(path, roots) or blocked.intersection(ancestors):
            skip(path, "safety.forbidden", "Application data or export destination")
            return True
        if forbidden(path, nested) or nested_ids.intersection(ancestors):
            # Preserve previous parent assignments until the nested source scans.
            skip(path)
            return True
        result = engine.evaluate(path, directory=True, root=root)
        if result.pruned and not engine.has_include_below(path, conn):
            reason = next((r["detail"] for r in reversed(result.reasons)
                           if r["rule_id"] == result.rule_id), "Excluded directory")
            skip(path, result.rule_id, reason)
            return True
        return False

    def log_error(path, exc):
        # A failed listing or stat can be the only evidence of a brief disconnect.
        incomplete.set()
        skip(path)
        # An error can refer to a directory or a single file.
        conn.execute("UPDATE files SET last_scan_job=? WHERE path=? AND source_id=?",
                     (ctx.job_id, path, source_id))
        ctx.error(path, "discovery", str(exc))

    workers = settings.limits.ssd_scan_workers if source["drive_type"] == "ssd" else settings.limits.hdd_scan_workers
    workers = max(1, min(_BATCH_LIMIT, workers))
    with closing(connect(ctx.db_path, readonly=True)) as lookup, ThreadPoolExecutor(max_workers=workers) as pool:
        batch = []
        with closing(walk(root, ctx, should_prune, log_error, root_chain)) as entries:
            for item in entries:
                batch.append(item)
                if len(batch) >= min(_BATCH_LIMIT, workers * 2):
                    if source_state() != "idle":
                        stop.set()
                    if stop.is_set():
                        incomplete.set()
                        break
                    _scan_batch(conn, lookup, pool, batch, source_id, root, identity,
                                engine, settings, ctx, mode, observe_error)
                    batch.clear()
                    if stop.is_set() or source_state() != "idle":
                        stop.set()
                        incomplete.set()
                        break
            if batch and not stop.is_set():
                if source_state() == "idle":
                    _scan_batch(conn, lookup, pool, batch, source_id, root, identity,
                                engine, settings, ctx, mode, observe_error)
                else:
                    incomplete.set()
    flush_coverage()
    state = source_state()
    ctx.check()
    if incomplete.is_set() or state != "idle":
        ctx.error(root, "discovery", "Incomplete scan coverage. Missing-file reconciliation skipped.")
        return state
    with transaction(conn):
        conn.execute(
            """UPDATE files AS f SET excluded=1,
                   exclusion_rule=(SELECT rule_id FROM scan_skipped s
                       WHERE s.rule_id IS NOT NULL AND substr(f.path_lc,1,length(s.prefix))=s.prefix
                       ORDER BY length(s.prefix) DESC LIMIT 1)
               WHERE source_id=? AND EXISTS (SELECT 1 FROM scan_skipped s
                   WHERE s.rule_id IS NOT NULL AND substr(f.path_lc,1,length(s.prefix))=s.prefix)""",
            (source_id,),
        )
        conn.execute(
            """UPDATE files AS f SET status='missing' WHERE source_id=? AND last_scan_job IS NOT ?
               AND NOT EXISTS (SELECT 1 FROM scan_skipped s
                               WHERE substr(f.path_lc,1,length(s.prefix))=s.prefix)""",
            (source_id, ctx.job_id),
        )
        conn.execute(
            """UPDATE sources SET last_scan_at=?,
               file_count=(SELECT count(*) FROM files WHERE source_id=? AND status<>'missing'),
               total_bytes=(SELECT coalesce(sum(size),0) FROM files WHERE source_id=? AND status<>'missing')
               WHERE id=?""",
            (utcnow(), source_id, source_id, source_id),
        )
    return state


@register("scan")
def run_scan(ctx):
    settings = get_settings()
    params = ctx.params
    state = ctx.get_checkpoint() or {}
    done = set(state.get("completed_sources", ()))
    targets = params.get("sources")
    if targets is None:
        ctx.error(None, "discovery", "Queued scan has no source identities. Submit a new scan.")
        return
    with closing(connect(ctx.db_path)) as conn:
        with transaction(conn):
            seed_rules(conn)
        engine = RuleEngine(conn, settings.prefs.min_image_dimension)
        # Use the previous scan to estimate the total without repeating discovery.
        sources = {row["id"]: row for row in conn.execute(
            "SELECT id,path,last_scan_at,file_count FROM sources WHERE enabled=1"
        )}
        estimates = [sources.get(target["id"]) for target in targets]
        if estimates and all(source and source["path"] == target["path"] and source["last_scan_at"]
                             for source, target in zip(estimates, targets)):
            ctx.progress(total=sum(source["file_count"] for source in estimates))
        for target in targets:
            ctx.check()
            if target["id"] in done:
                continue
            _scan_source(conn, target, engine, settings, ctx, params.get("mode", "incremental"))
            done.add(target["id"])
            ctx.checkpoint({"completed_sources": sorted(done)})
        if params.get("run_dedup", True):
            ctx.check()
            from ..dedup.engine import run_dedup

            try:
                run_dedup(conn, ctx, settings)
            except NotImplementedError:
                ctx.log("info", "Deduplication is unavailable")
    if params.get("run_ai"):
        ctx.check()
        try:
            handler = get_handler("ai")
        except KeyError:
            ctx.log("info", "AI analysis is unavailable")
        else:
            handler(ctx)
