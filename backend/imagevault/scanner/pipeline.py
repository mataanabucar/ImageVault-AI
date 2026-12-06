"""Bounded, resumable discovery and indexing."""
from __future__ import annotations

import io
import json
import multiprocessing
import os
import re
import stat
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, TimeoutError
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, closing, contextmanager, nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from threading import Condition, Event, Lock, Semaphore
from types import SimpleNamespace

from blake3 import blake3

from .. import perf, safety
from ..config import get_settings
from ..db.database import connect, to_signed64, transaction, utcnow
from ..jobs.context import JobCancelled
from ..jobs.registry import register
from ..media import analysis
from ..media.decode import DecodeError, EXTENSIONS, IMAGE_EXTENSIONS, decode_stream, sniff_format
from ..media.thumbs import cleanup_thumbnail_temps, write_thumbnail
from .discovery import boundary_identities, checked_stat, forbidden, forbidden_roots, walk
from .identity import (CloudOnlyFile, UnsafePath, directory_identity, identity_key,
                       is_cloud_tag, is_reparse, pin_chain, pin_file, requires_cloud_download)
from .rules import RuleEngine, seed_rules
from .volumes import remapped_paths

_MEMORY_LIMIT = 256 * 1024 * 1024
_CPU_SLOT_BYTES = 200 * 1024 * 1024
_CPU_CONDITION = Condition()
_CPU_LIMITS: list[int] = []
_CPU_ACTIVE = 0
_DEFAULT_ANALYZE = analysis.analyze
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
    cloud_skipped: bool = False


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


@contextmanager
def _cpu_budget(slots):
    with _CPU_CONDITION:
        _CPU_LIMITS.append(slots)
    try:
        yield
    finally:
        with _CPU_CONDITION:
            _CPU_LIMITS.remove(slots)
            _CPU_CONDITION.notify_all()


@contextmanager
def _cpu_slot(ctx):
    global _CPU_ACTIVE
    while True:
        ctx.check()
        with _CPU_CONDITION:
            # A newly started scan may lower the shared cap while existing
            # decodes finish. Admit more work only when the cap permits it.
            if _CPU_ACTIVE < min(_CPU_LIMITS):
                _CPU_ACTIVE += 1
                break
            _CPU_CONDITION.wait(0.2)
    try:
        yield
    finally:
        with _CPU_CONDITION:
            _CPU_ACTIVE -= 1
            _CPU_CONDITION.notify_all()


def _decode(stream, fmt, ext, digest, settings, ctx, cpu_pool=None):
    started = time.perf_counter()
    with _cpu_slot(ctx):
        perf.record("scan.decode_slot_wait", time.perf_counter() - started)
        ctx.check()
        content = cpu_pool.decode(stream, fmt, ext, digest, settings, ctx) if cpu_pool else None
        if content is None:
            ctx.check()
            content = _decode_content(stream, fmt, ext, digest, settings, ctx)
        if content["decode_status"] == "ok":
            content["analyzed_at"] = utcnow()
        return content


def _decode_content(stream, fmt, ext, digest, settings, ctx=None):
    stage = perf.stage if ctx is not None else nullcontext
    try:
        with stage("scan.decode"):
            image = decode_stream(stream, ext, detected_format=fmt,
                                  max_pixels=settings.prefs.max_decode_pixels)
    except DecodeError as exc:
        # Pillow can include a transient BytesIO address in identification errors.
        error = re.sub(r"<_io.BytesIO object at 0x[0-9a-fA-F]+>", "<buffered image>", str(exc))
        return {"decode_status": "corrupt", "decode_error": error}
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
        software=text_tag("Software"),
    )
    if ctx is not None:
        ctx.check()
    try:
        with stage("scan.analysis"):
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
    if ctx is not None:
        ctx.check()
    try:
        with stage("scan.thumbnail"):
            content["thumb_path"] = write_thumbnail(image, digest, settings, in_place=True)
    except Exception as exc:
        content["thumb_error"] = str(exc)
    return content


def _decode_buffered(data, fmt, ext, digest, data_dir, max_decode_pixels, thumbnail_size, thumbnail_quality):
    """Spawn-safe worker. Its input has no source path or open file handle."""
    settings = SimpleNamespace(data_dir=data_dir, prefs=SimpleNamespace(
        max_decode_pixels=max_decode_pixels, thumbnail_size=thumbnail_size, thumbnail_quality=thumbnail_quality,
    ))
    started = time.perf_counter()
    with io.BytesIO(data) as stream:
        content = _decode_content(stream, fmt, ext, digest, settings)
    return content, time.perf_counter() - started


class _ScanCpuPool:
    def __init__(self, limits):
        self.enabled = limits.scan_cpu_processes
        available_cpus = os.cpu_count() or 1
        if self.enabled and os.name == "nt":
            available_cpus = min(available_cpus, 61)  # ProcessPoolExecutor's Windows worker limit.
        ram_slots = int(limits.ram_budget_gb * (1024 ** 3) / (2 * _CPU_SLOT_BYTES))
        try:
            requested_slots = max(0, int(limits.scan_cpu_slots))
        except (TypeError, ValueError):
            requested_slots = 0  # Legacy settings may still contain the text "auto".
        self.slots = max(1, min(requested_slots or limits.cpu_workers, ram_slots, available_cpus))
        self.buffers = _BufferBudget(max(
            192 * 1024 * 1024,
            int(limits.ram_budget_gb * (1024 ** 3) / 2) - self.slots * _CPU_SLOT_BYTES,
        ))
        self._pool = None
        self._lock = Lock()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        with self._lock:
            self._shutdown(abort=exc_type is not None)

    def _shutdown(self, *, abort):
        # Called with the lock held so no submission can start during shutdown.
        pool = self._pool
        if pool is None:
            return
        self._pool = None
        if abort:
            if hasattr(pool, "kill_workers"):
                pool.kill_workers()
                return
            # Python 3.12 has no public API to stop running pool tasks.
            for process in pool._processes.copy().values():
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
        pool.shutdown(cancel_futures=True)

    def _disable(self, exc, ctx):
        # Called with the lock held, including when several waiters see a broken pool.
        if self.enabled:
            self.enabled = False
            ctx.log("warning", "Scan CPU process pool unavailable; using threads for the rest of the scan",
                    error=str(exc))

    def _submit(self, stream, fmt, ext, digest, settings, ctx):
        with self._lock:
            if not self.enabled:
                return None
            if self._pool is None:
                try:
                    self._pool = ProcessPoolExecutor(
                        max_workers=self.slots, mp_context=multiprocessing.get_context("spawn"),
                    )
                except Exception as exc:
                    self._disable(exc, ctx)
                    return None
            prefs = settings.prefs
            try:
                return self._pool.submit(
                    _decode_buffered, stream.getvalue(), fmt, ext, digest, settings.data_dir,
                    prefs.max_decode_pixels, prefs.thumbnail_size, prefs.thumbnail_quality,
                )
            except (OSError, RuntimeError) as exc:
                self._disable(exc, ctx)
                self._shutdown(abort=True)
                return None

    def decode(self, stream, fmt, ext, digest, settings, ctx):
        # A runtime replacement of the analyzer exists only in this interpreter.
        if analysis.analyze is not _DEFAULT_ANALYZE:
            return None
        future = self._submit(stream, fmt, ext, digest, settings, ctx)
        if future is None:
            return None
        try:
            content, elapsed = _wait(future, ctx)
            ctx.check()
        except JobCancelled:
            with self._lock:
                self.enabled = False
                self._shutdown(abort=True)
            raise
        except BrokenProcessPool as exc:
            ctx.check()
            with self._lock:
                self._disable(exc, ctx)
            return None
        perf.record("scan.cpu_process", elapsed)
        return content


def _fingerprint(info):
    return info.st_size, info.st_mtime_ns, info.st_dev, info.st_ino


class _Turns:
    """A cancellable ordering gate for I/O admission or digest claims."""

    def __init__(self):
        self.condition = Condition()
        self.next = 0

    @contextmanager
    def take(self, index, ctx, before_wait=None):
        while True:
            ctx.check()
            with self.condition:
                if self.next == index:
                    break
                if before_wait is not None:
                    before_wait()
                    before_wait = None
                self.condition.wait(0.2)
        try:
            yield
        finally:
            with self.condition:
                self.next += 1
                self.condition.notify_all()


class _BufferBudget:
    def __init__(self, capacity):
        self.capacity = capacity
        self.available = capacity
        self.condition = Condition()

    def reserve(self, size, ctx, stop):
        if size > min(_MEMORY_LIMIT, self.capacity):
            return False
        while not stop.is_set():
            ctx.check()
            with self.condition:
                if size <= self.available:
                    self.available -= size
                    return True
                self.condition.wait(0.2)
        return False

    def release(self, size):
        with self.condition:
            self.available += size
            self.condition.notify_all()


def _take_io(permit, io_slots, ctx):
    while True:
        ctx.check()
        if io_slots.acquire(timeout=0.2):
            permit.callback(io_slots.release)
            return


def _read_file(item, ext, root, identity, roots, blocked, settings, ctx,
               claim, finish_claim, observe_error, stop, io_slots, read_turns, claim_turns, index, cpu_pool):
    path, expected = item.path, item.info
    retries = max(0, min(MAX_READ_RETRIES, settings.prefs.read_retry_limit))
    claim_passed = False
    claimed_digest = None
    first_digest = None

    def try_claim(digest, before_wait):
        nonlocal claimed_digest, first_digest
        if digest is None:
            return False
        # A retry may reclaim its original digest outside the ordered gate.
        # Switching digests could make this item wait for a later claimant.
        if first_digest is not None and digest != first_digest:
            raise OSError("File changed between read attempts")
        first_digest = digest
        if claim(digest, index, before_wait):
            claimed_digest = digest
            return True
        return False

    def ordered_claim(digest, before_wait=None):
        nonlocal claim_passed
        if claim_passed:
            return try_claim(digest, before_wait)
        with claim_turns.take(index, ctx, before_wait):
            claim_passed = True
            return try_claim(digest, before_wait)

    outcome = None
    buffered = False
    try:
        with ExitStack() as permit:
            # Reserve in read order so later files cannot fill the budget while
            # an earlier file is still needed to advance the claim turnstile.
            with read_turns.take(index, ctx):
                buffered = cpu_pool.buffers.reserve(expected.st_size, ctx, stop)
                if not stop.is_set():
                    _take_io(permit, io_slots, ctx)
            deadline = time.monotonic() + _RETRY_WINDOW
            for attempt in range(retries + 1):
                ctx.check()
                if stop.is_set():
                    return None
                try:
                    with pin_chain(Path(path).parent) as chain:
                        if chain.get(root) != identity:
                            raise UnsafePath("Registered directory identity changed")
                        if forbidden(path, roots) or blocked.intersection(chain.values()):
                            raise UnsafePath("File is inside a forbidden scan root")
                        allow_cloud = ctx.params.get("allow_cloud_downloads") is True
                        with pin_file(path, cloud_file=True, allow_cloud_downloads=allow_cloud):
                            # Only failed attempts are subject to the retry window (S-14).
                            result = _read_once(path, expected, ext, settings, ctx, ordered_claim,
                                                permit, io_slots, cpu_pool, buffered)
                    outcome = result
                    return outcome
                except CloudOnlyFile:
                    return Outcome(cloud_skipped=True)
                except OSError as exc:
                    permit.close()
                    online = observe_error(exc)
                    remaining = deadline - time.monotonic()
                    if isinstance(exc, UnsafePath) or attempt >= retries or not online or remaining <= _RETRY_BACKOFF:
                        return Outcome(error=str(exc))
                    time.sleep(_RETRY_BACKOFF)
                    ctx.check()
                    if time.monotonic() >= deadline:
                        return Outcome(error=str(exc))
                    _take_io(permit, io_slots, ctx)
                    if time.monotonic() >= deadline:
                        return Outcome(error=str(exc))
    finally:
        if buffered:
            cpu_pool.buffers.release(expected.st_size)
        if not claim_passed:
            ordered_claim(None)
        if claimed_digest is not None:
            finish_claim(claimed_digest, index, outcome is not None and outcome.content is not None)
    raise AssertionError("Unreachable retry state")


def _read_once(path, expected, ext, settings, ctx, claim, permit, io_slots, cpu_pool, buffered):
    current = os.lstat(path)
    if is_reparse(current) and not is_cloud_tag(getattr(current, "st_reparse_tag", 0)):
        raise UnsafePath(f"Reparse point: {path}")
    # Windows DirEntry.stat() intentionally leaves device and inode at zero.
    if _fingerprint(current)[:2] != _fingerprint(expected)[:2] or not stat.S_ISREG(current.st_mode):
        raise OSError("File changed since discovery")
    with ExitStack() as buffers, ExitStack() as source:
        def open_source():
            options = {"allow_cloud_downloads": True} if ctx.params.get("allow_cloud_downloads") is True else {}
            stream = source.enter_context(safety.open_source_readonly(path, **options))
            if _fingerprint(os.fstat(stream.fileno())) != _fingerprint(current):
                raise OSError("File changed while opening")
            return stream

        def release_io():
            source.close()
            permit.close()

        stream = open_source()
        header = stream.read(4096)
        fmt = sniff_format(header, ext)
        if fmt is None and ext not in IMAGE_EXTENSIONS:
            return Outcome(bytes_read=len(header))
        hash_started = time.perf_counter()
        digest = blake3(header)
        memory = buffers.enter_context(io.BytesIO(header)) if buffered and fmt else None
        if memory is not None:
            memory.seek(0, io.SEEK_END)
        length = len(header)
        chunk_bytes = max(1, min(settings.prefs.hash_chunk_bytes, 16 * 1024 * 1024))
        while True:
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
        if length != expected.st_size or _fingerprint(os.fstat(stream.fileno())) != _fingerprint(current):
            raise OSError("File changed during hashing")
        hexdigest = digest.hexdigest()
        perf.record("scan.read_hash", time.perf_counter() - hash_started, 1, length)
        if memory is not None or not fmt:
            release_io()
        content = None
        # A claim can wait for its owner to retry. While waiting, give up any
        # remaining I/O permit so that the owner can complete its retry.
        if claim(hexdigest, release_io):
            if memory is not None:
                content = _decode(memory, fmt, ext, hexdigest, settings, ctx, cpu_pool)
            elif fmt:
                if stream.closed:
                    _take_io(permit, io_slots, ctx)
                    stream = open_source()
                content = _decode(stream, fmt, ext, hexdigest, settings, ctx)
                if _fingerprint(os.fstat(stream.fileno())) != _fingerprint(current):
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
            outcome.error = error = "Content could not be indexed from a changing file"
            status = "error"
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


def _commit_results(conn, results, source_id, root, engine, ctx):
    ctx.check()
    with perf.stage("scan.db_write", items=len(results)), transaction(conn):
        for item, _, outcome in results:
            if outcome and outcome.content is not None:
                _save_content(conn, outcome, item.info.st_size)
        for item, ext, outcome in results:
            if outcome and outcome.cloud_skipped:
                conn.execute("UPDATE files SET last_scan_job=? WHERE source_id=? AND path=?",
                             (ctx.job_id, source_id, item.path))
            else:
                _save_file(conn, source_id, root, ctx.job_id, item, ext, outcome, engine)
    for item, _, outcome in results:
        if outcome is None:
            ctx.progress(add_done=1)
            continue
        if outcome.cloud_skipped:
            ctx.error(item.path, "cloud-only", "Skipped cloud-only file. Enable downloads for this scan to process it.")
        if outcome.error:
            ctx.error(item.path, "read", outcome.error)
        if outcome.content:
            for key, stage in (("decode_error", "decode"), ("thumb_error", "thumbnail"),
                               ("analysis_error", "analysis")):
                if outcome.content.get(key):
                    ctx.error(item.path, stage, outcome.content[key])
        ctx.progress(add_done=int(bool(outcome.digest or outcome.error or outcome.cloud_skipped)), add_bytes=outcome.bytes_read)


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


def _scan_source(conn, target, engine, settings, ctx, mode, cpu_pool):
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
            state = _scan_tree(conn, source, root_chain, engine, settings, ctx, mode, cpu_pool)
    except OSError as exc:
        state = "offline" if _disconnected(exc) else "error"
        ctx.error(root, "discovery", str(exc))
    finally:
        conn.execute("UPDATE sources SET status=? WHERE id=?", (state, source_id))


def _scan_tree(conn, source, root_chain, engine, settings, ctx, mode, cpu_pool):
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
        if isinstance(exc, CloudOnlyFile):
            skip(path)
            ctx.error(path, "cloud-only", str(exc))
            return
        # A failed listing or stat can be the only evidence of a brief disconnect.
        incomplete.set()
        skip(path)
        # An error can refer to a directory or a single file.
        conn.execute("UPDATE files SET last_scan_job=? WHERE path=? AND source_id=?",
                     (ctx.job_id, path, source_id))
        ctx.error(path, "discovery", str(exc))

    limits = settings.limits
    io_workers = limits.ssd_scan_workers if source["drive_type"] == "ssd" else limits.hdd_scan_workers
    io_workers = max(1, min(_BATCH_LIMIT, io_workers))
    cpu_slots = cpu_pool.slots
    io_slots = Semaphore(io_workers)
    read_turns, claim_turns = _Turns(), _Turns()
    workers = io_workers + cpu_slots
    window = 2 * workers
    boundary_interval = min(_BATCH_LIMIT, 2 * io_workers)
    inflight = deque()
    results = []
    # Keep each claim until the owner fails or its content is committed.
    claimed: dict[str, tuple[int, bool]] = {}
    claim_ready = Condition()

    def claim(digest, index, before_wait):
        while True:
            ctx.check()
            with claim_ready:
                if digest not in claimed:
                    if lookup.execute("SELECT 1 FROM contents WHERE blake3=?", (digest,)).fetchone():
                        return False
                    claimed[digest] = (index, False)
                    return True
                owner, complete = claimed[digest]
                if owner == index:
                    return True
                if complete:
                    return False
                if before_wait is not None:
                    before_wait()
                    before_wait = None
                claim_ready.wait(0.2)

    def finish_claim(digest, index, complete):
        with claim_ready:
            if complete:
                claimed[digest] = (index, True)
            else:
                del claimed[digest]
            claim_ready.notify_all()

    def check_source():
        if stop.is_set() or source_state() != "idle":
            stop.set()
            incomplete.set()

    def commit():
        _commit_results(conn, results, source_id, root, engine, ctx)
        with claim_ready:
            for _, _, outcome in results:
                if outcome and outcome.content is not None:
                    del claimed[outcome.digest]
        results.clear()
        check_source()

    def collect():
        item, ext, future = inflight.popleft()
        with perf.stage("scan.batch_wait"):
            outcome = _wait(future, ctx) if future else None
        if future is None or outcome is not None:
            results.append((item, ext, outcome))
        if len(results) >= _BATCH_LIMIT:
            commit()

    with _cpu_budget(cpu_slots), closing(connect(ctx.db_path, readonly=True)) as lookup:
        pool = ThreadPoolExecutor(max_workers=workers)
        try:
            with closing(walk(root, ctx, should_prune, log_error, root_chain)) as entries:
                check_source()
                index = 0
                submitted = 0
                discovered = perf.timed_iter("scan.walk", entries)
                while not stop.is_set():
                    ctx.check()
                    item = next(discovered, None)
                    if item is None or stop.is_set():
                        break
                    if submitted % boundary_interval == 0:
                        read_roots = forbidden_roots(conn, settings.data_dir)
                        read_blocked = boundary_identities(read_roots)
                    submitted += 1
                    if forbidden(item.path, read_roots):
                        continue
                    ext = os.path.splitext(item.path)[1].lower().lstrip(".")
                    with perf.stage("scan.origin_rules"):
                        previous = _existing(conn, item.path)
                        evaluation = _evaluation(engine, item, previous["override"] if previous else None, None, root)
                    unchanged = (mode == "incremental" and previous and previous["content_id"] is not None
                                 and previous["status"] != "error"
                                 and previous["size"] == item.info.st_size
                                 and previous["mtime_ns"] == item.info.st_mtime_ns)
                    future = None
                    if (requires_cloud_download(getattr(item.info, "st_file_attributes", 0))
                            and not evaluation.excluded and ctx.params.get("allow_cloud_downloads") is not True):
                        results.append((item, ext, Outcome(cloud_skipped=True)))
                        if len(results) >= _BATCH_LIMIT:
                            commit()
                        continue
                    if not evaluation.excluded and not unchanged:
                        future = pool.submit(
                            _read_file, item, ext, root, identity, read_roots, read_blocked, settings, ctx,
                            claim, finish_claim, observe_error, stop, io_slots, read_turns, claim_turns, index,
                            cpu_pool,
                        )
                        index += 1
                    inflight.append((item, ext, future))
                    while inflight:
                        head = inflight[0][2]
                        if len(inflight) < window and head is not None and not head.done():
                            break
                        collect()
                        if stop.is_set():
                            break
                check_source()
                while inflight:
                    collect()
                if results:
                    commit()
        finally:
            stop.set()
            pool.shutdown(cancel_futures=True)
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
        try:
            with _ScanCpuPool(settings.limits) as cpu_pool:
                for target in targets:
                    ctx.check()
                    if target["id"] in done:
                        continue
                    _scan_source(conn, target, engine, settings, ctx, params.get("mode", "incremental"), cpu_pool)
                    done.add(target["id"])
                    ctx.checkpoint({"completed_sources": sorted(done)})
        finally:
            cleanup_thumbnail_temps(settings)
        from ..workflow import run_followups
        run_followups(ctx, conn, settings)
