"""Scanner concurrency on synthetic, temporary sources."""
from __future__ import annotations

import io
import os
import runpy
import subprocess
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from threading import Event, Lock
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from PIL import Image

from imagevault import config, perf, safety
from imagevault.api.routes.sources import _register_source
from imagevault.api.routes.system import update_settings
from imagevault.config import Settings
from imagevault.db.database import connect, init_db
from imagevault.jobs.context import JobCancelled, NullJobContext
from imagevault.scanner import pipeline
from imagevault.scanner.identity import source_snapshot


make_fixtures = runpy.run_path(str(Path(__file__).resolve().parents[2] / "tools/make_fixtures.py"))["make_fixtures"]


def _settings(monkeypatch, data_dir, source, *, cpu_slots, drive_type="ssd", ssd_workers=4,
              cpu_processes=False):
    settings = Settings(data_dir=data_dir)
    settings.apply_update({"limits": {"scan_cpu_slots": cpu_slots, "scan_cpu_processes": cpu_processes}})
    settings.limits.ssd_scan_workers = ssd_workers
    settings.limits.hdd_scan_workers = 1
    settings.ensure_dirs()
    init_db(settings.db_path)
    with closing(connect(settings.db_path)) as conn:
        row, _ = _register_source(conn, str(source), None, False, settings.data_dir, [])
        conn.execute("UPDATE sources SET drive_type=? WHERE id=?", (drive_type, row["id"]))
    monkeypatch.setattr(config, "_settings", settings)
    return settings


def _context(settings, job_id=1, context_type=NullJobContext):
    with closing(connect(settings.db_path)) as conn:
        targets = source_snapshot(conn, None)
    ctx = context_type(settings.db_path, {"sources": targets, "run_dedup": False})
    ctx.job_id = job_id
    return ctx


def _snapshot(settings):
    with closing(connect(settings.db_path)) as conn:
        contents = [dict(row) for row in conn.execute("SELECT * FROM contents ORDER BY id")]
        files = [dict(row) for row in conn.execute("SELECT * FROM files ORDER BY id")]
    thumbs = {row["blake3"]: (settings.data_dir / row["thumb_path"]).read_bytes()
              for row in contents if row["thumb_path"]}
    assert thumbs
    assert any(all(row[key] is not None for key in
                   ("blake3", "phash", "dhash", "pdq", "quality_score", "sharpness"))
               for row in contents)
    return contents, files, thumbs


def test_scan_cpu_slots_round_trip_in_settings(tmp_path, monkeypatch):
    settings = Settings(data_dir=tmp_path)
    init_db(settings.db_path)
    monkeypatch.setattr(config, "_settings", settings)
    with closing(connect(settings.db_path)) as conn:
        assert update_settings({"theme": "light"}, conn)["limits"]["scan_cpu_slots"] == 0      # 0 = auto
        assert update_settings({"limits": {"scan_cpu_slots": 4}}, conn)["limits"]["scan_cpu_slots"] == 4
        assert update_settings({"limits": {"scan_cpu_slots": 0}}, conn)["limits"]["scan_cpu_slots"] == 0
        with pytest.raises(HTTPException):
            update_settings({"limits": {"scan_cpu_slots": "lots"}}, conn)


def test_parallel_scan_matches_serial_and_legacy_thumbnails(tmp_path, monkeypatch):
    source = tmp_path / "source"
    expected = make_fixtures(source)
    monkeypatch.setattr(pipeline, "utcnow", lambda: "2026-01-01T00:00:00+00:00")
    real_thumbnail = pipeline.write_thumbnail
    serial = _settings(monkeypatch, tmp_path / "serial", source, cpu_slots=1, ssd_workers=1)
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "write_thumbnail",
                      lambda image, digest, settings, **_: real_thumbnail(image, digest, settings))
        serial_ctx = _context(serial)
        pipeline.run_scan(serial_ctx)

    decode_calls = Counter()
    counter_lock = Lock()
    real_decode = pipeline._decode

    def count_decodes(stream, fmt, ext, digest, settings, ctx, cpu_pool):
        with counter_lock:
            decode_calls[digest] += 1
        return real_decode(stream, fmt, ext, digest, settings, ctx, cpu_pool)

    monkeypatch.setattr(pipeline, "_decode", count_decodes)
    parallel = _settings(monkeypatch, tmp_path / "parallel", source, cpu_slots=4)
    parallel_ctx = _context(parallel)
    pipeline.run_scan(parallel_ctx)
    contents, files, thumbs = _snapshot(parallel)
    assert (contents, files, thumbs) == _snapshot(serial)
    assert sorted(parallel_ctx.errors) == sorted(serial_ctx.errors)
    assert parallel_ctx.get_checkpoint() == serial_ctx.get_checkpoint() == {"completed_sources": [1]}

    by_path = {Path(row["rel_path"]).as_posix(): row["content_id"] for row in files}
    duplicate_ids = {by_path[path] for path in expected["exact_groups"][0]}
    assert len(duplicate_ids) == 1
    duplicate_digest = next(row["blake3"] for row in contents if row["id"] in duplicate_ids)
    assert decode_calls[duplicate_digest] == 1


def test_scan_bounds_concurrent_read_buffers(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    size = 2048
    for index in range(6):
        path = source / f"{index}.png"
        Image.new("RGB", (64, 40), (index, 0, 0)).save(path)
        path.write_bytes(path.read_bytes().ljust(size, b"\0"))

    budget_waiting, two_buffers = Event(), Event()
    real_budget, real_decode = pipeline._BufferBudget, pipeline._decode
    lock = Lock()
    live_bytes = peak_bytes = 0

    class SmallBudget(real_budget):
        def __init__(self, capacity):
            super().__init__(2 * size)

        def reserve(self, length, ctx, stop):
            with self.condition:
                if length > self.available:
                    budget_waiting.set()
            return super().reserve(length, ctx, stop)

    class TrackedBuffer(io.BytesIO):
        def __init__(self, data):
            super().__init__(data)
            nonlocal live_bytes, peak_bytes
            assert len(data) == size  # Each fixture fits entirely in the hash header read.
            with lock:
                live_bytes += len(data)
                peak_bytes = max(peak_bytes, live_bytes)
                if live_bytes == 2 * size:
                    two_buffers.set()

        def close(self):
            nonlocal live_bytes
            if not self.closed:
                with lock:
                    super().close()
                    live_bytes -= size

    def hold_decode(*args, **kwargs):
        assert budget_waiting.wait(5)
        assert two_buffers.wait(5)
        return real_decode(*args, **kwargs)

    monkeypatch.setattr(pipeline, "_BufferBudget", SmallBudget)
    monkeypatch.setattr(pipeline, "io", SimpleNamespace(BytesIO=TrackedBuffer, SEEK_END=io.SEEK_END))
    monkeypatch.setattr(pipeline, "_decode", hold_decode)
    settings = _settings(monkeypatch, tmp_path / "data", source, cpu_slots=4)
    ctx = _context(settings)
    pipeline.run_scan(ctx)

    assert ctx.errors == []
    assert len(_snapshot(settings)[1]) == 6
    assert peak_bytes == 2 * size
    assert live_bytes == 0


def test_file_larger_than_buffer_budget_streams_with_identical_results(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (64, 40), "blue").save(source / "image.png")
    monkeypatch.setattr(pipeline, "utcnow", lambda: "2026-01-01T00:00:00+00:00")
    real_budget, real_decode = pipeline._BufferBudget, pipeline._decode
    inputs = []

    def track_input(stream, *args, **kwargs):
        inputs.append(isinstance(stream, io.BytesIO))
        return real_decode(stream, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_decode", track_input)
    buffered = _settings(monkeypatch, tmp_path / "buffered", source, cpu_slots=1)
    buffered_ctx = _context(buffered)
    pipeline.run_scan(buffered_ctx)
    assert 1 < (source / "image.png").stat().st_size < pipeline._MEMORY_LIMIT

    monkeypatch.setattr(pipeline, "_BufferBudget", lambda _: real_budget(1))
    streamed = _settings(monkeypatch, tmp_path / "streamed", source, cpu_slots=1)
    streamed_ctx = _context(streamed)
    pipeline.run_scan(streamed_ctx)

    assert inputs == [True, False]
    assert _snapshot(streamed) == _snapshot(buffered)
    assert streamed_ctx.errors == buffered_ctx.errors == []


@pytest.mark.parametrize("streamed", [False, True])
def test_claim_owner_retries_decode_after_oserror(tmp_path, monkeypatch, streamed):
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (64, 40), "blue").save(source / "image.png")
    settings = _settings(monkeypatch, tmp_path / "data", source, cpu_slots=1)
    if streamed:
        monkeypatch.setattr(pipeline, "_MEMORY_LIMIT", 1)
    real_decode = pipeline._decode
    calls = []

    def fail_first_decode(stream, fmt, ext, digest, *args, **kwargs):
        calls.append(digest)
        if len(calls) == 1:
            raise OSError("Transient read error after claiming")
        return real_decode(stream, fmt, ext, digest, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_decode", fail_first_decode)
    ctx = _context(settings)
    pipeline.run_scan(ctx)

    contents, files, _ = _snapshot(settings)
    assert calls == [contents[0]["blake3"]] * 2
    assert files[0]["content_id"] == contents[0]["id"]
    assert files[0]["status"] == "analyzed"
    assert ctx.errors == []


@pytest.mark.parametrize("streamed", [False, True])
def test_waiting_duplicate_decodes_after_claim_owner_fails(tmp_path, monkeypatch, streamed):
    source = tmp_path / "source"
    source.mkdir()
    first = source / "a.png"
    second = source / "b.png"
    Image.new("RGB", (64, 40), "blue").save(first)
    second.write_bytes(first.read_bytes())
    settings = _settings(monkeypatch, tmp_path / "data", source, cpu_slots=2, ssd_workers=2)
    settings.prefs.read_retry_limit = 0
    if streamed:
        monkeypatch.setattr(pipeline, "_MEMORY_LIMIT", 1)
    real_walk, real_read, real_decode = pipeline.walk, pipeline._read_once, pipeline._decode
    owner_decoding, duplicate_waiting = Event(), Event()
    calls = []

    def ordered_walk(*args):
        with closing(real_walk(*args)) as entries:
            yield from sorted(entries, key=lambda item: item.path)

    def track_claim(path, expected, ext, settings, ctx, claim, *args):
        def observed_claim(digest, before_wait):
            if path != str(second):
                return claim(digest, before_wait)
            assert owner_decoding.wait(5)

            def observed_wait():
                before_wait()
                duplicate_waiting.set()

            return claim(digest, observed_wait)

        return real_read(path, expected, ext, settings, ctx, observed_claim, *args)

    def fail_owner(stream, fmt, ext, digest, *args, **kwargs):
        calls.append(digest)
        if len(calls) == 1:
            owner_decoding.set()
            assert duplicate_waiting.wait(5)
            raise OSError("Claim owner's read failed")
        return real_decode(stream, fmt, ext, digest, *args, **kwargs)

    monkeypatch.setattr(pipeline, "walk", ordered_walk)
    monkeypatch.setattr(pipeline, "_read_once", track_claim)
    monkeypatch.setattr(pipeline, "_decode", fail_owner)
    ctx = _context(settings)
    pipeline.run_scan(ctx)

    contents, files, _ = _snapshot(settings)
    assert calls == [contents[0]["blake3"]] * 2
    assert [(row["name"], row["status"], row["content_id"]) for row in files] == [
        ("a.png", "error", None), ("b.png", "analyzed", contents[0]["id"]),
    ]
    assert ctx.errors == [(str(first), "read", "Claim owner's read failed")]


def test_scan_cleans_only_thumbnail_temps_in_real_shards(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    settings = _settings(monkeypatch, tmp_path / "data", source, cpu_slots=1)
    thumbs = settings.data_dir / "thumbs"
    stale = thumbs / "ab" / "tmpabcd_123.tmp"
    preserved = [
        thumbs / "ab" / "notes.tmp",
        thumbs / "ab" / "tmpabcd_12.tmp",
        thumbs / "ab" / "tmpabcd_123.webp",
        thumbs / "ab" / "nested" / stale.name,
        thumbs / "xyz" / stale.name,
        thumbs / stale.name,
        tmp_path / "outside" / stale.name,
    ]
    for path in [stale, *preserved]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (stale.parent / "tmp00000000.tmp").mkdir()

    link = thumbs / "cd"
    try:
        link.symlink_to(preserved[-1].parent, target_is_directory=True)
    except OSError:
        if os.name == "nt":
            subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(link), str(preserved[-1].parent)],
                           capture_output=True, check=True)
        else:
            raise

    pipeline.run_scan(_context(settings))

    assert not stale.exists()
    assert all(path.is_file() for path in preserved)
    assert (stale.parent / "tmp00000000.tmp").is_dir()


class _LoggingContext(NullJobContext):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logs = []

    def log(self, level, message, **data):
        self.logs.append((level, message, data))


def _crash_decode_worker(*args):
    os._exit(1)


@pytest.mark.parametrize("pool_failure", [None, "create", "worker"])
def test_process_scan_matches_thread_results(tmp_path, monkeypatch, pool_failure):
    source = tmp_path / "source"
    make_fixtures(source)
    monkeypatch.setattr(pipeline, "utcnow", lambda: "2026-01-01T00:00:00+00:00")
    threads = _settings(monkeypatch, tmp_path / "threads", source, cpu_slots=4)
    threads.prefs.thumbnail_size = 72
    threads.prefs.thumbnail_quality = 68
    pipeline.run_scan(_context(threads))

    attempts = []

    def fail_pool_creation(*args, **kwargs):
        attempts.append(1)
        raise OSError("Simulated process pool creation failure")

    if pool_failure == "create":
        monkeypatch.setattr(pipeline, "ProcessPoolExecutor", fail_pool_creation)
    elif pool_failure == "worker":
        monkeypatch.setattr(pipeline, "_decode_buffered", _crash_decode_worker)

    processes = _settings(monkeypatch, tmp_path / "processes", source, cpu_slots=4, cpu_processes=True)
    processes.prefs.thumbnail_size = threads.prefs.thumbnail_size
    processes.prefs.thumbnail_quality = threads.prefs.thumbnail_quality
    ctx = _context(processes, context_type=_LoggingContext)
    perf.reset()
    pipeline.run_scan(ctx)
    assert _snapshot(processes) == _snapshot(threads)
    assert ctx.get_checkpoint() == {"completed_sources": [1]}
    stages = perf.snapshot()["stages"]
    if pool_failure is None:
        assert ctx.logs == []
        assert stages["scan.cpu_process"]["items"] > 1
        assert "scan.decode" not in stages
    else:
        assert len(ctx.logs) == 1
        assert "using threads" in ctx.logs[0][1]
        assert "scan.cpu_process" not in stages
        if pool_failure == "create":
            assert len(attempts) == 1


def _slow_decode_worker(data, fmt, ext, digest, data_dir, *prefs):
    assert isinstance(data, bytes)
    shard = data_dir / "thumbs" / digest[:2]
    shard.mkdir(parents=True, exist_ok=True)
    (shard / "tmp_0123456.tmp").touch()
    (data_dir / "worker-started").touch()
    time.sleep(20)
    raise AssertionError("The scanner should have stopped this worker")


def test_cancel_while_process_worker_is_running(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    Image.new("RGB", (64, 40), "blue").save(source / "slow.png")
    settings = _settings(monkeypatch, tmp_path / "data", source, cpu_slots=1, cpu_processes=True)
    monkeypatch.setattr(pipeline, "_decode_buffered", _slow_decode_worker)
    marker = settings.data_dir / "worker-started"
    lock = Lock()

    class CancelOnWorkerStart(NullJobContext):
        cancelled_at = None

        def check(self):
            with lock:
                if not self.cancelled and marker.exists():
                    self.cancelled_at = time.monotonic()
                    self.cancelled = True
            super().check()

    ctx = _context(settings, context_type=CancelOnWorkerStart)
    with pytest.raises(JobCancelled):
        pipeline.run_scan(ctx)
    assert ctx.cancelled_at is not None
    assert time.monotonic() - ctx.cancelled_at < 2
    assert not list((settings.data_dir / "thumbs").glob("*/tmp*.tmp"))
    assert ctx.get_checkpoint() is None
    with closing(connect(settings.db_path)) as conn:
        assert conn.execute("SELECT count(*) FROM contents").fetchone()[0] == 0


@pytest.mark.parametrize("streamed", [False, True])
def test_hdd_serializes_reads_and_keeps_streamed_decode_under_permit(tmp_path, monkeypatch, streamed):
    source = tmp_path / "source"
    source.mkdir()
    for index in range(8):
        Image.new("RGB", (64, 40), (index, 0, 0)).save(source / f"{index}.png")
    settings = _settings(monkeypatch, tmp_path / "data", source, cpu_slots=4, drive_type="hdd",
                         cpu_processes=streamed)
    if streamed:
        monkeypatch.setattr(pipeline, "_MEMORY_LIMIT", 1)
    real_open = safety.open_source_readonly
    real_decode = pipeline.decode_stream
    lock = Lock()
    handles = max_handles = opens = 0
    decoding = Event()
    read_during_decode = Event()

    first_decode = True

    def track_decode(stream, *args, **kwargs):
        nonlocal first_decode
        with lock:
            observe_overlap = first_decode
            first_decode = False
            if observe_overlap:
                decoding.set()
        try:
            if observe_overlap:
                # Buffered decode should allow another read to start. Streamed
                # decode must keep the sole HDD permit, even during this wait.
                read_during_decode.wait(0.1 if streamed else 2)
            return real_decode(stream, *args, **kwargs)
        finally:
            if observe_overlap:
                decoding.clear()

    class TrackedHandle:
        def __init__(self, path):
            nonlocal handles, max_handles, opens
            with lock:
                opens += 1
                second_open = opens == 2
                handles += 1
                max_handles = max(max_handles, handles)
            if second_open and not streamed:
                decoding.wait(2)
            if decoding.is_set():
                read_during_decode.set()
            self.stream = real_open(path)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

        def __getattr__(self, attr):
            return getattr(self.stream, attr)

        def close(self):
            nonlocal handles
            if not self.stream.closed:
                self.stream.close()
                with lock:
                    handles -= 1

    monkeypatch.setattr(safety, "open_source_readonly", TrackedHandle)
    monkeypatch.setattr(pipeline, "decode_stream", track_decode)
    ctx = _context(settings)
    pipeline.run_scan(ctx)
    assert ctx.errors == []
    assert max_handles == 1
    assert not first_decode
    assert read_during_decode.is_set() == (not streamed)


def test_cancel_mid_scan_keeps_committed_files_and_skips_missing_reconciliation(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    old = source / "previous.png"
    Image.new("RGB", (64, 40), "blue").save(old)
    settings = _settings(monkeypatch, tmp_path / "data", source, cpu_slots=4)
    pipeline.run_scan(_context(settings))
    old.rename(tmp_path / "moved.png")
    for index in range(96):
        Image.new("RGB", (64, 40), (index, 0, 0)).save(source / f"{index:03}.png")

    class CancelAfterCommit(NullJobContext):
        def progress(self, *args, add_done=0, **kwargs):
            if add_done and not self.cancelled:
                self.cancelled_at = time.monotonic()
                self.cancelled = True

    ctx = _context(settings, 2, CancelAfterCommit)
    with pytest.raises(JobCancelled):
        pipeline.run_scan(ctx)
    assert time.monotonic() - ctx.cancelled_at < 2
    assert ctx.get_checkpoint() is None
    with closing(connect(settings.db_path)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
        assert conn.execute("SELECT status FROM files WHERE path=?", (str(old),)).fetchone()[0] == "analyzed"
        assert conn.execute("SELECT count(*) FROM files WHERE last_scan_job=2").fetchone()[0] == 32
        assert conn.execute("SELECT count(*) FROM contents").fetchone()[0] == 33
    pipeline.run_scan(_context(settings, 3))
    with closing(connect(settings.db_path)) as conn:
        assert conn.execute("SELECT count(*) FROM files WHERE status='analyzed'").fetchone()[0] == 96
        assert conn.execute("SELECT status FROM files WHERE path=?", (str(old),)).fetchone()[0] == "missing"
