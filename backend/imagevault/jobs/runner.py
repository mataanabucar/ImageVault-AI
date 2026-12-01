"""Durable job queue with one executor and cooperative controls."""
from __future__ import annotations

import json
import logging
import time
from contextlib import closing, contextmanager
from queue import Queue
from threading import Event, Lock, Thread

from ..api.schemas import Job
from ..config import get_settings
from ..db.database import connect, init_db, log_activity, transaction, utcnow
from ..scanner.identity import source_snapshot
from .context import JobCancelled, JobContext
from .handlers import load_all
from .registry import get_handler

logger = logging.getLogger(__name__)


class InvalidJobState(ValueError):
    pass


def job_from_row(row) -> Job:
    return Job(**dict(row), params=json.loads(row["params_json"]))


class PersistedJobContext(JobContext):
    def __init__(self, db_path, conn, row):
        self.db_path = db_path
        self.job_id, self.kind = row["id"], row["kind"]
        self.params = json.loads(row["params_json"])
        self.conn = conn
        self.cancelled = Event()
        self.ready = Event()
        self.ready.set()
        self.interrupt = False
        self._checkpoint = json.loads(row["checkpoint_json"]) if row["checkpoint_json"] else None
        self.done, self.total, self.bytes_done = row["progress_done"], row["progress_total"], row["bytes_done"]
        self.stage, self.message = row["stage"], row["message"]
        self.errors = row["error_count"]
        self._dirty = False
        self._last_flush = time.monotonic()
        self._last_done = self.done
        self._rate = None

    def check(self):
        while not self.ready.wait(0.1):
            if self.cancelled.is_set():
                raise JobCancelled()
        if self.cancelled.is_set():
            raise JobCancelled()

    def progress(self, done=None, total=None, *, stage=None, add_done=0, add_bytes=0, message=None):
        self.done = (self.done if done is None else done) + add_done
        self.total = self.total if total is None else total
        self.bytes_done += add_bytes
        self.stage = stage if stage is not None else self.stage
        self.message = message if message is not None else self.message
        self._dirty = True
        self.flush()

    def flush(self, *, force=False):
        now = time.monotonic()
        interval = now - self._last_flush
        if not self._dirty or (interval < 0.5 and not force):
            return
        if interval >= 0.5:
            rate = max(0.0, (self.done - self._last_done) / interval)
            self._rate = rate if self._rate is None else 0.65 * self._rate + 0.35 * rate
        eta = max(0, self.total - self.done) / self._rate if self.total is not None and self._rate else None
        self.conn.execute(
            """UPDATE jobs SET stage=?,progress_done=?,progress_total=?,bytes_done=?,rate=?,eta_seconds=?,
                  error_count=?,message=? WHERE id=?""",
            (self.stage, self.done, self.total, self.bytes_done, self._rate, eta, self.errors, self.message, self.job_id),
        )
        self._last_done, self._last_flush, self._dirty = self.done, now, False

    def error(self, path, stage, message):
        self.conn.execute("INSERT INTO job_errors(job_id,path,stage,error,created_at) VALUES (?,?,?,?,?)",
                          (self.job_id, path, stage, message, utcnow()))
        self.errors += 1
        self._dirty = True
        self.flush()

    def checkpoint(self, state):
        self.conn.execute("UPDATE jobs SET checkpoint_json=? WHERE id=?", (json.dumps(state), self.job_id))
        self._checkpoint = state

    def get_checkpoint(self):
        return self._checkpoint

    def log(self, level, message, **data):
        log_activity(self.conn, level, self.kind, message, json.dumps(data) if data else None)


class JobRunner:
    def __init__(self, db_path):
        self.db_path = db_path
        init_db(db_path)
        load_all()
        self._lock = Lock()
        self._queue = Queue()
        self._active = None
        self._stopping = False
        with closing(connect(db_path)) as conn, transaction(conn):
            conn.execute(
                """UPDATE jobs SET state='interrupted',finished_at=?
                   WHERE state IN ('running','paused','cancelling')""", (utcnow(),)
            )
            conn.execute("""UPDATE archive_verifications SET state='failed',finished_at=?
                            WHERE state='running'""", (utcnow(),))
            conn.execute("UPDATE sources SET status='idle' WHERE status='scanning'")
            for row in conn.execute("SELECT id FROM jobs WHERE state='queued' ORDER BY id"):
                self._queue.put(row["id"])
        self._thread = Thread(target=self._execute, name="imagevault-jobs", daemon=True)
        self._thread.start()

    def submit(self, kind, params=None):
        get_handler(kind)
        with self._lock, closing(connect(self.db_path)) as conn:
            if self._stopping:
                raise InvalidJobState("Job runner is shutting down")
            params = dict(params or {})
            with transaction(conn):
                if kind == "scan":
                    params["sources"] = source_snapshot(conn, params.get("source_ids"))
                job_id = conn.execute("INSERT INTO jobs(kind,state,params_json,created_at) VALUES (?,?,?,?)",
                                      (kind, "queued", json.dumps(params), utcnow())).lastrowid
            self._queue.put(job_id)
            return job_id

    def get_job(self, job_id: int) -> Job:
        with closing(connect(self.db_path)) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            return job_from_row(row)

    def control(self, job_id, action):
        with self._lock, closing(connect(self.db_path)) as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            state = row["state"]
            active = self._active if self._active and self._active.job_id == job_id else None
            if action == "pause" and state in ("queued", "running"):
                if active:
                    active.ready.clear()
                new_state = "paused"
            elif action == "resume" and state in ("paused", "interrupted"):
                new_state = "running" if active else "queued"
                if active:
                    active.ready.set()
            elif action == "cancel" and state in ("queued", "running", "paused", "interrupted"):
                new_state = "cancelling" if active else "cancelled"
                if active:
                    active.cancelled.set()
                    active.ready.set()
            else:
                raise InvalidJobState(f"Cannot {action} a {state} job")
            conn.execute("UPDATE jobs SET state=?,finished_at=? WHERE id=?",
                         (new_state, utcnow() if new_state == "cancelled" else None, job_id))
            if new_state == "queued":
                self._queue.put(job_id)
            return conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()

    def _execute(self):
        with closing(connect(self.db_path)) as conn:
            while (job_id := self._queue.get()) is not None:
                with self._lock:
                    if self._stopping:
                        return
                    row = conn.execute("SELECT * FROM jobs WHERE id=? AND state='queued'", (job_id,)).fetchone()
                    if row is None:
                        continue
                    ctx = PersistedJobContext(self.db_path, conn, row)
                    conn.execute("UPDATE jobs SET state='running',started_at=coalesce(started_at,?) WHERE id=?",
                                 (utcnow(), job_id))
                    self._active = ctx
                    from .. import perf
                    perf.reset()
                state, message = "completed", None
                try:
                    ctx.check()
                    get_handler(ctx.kind)(ctx)
                except JobCancelled:
                    state = "cancelled"
                except Exception as exc:
                    logger.exception("Job %s failed", job_id)
                    state, message = "failed", str(exc)
                    ctx.error(None, ctx.stage or ctx.kind, message)
                with self._lock, transaction(conn):
                    if ctx.interrupt:
                        state = "interrupted"
                    elif ctx.cancelled.is_set():
                        state = "cancelled"
                    ctx.flush(force=True)
                    conn.execute(
                        """UPDATE jobs SET state=?,finished_at=?,eta_seconds=NULL,message=coalesce(?,message)
                           WHERE id=?""", (state, utcnow(), message, job_id),
                    )
                    self._active = None

    def shutdown(self):
        with self._lock:
            self._stopping = True
            if self._active:
                if not self._active.cancelled.is_set():
                    self._active.interrupt = True
                self._active.cancelled.set()
                self._active.ready.set()
            self._queue.put(None)
        self._thread.join()


_runner = None
_runner_lock = Lock()


@contextmanager
def idle_runner():
    """Prevent job submissions and starts while library data is being replaced."""
    runner = get_runner()
    with _runner_lock, runner._lock, closing(connect(runner.db_path)) as conn:
        if runner is not _runner or runner._stopping or conn.execute(
            "SELECT 1 FROM jobs WHERE state IN ('queued','running','paused','cancelling') LIMIT 1"
        ).fetchone():
            raise InvalidJobState("Finish or cancel active jobs first")
        yield


def get_runner():
    global _runner
    with _runner_lock:
        db_path = get_settings().db_path
        if _runner is None or _runner.db_path != db_path:
            if _runner is not None:
                _runner.shutdown()
            _runner = JobRunner(db_path)
        return _runner


def stop_runner(runner=None):
    global _runner
    with _runner_lock:
        if _runner is not None and (runner is None or _runner is runner):
            _runner.shutdown()
            _runner = None
