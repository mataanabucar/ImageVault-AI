"""Lightweight, thread-safe processing-stage metrics (lead-owned).

``with stage("scan.decode"):`` records wall time per call. Busy seconds can exceed elapsed time when
workers run in parallel; ``items`` counts images (or pairs) and ``bytes`` the data read or written.
Reset when a job starts; read by the benchmark tool and the live stage-metrics UI.
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from threading import Lock

_lock = Lock()
_stats: dict[str, list] = {}       # name -> [calls, seconds, max_seconds, items, bytes]
_started = time.monotonic()


@contextmanager
def stage(name: str, items: int = 1, nbytes: int = 0):
    start = time.perf_counter()
    try:
        yield
    finally:
        record(name, time.perf_counter() - start, items, nbytes)


def record(name: str, seconds: float, items: int = 1, nbytes: int = 0) -> None:
    with _lock:
        entry = _stats.get(name)
        if entry is None:
            _stats[name] = [1, seconds, seconds, items, nbytes]
        else:
            entry[0] += 1
            entry[1] += seconds
            entry[2] = max(entry[2], seconds)
            entry[3] += items
            entry[4] += nbytes


def reset() -> None:
    global _started
    with _lock:
        _stats.clear()
        _started = time.monotonic()


def snapshot() -> dict:
    with _lock:
        elapsed = time.monotonic() - _started
        stages = {
            name: {"calls": c, "busy_s": round(s, 4), "max_ms": round(m * 1000, 2), "items": i, "bytes": b,
                   "ms_per_item": round(s * 1000 / i, 3) if i else None,
                   "items_per_busy_s": round(i / s, 2) if s > 0 else None}
            for name, (c, s, m, i, b) in sorted(_stats.items())
        }
    return {"elapsed_s": round(elapsed, 3), "stages": stages}


def timed_iter(name: str, iterable):
    """Yield from iterable, recording the time spent producing each item (e.g. directory walking)."""
    iterator = iter(iterable)
    while True:
        start = time.perf_counter()
        try:
            item = next(iterator)
        except StopIteration:
            record(name, time.perf_counter() - start, 0)
            return
        record(name, time.perf_counter() - start)
        yield item
