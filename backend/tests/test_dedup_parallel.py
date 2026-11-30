"""Check dedup output determinism and equivalence of batched hash probes."""
from contextlib import closing
import random
import sqlite3
from threading import Event, Lock, get_ident
from time import monotonic

import numpy as np
import pytest

from imagevault.config import ProcessingPrefs
from imagevault.db.database import to_signed64
from imagevault.dedup import engine, relations
from imagevault.dedup.candidates import HashIndex, _BUCKET_LIMIT, _bands
from imagevault.jobs.context import JobCancelled, NullJobContext
from test_dedup_pipeline import library  # noqa: F401


def _snapshot(conn):
    queries = (
        "SELECT * FROM dup_pairs ORDER BY a_id,b_id",
        "SELECT * FROM dup_groups ORDER BY id",
        "SELECT * FROM dup_members ORDER BY group_id,content_id",
    )
    return [[tuple(row) for row in conn.execute(query)] for query in queries]


@pytest.mark.parametrize("library", [None, "local"], indirect=True)
def test_parallel_verification_matches_serial(library, monkeypatch):
    conn, settings, *_ = library
    monkeypatch.setattr(engine, "utcnow", lambda: "2026-01-01T00:00:00+00:00")
    owner = get_ident()
    lock = Lock()
    active = peak = comparisons = 0
    local_pixel_verifier = engine.local_pixel_verifier

    def track_verifications(*args, **kwargs):
        compare = local_pixel_verifier(*args, **kwargs)

        def tracked(*args, **kwargs):
            nonlocal active, peak, comparisons
            with lock:
                active += 1
                peak = max(peak, active)
                comparisons += 1
            try:
                return compare(*args, **kwargs)
            finally:
                with lock:
                    active -= 1

        return tracked

    monkeypatch.setattr(engine, "local_pixel_verifier", track_verifications)

    class CallingThreadContext(NullJobContext):
        def check(self):
            assert get_ident() == owner
            super().check()

        def error(self, path, stage, message):
            assert get_ident() == owner
            super().error(path, stage, message)

    snapshots = []
    for workers, ram_budget_gb in ((1, 6), (4, 6), (8, 6), (8, 1 / 1024 ** 3)):
        settings.limits.cpu_workers = workers
        settings.limits.ram_budget_gb = ram_budget_gb
        peak = comparisons = 0
        # Start each run with the same cold database, including IDs and timestamps.
        # The default same-thread check also guards all uses of the SQLite connection.
        with closing(sqlite3.connect(":memory:", isolation_level=None)) as target:
            conn.backup(target)
            target.row_factory = sqlite3.Row
            target.execute("PRAGMA foreign_keys=ON")
            ctx = CallingThreadContext()
            result = engine.run_dedup(target, ctx, settings)
            assert not ctx.errors
            assert result["pairs_reused"] == 0
            assert result["pairs"] > 0
            assert result["visual_groups"] > 0
            snapshots.append(_snapshot(target))
        if ram_budget_gb < 1:
            assert comparisons > 1
            assert peak == 1

    assert all(snapshot == snapshots[0] for snapshot in snapshots[1:])


def test_pixel_cache_evicts_by_bytes_and_skips_oversized_entries():
    cache = relations._ImageCache(maxsize=8, max_bytes=12)
    loads = []

    def load(size):
        loads.append(size)
        return np.empty(size, dtype=np.uint8), np.empty(size, dtype=np.uint8)

    first = cache.get("first", load, 3)
    cache.get("second", load, 2)
    assert cache.get("first", load, 3) is first
    cache.get("third", load, 3)
    oversized = cache.get("oversized", load, 7)
    assert cache.get("oversized", load, 7) is not oversized
    assert cache.get("first", load, 3) is first
    cache.get("second", load, 2)
    assert loads == [3, 2, 3, 7, 7, 2]


def test_cancellation_stops_before_fine_pass(library, monkeypatch):
    conn, settings, *_ = library
    settings.limits.cpu_workers = 4
    settings.limits.ram_budget_gb = 1 / 1024 ** 3
    conn.execute("UPDATE contents SET upscale_score=0")
    before = _snapshot(conn)
    stopping = Event()
    fine_started = Event()
    overview_started = []
    monkeypatch.setattr(engine, "Event", lambda: stopping)

    class CancelDuringOverview(NullJobContext):
        def check(self):
            if overview_started:
                raise JobCancelled()

    def overview(first, second, *, upscaled):
        assert not upscaled
        overview_started.append(monotonic())
        assert stopping.wait(3), "Job thread did not signal cancellation"
        return {}

    def fine(first, second):
        fine_started.set()
        return None

    monkeypatch.setattr(relations, "pixel_evidence", overview)
    monkeypatch.setattr(relations, "fine_evidence", fine)
    with pytest.raises(JobCancelled):
        engine.run_dedup(conn, CancelDuringOverview(), settings)

    assert len(overview_started) == 1
    assert monotonic() - overview_started[0] < 3
    assert not fine_started.is_set()
    assert conn.execute("SELECT count(*) FROM ws_b_pairs").fetchone()[0] == 0
    assert _snapshot(conn) == before


class _PerProbeIndex(HashIndex):
    def _lookup(self, kind, value, bits, aspect, *, fuzzy=False):
        hits = {}
        probes = [0] + ([1 << bit for bit in range(bits)] if fuzzy else [])
        for band, key in _bands(value, bits):
            for xor in probes:
                rows = self.conn.execute("""
                    SELECT id FROM ws_b_bands WHERE kind=? AND aspect=? AND band=? AND value=?
                    ORDER BY id DESC LIMIT ?
                """, (kind, aspect, band, key ^ xor, _BUCKET_LIMIT))
                for (candidate,) in rows:
                    hits[candidate] = hits.get(candidate, 0) + (2 if xor == 0 else 1)
        return hits


@pytest.mark.parametrize("radii", [(7, 15), (12, 70)])
def test_batched_hash_proposals_match_per_probe_lookup(radii):
    rng = random.Random(776)
    image_rng = np.random.default_rng(776)
    families = [(rng.getrandbits(64), rng.getrandbits(256)) for _ in range(6)]
    grays = [image_rng.integers(0, 256, size=(96, 120), dtype=np.uint8) for _ in families]
    prefs = ProcessingPrefs(dedup_phash_radius=radii[0], dedup_pdq_radius=radii[1])
    with closing(sqlite3.connect(":memory:")) as batched_db, closing(sqlite3.connect(":memory:")) as reference_db:
        batched = HashIndex(batched_db, prefs)
        reference = _PerProbeIndex(reference_db, prefs)
        for key in range(1, 121):
            # Crowd some buckets past their cap and generate both exact and one-bit probes.
            family = 0 if key <= 48 else rng.randrange(len(families))
            phash, pdq = families[family]
            if key % 3 == 0:
                phash ^= 1 << rng.randrange(64)
                pdq ^= 1 << rng.randrange(256)
            row = {
                "id": key,
                "width": 120 if key <= 48 else rng.choice([96, 105, 120, 135, 192]),
                "height": 96,
                "phash": to_signed64(phash) if key % 23 else None,
                "pdq": pdq.to_bytes(32, "big") if key % 17 else None,
                "pdq_quality": 20 if key % 19 == 0 else 90,
            }
            gray = grays[family] if key % 4 else None
            assert list(batched.proposals(row, gray)) == list(reference.proposals(row, gray))
