"""Disk-backed bounded multi-index hashing and optional semantic proposals."""
from __future__ import annotations

import json
import math

import cv2
import numpy as np

from ..db.database import to_unsigned64
from ..media.analysis import perceptual_hash
from .relations import distance

# Highly populated buckets are sampled by ID. All proposals still pass the
# configured full-hash distance and independent thumbnail verification.
_BUCKET_LIMIT = 24
_PROPOSAL_LIMIT = 160


def signatures(row):
    phash = row["phash"]
    return (to_unsigned64(phash) if phash is not None else None,
            int.from_bytes(row["pdq"], "big") if row["pdq"] and len(row["pdq"]) == 32 else None)


def _bands(value, bits):
    mask = (1 << bits) - 1
    for number in range(64 // bits if bits == 8 else 256 // bits):
        yield number, (value >> (number * bits)) & mask


def _tiles(gray):
    h, w = gray.shape
    if min(h, w) < 80:
        return
    for size, positions in ((0.65, (0, 0.5, 1)), (0.80, (0.5,))):
        th, tw = round(h * size), round(w * size)
        for py in positions:
            for px in positions:
                x, y = round((w - tw) * px), round((h - th) * py)
                yield perceptual_hash(gray[y:y + th, x:x + tw])


class HashIndex:
    def __init__(self, conn, prefs):
        self.conn = conn
        self.phash_radius = min(64, max(0, prefs.dedup_phash_radius))
        self.pdq_radius = min(256, max(0, prefs.dedup_pdq_radius))
        conn.execute("""CREATE TEMP TABLE IF NOT EXISTS ws_b_bands (
            kind INTEGER, aspect INTEGER, band INTEGER, value INTEGER, id INTEGER,
            PRIMARY KEY(kind, aspect, band, value, id)) WITHOUT ROWID""")
        conn.execute("DELETE FROM ws_b_bands")

    def _lookup(self, kind, value, bits, aspect, *, fuzzy=False):
        hits = {}
        probes = [0] + ([1 << index for index in range(bits)] if fuzzy else [])
        buckets = [(band, key ^ xor, 1 if xor else 2)
                   for band, key in _bands(value, bits) for xor in probes]
        # Keep LIMIT inside each indexed seek so even a hot bucket costs at
        # most _BUCKET_LIMIT rows. JSON carries the probes and streams each
        # bounded list back in one statement.
        rows = self.conn.execute("""
            SELECT candidates.value, json_extract(probes.value, '$[2]')
            FROM json_each(?) AS probes
            CROSS JOIN json_each((
                SELECT json_group_array(id) FROM (
                    SELECT id FROM ws_b_bands
                    WHERE kind=? AND aspect=?
                    AND band=json_extract(probes.value, '$[0]')
                    AND value=json_extract(probes.value, '$[1]')
                    ORDER BY id DESC LIMIT ?
                )
            )) AS candidates
        """, (json.dumps(buckets, separators=(",", ":")), kind, aspect, _BUCKET_LIMIT))
        for candidate, votes in rows:
            hits[candidate] = hits.get(candidate, 0) + votes
        return hits

    def proposals(self, row, gray):
        key = row["id"]
        phash, pdq = signatures(row)
        aspect = math.floor(math.log(row["width"] / row["height"]) / 0.14)
        tiles = list(_tiles(gray)) if gray is not None and phash is not None else []
        hits = {}
        for bucket in range(aspect - 1, aspect + 2):
            lookups = []
            if phash is not None:
                lookups.append((0, phash, 8, self.phash_radius >= 8))
            if pdq is not None and (row["pdq_quality"] or 0) >= 25:
                lookups.append((1, pdq, 16, self.pdq_radius >= 16))
            for kind, value, bits, fuzzy in lookups:
                for candidate, votes in self._lookup(kind, value, bits, bucket, fuzzy=fuzzy).items():
                    hits[candidate] = hits.get(candidate, 0) + votes

        for candidate, _ in sorted(hits.items(), key=lambda pair: (-pair[1], -pair[0]))[:_PROPOSAL_LIMIT]:
            yield candidate, False

        crop_hits = {}
        # Require multiple matching bands before adding a tile proposal.
        for kind, value in [(2, tile) for tile in tiles] + ([(3, phash)] if phash is not None else []):
            for candidate, votes in self._lookup(kind, value, 8, 0).items():
                crop_hits[candidate] = max(crop_hits.get(candidate, 0), votes)
        for candidate, votes in sorted(crop_hits.items(), key=lambda pair: (-pair[1], -pair[0]))[:24]:
            if votes >= 6:
                yield candidate, True

        bands = []
        if phash is not None:
            bands.extend((0, aspect, i, v, key) for i, v in _bands(phash, 8))
            bands.extend((2, 0, i, v, key) for i, v in _bands(phash, 8))
        if pdq is not None and (row["pdq_quality"] or 0) >= 25:
            bands.extend((1, aspect, i, v, key) for i, v in _bands(pdq, 16))
        for tile in tiles:
            bands.extend((3, 0, i, v, key) for i, v in _bands(tile, 8))
        self.conn.executemany("INSERT OR IGNORE INTO ws_b_bands VALUES (?,?,?,?,?)", bands)

    def within_radius(self, a, b):
        pa, da = signatures(a)
        pb, db = signatures(b)
        p, d = distance(pa, pb), distance(da, db)
        return ((p is not None and p <= self.phash_radius)
                or (d is not None and d <= self.pdq_radius
                    and min(a["pdq_quality"] or 0, b["pdq_quality"] or 0) >= 25))


def embedding_proposals(conn, ctx, max_index_bytes):
    """Yield bounded-window approximate cosine neighbors for compatible embeddings."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='embeddings' AND type='table'").fetchone():
        return
    models = conn.execute("""SELECT DISTINCT e.model, e.dim FROM embeddings e
                            JOIN ws_b_contents c ON c.id=e.content_id""")
    for model, dim in models:
        if not 0 < dim <= 8192:
            continue
        import faiss

        count = max(32, min(40_000, max_index_bytes // (dim * 8 + 512)))
        last = 0
        index = faiss.IndexHNSWFlat(dim, 16, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = 48
        ids = []
        while True:
            ctx.check()
            rows = conn.execute("""
                SELECT e.content_id, e.vector FROM embeddings e JOIN ws_b_contents c ON c.id=e.content_id
                WHERE e.model=? AND e.dim=? AND e.content_id>? ORDER BY e.content_id LIMIT 128
            """, (model, dim, last)).fetchall()
            if not rows:
                break
            last = rows[-1][0]
            batch = [(key, np.frombuffer(vector, dtype="<f2").astype(np.float32))
                     for key, vector in rows if len(vector) == dim * 2]
            batch = [(key, v) for key, v in batch if np.isfinite(v).all() and np.linalg.norm(v) > 0]
            if not batch:
                continue
            if len(ids) + len(batch) > count:
                index.reset()
                ids.clear()
            vectors = np.vstack([v for _, v in batch])
            faiss.normalize_L2(vectors)
            index.add(vectors)
            ids.extend(key for key, _ in batch)
            scores, neighbors = index.search(vectors, min(12, len(ids)))
            for (key, _), ranks, values in zip(batch, neighbors, scores):
                for rank, similarity in zip(ranks, values):
                    if rank >= 0 and ids[rank] != key and similarity >= 0.78:
                        yield tuple(sorted((key, ids[rank])))
