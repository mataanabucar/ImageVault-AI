"""Compare indexed hashes with other libraries, holding only small batches in memory."""
import json
from contextlib import closing

from ..config import get_settings
from ..db.database import connect, transaction
from ..dedup.candidates import HashIndex, _bands, signatures
from ..libraries import inactive_connection
from .registry import register

_CONTENT = """SELECT c.id,c.blake3,c.phash,c.pdq,c.pdq_quality,
              (SELECT min(f.path) FROM files f WHERE f.content_id=c.id
                            AND f.excluded=0 AND f.status NOT IN ('missing','error')) AS representative
              FROM contents c"""
_BATCH = 256
_PROPOSALS = 160


def result_prefix(job_id):
    return f"cross-duplicates:{job_id}:"


def _visual_distance(a, b, prefs):
    row, (ap, ad) = a
    other, (bp, bd) = b
    if ap is not None and bp is not None and (distance := (ap ^ bp).bit_count()) <= prefs.dedup_phash_radius:
        return distance
    if (ad is not None and bd is not None and min(row["pdq_quality"] or 0, other["pdq_quality"] or 0) >= 25
            and (distance := (ad ^ bd).bit_count()) <= prefs.dedup_pdq_radius):
        return distance
    return None


def _hash_index(conn, other, prefs, ctx):
    index = HashIndex(conn, prefs)
    conn.execute("DROP TABLE IF EXISTS temp.cross_visual_contents")
    conn.execute("""CREATE TEMP TABLE cross_visual_contents(
        id INTEGER PRIMARY KEY,blake3 TEXT,phash INTEGER,pdq BLOB,pdq_quality INTEGER,representative TEXT)""")
    hashes = other.execute(f"""SELECT * FROM ({_CONTENT})
                              WHERE (phash IS NOT NULL OR pdq_quality>=25) AND representative IS NOT NULL""")
    while batch := hashes.fetchmany(_BATCH):
        ctx.check()
        conn.executemany("INSERT INTO cross_visual_contents VALUES (?,?,?,?,?,?)", batch)
        bands = []
        for item in batch:
            phash, pdq = signatures(item)
            if phash is not None:
                bands.extend((0, 0, band, value, item["id"]) for band, value in _bands(phash, 8))
            if pdq is not None and (item["pdq_quality"] or 0) >= 25:
                bands.extend((1, 0, band, value, item["id"]) for band, value in _bands(pdq, 16))
        conn.executemany("INSERT INTO ws_b_bands VALUES (?,?,?,?,?)", bands)
    return index


def _visual_candidates(conn, index, row, phash, pdq):
    ids = set()
    for kind, value, bits, radius in ((0, phash, 8, index.phash_radius), (1, pdq, 16, index.pdq_radius)):
        if value is None or (kind == 1 and (row["pdq_quality"] or 0) < 25):
            continue
        hits = index._lookup(kind, value, bits, 0, fuzzy=radius >= bits)
        ids.update(sorted(hits, key=lambda candidate: (-hits[candidate], candidate))[:_PROPOSALS])
    return conn.execute("""SELECT * FROM cross_visual_contents
                           WHERE id IN (SELECT value FROM json_each(?)) AND blake3<>? ORDER BY id""",
                        (json.dumps(sorted(ids)), row["blake3"]))


def _matches(conn, other, mode, prefs, ctx):
    index = _hash_index(conn, other, prefs, ctx) if mode == "visual" else None
    rows = conn.execute(f"SELECT * FROM ({_CONTENT}) WHERE representative IS NOT NULL ORDER BY id")
    for row in rows:
        ctx.check()
        exact = other.execute(f"SELECT * FROM ({_CONTENT}) WHERE blake3=? AND representative IS NOT NULL",
                              (row["blake3"],)).fetchone()
        if exact:
            yield row, exact, "exact", 0
        if index is not None:
            own = row, signatures(row)
            cursor = _visual_candidates(conn, index, row, *own[1])
            while batch := cursor.fetchmany(_BATCH):
                ctx.check()
                for item in batch:
                    distance = _visual_distance(own, (item, signatures(item)), prefs)
                    if distance is not None:
                        yield row, item, "visual", distance
        ctx.progress(add_done=1, stage="cross_library_dedup")


@register("cross_library_dedup")
def run(ctx):
    settings = get_settings()
    prefix = result_prefix(ctx.job_id)
    with closing(connect(ctx.db_path)) as conn:
        conn.execute("PRAGMA temp_store=FILE")
        conn.execute("DELETE FROM settings WHERE key GLOB ?", (prefix + "*",))
        items, sequence = [], 0

        def flush():
            nonlocal sequence
            if items:
                with transaction(conn):
                    conn.execute("INSERT INTO settings(key,value_json) VALUES (?,?)",
                                 (f"{prefix}{sequence:012d}", json.dumps(items)))
                items.clear()
                sequence += 1

        try:
            for library_id in ctx.params["library_ids"]:
                with inactive_connection(settings, library_id) as other:
                    for row, match, kind, distance in _matches(conn, other, ctx.params["mode"], settings.prefs, ctx):
                        items.append(dict(content_id=row["id"], other_library_id=library_id,
                                          other_content_id=match["id"], other_path=match["representative"],
                                          kind=kind, distance=distance))
                        if len(items) >= _BATCH:
                            flush()
            flush()
            ctx.check()
        except BaseException:
            conn.execute("DELETE FROM settings WHERE key GLOB ?", (prefix + "*",))
            raise
