"""Dedup job registration.

v0.3.1 (C6): a scan follow-up passes ``skip_if_unchanged``. Duplicate analysis is then skipped when its
inputs are identical to the inputs of the last completed analysis (no file added, changed, removed,
excluded or re-pointed; same profile, hash radii and algorithm versions). An explicit "Find duplicates"
run always analyses.
"""
from contextlib import closing
import hashlib
import json

from ..config import get_settings
from ..db.database import connect, transaction
from ..jobs.registry import register
from .engine import run_dedup
from .relations import LOCAL_VERIFICATION_VERSION

DIGEST_KEY = "dedup:last_input_digest"


def input_digest(conn, settings) -> str:
    """Digest of everything duplicate analysis reads: indexed file rows and dedup preferences."""
    prefs = settings.prefs
    digest = hashlib.blake2b(digest_size=20)
    digest.update(json.dumps([LOCAL_VERIFICATION_VERSION, prefs.dedup_profile, prefs.dedup_phash_radius,
                              prefs.dedup_pdq_radius, prefs.max_decode_pixels]).encode())
    rows = conn.execute("""
        SELECT f.id,f.path,f.content_id,f.excluded,f.status,f.size,f.mtime_ns,f.origin,c.decode_status
        FROM files f LEFT JOIN contents c ON c.id=f.content_id ORDER BY f.id""")
    while batch := rows.fetchmany(5000):
        digest.update(repr([tuple(row) for row in batch]).encode())
    return digest.hexdigest()


def stored_digest(conn):
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (DIGEST_KEY,)).fetchone()
    return json.loads(row[0]) if row else None


@register("dedup")
def run(ctx):
    settings = get_settings()
    with closing(connect(ctx.db_path)) as conn:
        before = input_digest(conn, settings)
        if (ctx.params or {}).get("skip_if_unchanged") and stored_digest(conn) == before:
            ctx.log("info", "Duplicate analysis skipped: nothing was added, changed or removed since the last run")
            return
        result = run_dedup(conn, ctx, settings)
        # Store the inputs seen at the start: anything that changed during the run makes the next
        # follow-up analyse again.
        with transaction(conn):
            conn.execute("""INSERT INTO settings(key,value_json) VALUES (?,?)
                            ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json""",
                         (DIGEST_KEY, json.dumps(before)))
    ctx.log("info", "Deduplication completed", **result)
