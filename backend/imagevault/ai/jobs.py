"""'ai' job handler (lead-owned). Processes unique, included, decoded contents only (R-P)."""
from __future__ import annotations

from ..config import get_settings
from ..db.database import connect, log_activity
from ..jobs.context import JobContext
from ..jobs.registry import register
from .categories import seed_categories

_PENDING = """SELECT c.id, c.thumb_path FROM contents c
  WHERE c.decode_status='ok' AND c.thumb_path IS NOT NULL AND {cond}
    AND EXISTS (SELECT 1 FROM files f WHERE f.content_id=c.id AND f.excluded=0 AND f.status!='missing')
  ORDER BY c.id LIMIT ?"""


@register("ai")
def run_ai(ctx: JobContext) -> None:
    from . import faces, service
    from .models import manager
    st = get_settings()
    conn = connect(st.db_path)
    try:
        seed_categories(conn)
        if ctx.params.get("rescore"):
            n = service.rescore_all(conn, ctx)
            log_activity(conn, "info", "ai", f"Categories re-applied to {n} images from stored embeddings")
            return
        if ctx.params.get("recompute"):
            conn.execute("UPDATE contents SET ai_status='pending' WHERE ai_status!='pending'")
        total = conn.execute("SELECT COUNT(*) FROM (" + _PENDING.format(cond="c.ai_status='pending'") + ")",
                             (10**12,)).fetchone()[0]
        ctx.progress(0, total, stage="classify")
        manager().pick_device()
        done = 0
        bs = max(64, st.limits.ai_batch_size * 4)  # DB fetch chunk; GPU batching is adaptive inside
        while True:
            ctx.check()
            rows = conn.execute(_PENDING.format(cond="c.ai_status='pending'"), (bs,)).fetchall()
            if not rows:
                break
            try:
                n = service.analyze_batch(conn, rows, do_people=ctx.params.get("people", True))
            except Exception as e:  # never loop forever on one bad batch
                ctx.error(None, "classify", f"{type(e).__name__}: {e}")
                conn.executemany("UPDATE contents SET ai_status='error' WHERE id=?", [(r["id"],) for r in rows])
                n = len(rows)
            done += len(rows)
            ctx.progress(done, total, stage="classify", add_done=0)
        if ctx.params.get("faces", st.prefs.face_grouping_enabled):
            # Duplicate-aware: a redundant copy in a verified duplicate group shows the same faces as
            # its kept original, so it is not detected (and clustered) a second time.
            rows = conn.execute(_PENDING.format(cond="""c.face_count IS NULL AND COALESCE(c.people_count,0)>0
                AND NOT EXISTS (SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                                WHERE m.content_id=c.id AND m.role='duplicate' AND g.kind='visual'
                                AND g.status IN ('confirmed','reviewed'))"""), (10**12,)).fetchall()
            ctx.progress(0, len(rows), stage="faces")
            for i in range(0, len(rows), 64):
                ctx.check()
                faces.process_contents(conn, rows[i:i + 64])
                ctx.progress(min(i + 64, len(rows)), len(rows), stage="faces")
        log_activity(conn, "info", "ai", f"AI analysis finished: {done} images on {manager().device}")
    finally:
        manager().unload_all()  # free VRAM for other work (one large model at a time)
        conn.close()
