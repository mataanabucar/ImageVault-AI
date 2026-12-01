"""Configurable sequence of scan follow-up jobs and review counts."""
from contextlib import closing

from .config import get_settings
from .db.database import connect
from .jobs.registry import get_handler, register

STAGES = ("scan", "dedup", "classify", "faces", "ocr", "captions", "index")
ALIASES = {"auto_detect_duplicates": "workflow_dedup", "auto_classify": "workflow_classify"}


def sync_preferences(patch):
    prefs = patch.get("prefs")
    if isinstance(prefs, dict):
        for old, new in ALIASES.items():
            if new in prefs:
                prefs[old] = prefs[new]
            elif old in prefs:
                prefs[new] = prefs[old]
    return patch


def stages_for(prefs):
    return {key: getattr(prefs, f"workflow_{key}") for key in STAGES}


def run_followups(ctx, conn, settings):
    stages = ctx.params.get("workflow")
    legacy_scan = stages is None
    if legacy_scan:
        # Jobs and direct scan callers from v0.2 keep their stage and checkpoint formats.
        stages = dict.fromkeys(STAGES, False)
        stages.update(dedup=ctx.params.get("run_dedup", True), classify=ctx.params.get("run_ai", False))
    checkpoint = ctx.get_checkpoint() or {}
    finished = set(checkpoint.get("completed_stages", []))
    handlers = {
        "dedup": ("dedup", {}),
        "classify": ("ai", {} if legacy_scan else {"faces": False}),
        "faces": ("workflow_faces", {}),
        "ocr": ("ai_ocr", {"only_missing": True}),
        "captions": ("ai_captions", {"only_missing": True}),
        "index": ("search_index", {"only_missing": True}),
    }
    for stage, (kind, params) in handlers.items():
        if not stages[stage] or stage in finished:
            continue
        ctx.check()
        ctx.progress(done=0, stage=stage)
        try:
            handler = get_handler(kind)
        except KeyError:
            ctx.log("info", f"Skipped {stage}: {kind} handler is unavailable")
            continue
        original_params, original_kind = ctx.params, ctx.kind
        try:
            ctx.params = params
            ctx.kind = kind
            handler(ctx)
        finally:
            ctx.params, ctx.kind = original_params, original_kind
        finished.add(stage)
        if not legacy_scan:
            ctx.checkpoint({**checkpoint, "completed_stages": sorted(finished)})
    ctx.check()
    from .backup import daily_backup
    try:
        daily_backup(settings, conn)
    except Exception as exc:
        ctx.error(None, "backup", f"Automatic backup failed: {exc}")


@register("workflow")
def run_workflow(ctx):
    with closing(connect(ctx.db_path)) as conn:
        run_followups(ctx, conn, get_settings())


@register("workflow_faces")
def run_faces(ctx):
    from .ai.faces import process_contents

    eligible = """FROM contents c WHERE c.decode_status='ok' AND c.thumb_path IS NOT NULL
        AND c.face_count IS NULL AND (c.people_count IS NULL OR c.people_count>0)
        AND EXISTS (SELECT 1 FROM files f WHERE f.content_id=c.id AND f.excluded=0
                    AND f.status NOT IN ('missing','error'))
        AND NOT EXISTS (SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                        WHERE m.content_id=c.id AND m.role='duplicate' AND g.kind='visual'
                        AND g.status IN ('confirmed','reviewed'))"""
    with closing(connect(ctx.db_path)) as conn:
        total = conn.execute(f"SELECT count(*) {eligible}").fetchone()[0]
        ctx.progress(done=0, total=total, stage="faces")
        last = 0
        while rows := conn.execute(
            f"SELECT c.id,c.thumb_path {eligible} AND c.id>? ORDER BY c.id LIMIT 32", (last,)
        ).fetchall():
            ctx.check()
            process_contents(conn, rows, ctx=ctx)
            last = rows[-1]["id"]
            ctx.progress(add_done=len(rows), stage="faces")


def review_queue(conn):
    counts, items = {}, []
    for kind, link, query in (
        ("uncertain_duplicates", "/duplicates", "SELECT count(*) FROM dup_groups WHERE status='uncertain'"),
        ("low_confidence_categories", "/categories", """
            SELECT count(DISTINCT cc.content_id) FROM content_categories cc
            JOIN categories c ON c.id=cc.category_id
            WHERE cc.source='ai' AND cc.state='auto' AND c.enabled=1 AND cc.score<c.threshold
        """),
        ("unnamed_people", "/people", """
            SELECT count(*) FROM face_clusters WHERE trim(coalesce(name,''))='' AND face_count>0
        """),
        ("failed_files", "/library", """
            SELECT count(*) FROM files f LEFT JOIN contents c ON c.id=f.content_id
            WHERE f.status='error' OR (f.status<>'missing' AND c.decode_status IN ('corrupt','error'))
        """),
        ("unverified_exports", "/consolidation", """
            SELECT count(*) FROM exports e WHERE e.dry_run=0 AND e.state='completed' AND NOT EXISTS (
                SELECT 1 FROM archive_verifications a WHERE a.export_id=e.id AND a.state='completed'
            )
        """),
    ):
        counts[kind] = conn.execute(query).fetchone()[0]
        items.append(dict(kind=kind, count=counts[kind], link=link))
    return {**counts, "items": items}
