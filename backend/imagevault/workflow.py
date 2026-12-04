"""Configurable sequence of scan follow-up jobs and review counts."""
import json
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


def project_content_filter(scope):
    """Parameterized predicate for a content row aliased as c. Scope uses the scan's saved inputs."""
    if scope is None:
        return "", []
    clauses = ["""EXISTS (SELECT 1 FROM files pf WHERE pf.content_id=c.id AND pf.excluded=0
                   AND pf.status NOT IN ('missing','error')
                   AND pf.source_id IN (SELECT value FROM json_each(?)))"""]
    args = [json.dumps(scope["source_ids"])]
    filters = scope.get("filter") or {}
    if filters.get("formats"):
        clauses.append("c.format IN (SELECT value FROM json_each(?))")
        args.append(json.dumps(filters["formats"]))
    for name, column in (("min_width", "width"), ("min_height", "height")):
        if filters.get(name):
            clauses.append(f"c.{column}>=?")
            args.append(filters[name])
    return " AND " + " AND ".join(clauses), args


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
        # C6: an unchanged rescan does not re-run duplicate analysis (dedup.jobs input digest).
        "dedup": ("dedup", {"skip_if_unchanged": True}),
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
            # Duplicate decisions belong to library-wide groups. The other stages can filter by content.
            if stage != "dedup" and original_params.get("project_scope") is not None:
                ctx.params = {**params, "project_scope": original_params["project_scope"],
                              "ai_mode": original_params["ai_mode"]}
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
    project_filter, args = project_content_filter(ctx.params.get("project_scope"))
    eligible += project_filter
    with closing(connect(ctx.db_path)) as conn:
        total = conn.execute(f"SELECT count(*) {eligible}", args).fetchone()[0]
        ctx.progress(done=0, total=total, stage="faces")
        last = 0
        while rows := conn.execute(
            f"SELECT c.id,c.thumb_path {eligible} AND c.id>? ORDER BY c.id LIMIT 32", (*args, last)
        ).fetchall():
            ctx.check()
            process_contents(conn, rows, ctx=ctx)
            last = rows[-1]["id"]
            ctx.progress(add_done=len(rows), stage="faces")


def review_queue(conn):
    counts, items = {}, []
    for kind, link, query in (
        ("uncertain_duplicates", "/duplicates?status=uncertain", "SELECT count(*) FROM dup_groups WHERE status='uncertain'"),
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
    for kind, link, rows in (
        ("ambiguous_categories", "/categories?tier=review", _ambiguous_categories(conn)),
        ("category_conflicts", "/categories?view=conflicts", _category_conflicts(conn)),
    ):
        counts[kind] = sum(row["count"] for row in rows)
        items.append(dict(kind=kind, count=counts[kind], link=link, categories=rows))
    return {**counts, "items": items}


# Current evidence only: the evidence digest must equal the category's current rules_digest.
_CURRENT_EVIDENCE = """FROM category_evidence e JOIN categories c ON c.id=e.category_id
    WHERE c.enabled=1 AND c.rules_digest IS NOT NULL AND e.rules_digest=c.rules_digest"""


def _ambiguous_categories(conn):
    """Per category: current evidence with decision 'review' and no manual decision on the image.
    link selects exactly those items: /categories?category=<id>&tier=review."""
    return [dict(category_id=row[0], name=row[1], count=row[2], link=f"/categories?category={row[0]}&tier=review")
            for row in conn.execute(f"""
        SELECT c.id,c.name,count(*) {_CURRENT_EVIDENCE} AND e.decision='review'
        AND NOT EXISTS (SELECT 1 FROM content_categories a WHERE a.content_id=e.content_id
                        AND a.category_id=e.category_id AND (a.source='user' OR a.state IN ('confirmed','rejected')))
        GROUP BY c.id ORDER BY c.name COLLATE NOCASE,c.id""")]


def _category_conflicts(conn):
    """Per category: manual positive assignments whose current evidence has hard reasons.
    link selects exactly those items: /categories?category=<id>&view=conflicts
    (same rows as GET /categories/{id}/conflicts)."""
    return [dict(category_id=row[0], name=row[1], count=row[2], link=f"/categories?category={row[0]}&view=conflicts")
            for row in conn.execute(f"""
        SELECT c.id,c.name,count(*) {_CURRENT_EVIDENCE}
        AND coalesce(e.hard_reasons_json,'[]') NOT IN ('','[]')
        AND EXISTS (SELECT 1 FROM content_categories a WHERE a.content_id=e.content_id
                    AND a.category_id=e.category_id AND a.state<>'rejected'
                    AND (a.source='user' OR a.state='confirmed'))
        GROUP BY c.id ORDER BY c.name COLLATE NOCASE,c.id""")]
