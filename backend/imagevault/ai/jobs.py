"""'ai' job handler (lead-owned). Processes unique, included, decoded contents only (R-P)."""
from __future__ import annotations

from ..config import get_settings
import json
from contextlib import closing

from ..db.database import connect, log_activity, transaction
from ..jobs.context import JobCancelled, JobContext
from ..jobs.registry import register
from .categories import seed_categories

_PENDING = """SELECT c.id, c.thumb_path FROM contents c
  WHERE c.decode_status='ok' AND c.thumb_path IS NOT NULL AND {cond}
    AND EXISTS (SELECT 1 FROM files f WHERE f.content_id=c.id AND f.excluded=0 AND f.status!='missing')
  ORDER BY c.id LIMIT ?"""


@register("ai")
def run_ai(ctx: JobContext) -> None:
    from . import faces, service, text
    from .models import manager
    from ..workflow import project_content_filter

    st = get_settings()
    project_scope = ctx.params.get("project_scope")
    ai_mode = ctx.params.get("ai_mode", st.prefs.ai_mode)
    conn = connect(ctx.db_path)
    try:
        seed_categories(conn)
        text.ensure_index_tracking(conn)
        if ctx.params.get("rescore"):
            result = service.apply_categories(conn, ctx.params.get("category_ids"), ctx)
            if ctx.params.get("category_ids") is None:
                service._cache_put(conn, "category_scoring_version", 3)
            log_activity(conn, "info", "ai", f"Categories re-applied to {result['images']} images from stored embeddings")
            return
        # content_ids (AI action "reanalyze_selected"): only those images are re-run.
        selection = ctx.params.get("content_ids")
        cond, args = "c.ai_status='pending'", ()
        if selection is not None:
            cond += " AND c.id IN (SELECT value FROM json_each(?))"
            args = (json.dumps([int(c) for c in selection]),)
        if ctx.params.get("recompute"):
            if selection is not None:
                conn.execute("UPDATE contents SET ai_status='pending' WHERE id IN (SELECT value FROM json_each(?))", args)
            else:
                conn.execute("UPDATE contents SET ai_status='pending' WHERE ai_status!='pending'")
        scope_filter, scope_args = project_content_filter(project_scope)
        cond += scope_filter
        args = (*args, *scope_args)
        total = conn.execute("SELECT COUNT(*) FROM (" + _PENDING.format(cond=cond) + ")",
                             (*args, 10**12)).fetchone()[0]
        ctx.progress(0, total, stage="classify")
        manager().pick_device()
        done = 0
        bs = max(64, st.limits.ai_batch_size * 4)  # DB fetch chunk; GPU batching is adaptive inside
        while True:
            ctx.check()
            rows = conn.execute(_PENDING.format(cond=cond), (*args, bs)).fetchall()
            if not rows:
                break
            try:
                mode = "fast" if ai_mode == "balanced" else ai_mode
                service.analyze_batch(conn, rows, do_people=ctx.params.get("people", True), mode=mode, ctx=ctx)
            except JobCancelled:
                raise
            except Exception as e:  # never loop forever on one bad batch
                ctx.error(None, "classify", f"{type(e).__name__}: {e}")
                with transaction(conn):
                    conn.executemany("UPDATE contents SET ai_status='error' WHERE id=?", ((r["id"],) for r in rows))
            done += len(rows)
            ctx.progress(done, total, stage="classify", add_done=0)
        if ctx.params.get("faces", st.prefs.face_grouping_enabled) and ai_mode != "fast":
            # Duplicate-aware: a redundant copy in a verified duplicate group shows the same faces as
            # its kept original, so it is not detected (and clustered) a second time.
            condition = """c.face_count IS NULL AND COALESCE(c.people_count,0)>0
                AND NOT EXISTS (SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                                WHERE m.content_id=c.id AND m.role='duplicate' AND g.kind='visual'
                                AND g.status IN ('confirmed','reviewed'))"""
            total_faces = conn.execute("SELECT count(*) FROM (" + _PENDING.format(cond=condition) + ")", (10**12,)).fetchone()[0]
            ctx.progress(0, total_faces, stage="faces")
            last = done_faces = 0
            while True:
                ctx.check()
                sql = _PENDING.format(cond=f"c.id>? AND {condition}")
                rows = conn.execute(sql, (last, 64)).fetchall()
                if not rows:
                    break
                faces.process_contents(conn, rows, ctx=ctx)
                last = rows[-1]["id"]
                done_faces += len(rows)
                ctx.progress(done_faces, total_faces, stage="faces")
        log_activity(conn, "info", "ai", f"AI analysis finished: {done} images on {manager().device}")
        if project_scope is None and ai_mode == "balanced" and st.prefs.ocr_enabled:
            run_text_analysis(ctx, kind="ai_ocr", all_images=False)
        if project_scope is None and ai_mode != "fast" and st.prefs.captions_for_search:
            run_text_analysis(ctx, kind="ai_captions")
    finally:
        manager().unload_all()  # free VRAM for other work (one large model at a time)
        conn.close()


@register("ai_ocr")
@register("ai_captions")
@register("ai_detailed")
def run_text_analysis(ctx: JobContext, *, kind=None, all_images=None) -> None:
    from ..naming.describe import is_text_like
    from ..naming.service import primary_categories
    from ..workflow import project_content_filter
    from . import service, text
    from .models import manager, model_lock

    st = get_settings()
    job_kind = kind or ctx.kind
    all_images = st.prefs.ocr_all_images if all_images is None else all_images
    selection = ctx.params.get("content_ids")
    criteria = ["c.id>?"]
    args = []
    if selection is not None:
        criteria.append("c.id IN (SELECT value FROM json_each(?))")
        args.append(json.dumps(selection))
    scope_filter, scope_args = project_content_filter(ctx.params.get("project_scope"))
    query = _PENDING.format(cond=" AND ".join(criteria) + scope_filter)
    args.extend(scope_args)
    with closing(connect(ctx.db_path)) as conn:
        seed_categories(conn)
        text.ensure_index_tracking(conn)
        total = conn.execute(f"SELECT count(*) FROM ({query})", (0, *args, 10**12)).fetchone()[0]
        last = done = 0
        try:
            while True:
                ctx.check()
                rows = conn.execute(query, (last, *args, 16)).fetchall()
                if not rows:
                    break
                ids = [r["id"] for r in rows]
                with model_lock:
                    if job_kind == "ai_detailed":
                        try:
                            service.analyze_batch(conn, rows, mode="advanced", detailed=True,
                                                  recheck_all=ctx.params.get("detailed", True), ctx=ctx)
                        except JobCancelled:
                            raise
                        except Exception as exc:
                            for row in rows:
                                ctx.error(None, "ai_detailed", f"Content {row['id']}: {exc}")
                    else:
                        kind = "caption" if job_kind == "ai_captions" else "ocr"
                        if kind == "ocr" and selection is None and not all_images:
                            categories = primary_categories(conn, ids, include_rules=True)
                            rows = [r for r in rows if is_text_like(categories.get(r["id"], []),
                                                                   text.cached_text(conn, r["id"], "caption") or "")]
                        targets = [r["id"] for r in rows]
                        imgs = [service._thumb(st.data_dir, r["thumb_path"]) for r in rows]
                        for cid, im in zip(targets, imgs):
                            if im is None and text.cached_text(conn, cid, kind) is None:
                                ctx.error(None, kind, f"Thumbnail unavailable for content {cid}")
                        text.extract(conn, targets, imgs, kind, force=not ctx.params.get("only_missing", True), ctx=ctx)
                last = ids[-1]
                done += len(ids)
                with transaction(conn):
                    text.refresh_index(conn, ids)
                    conn.executemany("DELETE FROM ai_index_dirty WHERE content_id=?", ((cid,) for cid in ids))
                ctx.progress(done, total, stage=job_kind)
        finally:
            manager().unload_all()


@register("search_index")
def run_search_index(ctx: JobContext) -> None:
    from .text import update_index
    with closing(connect(ctx.db_path)) as conn:
        update_index(conn, ctx.params.get("content_ids"), only_missing=ctx.params.get("only_missing", True),
                     project_scope=ctx.params.get("project_scope"), ctx=ctx)


@register("model_install")
def run_model_install(ctx: JobContext) -> None:
    from .model_store import install
    ctx.check()
    ctx.progress(0, 1, stage="model_install")
    install(ctx.params["id"], ctx)
    ctx.check()
    ctx.progress(1, 1, stage="model_install")


@register("faces_recluster")
def run_faces_recluster(ctx: JobContext) -> None:
    from .faces import recluster
    with closing(connect(ctx.db_path)) as conn:
        recluster(conn, ctx)


@register("category_apply")
def run_category_apply(ctx: JobContext) -> None:
    """Re-apply categories from cached embeddings/detections only (no image inference). params:
    category_id | category_ids (None = all enabled categories). Manual decisions are never changed."""
    from . import service
    ids = ctx.params.get("category_ids")
    if ids is None and ctx.params.get("category_id") is not None:
        ids = [ctx.params["category_id"]]
    with closing(connect(ctx.db_path)) as conn:
        seed_categories(conn)
        from .models import manager, model_lock
        try:
            with model_lock:      # text embeddings of new prompts may load the SigLIP text tower
                result = service.apply_categories(conn, ids, ctx)
        finally:
            manager().unload_all()
        if ids is None:
            service._cache_put(conn, "category_scoring_version", 3)
        log_activity(conn, "info", "ai", f"Category rules applied to {result['images']} images "
                                         f"({result['assigned']} automatic assignments)",
                     json.dumps({"category_ids": result["categories"]}))


@register("ai_verify")
def run_ai_verify(ctx: JobContext) -> None:
    """Advanced verification: Florence-2 captions for items in ``review`` (C1 step 'advanced')."""
    from . import service
    from .models import manager, model_lock
    with closing(connect(ctx.db_path)) as conn:
        seed_categories(conn)
        try:
            with model_lock:
                result = service.verify_uncertain(conn, ctx, content_ids=ctx.params.get("content_ids"),
                                                  category_ids=ctx.params.get("category_ids"))
        finally:
            manager().unload_all()
        log_activity(conn, "info", "ai", f"Verified {result['verified']} uncertain images; "
                                         f"{result['changed']} decisions changed")


@register("hierarchy_evaluate")
def run_hierarchy_evaluate(ctx: JobContext) -> None:
    """Hierarchical classification (ai/hierarchy.py) from cached embeddings, detections, faces and captions;
    no image inference. The SigLIP text tower loads only when the attribute prompts are not cached yet."""
    from . import hierarchy
    from .models import manager, model_lock
    with closing(connect(ctx.db_path)) as conn:
        try:
            with model_lock:
                result = hierarchy.evaluate(conn, ctx)
        finally:
            manager().unload_all()
        log_activity(conn, "info", "ai", f"Hierarchy evaluated {result['images']} images: {result['counts']}",
                     json.dumps(result))
