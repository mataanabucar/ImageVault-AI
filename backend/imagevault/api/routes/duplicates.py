"""Duplicate groups, review decisions and job submission."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

import hashlib
import hmac
import uuid
from typing import Optional

from pydantic import BaseModel

from ...config import get_settings
from ...db.database import transaction, utcnow
from ...dedup.engine import content_files
from ...dedup.relations import LOCAL_VERIFICATION_VERSION
from ...quality.classify import ARCHIVAL_MASTER, EQUIVALENT, REDUNDANT, VARIANT, classify_group
from ...quality.context import content_context
from ..deps import get_conn
from .images import Scope
from ..schemas import (BulkReviewApply, BulkReviewPreview, BulkReviewRequest, BulkReviewResult, DupDecision,
                       DupGroup, DupGroupPage, DupSummary, Job)

router = APIRouter()

_STATUS = ("CASE WHEN kind='visual' AND status='confirmed' AND algo_version<>"
           f"'{LOCAL_VERIFICATION_VERSION}' THEN 'uncertain' ELSE status END")
_COUNTS = f"""
    SELECT g.*, ({_STATUS}) AS effective_status,
        (SELECT count(*) FROM dup_members WHERE group_id=g.id) AS member_count,
        (SELECT count(*) FROM dup_members m JOIN files f ON f.content_id=m.content_id
            WHERE m.group_id=g.id AND f.excluded=0 AND f.status NOT IN ('missing','error')) AS file_count,
        (SELECT coalesce(sum(c.size),0) FROM dup_members m JOIN contents c ON c.id=m.content_id
            WHERE m.group_id=g.id
            AND EXISTS(SELECT 1 FROM files f WHERE f.content_id=m.content_id AND f.excluded=0
                AND f.status NOT IN ('missing','error'))
            AND ((g.user_keep_json IS NULL AND m.role='duplicate')
                OR (g.user_keep_json IS NOT NULL AND m.content_id NOT IN
                    (SELECT value FROM json_each(g.user_keep_json))))) AS candidate_bytes
    FROM dup_groups g
"""
_SIZES = f"""
    SELECT d.*, CASE WHEN status='dismissed' THEN 0
        WHEN kind='exact' THEN max(0,file_count-1) *
            coalesce((SELECT size FROM contents WHERE id=d.anchor_content_id),0)
        WHEN effective_status IN ('confirmed','reviewed') AND EXISTS(
             SELECT 1 FROM dup_members m JOIN files f ON m.content_id=f.content_id
             WHERE m.group_id=d.id AND f.excluded=0 AND f.status NOT IN ('missing','error')
             AND (CASE WHEN d.user_keep_json IS NULL THEN m.role='keep'
                       ELSE m.content_id IN (SELECT value FROM json_each(d.user_keep_json)) END))
             THEN candidate_bytes ELSE 0 END AS recoverable_bytes
    FROM ({_COUNTS}) d
"""


def _file(row):
    values = dict(row)
    values["mtime"] = datetime.fromtimestamp(row["mtime_ns"] / 1e9, timezone.utc).isoformat()
    values["origin_reasons"] = json.loads(row["origin_reasons"] or "[]")
    return values


def _members(conn, row):
    return [dict(m) for m in conn.execute("""
        SELECT c.*,m.role,m.relation,m.similarity FROM dup_members m
        JOIN contents c ON c.id=m.content_id WHERE m.group_id=?
        ORDER BY (m.content_id=?) DESC, (m.role='keep') DESC,c.id
    """, (row["id"], row["recommended_content_id"]))]


def _classify(conn, row, members):
    """Per-member archival/derivative classification + protection context (read-only)."""
    contexts = {m["id"]: content_context(content_files(conn, m["id"]), m["format"]) for m in members}
    if row["kind"] == "exact":
        files = conn.execute("""SELECT count(*) FROM files WHERE content_id=? AND excluded=0
                                AND status NOT IN ('missing','error')""", (members[0]["id"],)).fetchone()[0]
        reason = f"{files} byte-identical copies; one preferred copy goes to the archive"
        return {members[0]["id"]: {"classification": "exact_duplicate", "confidence": 1.0, "redundant": True,
                                   "reasons": [reason]}}, contexts
    return classify_group(dict(row), members, contexts), contexts


def _group(conn, row, expand=False):
    data = dict(row)
    data["status"] = row["effective_status"]
    data["recommendation"] = json.loads(row["recommendation_json"] or "{}")
    if expand:
        explicit = set(json.loads(row["user_keep_json"])) if row["user_keep_json"] else None
        data["members"] = []
        members = _members(conn, row)
        classes, contexts = _classify(conn, row, members)
        for member in members:
            key = member["id"]
            c, ctx = classes.get(key, {}), contexts.get(key, {})
            files = conn.execute("""
                SELECT * FROM files WHERE content_id=? AND excluded=0 AND status NOT IN ('missing','error')
                ORDER BY (id=?) DESC,mtime_ns,id
            """, (key, row["recommended_file_id"]))
            data["members"].append(dict(member) | {
                "content_id": key, "has_exif": bool(json.loads(member["exif_json"] or "{}")),
                "recommended": member["role"] == "keep",
                "user_keep": key in explicit if explicit is not None else None,
                "files": [_file(f) for f in files],
                "thumb_url": f"/api/thumbs/{key}", "preview_url": f"/api/contents/{key}/preview",
                "classification": c.get("classification"), "classification_confidence": c.get("confidence"),
                "classification_reasons": c.get("reasons", []), "redundant": bool(c.get("redundant")),
                "protected": bool(ctx.get("protected")), "protected_reason": ctx.get("protected_reason"),
            })
    return data


def _get_group(conn, group_id):
    row = conn.execute(f"{_SIZES} WHERE d.id=?", (group_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Duplicate group not found")
    return _group(conn, row, expand=True)


@router.get("/duplicates/summary", response_model=DupSummary)
def summary(conn=Depends(get_conn)):
    row = conn.execute(f"""
        SELECT
            sum(kind='exact') AS exact_groups,
            sum(CASE WHEN kind='exact' AND status<>'dismissed' THEN max(file_count-1,0) ELSE 0 END)
                AS exact_redundant_files,
            sum(kind='visual' AND effective_status='confirmed') AS visual_confirmed,
            sum(kind='visual' AND effective_status='uncertain') AS visual_uncertain,
            sum(status='reviewed') AS reviewed, sum(status='dismissed') AS dismissed,
            sum(CASE WHEN kind='exact' THEN recoverable_bytes ELSE 0 END) AS recoverable_bytes_exact,
            sum(CASE WHEN kind='visual' THEN recoverable_bytes ELSE 0 END) AS recoverable_bytes_visual
        FROM ({_SIZES})
    """).fetchone()
    return {key: row[key] or 0 for key in row.keys()}


@router.get("/duplicates/groups", response_model=DupGroupPage)
def list_groups(kind: Literal["exact", "visual"] | None = None,
                status: Literal["confirmed", "uncertain", "reviewed", "dismissed"] | None = None,
                offset: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000),
                expand: bool = False, conn=Depends(get_conn)):
    terms, args = [], []
    for column, value in (("kind", kind), ("effective_status", status)):
        if value is not None:
            terms.append(f"{column}=?")
            args.append(value)
    where = " WHERE " + " AND ".join(terms) if terms else ""
    total = conn.execute(f"""
        SELECT count(*) FROM (SELECT kind,({_STATUS}) AS effective_status FROM dup_groups){where}
    """, args).fetchone()[0]
    rows = conn.execute(f"""
        SELECT * FROM ({_SIZES}){where} ORDER BY confidence DESC,id LIMIT ? OFFSET ?
    """, (*args, limit, offset))
    return {"items": [_group(conn, row, expand) for row in rows], "total": total,
            "offset": offset, "limit": limit}


@router.get("/duplicates/groups/{group_id}", response_model=DupGroup)
def get_group(group_id: int, conn=Depends(get_conn)):
    return _get_group(conn, group_id)


def _automatic_status(group):
    """The status duplicate analysis assigned, ignoring any manual decision."""
    recommendation = json.loads(group["recommendation_json"] or "{}")
    verified = group["kind"] == "exact" or group["algo_version"] == LOCAL_VERIFICATION_VERSION
    # Decision v2 separates identity from quality preference (a quality tie stays confirmed).
    automatic = recommendation.get("auto_status") or (
        "confirmed" if recommendation.get("confident") else "uncertain")
    return "confirmed" if verified and automatic == "confirmed" else "uncertain"


@router.post("/duplicates/groups/{group_id}/decision", response_model=DupGroup)
def decide(group_id: int, decision: DupDecision, conn=Depends(get_conn)):
    with transaction(conn):
        group = conn.execute("SELECT * FROM dup_groups WHERE id=?", (group_id,)).fetchone()
        if group is None:
            raise HTTPException(404, "Duplicate group not found")
        explicit = None
        reviewed = utcnow()
        if decision.action == "override":
            members = {r[0] for r in conn.execute("SELECT content_id FROM dup_members WHERE group_id=?", (group_id,))}
            keeps = set(decision.keep_content_ids or [])
            if not keeps or not keeps <= members:
                raise HTTPException(422, "Choose at least one content ID from the group")
            explicit = json.dumps(sorted(keeps))
            status = "reviewed"
        elif decision.action == "accept":
            # Accept the suggested set, including variants and close contenders.
            keeps = [r[0] for r in conn.execute("""
                SELECT content_id FROM dup_members WHERE group_id=? AND role IN ('keep','variant','candidate')
                ORDER BY content_id
            """, (group_id,))]
            explicit = json.dumps(keeps) if keeps else None
            status = "reviewed"
        elif decision.action == "dismiss":
            status = "dismissed"
        else:
            status = _automatic_status(group)
            reviewed = None
        conn.execute("UPDATE dup_groups SET status=?,user_keep_json=?,reviewed_at=? WHERE id=?",
                     (status, explicit, reviewed, group_id))
    return _get_group(conn, group_id)


@router.post("/dedup/run", response_model=Job)
def submit_dedup(conn=Depends(get_conn)):
    from ...jobs.runner import InvalidJobState, get_runner
    from .jobs import job_from_row

    try:
        job_id = get_runner().submit("dedup", {})
    except InvalidJobState as exc:
        raise HTTPException(409, str(exc)) from exc
    return job_from_row(conn.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())


# ---------------------------------------------------------------- bulk review
# Bulk review only records archive-exclusion decisions (honoured by copy-only export).
# It never removes, moves or modifies any source file.

class BulkUndo(BaseModel):
    batch_id: str


_LEGACY_BULK_DEFAULT = {"compressed_derivative", "web_optimized_derivative", "resized_derivative",
                        "upscaled_derivative", "exact_duplicate"}


def _bulk_params(req: BulkReviewRequest):
    prefs = get_settings().prefs
    min_conf = prefs.bulk_review_min_confidence if req.min_confidence is None else float(req.min_confidence)
    classes = req.classes if req.classes is not None else [
        c.strip() for c in prefs.bulk_review_classes.split(",") if c.strip()]
    if req.classes is None and set(classes) == _LEGACY_BULK_DEFAULT:
        classes.append(EQUIVALENT)  # settings saved before the equivalent-quality class existed
    bad = sorted(set(classes) - REDUNDANT)
    if bad or not classes:
        raise HTTPException(422, f"Only redundant derivative classes can be bulk-excluded: "
                                 f"{sorted(REDUNDANT)}; got {bad or classes}")
    if not 0.5 <= min_conf <= 1.0:
        raise HTTPException(422, "min_confidence must be between 0.5 and 1.0")
    include_protected = (prefs.bulk_review_include_protected if req.include_protected is None
                         else bool(req.include_protected))
    return min_conf, sorted(set(classes)), include_protected


def _available(conn, content_id):
    return conn.execute("""SELECT path FROM files WHERE content_id=? AND excluded=0
        AND status NOT IN ('missing','error') ORDER BY id LIMIT 1""", (content_id,)).fetchone()


def _bulk_plan(conn, req: BulkReviewRequest) -> dict:
    min_conf, classes, include_protected = _bulk_params(req)
    groups, skipped_protected, skipped_low = [], 0, 0
    skipped_uncertain = conn.execute(
        f"SELECT count(*) FROM ({_SIZES}) WHERE kind='visual' AND effective_status='uncertain'").fetchone()[0]
    rows = conn.execute(
        f"SELECT * FROM ({_SIZES}) WHERE kind='visual' AND effective_status='confirmed' ORDER BY id").fetchall()
    skipped_stale = 0
    for row in rows:
        # Groups decided before identity/variation/preference were separated are re-checked by
        # the next duplicate analysis before they can be bulk-reviewed.
        if (json.loads(row["recommendation_json"] or "{}").get("decision_version") or 0) < 2:
            skipped_stale += 1
            continue
        members = _members(conn, row)
        by_id, contexts = _classify(conn, row, members)
        master = row["recommended_content_id"]
        master_file = _available(conn, master)
        # The master must be a confident archival master with an available file, so excluding
        # derivatives can never remove the image from the archive entirely.
        if by_id.get(master, {}).get("classification") != ARCHIVAL_MASTER or master_file is None:
            continue
        keep, exclude = [], []
        for m in members:
            c, ctx = by_id.get(m["id"], {}), contexts.get(m["id"], {})
            # Members the decision keeps by default (trade-off contenders) are never bulk-excluded,
            # whatever confidence threshold the user picks; they need an explicit per-group review.
            if (m["id"] != master and m.get("role") != "keep" and c.get("redundant")
                    and c.get("classification") in classes):
                if c["confidence"] < min_conf:
                    skipped_low += 1
                elif ctx.get("protected") and not include_protected:
                    skipped_protected += 1
                else:
                    f = _available(conn, m["id"])
                    exclude.append({"content_id": m["id"], "classification": c["classification"],
                                    "confidence": c["confidence"], "size": m["size"], "width": m["width"],
                                    "height": m["height"], "format": m["format"],
                                    "path": f["path"] if f else None, "protected": bool(ctx.get("protected")),
                                    "thumb_url": f"/api/thumbs/{m['id']}"})
                    continue
            keep.append(m["id"])
        if exclude:
            groups.append({"group_id": row["id"], "master_content_id": master, "master_path": master_file["path"],
                           "master_thumb_url": f"/api/thumbs/{master}", "keep_content_ids": sorted(keep),
                           "exclude": exclude, "bytes": sum(e["size"] for e in exclude)})
    canonical = json.dumps([min_conf, classes, include_protected,
                            [[g["group_id"], g["keep_content_ids"], sorted(e["content_id"] for e in g["exclude"])]
                             for g in groups]], separators=(",", ":"))
    return {"token": hashlib.sha256(canonical.encode()).hexdigest()[:32], "min_confidence": min_conf,
            "classes": classes, "include_protected": include_protected, "groups": groups,
            "total_groups": len(groups), "total_items": sum(len(g["exclude"]) for g in groups),
            "total_bytes": sum(g["bytes"] for g in groups), "skipped_protected": skipped_protected,
            "skipped_low_confidence": skipped_low, "skipped_uncertain_groups": skipped_uncertain,
            "skipped_stale_groups": skipped_stale}


@router.post("/duplicates/bulk-review/preview", response_model=BulkReviewPreview)
def bulk_preview(req: BulkReviewRequest = BulkReviewRequest(), conn=Depends(get_conn)):
    return _bulk_plan(conn, req)


@router.post("/duplicates/bulk-review/apply", response_model=BulkReviewResult)
def bulk_apply(req: BulkReviewApply, conn=Depends(get_conn)):
    if not req.confirm:
        raise HTTPException(400, "Explicit confirmation required (confirm=true)")
    plan = _bulk_plan(conn, req)
    if plan["token"] != req.token:
        raise HTTPException(409, "Duplicate groups changed since the preview; preview again before applying")
    batch_id = uuid.uuid4().hex[:12]
    stamp = utcnow()
    record = {"created_at": stamp, "min_confidence": plan["min_confidence"], "classes": plan["classes"],
              "items": plan["total_items"], "bytes": plan["total_bytes"], "groups": []}
    with transaction(conn):
        for g in plan["groups"]:
            prev = conn.execute("SELECT status,user_keep_json,reviewed_at FROM dup_groups WHERE id=?",
                                (g["group_id"],)).fetchone()
            keep_json = json.dumps(g["keep_content_ids"])
            record["groups"].append({"id": g["group_id"], "prev_status": prev["status"],
                                     "prev_keep": prev["user_keep_json"], "prev_reviewed_at": prev["reviewed_at"],
                                     "applied_keep": keep_json})
            conn.execute("UPDATE dup_groups SET status='reviewed', user_keep_json=?, reviewed_at=? WHERE id=?",
                         (keep_json, stamp, g["group_id"]))
        conn.execute("INSERT INTO settings(key,value_json) VALUES (?,?)",
                     (f"bulk_review_batch:{batch_id}", json.dumps(record)))
        conn.execute("INSERT INTO activity_log(ts,level,component,message,data_json) VALUES (?,?,?,?,?)",
                     (stamp, "info", "duplicates",
                      f"Bulk review {batch_id}: {plan['total_items']} derivatives excluded from the archive in "
                      f"{plan['total_groups']} groups (no source files touched)", json.dumps({"batch_id": batch_id})))
    return {"batch_id": batch_id, "groups_updated": plan["total_groups"], "items_excluded": plan["total_items"],
            "bytes": plan["total_bytes"]}


# ---------------------------------------------------------------- auto-decide (one-click consolidation)
# Picks the AI-recommended best version in every duplicate group in one step. Like bulk review it only
# records archive decisions (recorded as an undoable batch); it never touches a source file.

class AutoDecideRequest(BaseModel):
    # "recommended": keep the best version plus anything that is not clearly a copy of it (edits, crops,
    #                uncertain matches); "one_per_group": keep only the single best version of each group
    #                (meaningful variants are still kept: they are different images, never auto-excluded).
    mode: Literal["recommended", "one_per_group"] = "recommended"
    replace_decisions: bool = False     # legacy name of replace_manual
    replace_manual: bool = False        # also re-decide groups the user already reviewed or dismissed
    scope: Optional[Scope] = None       # v0.3.1: groups with a member in scope; empty = whole library

    @property
    def replace(self) -> bool:
        return bool(self.replace_manual or self.replace_decisions)


class AutoDecideApply(BaseModel):
    """Apply exactly the stored preview (decision_plans row); never regenerated."""
    plan_id: Optional[int] = None
    token: str
    confirm: bool = False


def _group_state(conn, group_id) -> str:
    """Digest of everything an auto-decide plan depends on for one group: the group row and decision,
    its members/roles/relations and which members still have an available file."""
    row = conn.execute("""SELECT id,kind,status,user_keep_json,reviewed_at,recommended_content_id,recommended_file_id,
                                 recommendation_json,algo_version,confidence FROM dup_groups WHERE id=?""",
                       (group_id,)).fetchone()
    if row is None:
        return "missing"
    members = conn.execute("""SELECT m.content_id,m.role,m.relation,m.similarity,
            (SELECT f.path FROM files f WHERE f.content_id=m.content_id AND f.excluded=0
             AND f.status NOT IN ('missing','error') ORDER BY f.id LIMIT 1) AS available
        FROM dup_members m WHERE m.group_id=? ORDER BY m.content_id""", (group_id,)).fetchall()
    canonical = json.dumps([list(row), [list(m) for m in members]], separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode()).hexdigest()[:24]


def _scoped_group_ids(conn, scope):
    from ...export.selection import resolve_scope
    if not resolve_scope(conn, scope, "auto_decide_scope"):
        return None
    try:
        return {r[0] for r in conn.execute(
            "SELECT DISTINCT group_id FROM dup_members WHERE content_id IN (SELECT id FROM auto_decide_scope)")}
    finally:
        conn.execute("DROP TABLE IF EXISTS temp.auto_decide_scope")


def _auto_plan(conn, req: AutoDecideRequest) -> dict:
    groups, exact_reset, skipped_decided, skipped_no_master = [], [], 0, 0
    in_scope = _scoped_group_ids(conn, req.scope)
    rows = conn.execute(f"SELECT * FROM ({_SIZES}) ORDER BY id").fetchall()
    for row in rows:
        if in_scope is not None and row["id"] not in in_scope:
            continue
        decided = row["status"] in ("reviewed", "dismissed")
        if decided and not req.replace:
            skipped_decided += 1           # manual decisions are preserved
            continue
        if row["kind"] == "exact":
            # Byte-identical copies are always archived once unless the group was dismissed.
            if row["status"] != "confirmed":
                exact_reset.append(row["id"])
            continue
        master = row["recommended_content_id"]
        master_file = _available(conn, master) if master else None
        if master_file is None:
            skipped_no_master += 1
            continue
        members = _members(conn, row)
        # Judge the group by the app's automatic verdict, not by an earlier manual decision being replaced.
        auto = _automatic_status(row)
        by_id, _ = _classify(conn, dict(row) | {"status": auto, "effective_status": auto}, members)
        keep, exclude = [master], []
        for m in members:
            if m["id"] == master:
                continue
            c = by_id.get(m["id"], {})
            # Meaningful variants are different images: never excluded automatically, in any mode.
            variant = c.get("classification") == VARIANT or m.get("role") == "variant"
            if variant or (req.mode == "recommended" and not c.get("redundant")):
                keep.append(m["id"])          # edits, crops, uncertain matches: not clearly a copy
                continue
            f = _available(conn, m["id"])
            if f is None:
                continue
            exclude.append({"content_id": m["id"], "classification": c.get("classification"),
                            "size": m["size"], "path": f["path"], "thumb_url": f"/api/thumbs/{m['id']}"})
        if exclude or decided or row["effective_status"] == "uncertain":
            groups.append({"group_id": row["id"], "master_content_id": master, "master_path": master_file["path"],
                           "master_thumb_url": f"/api/thumbs/{master}", "keep_content_ids": sorted(keep),
                           "exclude": exclude, "bytes": sum(e["size"] for e in exclude)})
    return {"mode": req.mode, "replace_decisions": req.replace, "replace_manual": req.replace,
            "scope": req.scope.model_dump(exclude_none=True) if req.scope else None,
            "groups": groups, "total_groups": len(groups),
            "total_items": sum(len(g["exclude"]) for g in groups), "total_bytes": sum(g["bytes"] for g in groups),
            "exact_groups_reset": len(exact_reset), "exact_reset_ids": exact_reset,
            "skipped_decided_groups": skipped_decided, "skipped_no_master": skipped_no_master,
            "decided_groups": conn.execute(
                "SELECT count(*) FROM dup_groups WHERE status IN ('reviewed','dismissed')").fetchone()[0]}


def _plan_token(plan_id, plan_json, state_digest):
    return hashlib.sha256(f"{plan_id}:{plan_json}:{state_digest}".encode()).hexdigest()[:32]


@router.post("/duplicates/auto-decide/preview")
def auto_preview(req: AutoDecideRequest = AutoDecideRequest(), conn=Depends(get_conn)):
    """Compute the decisions once and store them exactly (decision_plans). Apply never regenerates."""
    with transaction(conn):
        plan = _auto_plan(conn, req)
        decisions = {"groups": [{"group_id": g["group_id"], "status": "reviewed", "keep": g["keep_content_ids"],
                                 "exclude": sorted(e["content_id"] for e in g["exclude"]), "bytes": g["bytes"]}
                                for g in plan["groups"]],
                     "exact_reset": plan["exact_reset_ids"]}
        involved = sorted({g["group_id"] for g in decisions["groups"]} | set(decisions["exact_reset"]))
        group_digests = {str(gid): _group_state(conn, gid) for gid in involved}
        decisions["group_digests"] = group_digests
        decisions["totals"] = {"groups": plan["total_groups"], "items": plan["total_items"],
                               "bytes": plan["total_bytes"], "exact_groups_reset": plan["exact_groups_reset"]}
        plan_json = json.dumps(decisions, separators=(",", ":"), sort_keys=True)
        state_digest = hashlib.sha256(json.dumps(group_digests, sort_keys=True).encode()).hexdigest()
        # Older unapplied previews can no longer be applied once a newer one exists.
        conn.execute("UPDATE decision_plans SET state='superseded' WHERE kind='auto_decide' AND state='previewed'")
        plan_id = conn.execute("""INSERT INTO decision_plans(kind,scope_json,params_json,plan_json,state_digest,state,
                                                             created_at) VALUES ('auto_decide',?,?,?,?,'previewed',?)""",
                               (json.dumps(plan["scope"] or {}),
                                json.dumps({"mode": req.mode, "replace_manual": req.replace}),
                                plan_json, state_digest, utcnow())).lastrowid
    plan.pop("exact_reset_ids")
    return {"plan_id": plan_id, "token": _plan_token(plan_id, plan_json, state_digest), **plan}


def _stale(conn, plan_id, changed, message):
    conn.execute("UPDATE decision_plans SET state='stale' WHERE id=? AND state='previewed'", (plan_id,))
    return {"code": "plan_stale", "changed_groups": changed, "message": message}


@router.post("/duplicates/auto-decide/apply")
def auto_apply(req: AutoDecideApply, conn=Depends(get_conn)):
    if not req.confirm:
        raise HTTPException(400, "Explicit confirmation required (confirm=true)")
    if req.plan_id is None:
        raise HTTPException(422, "plan_id is required: preview the decisions, then apply that preview")
    stale = None
    with transaction(conn):
        row = conn.execute("SELECT * FROM decision_plans WHERE id=? AND kind='auto_decide'", (req.plan_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Plan not found")
        if not hmac.compare_digest(_plan_token(row["id"], row["plan_json"], row["state_digest"]), req.token):
            raise HTTPException(409, {"code": "plan_token_mismatch", "message": "Token does not match this plan"})
        if row["state"] != "previewed":
            raise HTTPException(409, {"code": "plan_" + row["state"], "changed_groups": [],
                                      "message": f"This preview is {row['state']}; preview again"})
        decisions = json.loads(row["plan_json"])
        changed = sorted(int(gid) for gid, digest in decisions["group_digests"].items()
                         if _group_state(conn, int(gid)) != digest)
        if changed:
            # Commit the 'stale' mark, then refuse (409) outside the transaction.
            stale = _stale(conn, row["id"], changed,
                           "Duplicate groups changed since the preview; preview again before applying")
        else:
            totals = decisions["totals"]
            params = json.loads(row["params_json"])
            batch_id = uuid.uuid4().hex[:12]
            stamp = utcnow()
            record = {"created_at": stamp, "min_confidence": None, "classes": [f"auto:{params['mode']}"],
                      "items": totals["items"], "bytes": totals["bytes"], "groups": [], "plan_id": row["id"]}

            def remember(group_id, status, keep_json, reviewed_at):
                prev = conn.execute("SELECT status,user_keep_json,reviewed_at FROM dup_groups WHERE id=?",
                                    (group_id,)).fetchone()
                record["groups"].append({"id": group_id, "prev_status": prev["status"],
                                         "prev_keep": prev["user_keep_json"], "prev_reviewed_at": prev["reviewed_at"],
                                         "applied_keep": keep_json, "applied_status": status})
                conn.execute("UPDATE dup_groups SET status=?, user_keep_json=?, reviewed_at=? WHERE id=?",
                             (status, keep_json, reviewed_at, group_id))

            for g in decisions["groups"]:
                remember(g["group_id"], g["status"], json.dumps(g["keep"]), stamp)
            for group_id in decisions["exact_reset"]:
                remember(group_id, "confirmed", None, None)
            conn.execute("UPDATE decision_plans SET state='applied',applied_at=? WHERE id=?", (stamp, row["id"]))
            conn.execute("INSERT INTO settings(key,value_json) VALUES (?,?)",
                         (f"bulk_review_batch:{batch_id}", json.dumps(record)))
            conn.execute("INSERT INTO activity_log(ts,level,component,message,data_json) VALUES (?,?,?,?,?)",
                         (stamp, "info", "duplicates",
                          f"Auto-decide {batch_id} ({params['mode']}, plan {row['id']}): best version chosen in "
                          f"{totals['groups']} groups, {totals['items']} copies excluded from the archive "
                          f"(no source files touched)", json.dumps({"batch_id": batch_id, "plan_id": row["id"]})))
    if stale is not None:
        raise HTTPException(409, stale)
    return {"batch_id": batch_id, "plan_id": req.plan_id,
            "groups_updated": totals["groups"] + totals["exact_groups_reset"],
            "items_excluded": totals["items"], "bytes": totals["bytes"]}


@router.get("/duplicates/bulk-review/batches")
def bulk_batches(conn=Depends(get_conn)):
    out = []
    for key, value in conn.execute("SELECT key,value_json FROM settings WHERE key LIKE 'bulk_review_batch:%'"):
        rec = json.loads(value)
        out.append({"batch_id": key.split(":", 1)[1], "created_at": rec["created_at"], "groups": len(rec["groups"]),
                    "items": rec["items"], "bytes": rec["bytes"], "classes": rec["classes"],
                    "min_confidence": rec["min_confidence"]})
    return sorted(out, key=lambda r: r["created_at"], reverse=True)


@router.post("/duplicates/bulk-review/undo")
def bulk_undo(body: BulkUndo, conn=Depends(get_conn)):
    key = f"bulk_review_batch:{body.batch_id}"
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (key,)).fetchone()
    if row is None:
        raise HTTPException(404, "Bulk review batch not found")
    rec, restored, skipped = json.loads(row[0]), 0, 0
    with transaction(conn):
        for g in rec["groups"]:
            cur = conn.execute("SELECT status,user_keep_json FROM dup_groups WHERE id=?", (g["id"],)).fetchone()
            # Never clobber a decision the user changed manually after the bulk review.
            if (cur is None or cur["status"] != g.get("applied_status", "reviewed")
                    or cur["user_keep_json"] != g["applied_keep"]):
                skipped += 1
                continue
            conn.execute("UPDATE dup_groups SET status=?,user_keep_json=?,reviewed_at=? WHERE id=?",
                         (g["prev_status"], g["prev_keep"], g["prev_reviewed_at"], g["id"]))
            restored += 1
        conn.execute("DELETE FROM settings WHERE key=?", (key,))
    return {"batch_id": body.batch_id, "restored": restored, "skipped_changed": skipped}
