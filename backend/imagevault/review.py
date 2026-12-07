"""Unified review center (v0.4.0 M4): everything that needs a human decision, in one place.

Read-only over existing state. Every kind is one SQL row source with the same columns, so counts are a single
aggregate query per kind (no per-item Python work) and item pages are ordered + paginated in SQL with a unique
tie-break (stable across pages). Semantics are reused, not re-derived:

- duplicate statuses: ``api.routes.duplicates._STATUS`` (legacy-verified visual groups count as uncertain);
  ``bulk_duplicates`` = confirmed visual groups with a decision-v2 confident recommendation (the groups the bulk
  review considers; its preview still applies the per-member class/confidence/protection rules);
  ``uncertain_origin`` = confirmed visual groups whose best original is a trade-off (``confident`` false).
- category kinds: ``workflow._CURRENT_EVIDENCE`` with the same review-tier / conflict predicates as the workflow
  review queue (``workflow._ambiguous_categories`` / ``_category_conflicts``), one item per (image, category).
- unnamed people / failed files: the workflow review-queue predicates, one item per cluster / file.
- archive kinds: ops of each archive's latest non-superseded plan (``archive.managed.latest_plan``).

Dismissed items, and snoozed items until their ``until`` time, are excluded from counts and items.
Nothing here changes duplicates, categories, files or archives.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .api.routes.duplicates import _STATUS
from .db.database import transaction, utcnow
from .workflow import _CURRENT_EVIDENCE

SORTS = ("confidence", "size", "date", "name")
_SORT_COLUMN = {"confidence": "score", "size": "size", "date": "date", "name": "name"}
_DEFAULT_ORDER = {"confidence": "desc", "size": "desc", "date": "desc", "name": "asc"}
DISMISS_STATES = ("dismissed", "snoozed")
DEFAULT_SNOOZE = timedelta(days=7)
MAX_KEY = 200


class ReviewError(ValueError):
    """Invalid request (HTTP 422)."""


@dataclass(frozen=True)
class Kind:
    id: str
    label: str
    scope: str          # content | group | cluster | file
    sort: str           # default sort
    sql: str            # row source; columns listed in _COLUMNS
    informational: bool = False   # browsable lane, not counted as decisions awaiting review


# Every row source yields exactly these columns (NULL where not applicable).
_COLUMNS = ("item_key", "content_id", "group_id", "category_id", "archive_id", "cluster_id", "source_id",
            "score", "size", "date", "name", "extra", "sub", "tb1", "tb2")


def _group_kind(where: str, score: str = "g.confidence") -> str:
    return f"""
        SELECT CAST(g.id AS TEXT) AS item_key, g.recommended_content_id AS content_id, g.id AS group_id,
               NULL AS category_id, NULL AS archive_id, NULL AS cluster_id, NULL AS source_id,
               {score} AS score,
               (SELECT coalesce(sum(c.size),0) FROM dup_members m JOIN contents c ON c.id=m.content_id
                WHERE m.group_id=g.id) AS size,
               g.created_at AS date,
               (SELECT f.name FROM files f WHERE f.id=g.recommended_file_id) AS name,
               g.recommendation_json AS extra, g.kind AS sub, g.id AS tb1, 0 AS tb2
        FROM dup_groups g WHERE {where}"""


# dup_groups is the only table in the row source's FROM, so _STATUS's unqualified columns resolve to g.
_GROUP_STATUS = _STATUS


def _evidence_kind(predicate: str) -> str:
    return f"""
        SELECT e.content_id || ':' || e.category_id AS item_key, e.content_id AS content_id, NULL AS group_id,
               e.category_id AS category_id, NULL AS archive_id, NULL AS cluster_id, NULL AS source_id,
               e.score AS score, (SELECT size FROM contents WHERE id=e.content_id) AS size,
               e.updated_at AS date, c.name AS name, e.hard_reasons_json AS extra, c.name AS sub,
               e.content_id AS tb1, e.category_id AS tb2
        {_CURRENT_EVIDENCE} AND {predicate}"""


def _hierarchy_kind(status: str) -> str:
    """Hierarchy lanes (ai/hierarchy.py): images without a human taxonomy decision in the given status."""
    return f"""
        SELECT CAST(h.content_id AS TEXT) AS item_key, h.content_id AS content_id, NULL AS group_id,
               (SELECT id FROM categories WHERE kind='taxonomy' AND description='taxonomy:' ||
                  coalesce(h.root_key, json_extract(h.result_json,'$.root_candidate'))) AS category_id,
               NULL AS archive_id, NULL AS cluster_id, NULL AS source_id, h.confidence AS score,
               (SELECT size FROM contents WHERE id=h.content_id) AS size, h.updated_at AS date,
               coalesce(h.root_key, json_extract(h.result_json,'$.root_candidate')) AS name, h.reason AS extra,
               h.status AS sub, h.content_id AS tb1, 0 AS tb2
        FROM hierarchy_results h WHERE h.status='{status}'
          AND NOT EXISTS (SELECT 1 FROM content_categories a JOIN categories t ON t.id=a.category_id
                          WHERE a.content_id=h.content_id AND t.kind='taxonomy' AND a.source='user'
                            AND a.state='confirmed')"""


def reason_text(raw) -> str:
    """Hard reasons are stored as [{rule, detail}] objects; render them as text (never '[object Object]')."""
    data = json.loads(raw) if isinstance(raw, str) else (raw or [])
    return "; ".join((f"{h.get('rule')}: {h.get('detail') or h.get('reason') or ''}" if h.get("rule")
                      else str(h.get("detail") or h.get("reason") or h)) if isinstance(h, dict) else str(h)
                     for h in data)


def _archive_kind(predicate: str) -> str:
    return f"""
        SELECT CAST(o.id AS TEXT) AS item_key, o.content_id AS content_id, NULL AS group_id, NULL AS category_id,
               p.archive_id AS archive_id, NULL AS cluster_id, NULL AS source_id, NULL AS score, o.size AS size,
               p.created_at AS date, coalesce(o.to_rel, o.from_rel) AS name, o.reason AS extra,
               o.op || '|' || (SELECT name FROM managed_archives WHERE id=p.archive_id) AS sub,
               o.id AS tb1, 0 AS tb2
        FROM (SELECT max(id) AS plan_id FROM archive_sync_plans WHERE state<>'superseded' GROUP BY archive_id) lp
        JOIN archive_sync_plans p ON p.id=lp.plan_id JOIN archive_sync_ops o ON o.plan_id=p.id
        WHERE {predicate}"""


KINDS: dict[str, Kind] = {k.id: k for k in (
    Kind("uncertain_duplicates", "Uncertain duplicates", "group", "size",
         _group_kind(f"({_GROUP_STATUS})='uncertain'")),
    Kind("bulk_duplicates", "High-confidence duplicates", "group", "size",
         _group_kind(f"""g.kind='visual' AND ({_GROUP_STATUS})='confirmed'
             AND coalesce(json_extract(g.recommendation_json,'$.decision_version'),0)>=2
             AND json_extract(g.recommendation_json,'$.confident')=1""")),
    Kind("category_conflicts", "Category conflicts", "content", "confidence",
         # Same predicate as workflow._category_conflicts.
         _evidence_kind("""coalesce(e.hard_reasons_json,'[]') NOT IN ('','[]')
             AND EXISTS (SELECT 1 FROM content_categories a WHERE a.content_id=e.content_id
                         AND a.category_id=e.category_id AND a.state<>'rejected'
                         AND (a.source='user' OR a.state='confirmed'))""")),
    Kind("ambiguous_categories", "Ambiguous categories", "content", "confidence",
         # Same predicate as workflow._ambiguous_categories.
         _evidence_kind("""e.decision='review'
             AND NOT EXISTS (SELECT 1 FROM content_categories a WHERE a.content_id=e.content_id
                             AND a.category_id=e.category_id
                             AND (a.source='user' OR a.state IN ('confirmed','rejected')))""")),
    Kind("hard_rejections", "Hard category rejections", "content", "confidence",
         # Decisive exclusions (people, excluded descriptions, required objects) on images nobody decided yet.
         _evidence_kind("""coalesce(e.hard_reasons_json,'[]') NOT IN ('','[]') AND c.kind<>'taxonomy'
             AND NOT EXISTS (SELECT 1 FROM content_categories a WHERE a.content_id=e.content_id
                             AND a.category_id=e.category_id
                             AND (a.source='user' OR a.state IN ('confirmed','rejected')))"""), True),
    Kind("hierarchy_ambiguous", "Ambiguous images (no broad category)", "content", "confidence",
         _hierarchy_kind("ambiguous")),
    Kind("hierarchy_broad", "Broad category only (specific subcategory uncertain)", "content", "confidence",
         _hierarchy_kind("broad"), True),
    Kind("uncertain_origin", "Uncertain best original", "group", "confidence",
         _group_kind(f"""g.kind='visual' AND ({_GROUP_STATUS})='confirmed'
             AND coalesce(json_extract(g.recommendation_json,'$.confident'),0)=0""",
                     "coalesce(json_extract(g.recommendation_json,'$.preference_confidence'),g.confidence)")),
    Kind("unnamed_people", "Unnamed people", "cluster", "size", """
        SELECT CAST(fc.id AS TEXT) AS item_key,
               (SELECT x.content_id FROM faces x WHERE x.id=fc.cover_face_id) AS content_id, NULL AS group_id,
               NULL AS category_id, NULL AS archive_id, fc.id AS cluster_id, NULL AS source_id, NULL AS score,
               fc.face_count AS size, fc.created_at AS date, 'Person #' || fc.id AS name, NULL AS extra,
               NULL AS sub, fc.id AS tb1, 0 AS tb2
        FROM face_clusters fc WHERE trim(coalesce(fc.name,''))='' AND fc.face_count>0"""),
    Kind("failed_files", "Failed files", "file", "date", """
        SELECT CAST(f.id AS TEXT) AS item_key, f.content_id AS content_id, NULL AS group_id, NULL AS category_id,
               NULL AS archive_id, NULL AS cluster_id, f.source_id AS source_id, NULL AS score, f.size AS size,
               f.last_seen_at AS date, f.name AS name,
               coalesce(f.error, c.decode_error, 'Decode status: ' || c.decode_status) AS extra, f.path AS sub,
               f.id AS tb1, 0 AS tb2
        FROM files f LEFT JOIN contents c ON c.id=f.content_id
        WHERE f.excluded=0 AND (f.status='error' OR (f.status<>'missing' AND c.decode_status IN ('corrupt','error')))"""),
    Kind("archive_changes", "Archive changes awaiting approval", "content", "name",
         _archive_kind("p.state='previewed' AND o.op<>'conflict' AND o.status='pending'")),
    Kind("archive_conflicts", "Archive conflicts", "content", "name",
         _archive_kind("o.op='conflict' AND o.status IN ('pending','postponed')")),
)}

_SCOPES = {
    "content": """EXISTS (SELECT 1 FROM files sf WHERE sf.content_id=i.content_id AND sf.status<>'missing'
                  AND sf.source_id IN (SELECT value FROM json_each(?)))""",
    "group": """EXISTS (SELECT 1 FROM dup_members sm JOIN files sf ON sf.content_id=sm.content_id
                WHERE sm.group_id=i.group_id AND sf.status<>'missing'
                AND sf.source_id IN (SELECT value FROM json_each(?)))""",
    "cluster": """EXISTS (SELECT 1 FROM faces sx JOIN files sf ON sf.content_id=sx.content_id
                  WHERE sx.cluster_id=i.cluster_id AND sf.status<>'missing'
                  AND sf.source_id IN (SELECT value FROM json_each(?)))""",
    "file": "i.source_id IN (SELECT value FROM json_each(?))",
}

_ACTIVE_DISMISSAL = """NOT EXISTS (SELECT 1 FROM review_dismissals d WHERE d.kind=? AND d.item_key=i.item_key
    AND (d.state='dismissed' OR d.until IS NULL OR d.until>?))"""


def _kind(kind: str) -> Kind:
    try:
        return KINDS[kind]
    except KeyError:
        raise ReviewError(f"Unknown review kind {kind!r}; expected one of {list(KINDS)}") from None


def _filtered(spec: Kind, source_ids, category_id: int | None = None) -> tuple[str, list]:
    sql = f"SELECT * FROM ({spec.sql}) i WHERE {_ACTIVE_DISMISSAL}"
    args: list = [spec.id, utcnow()]
    if category_id is not None:          # category-specific review queue
        sql += " AND i.category_id=?"
        args.append(int(category_id))
    if source_ids is not None:
        sql += f" AND {_SCOPES[spec.scope]}"
        args.append(json.dumps(sorted({int(s) for s in source_ids})))
    return sql, args


def count(conn, kind: str, source_ids=None, category_id: int | None = None) -> int:
    sql, args = _filtered(_kind(kind), source_ids, category_id)
    return conn.execute(f"SELECT count(*) FROM ({sql})", args).fetchone()[0]


def summary(conn, source_ids=None) -> dict:
    kinds = [{"kind": k.id, "label": k.label, "count": count(conn, k.id, source_ids), "link": f"/review?kind={k.id}",
              "informational": k.informational} for k in KINDS.values()]
    return {"kinds": kinds, "total": sum(k["count"] for k in kinds if not k["informational"]),
            "source_ids": sorted(set(source_ids)) if source_ids is not None else None}


def category_queues(conn, kind: str) -> list[dict]:
    """Per-category counts for a category kind (category-specific review queues)."""
    spec = _kind(kind)
    sql, args = _filtered(spec, None)
    return [{"category_id": r[0], "name": r[1], "count": r[2]} for r in conn.execute(
        f"""SELECT i.category_id, c.name, count(*) FROM ({sql}) i JOIN categories c ON c.id=i.category_id
            GROUP BY i.category_id ORDER BY count(*) DESC, c.name""", args)]


def items(conn, kind: str, *, sort: str | None = None, order: str | None = None, source_ids=None,
          limit: int = 50, offset: int = 0, category_id: int | None = None) -> dict:
    spec = _kind(kind)
    sort = sort or spec.sort
    if sort not in SORTS:
        raise ReviewError(f"sort must be one of {list(SORTS)}")
    order = (order or _DEFAULT_ORDER[sort]).lower()
    if order not in ("asc", "desc"):
        raise ReviewError("order must be asc or desc")
    column = _SORT_COLUMN[sort]
    sql, args = _filtered(spec, source_ids, category_id)
    total = conn.execute(f"SELECT count(*) FROM ({sql})", args).fetchone()[0]
    collate = " COLLATE NOCASE" if column == "name" else ""
    # NULLs last whatever the direction; (tb1, tb2) is unique per kind, so pages never overlap or skip.
    rows = conn.execute(f"""SELECT * FROM ({sql}) ORDER BY ({column} IS NULL), {column}{collate} {order.upper()},
                            tb1, tb2 LIMIT ? OFFSET ?""", [*args, int(limit), int(offset)]).fetchall()
    out = [_item(spec, row) for row in rows]
    _attach_members(conn, spec, out)
    return {"kind": kind, "sort": sort, "order": order, "items": out, "total": total,
            "limit": int(limit), "offset": int(offset)}


def _item(spec: Kind, row) -> dict:
    item = {"kind": spec.id, "key": row["item_key"], "content_id": row["content_id"], "content_ids": None,
            "group_id": row["group_id"], "category_id": row["category_id"], "archive_id": row["archive_id"],
            "cluster_id": row["cluster_id"], "title": "", "detail": "", "score": row["score"],
            "size": row["size"], "created_at": row["date"],
            "thumb_url": f"/api/thumbs/{row['content_id']}" if row["content_id"] else None}
    kind, extra = spec.id, row["extra"]
    if spec.scope == "group":
        rec = json.loads(extra or "{}")
        item["title"] = f"Duplicate group #{row['group_id']}" + (f" ({row['name']})" if row["name"] else "")
        reasons = rec.get("reasons") or []
        if kind == "uncertain_origin":
            tradeoffs = rec.get("tradeoffs") or {}
            item["detail"] = (f"{len(tradeoffs)} close contender(s) are better on some axis; choose the best original"
                              if tradeoffs else (reasons[0] if reasons else "Best original is uncertain"))
        else:
            item["detail"] = rec.get("explanation") or (reasons[0] if reasons else "")
    elif kind in ("hierarchy_ambiguous", "hierarchy_broad"):
        item["title"] = f"Image #{row['content_id']}"
        item["detail"] = extra or ""
        item["node"] = row["name"]
    elif kind in ("category_conflicts", "ambiguous_categories", "hard_rejections"):
        item["title"] = f"{row['sub']}: image #{row['content_id']}"
        if kind == "category_conflicts":
            item["detail"] = "Manual assignment conflicts with: " + reason_text(extra)
        elif kind == "hard_rejections":
            item["detail"] = "Rejected: " + reason_text(extra)
        else:
            item["detail"] = ("Evidence is in the review tier" +
                              (f" (score {row['score']:.3f})" if row["score"] is not None else ""))
    elif kind == "unnamed_people":
        item["title"] = f"Unnamed person #{row['cluster_id']}"
        item["detail"] = f"{row['size']} face(s)"
    elif kind == "failed_files":
        item["title"] = row["name"]
        item["detail"] = f"{extra or 'Error'} — {row['sub']}"
        item["file_id"] = int(row["item_key"])
        item["source_id"] = row["source_id"]
    else:  # archive kinds
        op, _, archive_name = (row["sub"] or "").partition("|")
        item["title"] = f"{op}: {row['name'] or ''}".strip()
        item["detail"] = f"{extra or ''} (archive {archive_name or row['archive_id']})".strip()
        item["op"] = op
        item["op_id"] = int(row["item_key"])
    return item


def _attach_members(conn, spec: Kind, out: list[dict]) -> None:
    """content_ids for the page's groups / people (bounded: one query for at most one page)."""
    if spec.scope == "group":
        ids = [i["group_id"] for i in out]
        sql = """SELECT group_id AS owner, content_id FROM dup_members WHERE group_id IN (SELECT value FROM json_each(?))
                 ORDER BY group_id, (role='keep') DESC, content_id"""
        field, cap = "group_id", 50
    elif spec.scope == "cluster":
        ids = [i["cluster_id"] for i in out]
        sql = """SELECT DISTINCT cluster_id AS owner, content_id FROM faces
                 WHERE cluster_id IN (SELECT value FROM json_each(?)) ORDER BY cluster_id, content_id"""
        field, cap = "cluster_id", 12
    else:
        return
    if not ids:
        return
    members: dict[int, list[int]] = {}
    for row in conn.execute(sql, (json.dumps(ids),)):
        bucket = members.setdefault(row["owner"], [])
        if len(bucket) < cap:
            bucket.append(row["content_id"])
    for item in out:
        item["content_ids"] = members.get(item[field], [])


# ---------------------------------------------------------------- dismissals

def _until(state: str, until: str | None) -> str | None:
    if state == "dismissed":
        return None
    if until is None:
        moment = datetime.now(timezone.utc) + DEFAULT_SNOOZE
    else:
        try:
            moment = datetime.fromisoformat(until.replace("Z", "+00:00"))
        except ValueError:
            raise ReviewError("until must be an ISO-8601 date/time") from None
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        if moment <= datetime.now(timezone.utc):
            raise ReviewError("until must be in the future")
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _check_key(key: str) -> str:
    key = (key or "").strip()
    if not key or len(key) > MAX_KEY:
        raise ReviewError(f"key must be 1..{MAX_KEY} characters")
    return key


def dismiss(conn, kind: str, key: str, state: str = "dismissed", until: str | None = None) -> dict:
    _kind(kind)
    key = _check_key(key)
    if state not in DISMISS_STATES:
        raise ReviewError(f"state must be one of {list(DISMISS_STATES)}")
    until = _until(state, until)
    now = utcnow()
    with transaction(conn):
        conn.execute("""INSERT INTO review_dismissals(kind,item_key,state,until,created_at) VALUES (?,?,?,?,?)
                        ON CONFLICT(kind,item_key) DO UPDATE SET state=excluded.state,until=excluded.until,
                        created_at=excluded.created_at""", (kind, key, state, until, now))
    return {"kind": kind, "key": key, "state": state, "until": until, "created_at": now}


def undismiss(conn, kind: str, key: str) -> bool:
    _kind(kind)
    with transaction(conn):
        return conn.execute("DELETE FROM review_dismissals WHERE kind=? AND item_key=?",
                            (kind, _check_key(key))).rowcount > 0


def dismissals(conn, kind: str | None = None, *, limit: int = 200, offset: int = 0) -> dict:
    """Current dismissals and active snoozes (expired snoozes are not listed: those items are back)."""
    where, args = "(state='dismissed' OR until IS NULL OR until>?)", [utcnow()]
    if kind is not None:
        _kind(kind)
        where += " AND kind=?"
        args.append(kind)
    total = conn.execute(f"SELECT count(*) FROM review_dismissals WHERE {where}", args).fetchone()[0]
    rows = conn.execute(f"""SELECT kind,item_key,state,until,created_at FROM review_dismissals WHERE {where}
                            ORDER BY created_at DESC,kind,item_key LIMIT ? OFFSET ?""", [*args, limit, offset])
    return {"items": [{"kind": r["kind"], "key": r["item_key"], "state": r["state"], "until": r["until"],
                       "created_at": r["created_at"]} for r in rows], "total": total}
