"""Selection and layout metadata for copy plans and quarantine previews."""
from __future__ import annotations

from datetime import datetime, timezone
import json

from ..quality.recommend import file_preference


def _date(value, *, end=False):
    if not value:
        return None
    date = datetime.fromisoformat(value)
    if date.tzinfo:
        date = date.astimezone(timezone.utc).replace(tzinfo=None)
    if end and len(value) == 10:
        date = date.replace(hour=23, minute=59, second=59, microsecond=999999)
    return date.isoformat()


def matching_files(conn, query):
    if query.semantic or query.similar_to_content_id is not None:
        raise ValueError("Export filters do not support semantic or reference-image search")
    terms, args = ["f.status NOT IN ('missing','error')", "c.decode_status='ok'"], []

    def condition(sql, *values):
        terms.append(sql)
        args.extend(values)

    def choices(expr, values):
        if values:
            condition(f"{expr} IN (SELECT value FROM json_each(?))", json.dumps(values))

    if query.excluded_only:
        condition("f.excluded=1")
    elif not query.include_excluded:
        condition("f.excluded=0")
    if query.origin is None and not (query.include_excluded or query.excluded_only):
        condition("f.origin!='system'")
    choices("f.origin", query.origin)
    choices("f.source_id", query.source_ids)
    choices("c.format", [fmt.lower() for fmt in query.formats or []])
    choices("c.decode_status", query.decode_status)
    if query.text:
        condition("instr(f.path_lc,?)>0", query.text.casefold())
    if query.path_prefix:
        prefix = query.path_prefix.casefold().replace("/", "\\").rstrip("\\")
        condition(r"""(replace(f.path_lc,'/','\')=? OR
                      instr(replace(f.path_lc,'/','\'),?)=1)""", prefix, prefix + "\\")
    time = "coalesce(c.capture_time, strftime('%Y-%m-%dT%H:%M:%S',f.mtime_ns/1e9,'unixepoch'))"
    for expr, operator, value in (
            ("c.width", ">=", query.min_width), ("c.height", ">=", query.min_height),
            ("c.width", "<=", query.max_width), ("c.height", "<=", query.max_height),
            ("c.quality_score", ">=", query.min_quality), ("c.people_count", ">=", query.people_min),
            ("c.people_count", "<=", query.people_max), ("f.origin_score", ">=", query.min_origin_score),
            (time, ">=", _date(query.date_from)), (time, "<=", _date(query.date_to, end=True))):
        if value is not None:
            condition(f"{expr} {operator} ?", value)

    assignments = """SELECT 1 FROM content_categories cc JOIN categories t ON t.id=cc.category_id
                     WHERE cc.content_id=c.id AND cc.state<>'rejected' AND t.enabled=1"""
    required = sorted(set(query.categories_all or []))
    if required:
        condition(f"(SELECT count(*) FROM ({assignments} AND cc.category_id IN (SELECT value FROM json_each(?))))=?",
                  json.dumps(required), len(required))
    for operator, values in (("EXISTS", query.categories_any), ("NOT EXISTS", query.categories_none)):
        if values:
            condition(f"{operator}({assignments} AND cc.category_id IN (SELECT value FROM json_each(?)))",
                      json.dumps(values))
    if query.face_cluster_ids:
        condition("""EXISTS(SELECT 1 FROM faces WHERE content_id=c.id
                     AND cluster_id IN (SELECT value FROM json_each(?)))""",
                  json.dumps(query.face_cluster_ids))

    exact = "(SELECT count(*) FROM files copies WHERE copies.content_id=c.id AND copies.excluded=0 AND copies.status NOT IN ('missing','error'))>1"
    visual = """EXISTS(SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                    WHERE m.content_id=c.id AND g.kind='visual' AND g.status<>'dismissed'
                    AND EXISTS(SELECT 1 FROM dup_members d WHERE d.group_id=g.id AND d.role='duplicate')
                    AND m.role IN ('duplicate','keep'))"""
    group = """EXISTS(SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                    WHERE m.content_id=c.id AND g.status<>'dismissed')"""
    duplicate_filter = {"exact_dup": exact, "visual_dup": visual, "duplicate": f"({exact} OR {visual})",
                        "unique": f"NOT ({exact} OR {group})", "in_group": f"({exact} OR {group})"}
    if query.dup_status in duplicate_filter:
        condition(duplicate_filter[query.dup_status])

    conn.execute("DROP TABLE IF EXISTS ws_b_export_selection")
    conn.execute(f"""
        CREATE TEMP TABLE ws_b_export_selection AS
        SELECT content_id,id AS file_id,0 AS keep,0 AS suppress FROM (
            SELECT c.id AS content_id,f.id,
                   row_number() OVER (PARTITION BY c.id ORDER BY {file_preference()}) AS rank
            FROM contents c JOIN files f ON f.content_id=c.id WHERE {' AND '.join(terms)}
        ) WHERE rank=1
    """, args)
    conn.execute("CREATE UNIQUE INDEX ws_b_export_content ON ws_b_export_selection(content_id)")


def group_policy(group, members, include_uncertain=True):
    """Return kept and suppressible member IDs, relative to candidate availability."""
    explicit = json.loads(group["user_keep_json"]) if group["user_keep_json"] else None
    all_ids = {row["content_id"] for row in members}
    variants = {row["content_id"] for row in members if row["role"] == "variant"}
    originals = all_ids - variants
    recommended = group["recommended_content_id"]
    if group["status"] == "dismissed":
        return all_ids, set()
    if explicit is not None and all_ids.intersection(explicit):
        kept = all_ids.intersection(explicit)
        return kept, all_ids - kept
    if explicit is not None:
        return all_ids, set()
    if not originals:
        return all_ids, set()
    if group["status"] == "uncertain" and include_uncertain:
        kept = variants | {r["content_id"] for r in members if r["role"] in {"keep", "candidate"}}
        if not kept.intersection(originals):
            return all_ids, set()
        return kept, all_ids - kept
    if recommended not in originals:
        scores = json.loads(group["recommendation_json"] or "{}").get("scores", {})
        recommended = max(originals, key=lambda key: (scores.get(str(key), 0), -key))
    kept = variants | {recommended}
    return kept, all_ids - kept


def apply_groups(conn, include_uncertain):
    for group in conn.execute("SELECT * FROM dup_groups WHERE kind='visual' ORDER BY id"):
        members = conn.execute("""
            SELECT m.content_id,m.role FROM dup_members m
            JOIN ws_b_export_selection s ON s.content_id=m.content_id WHERE m.group_id=?
        """, (group["id"],)).fetchall()
        keeps, suppresses = group_policy(group, members, include_uncertain)
        # A keep from any overlapping review or variant takes precedence.
        conn.executemany("UPDATE ws_b_export_selection SET keep=1 WHERE content_id=?", ((key,) for key in keeps))
        conn.executemany("UPDATE ws_b_export_selection SET suppress=1 WHERE content_id=?",
                         ((key,) for key in suppresses))


def categories(conn, key):
    return [r[0] for r in conn.execute("""
        SELECT c.name FROM content_categories a JOIN categories c ON c.id=a.category_id
        WHERE a.content_id=? AND a.state<>'rejected' AND c.enabled=1
        ORDER BY (a.source='user') DESC,(a.state='confirmed') DESC, a.score DESC,c.name,c.id
    """, (key,))]


def person(conn, key):
    row = conn.execute("""
        SELECT fc.name FROM face_clusters fc JOIN faces f ON f.cluster_id=fc.id
        WHERE f.content_id=? AND length(trim(fc.name))>0 ORDER BY f.user_assigned DESC,fc.name,fc.id LIMIT 1
    """, (key,)).fetchone()
    return row[0] if row else "Unknown person"
