"""Selection and layout metadata for copy plans and quarantine previews."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
import stat
from pathlib import Path

from blake3 import blake3
from ..safety import SafetyError, file_final_path, is_within, open_source_readonly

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


def resolve_scope(conn, scope, table="scope_contents") -> bool:
    """Materialize a v0.3.1 Scope into TEMP ``table(id)`` of content ids. Returns False (and creates
    nothing) when the scope is empty, i.e. the whole library."""
    if scope is None:
        return False
    if isinstance(scope, dict):
        from ..api.routes.images import Scope
        scope = Scope.model_validate(scope)
    if scope.is_empty():
        return False
    terms, args = [], []
    if scope.content_ids:
        terms.append("c.id IN (SELECT value FROM json_each(?))")
        args.append(json.dumps(sorted(set(scope.content_ids))))
    if scope.category_ids:
        terms.append("""EXISTS (SELECT 1 FROM content_categories a WHERE a.content_id=c.id AND a.state<>'rejected'
                        AND a.category_id IN (SELECT value FROM json_each(?)))""")
        args.append(json.dumps(sorted(set(scope.category_ids))))
    if scope.source_ids:
        terms.append("""EXISTS (SELECT 1 FROM files sf WHERE sf.content_id=c.id AND sf.status<>'missing'
                        AND sf.source_id IN (SELECT value FROM json_each(?)))""")
        args.append(json.dumps(sorted(set(scope.source_ids))))
    if scope.filter is not None:
        from ..api.routes.images import _filters
        predicates, filter_args = _filters(scope.filter)
        terms.append(f"EXISTS (SELECT 1 FROM files f WHERE f.content_id=c.id AND {predicates})")
        args.extend(filter_args)
    conn.execute(f"DROP TABLE IF EXISTS temp.{table}")
    conn.execute(f"CREATE TEMP TABLE {table}(id INTEGER PRIMARY KEY)")
    conn.execute(f"INSERT INTO {table} SELECT c.id FROM contents c WHERE {' AND '.join(terms)}", args)
    return True


def restrict_selection(conn, scope) -> None:
    """Drop export candidates outside the scope (call after matching_files)."""
    if resolve_scope(conn, scope, "ws_b_export_scope"):
        conn.execute("DELETE FROM ws_b_export_selection WHERE content_id NOT IN (SELECT id FROM ws_b_export_scope)")
        conn.execute("DROP TABLE temp.ws_b_export_scope")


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
        SELECT c.id AS content_id,f.id AS file_id,0 AS keep,0 AS suppress,
               row_number() OVER (PARTITION BY c.id ORDER BY
                 CASE WHEN EXISTS(
                    SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                    WHERE m.content_id=c.id AND g.kind='exact' AND g.status='reviewed'
                    AND g.recommended_file_id=f.id
                 ) THEN 0 ELSE 1 END, {file_preference()}) AS copy_rank
        FROM contents c JOIN files f ON f.content_id=c.id WHERE {' AND '.join(terms)}
    """, args)
    conn.execute("CREATE INDEX ws_b_export_content ON ws_b_export_selection(content_id,copy_rank)")
    conn.execute("CREATE UNIQUE INDEX ws_b_export_file ON ws_b_export_selection(file_id)")


def group_policy(group, members):
    """Return kept and suppressible member IDs, relative to candidate availability."""
    all_ids = {row["content_id"] for row in members}
    # R-C5/S-11: non-byte-identical images are omitted from export only after the user has
    # reviewed the group (accept/override). Automatic 'confirmed' status alone never omits.
    if group["status"] != "reviewed":
        return all_ids, set()
    explicit = json.loads(group["user_keep_json"]) if group["user_keep_json"] else None
    if explicit is not None:
        kept = all_ids.intersection(explicit)
        return (kept, all_ids - kept) if kept else (all_ids, set())
    variants = {row["content_id"] for row in members if row["role"] == "variant"}
    originals = all_ids - variants
    if not originals:
        return all_ids, set()
    recommended = group["recommended_content_id"]
    if recommended not in originals:
        scores = json.loads(group["recommendation_json"] or "{}").get("scores", {})
        recommended = max(originals, key=lambda key: (scores.get(str(key), 0), -key))
    kept = variants | {recommended}
    return kept, all_ids - kept


def apply_groups(conn):
    for group in conn.execute("SELECT * FROM dup_groups WHERE kind='visual' ORDER BY id"):
        members = conn.execute("""
            SELECT m.content_id,m.role FROM dup_members m
            JOIN ws_b_export_selection s ON s.content_id=m.content_id AND s.copy_rank=1 WHERE m.group_id=?
        """, (group["id"],)).fetchall()
        keeps, suppresses = group_policy(group, members)
        # A keep from any overlapping review or variant takes precedence.
        conn.executemany("UPDATE ws_b_export_selection SET keep=1 WHERE content_id=?", ((key,) for key in keeps))
        conn.executemany("UPDATE ws_b_export_selection SET suppress=1 WHERE content_id=?",
                         ((key,) for key in suppresses))



def selection_rows(conn):
    return conn.execute("""
        SELECT f.*,c.blake3,c.capture_time,c.format,c.size AS byte_size,src.path AS source_root,
               (sel.keep=0 AND sel.suppress=1 AND NOT EXISTS(
                   SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                   WHERE m.content_id=f.content_id AND g.kind='exact' AND g.status='dismissed'
               )) AS visual_omit,
               (sel.copy_rank>1 AND NOT EXISTS(
                   SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                   WHERE m.content_id=f.content_id AND g.kind='exact' AND g.status='dismissed'
               )) AS exact_omit
        FROM ws_b_export_selection sel JOIN files f ON f.id=sel.file_id
        JOIN contents c ON c.id=sel.content_id JOIN sources src ON src.id=f.source_id
        ORDER BY c.id,sel.copy_rank
    """)


def check_indexed_file(row, full_hash=False):
    """True if the file still matches the index. With full_hash=True (used before OMITTING a
    copy or listing it for quarantine) the whole file is re-hashed and compared to the indexed
    BLAKE3, so a same-size edit with a preserved mtime is never treated as a redundant copy."""
    try:
        with open_source_readonly(row["path"]) as handle:
            info = os.fstat(handle.fileno())
            if (stat.S_ISREG(info.st_mode) and info.st_size == row["size"] and info.st_mtime_ns == row["mtime_ns"]
                    and file_final_path(handle) == Path(row["path"])
                    and is_within(row["path"], Path(row["source_root"]).absolute())):
                if full_hash:
                    digest = blake3()
                    for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                        digest.update(chunk)
                    return digest.hexdigest() == row["blake3"]
                return not info.st_size or bool(handle.read(1))
    except (OSError, SafetyError):
        pass
    return False


def categories(conn, key):
    """Category names for the category / custom layouts. Taxonomy rows follow the same human hierarchy decisions
    as ``organization.resolve`` (ai/manual_decisions.py): e.g. a confirmed Needs category review keeps an
    automatic taxonomy prediction from naming the folder."""
    from ..ai import manual_decisions as MD
    rows = conn.execute("""
        SELECT c.name,c.kind,c.description,(a.source='user' OR a.state='confirmed') FROM content_categories a
        JOIN categories c ON c.id=a.category_id
        WHERE a.content_id=? AND a.state<>'rejected' AND c.enabled=1
        ORDER BY (a.source='user') DESC,(a.state='confirmed') DESC, a.score DESC,c.name,c.id
    """, (key,)).fetchall()
    decision = MD.load(conn, [key]).get(key)
    if decision is None:
        return [r[0] for r in rows]
    tree = MD.parents(conn)
    return [r[0] for r in rows                       # automatic taxonomy rows only; manual rows always count
            if r[3] or MD.allowed(decision, MD.node_key({"kind": r[1], "description": r[2]}), tree)]


def person(conn, key):
    row = conn.execute("""
        SELECT fc.name FROM face_clusters fc JOIN faces f ON f.cluster_id=fc.id
        WHERE f.content_id=? AND length(trim(fc.name))>0 ORDER BY f.user_assigned DESC,fc.name,fc.id LIMIT 1
    """, (key,)).fetchone()
    return row[0] if row else "Unknown person"
