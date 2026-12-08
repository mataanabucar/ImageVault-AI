"""Shared Florence outputs and incremental full-text indexing."""
from __future__ import annotations

import json

from ..db.database import transaction, utcnow
from ..naming import describe


def cached_text(conn, content_id, kind, *, any_model=False):
    column = {"caption": "raw_caption", "ocr": "ocr_text"}[kind]
    model = describe.detailed_generator(conn)
    row = conn.execute(
        """SELECT text FROM content_text WHERE content_id=? AND kind=? AND (model=? OR ?)
           ORDER BY (model=?) DESC, created_at DESC, model LIMIT 1""",
        (content_id, kind, model, any_model, model),
    ).fetchone()
    if row is not None:
        return row[0]
    row = conn.execute(
        f"""SELECT {column} FROM content_descriptions WHERE content_id=? AND (generator=? OR ?)
            AND status IN ('ok','empty') AND {column} IS NOT NULL
            ORDER BY (generator=?) DESC, created_at DESC, generator LIMIT 1""",
        (content_id, model, any_model, model),
    ).fetchone()
    return row[0] if row else None


def store_text(conn, content_id, kind, value):
    conn.execute(
        """INSERT INTO content_text VALUES (?,?,?,?,?)
           ON CONFLICT(content_id,kind,model) DO UPDATE SET text=excluded.text,created_at=excluded.created_at""",
        (content_id, kind, describe.detailed_generator(conn), value, utcnow()),
    )


def extract(conn, ids, images, kind, *, force=False, ctx=None):
    """Reuse existing outputs, including successful empty OCR results."""
    from ..naming.service import _safe_batch

    values = {cid: cached_text(conn, cid, kind) for cid in ids} if not force else {}
    missing = [(cid, im) for cid, im in zip(ids, images) if values.get(cid) is None and im is not None]
    fn = describe.caption_images if kind == "caption" else describe.ocr_images
    values.update(zip((cid for cid, _ in missing), _safe_batch(fn, [im for _, im in missing])))
    if ctx:
        ctx.check()
    with transaction(conn):
        for cid, value in values.items():
            if value is not None:
                store_text(conn, cid, kind, value)
    if ctx:
        for cid, value in values.items():
            if value is None:
                ctx.error(None, kind, f"Text extraction failed for content {cid}")
    return values


def person_names(conn, content_id):
    return [row[0] for row in conn.execute(
        """SELECT DISTINCT p.name FROM faces f JOIN face_clusters p ON p.id=f.cluster_id
           WHERE f.content_id=? AND f.ignored=0 AND p.name IS NOT NULL ORDER BY p.name""", (content_id,)
    )]


def refresh_index(conn, ids):
    for cid in ids:
        conn.execute("DELETE FROM search_fts WHERE rowid=?", (cid,))
        if not conn.execute("SELECT 1 FROM contents WHERE id=?", (cid,)).fetchone():
            continue
        categories = conn.execute(
            """SELECT c.name FROM content_categories a JOIN categories c ON c.id=a.category_id
               WHERE a.content_id=? AND a.state<>'rejected' AND c.enabled=1 ORDER BY c.id""", (cid,)
        )
        paths = conn.execute(
            "SELECT path FROM files WHERE content_id=? AND status<>'missing' ORDER BY excluded,id LIMIT 32", (cid,)
        )
        caption = cached_text(conn, cid, "caption", any_model=True)
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='external_analyses'").fetchone():
            from .external import search_text      # v0.5.0 Phase 1: hosted-agent descriptions + tags
            extra = search_text(conn, cid)
            caption = " ".join(p for p in (caption, extra) if p) or None
        conn.execute(
            "INSERT INTO search_fts(rowid,ocr,caption,path,categories,people) VALUES (?,?,?,?,?,?)",
            (cid, cached_text(conn, cid, "ocr", any_model=True), caption,
             "\n".join(row[0] for row in paths), " ".join(row[0] for row in categories),
             " ".join(person_names(conn, cid))),
        )


_TRACKING_MARKER = "ai_index_v2_cluster_update"


def _mark(select_sql: str) -> str:
    # No OR IGNORE: inside a trigger SQLite applies the OUTER statement's conflict policy (e.g. a scanner
    # INSERT OR REPLACE / ABORT), so duplicates are excluded explicitly instead.
    return (f"INSERT INTO ai_index_dirty(content_id) SELECT DISTINCT c FROM ({select_sql}) "
            f"WHERE c IS NOT NULL AND c NOT IN (SELECT content_id FROM ai_index_dirty);")


def ensure_index_tracking(conn):
    """Mark affected contents from writes by the scanner, AI, and review endpoints."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type='trigger' AND name=?", (_TRACKING_MARKER,)).fetchone():
        return
    with transaction(conn):
        conn.execute("CREATE TABLE IF NOT EXISTS ai_index_dirty(content_id INTEGER PRIMARY KEY)")
        for (name,) in conn.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND substr(name, 1, 9) = 'ai_index_'").fetchall():
            conn.execute(f'DROP TRIGGER IF EXISTS "{name}"')
        for table in ("files", "content_text", "content_descriptions", "content_categories", "faces", "contents"):
            column = "id" if table == "contents" else "content_id"
            for event, rows in (("insert", ("new",)), ("update", ("old", "new")), ("delete", ("old",))):
                if table == "contents" and event == "update":
                    continue
                statements = " ".join(_mark(f"SELECT {row}.{column} AS c") for row in rows)
                conn.execute(f"CREATE TRIGGER ai_index_v2_{table}_{event} AFTER {event} ON {table} "
                             f"BEGIN {statements} END")
        conn.execute("CREATE TRIGGER ai_index_v2_category_update AFTER UPDATE OF name,enabled ON categories BEGIN "
                     + _mark("SELECT content_id AS c FROM content_categories WHERE category_id=new.id") + " END")
        conn.execute(f"CREATE TRIGGER {_TRACKING_MARKER} AFTER UPDATE OF name ON face_clusters BEGIN "
                     + _mark("SELECT content_id AS c FROM faces WHERE cluster_id=new.id") + " END")


def update_index(conn, content_ids=None, *, only_missing=True, project_scope=None, ctx=None):
    from ..workflow import project_content_filter
    ensure_index_tracking(conn)
    restriction = "" if content_ids is None else "AND id IN (SELECT value FROM json_each(?))"
    args = [] if content_ids is None else [json.dumps(content_ids)]
    scope_filter, scope_args = project_content_filter(project_scope)
    if scope_filter:
        restriction += f" AND id IN (SELECT c.id FROM contents c WHERE 1 {scope_filter})"
        args.extend(scope_args)
    with transaction(conn):
        condition = "AND id NOT IN (SELECT rowid FROM search_fts)" if only_missing else ""
        conn.execute(f"INSERT OR IGNORE INTO ai_index_dirty SELECT id FROM contents WHERE 1 {condition} {restriction}", args)
    restriction = restriction.replace("AND id IN", "AND content_id IN")
    total = conn.execute(f"SELECT count(*) FROM ai_index_dirty WHERE 1 {restriction}", args).fetchone()[0]
    done = 0
    while True:
        if ctx:
            ctx.check()
        with transaction(conn):
            ids = [r[0] for r in conn.execute(
                f"SELECT content_id FROM ai_index_dirty WHERE 1 {restriction} ORDER BY content_id LIMIT 128", args
            )]
            if not ids:
                return done
            refresh_index(conn, ids)
            conn.executemany("DELETE FROM ai_index_dirty WHERE content_id=?", ((cid,) for cid in ids))
        done += len(ids)
        if ctx:
            ctx.progress(done, total, stage="search_index")
