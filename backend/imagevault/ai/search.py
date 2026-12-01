"""Rank full-text, metadata, people and SigLIP results over the gallery filters."""
from __future__ import annotations

import re

import numpy as np

from . import service
from .model_store import installed, selected
from .models import model_lock
from .text import update_index


def _terms(q):
    # Pass quoted tokens so punctuation in arbitrary user input never becomes FTS syntax.
    return " AND ".join(f'"{word}"*' for word in re.findall(r"[^\W_]+", q, re.UNICODE)[:32])


def _stage_visual(conn, table, vector, *, positive=False):
    conn.execute(f"CREATE TEMP TABLE {table}(id INTEGER PRIMARY KEY, score REAL NOT NULL)")
    conn.executemany(f"INSERT INTO {table} VALUES (?,?)",
                     ((cid, score) for cid, score in service.vector_matches(conn, vector)
                      if np.isfinite(score) and (not positive or score > 0)))


def search(conn, q, modes, filters, limit, offset):
    tables = ("search_matches", "search_visual", "search_semantic_filter", "search_reference_filter")
    try:
        return _search(conn, q, modes, filters, limit, offset)
    finally:
        for table in tables:
            conn.execute(f"DROP TABLE IF EXISTS temp.{table}")


def _search(conn, q, modes, filters, limit, offset):
    import json
    from ..api.routes.images import _filters

    predicates, args = _filters(filters)
    terms = _terms(q)
    columns = {"text": "{ocr caption}", "metadata": "{path categories}", "people": "people"}
    lexical = [(mode, f"{cols}: ({terms})") for mode, cols in columns.items() if mode in modes and terms]
    if lexical:
        update_index(conn)
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("""CREATE TEMP TABLE search_matches(
                    id INTEGER NOT NULL, reason TEXT NOT NULL, score REAL NOT NULL, snippet TEXT,
                    PRIMARY KEY(id,reason))""")
    for mode, expression in lexical:
        conn.execute("""INSERT INTO search_matches
                        SELECT rowid, ?, 1.0 + min(1.0,-bm25(search_fts)),
                               snippet(search_fts,-1,'','',' … ',18)
                        FROM search_fts WHERE search_fts MATCH ?""", (mode, expression))
    if "metadata" in modes and terms:
        conn.execute("""INSERT OR IGNORE INTO search_matches
                        SELECT id,'metadata',1.0,coalesce(
                            nullif(trim(coalesce(camera_make,'') || ' ' || coalesce(camera_model,'')),''),
                            capture_time,format)
                        FROM contents WHERE lower(format)=lower(?)
                           OR instr(lower(coalesce(camera_make,'') || ' ' || coalesce(camera_model,'') ||
                                          ' ' || coalesce(lens,'') || ' ' || coalesce(capture_time,'')),lower(?))>0""", (q, q))
    flags = []
    if ("visual" in modes and q) or filters.semantic or filters.similar_to_content_id is not None:
        with model_lock:
            flags = _visual_filters(conn, q if "visual" in modes else "", filters)
        if flags is None:
            return {"items": [], "total": 0}
    if filters.face_cluster_ids:
        flags.append("""EXISTS (SELECT 1 FROM faces WHERE content_id=c.id AND ignored=0
                         AND cluster_id IN (SELECT value FROM json_each(?)))""")
        args.append(json.dumps(filters.face_cluster_ids))
    if not q and "metadata" in modes:
        conn.execute("INSERT INTO search_matches SELECT id,'metadata',1.0,NULL FROM contents")
    where = " AND ".join([predicates, *flags])
    eligible = f"""SELECT DISTINCT m.id FROM search_matches m JOIN contents c ON c.id=m.id
                   JOIN files f ON f.content_id=c.id WHERE {where}"""
    total = conn.execute(f"SELECT count(*) FROM ({eligible})", args).fetchone()[0]
    rows = conn.execute(
        f"""WITH eligible AS ({eligible})
            SELECT m.id, sum(m.score) AS score, group_concat(m.reason) AS reasons,
                   coalesce(max(CASE WHEN m.reason='text' THEN m.snippet END),max(m.snippet)) AS snippet
            FROM eligible e JOIN search_matches m ON m.id=e.id GROUP BY m.id
            ORDER BY score DESC,m.id LIMIT ? OFFSET ?""", (*args, limit, offset)
    )
    return {"items": [
        {"content_id": r[0], "score": r[1], "matched": sorted(r[2].split(",")), "snippet": r[3]} for r in rows
    ], "total": total}


def _visual_filters(conn, q, filters):
    key = service.embedding_key(conn)
    flags = []
    semantic = (filters.semantic or "").strip()
    if q or semantic:
        embeddings = conn.execute("SELECT 1 FROM embeddings WHERE model=? LIMIT 1", (key,)).fetchone()
        if embeddings and installed(selected("classifier", conn)):
            try:
                vectors = iter(service.embed_texts([value for value in (q, semantic) if value]))
            except (ImportError, OSError, RuntimeError, ValueError):
                vectors = None
        else:
            vectors = None
        if vectors is None and semantic:
            return None
        if q and vectors is not None:
            _stage_visual(conn, "search_visual", next(vectors), positive=True)
            conn.execute("INSERT INTO search_matches SELECT id,'visual',score,NULL FROM search_visual")
        if semantic:
            _stage_visual(conn, "search_semantic_filter", next(vectors), positive=True)
            flags.append("c.id IN (SELECT id FROM search_semantic_filter)")
    if filters.similar_to_content_id is not None:
        row = conn.execute("SELECT vector FROM embeddings WHERE model=? AND content_id=?",
                           (key, filters.similar_to_content_id)).fetchone()
        if not row:
            return None
        _stage_visual(conn, "search_reference_filter", np.frombuffer(row[0], np.float16).astype(np.float32), positive=True)
        flags.append("c.id IN (SELECT id FROM search_reference_filter)")
    return flags
