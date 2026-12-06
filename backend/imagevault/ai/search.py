"""Rank full-text, metadata, people and SigLIP results over the gallery filters (v0.3.1, contract C4).

Every mode produces a calibrated relevance in 0..1 per (content, mode):
- visual text->image: SigLIP 2 cosine mapped linearly from ``VISUAL_CALIBRATION['text']`` (lo -> 0, hi -> 1).
  Calibrated on a 5.3k-image real library: unrelated queries peak around cos 0.09-0.10, real matches sit at
  0.12-0.16, so ``balanced`` (0.45) needs cos >= 0.095 and ``strict`` (0.70) cos >= 0.12.
- visual image->image (reference image / "similar to"): cosine mapped from ``VISUAL_CALIBRATION['image']``
  (the library median is ~0.55, near-identical frames >= 0.9).
- text (OCR/caption FTS): 0.60 + 0.40 x bm25 share of the best hit (every query term matched).
- people (named face cluster FTS): 0.90 (exact name evidence).
- metadata FTS (path/category words): 0.50 + 0.40 x bm25 share; metadata exact: format == query -> 1.0,
  camera/lens/capture-time substring -> 0.85.
- browse (no query, no reference): 1.0.
A content's relevance = best mode + 0.1 per additional agreeing mode (capped at 1). Results below
``min_relevance`` are dropped, so ``total`` and ``tier_counts`` only count returned items.
Tiers: strong >= 0.70, possible >= 0.45, weak below. Ordering: relevance DESC, content id ASC (stable pages).
All filters (gallery filters, category include/exclude, people incl. unknown) are applied identically to
every mode through ``api.routes.images._filters``.
"""
from __future__ import annotations

import json
import re

import numpy as np

from . import service
from .model_store import installed, selected
from .models import model_lock
from .text import update_index

PRESETS = {"strict": 0.70, "balanced": 0.45, "broad": 0.20}
STRONG, POSSIBLE = 0.70, 0.45
VISUAL_CALIBRATION = {"text": (0.05, 0.15), "image": (0.65, 0.95)}
AGREEMENT_BONUS = 0.1
_EPS = 1e-9
_TABLES = ("search_matches", "search_ranked", "search_visual", "search_semantic_filter",
           "search_reference_filter")


def tier(relevance: float) -> str:
    return "strong" if relevance >= STRONG else "possible" if relevance >= POSSIBLE else "weak"


def resolve_min_relevance(relevance: str | None, min_relevance: float | None) -> float:
    if min_relevance is not None:
        return max(0.0, min(1.0, float(min_relevance)))
    return PRESETS.get(relevance or "balanced", PRESETS["balanced"])


def visual_relevance(cosine: float, kind: str) -> float:
    lo, hi = VISUAL_CALIBRATION[kind]
    return float(min(1.0, max(0.0, (cosine - lo) / (hi - lo))))


def _terms(q):
    # Pass quoted tokens so punctuation in arbitrary user input never becomes FTS syntax.
    return " AND ".join(f'"{word}"*' for word in re.findall(r"[^\W_]+", q, re.UNICODE)[:32])


def _stage_visual(conn, table, vector, kind, floor):
    """Stage (id, calibrated relevance) for embeddings whose relevance is above ``floor``."""
    conn.execute(f"CREATE TEMP TABLE {table}(id INTEGER PRIMARY KEY, score REAL NOT NULL)")
    lo, hi = VISUAL_CALIBRATION[kind]
    rows = ((cid, min(1.0, (score - lo) / (hi - lo))) for cid, score in service.vector_matches(conn, vector)
            if np.isfinite(score))
    conn.executemany(f"INSERT INTO {table} VALUES (?,?)", ((cid, r) for cid, r in rows if r > floor))


def effective_filters(filters, *, category_ids=None, exclude_category_ids=None, people=None):
    """Merge the top-level v0.3.1 search filters into an ImageQueryV031 (same semantics as /images/query)."""
    from ..api.routes.images import ImageQueryV031

    data = filters.model_dump() if filters is not None else {}
    for key, extra in (("category_ids", category_ids), ("exclude_category_ids", exclude_category_ids)):
        if extra:
            data[key] = sorted(set(data.get(key) or []) | set(extra))
    if people is not None:
        data["people"] = people if isinstance(people, dict) else people.model_dump()
    return ImageQueryV031.model_validate(data)


def search(conn, q, modes, filters, limit, offset, *, relevance="balanced", min_relevance=None,
           category_ids=None, exclude_category_ids=None, people=None, reference_vector=None):
    """Unified search. ``reference_vector`` = an uploaded reference image embedding (image->image)."""
    flt = effective_filters(filters, category_ids=category_ids, exclude_category_ids=exclude_category_ids,
                            people=people)
    min_rel = resolve_min_relevance(relevance, min_relevance)
    try:
        return _search(conn, q, set(modes), flt, limit, offset, min_rel, relevance, reference_vector)
    finally:
        for table in _TABLES:
            conn.execute(f"DROP TABLE IF EXISTS temp.{table}")


def _empty(min_rel, relevance):
    return {"items": [], "total": 0, "tier_counts": {"strong": 0, "possible": 0, "weak": 0},
            "min_relevance": min_rel, "relevance": relevance}


def _search(conn, q, modes, filters, limit, offset, min_rel, relevance, reference_vector):
    from ..api.routes.images import _filters

    predicates, args = _filters(filters)
    terms = _terms(q)
    # (mode, FTS expression, base, span): relevance = base + span x share of the best bm25 in that mode.
    lexical = [(mode, f"{cols}: ({terms})", base, span) for mode, cols, base, span in (
        ("text", "{ocr caption}", 0.60, 0.40), ("metadata", "{path categories}", 0.50, 0.40),
        ("people", "people", 0.90, 0.0)) if mode in modes and terms]
    if lexical:
        update_index(conn)
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("""CREATE TEMP TABLE search_matches(
                    id INTEGER NOT NULL, reason TEXT NOT NULL, score REAL NOT NULL, snippet TEXT,
                    PRIMARY KEY(id,reason))""")
    for mode, expression, base, span in lexical:
        conn.execute("""INSERT INTO search_matches
                        SELECT rowid, ?, max(0.0,-bm25(search_fts)), snippet(search_fts,-1,'','',' … ',18)
                        FROM search_fts WHERE search_fts MATCH ?""", (mode, expression))
        best = conn.execute("SELECT max(score) FROM search_matches WHERE reason=?", (mode,)).fetchone()[0] or 0
        conn.execute("UPDATE search_matches SET score=?+?*(CASE WHEN ?>0 THEN score/? ELSE 1.0 END) WHERE reason=?",
                     (base, span, best, best or 1, mode))
    if "metadata" in modes and q:
        conn.execute("""INSERT INTO search_matches
                        SELECT id,'metadata',CASE WHEN lower(format)=lower(?) THEN 1.0 ELSE 0.85 END,coalesce(
                            nullif(trim(coalesce(camera_make,'') || ' ' || coalesce(camera_model,'')),''),
                            capture_time,format)
                        FROM contents WHERE lower(format)=lower(?)
                           OR instr(lower(coalesce(camera_make,'') || ' ' || coalesce(camera_model,'') ||
                                          ' ' || coalesce(lens,'') || ' ' || coalesce(capture_time,'')),lower(?))>0
                        ON CONFLICT(id,reason) DO UPDATE SET score=max(score,excluded.score)""", (q, q, q))
    if "metadata" in modes and q:
        # photography attribute values and garment types named in the query ("flat lay", "back view", "kimono")
        from .photo_attributes import search_values
        for attr, value, name in search_values(conn, q):
            conn.execute("""INSERT INTO search_matches SELECT content_id,'metadata',?,? FROM content_photo_attributes
                            WHERE attribute_key=? AND value_key=?
                            ON CONFLICT(id,reason) DO UPDATE SET score=max(score,excluded.score)""",
                         (0.8, name, attr, value))
        words = " " + " ".join(re.findall(r"[a-z0-9]+", q.casefold())) + " "
        for key, name in conn.execute("SELECT key, name FROM garment_types WHERE enabled=1 AND merged_into IS NULL"):
            t = " ".join(re.findall(r"[a-z0-9]+", name.casefold()))
            if len(t) >= 4 and f" {t} " in words:
                conn.execute("""INSERT INTO search_matches SELECT content_id,'metadata',0.8,? FROM content_garment_types
                                WHERE type_key=? ON CONFLICT(id,reason) DO UPDATE SET score=max(score,excluded.score)""",
                             (name, key))
    flags, flag_args = [], []
    reference = reference_vector is not None or filters.similar_to_content_id is not None
    if ("visual" in modes and q) or filters.semantic or reference:
        with model_lock:
            visual = _visual(conn, q if "visual" in modes else "", filters, min_rel, reference_vector,
                             rank_reference=not q)
        if visual is None:
            return _empty(min_rel, relevance)
        flags.extend(visual)
    if filters.face_cluster_ids:
        flags.append("""EXISTS (SELECT 1 FROM faces WHERE content_id=c.id AND ignored=0
                         AND cluster_id IN (SELECT value FROM json_each(?)))""")
        flag_args.append(json.dumps(filters.face_cluster_ids))
    if not q and not reference and "metadata" in modes:
        conn.execute("INSERT INTO search_matches SELECT id,'metadata',1.0,NULL FROM contents")
    where = " AND ".join([predicates, *flags])
    conn.execute(f"""
        CREATE TEMP TABLE search_ranked AS
        SELECT m.id AS id, min(1.0, max(m.score) + ? * (count(*) - 1)) AS relevance,
               group_concat(m.reason) AS reasons,
               coalesce(max(CASE WHEN m.reason='text' THEN m.snippet END),max(m.snippet)) AS snippet
        FROM search_matches m
        WHERE m.id IN (SELECT c.id FROM files f JOIN contents c ON c.id=f.content_id WHERE {where})
        GROUP BY m.id HAVING relevance >= ?""", (AGREEMENT_BONUS, *args, *flag_args, min_rel - _EPS))
    total, strong, possible = conn.execute(
        """SELECT count(*), coalesce(sum(relevance>=?),0), coalesce(sum(relevance>=? AND relevance<?),0)
           FROM search_ranked""", (STRONG, POSSIBLE, STRONG)).fetchone()
    rows = conn.execute("SELECT id,relevance,reasons,snippet FROM search_ranked ORDER BY relevance DESC, id "
                        "LIMIT ? OFFSET ?", (limit, offset)).fetchall()
    return {"items": [
        {"content_id": r[0], "score": round(r[1], 6), "tier": tier(r[1]), "matched": sorted(r[2].split(",")),
         "snippet": r[3]} for r in rows
    ], "total": total, "tier_counts": {"strong": strong, "possible": possible, "weak": total - strong - possible},
        "min_relevance": min_rel, "relevance": relevance}


def _visual(conn, q, filters, min_rel, reference_vector, *, rank_reference):
    """Stage visual matches/filters. Returns extra SQL predicates, or None when nothing can match."""
    key = service.embedding_key(conn)
    flags = []
    semantic = (filters.semantic or "").strip()
    if q or semantic:
        embeddings = conn.execute("SELECT 1 FROM embeddings WHERE model=? LIMIT 1", (key,)).fetchone()
        vectors = None
        if embeddings and installed(selected("classifier", conn)):
            try:
                vectors = iter(service.embed_texts([value for value in (q, semantic) if value]))
            except (ImportError, OSError, RuntimeError, ValueError):
                vectors = None
        if vectors is None and semantic:
            return None
        if q and vectors is not None:
            _stage_visual(conn, "search_visual", next(vectors), "text", 0.0)
            conn.execute("INSERT INTO search_matches SELECT id,'visual',score,NULL FROM search_visual")
        if semantic:
            _stage_visual(conn, "search_semantic_filter", next(vectors), "text", min_rel - _EPS)
            flags.append("c.id IN (SELECT id FROM search_semantic_filter)")
    if reference_vector is None and filters.similar_to_content_id is not None:
        row = conn.execute("SELECT vector FROM embeddings WHERE model=? AND content_id=?",
                           (key, filters.similar_to_content_id)).fetchone()
        if not row:
            return None
        reference_vector = np.frombuffer(row[0], np.float16).astype(np.float32)
    if reference_vector is not None:
        _stage_visual(conn, "search_reference_filter", np.asarray(reference_vector, np.float32), "image",
                      0.0 if rank_reference else min_rel - _EPS)
        if rank_reference:
            # No text query: the reference image is the ranking source (subject to min_relevance).
            conn.execute("INSERT INTO search_matches SELECT id,'visual',score,NULL FROM search_reference_filter")
        else:
            flags.append("c.id IN (SELECT id FROM search_reference_filter)")
    return flags
