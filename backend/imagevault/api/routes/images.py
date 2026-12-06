"""Image library queries, details, cached thumbnails and source previews."""
from __future__ import annotations

import io
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.responses import FileResponse
from PIL import Image

from ... import safety
from ...db.database import transaction
from ...media.decode import DecodeError, decode_stream
from ...scanner.discovery import checked_stat, forbidden, forbidden_roots
from ...scanner.rules import RuleEngine
from ..deps import get_conn, settings_dep
from typing import Literal, Optional

from pydantic import BaseModel, Field

from ..schemas import ImageDetail, ImageItem, ImagePage, ImageQuery, OverrideRequest

router = APIRouter()


class PeopleFilter(BaseModel):
    """v0.3.1 people filter. ``people_count IS NULL`` (no detector result) is UNKNOWN, never 0.
    unknown: include = known matches OR unknown; exclude = known matches only; only = unknown only.
    ``unknown`` omitted: unknown images are excluded when min/max is set, otherwise no restriction."""
    min: Optional[int] = Field(None, ge=0)
    max: Optional[int] = Field(None, ge=0)
    unknown: Optional[Literal["include", "exclude", "only"]] = None


class ImageQueryV031(ImageQuery):
    """ImageQuery plus the v0.3.1 category/people filters shared by /images/query and /search.
    Local extension of the lead-owned schema (candidate to fold into api/schemas.ImageQuery)."""
    category_ids: Optional[list[int]] = None          # any of these (merged with categories_any)
    exclude_category_ids: Optional[list[int]] = None  # none of these (merged with categories_none)
    people: Optional[PeopleFilter] = None
    garment_types: Optional[list[str]] = None         # garment type keys; a parent category includes its subtypes
    photo_attributes: Optional[list[str]] = None      # "attribute:value"; OR within an attribute, AND across them


class Scope(BaseModel):
    """v0.3.1 consolidation scope (auto-decide and export planning). Criteria are ANDed;
    empty/omitted = whole library. ``filter`` uses the gallery filter semantics of /images/query."""
    content_ids: Optional[list[int]] = None
    category_ids: Optional[list[int]] = None      # any of these (non-rejected assignment)
    source_ids: Optional[list[int]] = None
    filter: Optional[ImageQueryV031] = None

    def is_empty(self) -> bool:
        return not (self.content_ids or self.category_ids or self.source_ids) and self.filter is None


def people_predicate(people):
    """(sql, args) over ``c.people_count`` for a PeopleFilter, or None when it restricts nothing."""
    if people is None:
        return None
    known, args = ["c.people_count IS NOT NULL"], []
    if people.min is not None:
        known.append("c.people_count>=?")
        args.append(people.min)
    if people.max is not None:
        known.append("c.people_count<=?")
        args.append(people.max)
    bounded = people.min is not None or people.max is not None
    if people.unknown == "only":
        return "c.people_count IS NULL", []
    if people.unknown == "include":
        return (f"(({' AND '.join(known)}) OR c.people_count IS NULL)", args) if bounded else None
    if people.unknown == "exclude" or bounded:
        return f"({' AND '.join(known)})", args
    return None

_MTIME = "strftime('%Y-%m-%dT%H:%M:%S', f.mtime_ns / 1000000000, 'unixepoch')"
_FILE_COUNT = """(SELECT count(*) FROM files copies WHERE copies.content_id=c.id
                  AND copies.status<>'missing' AND copies.excluded=0)"""
_SORTS = {
    "capture_desc": "image_date DESC",
    "capture_asc": "image_date ASC",
    "size_desc": "size DESC",
    "size_asc": "size ASC",
    "name_asc": "name COLLATE NOCASE ASC",
    "quality_desc": "quality_score DESC",
    "resolution_desc": "width * height DESC",
    "relevance": "semantic_score DESC, origin_score DESC",
    "added_desc": "first_seen_at DESC",
}
_GROUP = """SELECT m.group_id,m.role,g.kind
            FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
            WHERE m.content_id=? AND g.status<>'dismissed'
            ORDER BY g.kind='visual' DESC,g.id LIMIT 1"""


def _date(value, *, end=False):
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise HTTPException(422, "Dates must use ISO 8601 format") from exc
    if parsed.tzinfo:
        parsed = parsed.astimezone(timezone.utc).replace(tzinfo=None)
    if end and len(value) == 10:
        parsed = parsed.replace(hour=23, minute=59, second=59, microsecond=999999)
    return parsed.isoformat()


def _filters(query):
    predicates, args = ["f.status<>'missing'"], []

    def add(sql, *values):
        predicates.append(sql)
        args.extend(values)

    def within(column, values):
        if values:
            add(f"{column} IN (SELECT value FROM json_each(?))", json.dumps(values))

    if query.excluded_only:
        add("f.excluded=1")
    elif not query.include_excluded:
        add("f.excluded=0")
    if not (query.excluded_only or query.include_excluded):
        add("f.content_id IS NOT NULL")
    if query.origin is not None:
        within("f.origin", query.origin)
    elif not (query.include_excluded or query.excluded_only):
        add("f.origin IN ('user','uncertain','unknown')")
    if query.text:
        add("instr(f.path_lc,?)>0", query.text.lower())
    if query.path_prefix:
        prefix = safety.norm(query.path_prefix).lower()
        descendant = prefix.rstrip("\\/") + os.sep
        add("(f.path_lc=? OR substr(f.path_lc,1,?)=?)", prefix, len(descendant), descendant)
    within("f.source_id", query.source_ids)
    within("c.format", [fmt.lower() for fmt in query.formats] if query.formats else None)
    within("coalesce(c.decode_status,'pending')", query.decode_status)

    for field, column, operator in (
        ("min_origin_score", "f.origin_score", ">="),
        ("min_width", "c.width", ">="), ("max_width", "c.width", "<="),
        ("min_height", "c.height", ">="), ("max_height", "c.height", "<="),
        ("min_quality", "c.quality_score", ">="),
        ("people_min", "c.people_count", ">="), ("people_max", "c.people_count", "<="),
    ):
        value = getattr(query, field)
        if value is not None:
            add(f"{column}{operator}?", value)

    image_date = f"coalesce(c.capture_time,{_MTIME})"
    if query.date_from:
        add(f"{image_date}>=?", _date(query.date_from))
    if query.date_to:
        add(f"{image_date}<=?", _date(query.date_to, end=True))

    groups = """SELECT 1 FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                WHERE m.content_id=c.id AND g.status<>'dismissed'"""
    visual = f"EXISTS ({groups} AND g.kind='visual')"
    exact = f"{_FILE_COUNT}>1"
    duplicate_filters = {
        "unique": f"NOT ({exact} OR {visual})", "duplicate": f"({exact} OR {visual})",
        "in_group": f"EXISTS ({groups})", "exact_dup": exact, "visual_dup": visual,
    }
    if query.dup_status in duplicate_filters:
        add(duplicate_filters[query.dup_status])

    people = people_predicate(getattr(query, "people", None))
    if people is not None:
        add(people[0], *people[1])

    assignments = "FROM content_categories a WHERE a.content_id=c.id AND a.state<>'rejected'"
    merged = {"categories_any": getattr(query, "category_ids", None),
              "categories_none": getattr(query, "exclude_category_ids", None)}
    for field, match in (("categories_all", "all"), ("categories_any", "exists"), ("categories_none", "not exists")):
        values = sorted(set(getattr(query, field) or []) | set(merged.get(field) or []))
        if not values:
            continue
        restriction = f"{assignments} AND a.category_id IN (SELECT value FROM json_each(?))"
        if match == "all":
            add(f"(SELECT count(*) {restriction})=?", json.dumps(values), len(values))
        else:
            add(f"{match.upper()} (SELECT 1 {restriction})", json.dumps(values))
    garment_keys = getattr(query, "garment_types", None)
    if garment_keys:
        add("""EXISTS (SELECT 1 FROM content_garment_types g WHERE g.content_id=c.id AND g.type_key IN (
               WITH RECURSIVE t(k) AS (SELECT value FROM json_each(?)
                 UNION SELECT gt.key FROM garment_types gt JOIN t ON gt.parent_key=t.k AND gt.merged_into IS NULL)
               SELECT k FROM t))""", json.dumps(sorted(set(garment_keys))))
    by_attr: dict[str, list[str]] = {}
    for item in getattr(query, "photo_attributes", None) or []:
        attr, _, value = item.partition(":")
        if attr and value:
            by_attr.setdefault(attr, []).append(value)
    for attr, values in sorted(by_attr.items()):
        add("""EXISTS (SELECT 1 FROM content_photo_attributes pa WHERE pa.content_id=c.id AND pa.attribute_key=?
               AND pa.value_key IN (SELECT value FROM json_each(?)))""", attr, json.dumps(sorted(set(values))))
    if query.face_cluster_ids:
        add("""EXISTS (SELECT 1 FROM faces WHERE content_id=c.id
               AND cluster_id IN (SELECT value FROM json_each(?)))""", json.dumps(query.face_cluster_ids))
    return " AND ".join(predicates), args


def _optional_search(search, conn, value):
    if search is None or value is None:
        return None
    try:
        return search(conn, value, limit=1000)
    except (ImportError, OSError, NotImplementedError):
        return None


def _hits(conn, query):
    semantic = (query.semantic or "").strip()
    if not semantic and query.similar_to_content_id is None:
        return None
    try:
        from ...ai import service
    except ImportError:
        return None
    text_hits = _optional_search(getattr(service, "search_text", None), conn, semantic or None)
    reference_hits = _optional_search(
        getattr(service, "search_similar_content", None), conn, query.similar_to_content_id
    )
    if text_hits is None:
        return reference_hits
    if reference_hits is None:
        return text_hits
    reference_scores = dict(reference_hits)
    return sorted(
        ((cid, (score + reference_scores[cid]) / 2) for cid, score in text_hits if cid in reference_scores),
        key=lambda hit: hit[1], reverse=True,
    )


def _mtime(ns):
    return datetime.fromtimestamp(ns / 1_000_000_000, timezone.utc).isoformat() if ns is not None else None


def _categories(conn, content_id):
    return [row[0] for row in conn.execute(
        """SELECT category_id FROM content_categories WHERE content_id=? AND state<>'rejected'
           ORDER BY category_id""", (content_id,)
    )]


def query_page(conn, query, hits=None):
    if query.offset < 0 or query.limit < 1:
        raise HTTPException(422, "Offset must be nonnegative and limit must be positive")
    conditions, args = _filters(query)
    tables = "files f LEFT JOIN contents c ON c.id=f.content_id"
    semantic_score, hit_order = "NULL", "NULL"
    if hits is not None:
        tables = """json_each(?) hits
                    CROSS JOIN contents c ON c.id=json_extract(hits.value,'$[0]')
                    CROSS JOIN files f ON f.content_id=c.id"""
        semantic_score = "json_extract(hits.value,'$[1]')"
        hit_order = "hits.key"
        args.insert(0, json.dumps(list(dict(hits).items())))
    # Rows without a digest are tracked as files only. Negative IDs give the
    # exclusions UI a stable key and cannot collide with an indexed content ID.
    # Rank matching paths so a path or source filter keeps its matching evidence.
    base = f"FROM {tables} WHERE {conditions}"
    sort = "hit_order" if hits is not None else _SORTS[query.sort]
    if hits is None:
        # v0.2.0: choose each image's representative file from a narrow row set (served by the covering
        # index ix_files_gallery), join full rows only for representatives, and compute the total in the
        # same pass. Same rows and order as the general query below (test_v020_scalability).
        # files.content_id is a foreign key (enforced), so coalesce(c.id,-f.id) equals
        # coalesce(f.content_id,-f.id): skip the contents join when no filter needs contents columns.
        narrow = base if "c." in conditions else f"FROM files f WHERE {conditions}"
        key = "coalesce(c.id,-f.id)" if "c." in conditions else "coalesce(f.content_id,-f.id)"
        rows = conn.execute(
            f"""WITH matched AS (
                SELECT {key} AS content_id, f.id AS file_id,
                    row_number() OVER (PARTITION BY {key}
                                      ORDER BY f.excluded,f.origin_score DESC,f.id) AS rank
                {narrow}
            )
            SELECT m.content_id,f.id AS file_id,f.path,f.name,c.format,c.width,c.height,
                coalesce(c.size,f.size) AS size,c.capture_time,f.mtime_ns,coalesce(c.capture_time,{_MTIME}) AS image_date,
                f.first_seen_at,c.quality_score,f.origin,f.origin_score,f.excluded,c.people_count,
                NULL AS semantic_score,NULL AS hit_order,count(*) OVER () AS total_rows
            FROM matched m JOIN files f ON f.id=m.file_id LEFT JOIN contents c ON c.id=f.content_id
            WHERE m.rank=1 ORDER BY {sort},m.content_id LIMIT ? OFFSET ?""",
            (*args, query.limit, query.offset),
        ).fetchall()
        total = rows[0]["total_rows"] if rows else (conn.execute(
            f"SELECT count(DISTINCT coalesce(c.id,-f.id)) {base}", args).fetchone()[0] if query.offset else 0)
        return _page(conn, query, rows, total)
    total = conn.execute(
        f"SELECT count(DISTINCT coalesce(c.id,-f.id)) {base}", args
    ).fetchone()[0]
    rows = conn.execute(
        f"""WITH ranked AS (
            SELECT coalesce(c.id,-f.id) AS content_id,f.id AS file_id,
                f.path,f.name,c.format,c.width,c.height,coalesce(c.size,f.size) AS size,
                c.capture_time,f.mtime_ns,coalesce(c.capture_time,{_MTIME}) AS image_date,
                f.first_seen_at,c.quality_score,f.origin,f.origin_score,f.excluded,c.people_count,
                {semantic_score} AS semantic_score,{hit_order} AS hit_order,
                row_number() OVER (PARTITION BY coalesce(c.id,-f.id)
                                  ORDER BY f.excluded,f.origin_score DESC,f.id) AS rank
                {base}
            )
            SELECT * FROM ranked WHERE rank=1 ORDER BY {sort},content_id
            LIMIT ? OFFSET ?""",
        (*args, query.limit, query.offset),
    ).fetchall()
    return _page(conn, query, rows, total)


def _page(conn, query, rows, total):
    items = []
    for row in rows:
        content_id = row["content_id"]
        group = conn.execute(_GROUP, (content_id,)).fetchone()
        file_count = conn.execute(
            "SELECT count(*) FROM files WHERE content_id=? AND status<>'missing'", (content_id,)
        ).fetchone()[0]
        items.append(ImageItem(
            **{k: row[k] for k in row.keys() if k != "total_rows"}, mtime=_mtime(row["mtime_ns"]), file_count=file_count or 1,
            dup_group_id=group["group_id"] if group else None, dup_role=group["role"] if group else None,
            category_ids=_categories(conn, content_id), thumb_url=f"/api/thumbs/{content_id}",
        ))
    return ImagePage(items=items, total=total, limit=query.limit, offset=query.offset)


def items_for_content_ids(conn, hits: list[tuple[int, float]], flt: ImageQuery | None, limit: int) -> dict:
    """Hydrate ranked AI results with the same gallery filters and representative rows."""
    query = (flt or ImageQuery()).model_copy(update={"limit": min(1000, limit)})
    page = query_page(conn, query, hits=hits)
    return {"items": page.items, "total": page.total}


@router.post("/images/query", response_model=ImagePage)
def query_images(body: ImageQueryV031, conn=Depends(get_conn)):
    return query_page(conn, body, hits=_hits(conn, body))


def _file_record(row):
    return dict(row, mtime=_mtime(row["mtime_ns"]), origin_reasons=json.loads(row["origin_reasons"] or "[]"))


@router.get("/contents/{content_id}", response_model=ImageDetail)
def detail(content_id: int, conn=Depends(get_conn)):
    if content_id < 0:
        row = conn.execute("SELECT * FROM files WHERE id=? AND content_id IS NULL AND excluded=1",
                           (-content_id,)).fetchone()
        if row is None:
            raise HTTPException(404, "Content not found")
        nullable = dict.fromkeys(("format", "width", "height", "mode", "bit_depth", "decode_error",
                                  "capture_time", "camera_make", "camera_model", "lens", "gps_lat", "gps_lon",
                                  "software", "quality_score", "sharpness", "noise", "jpeg_quality_est",
                                  "upscale_score", "watermark_score", "people_count", "face_count", "ai_generated_score"))
        return ImageDetail(
            content_id=content_id, blake3="", size=row["size"], decode_status="pending",
            files=[_file_record(row)], thumb_url=f"/api/thumbs/{content_id}",
            preview_url=f"/api/contents/{content_id}/preview", **nullable,
        )

    row = conn.execute("SELECT * FROM contents WHERE id=?", (content_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Content not found")
    files = conn.execute("SELECT * FROM files WHERE content_id=? ORDER BY excluded,status='missing',origin_score DESC,id",
                         (content_id,))
    assignments = conn.execute(
        """SELECT a.category_id,c.name,a.score,a.source,a.state FROM content_categories a
           JOIN categories c ON c.id=a.category_id WHERE a.content_id=? ORDER BY c.name""", (content_id,)
    )
    group = conn.execute(_GROUP, (content_id,)).fetchone()
    return ImageDetail(
        **dict(row), content_id=content_id, exif=json.loads(row["exif_json"] or "{}"),
        quality=json.loads(row["quality_json"] or "{}"),
        files=[_file_record(file) for file in files], categories=[dict(a) for a in assignments],
        dup_group_id=group["group_id"] if group else None, thumb_url=f"/api/thumbs/{content_id}",
        preview_url=f"/api/contents/{content_id}/preview",
    )


@router.get("/thumbs/{content_id}")
def thumbnail(content_id: int, conn=Depends(get_conn), settings=Depends(settings_dep)):
    row = conn.execute("SELECT thumb_path FROM contents WHERE id=?", (content_id,)).fetchone()
    if not row or not row[0]:
        raise HTTPException(404, "Thumbnail not found")
    path = (settings.data_dir / row[0]).resolve()
    safety.assert_app_owned(path, settings.thumbs_dir.resolve())
    safety.assert_app_owned(path, settings.data_dir.resolve())
    if not path.is_file():
        raise HTTPException(404, "Thumbnail not found")
    # Content ids restart after a library reset: always revalidate (cheap 304 via ETag).
    return FileResponse(path, media_type="image/webp", headers={"Cache-Control": "no-cache"})


@router.get("/contents/{content_id}/preview")
def preview(content_id: int, max_px: int = Query(2048, alias="max", ge=1),
            conn=Depends(get_conn), settings=Depends(settings_dep)):
    files = conn.execute(
        """SELECT path,ext,detected_format,size,mtime_ns FROM files WHERE content_id=? AND status<>'missing'
           ORDER BY excluded, origin_score DESC,id""", (content_id,)
    )
    roots = forbidden_roots(conn, settings.data_dir)
    failed_decode = False
    for row in files:
        if forbidden(row["path"], roots):
            continue
        try:
            current = checked_stat(row["path"])
            with safety.open_source_readonly(row["path"]) as stream:
                info = os.fstat(stream.fileno())
                if ((info.st_size, info.st_mtime_ns) != (row["size"], row["mtime_ns"])
                        or (info.st_dev, info.st_ino) != (current.st_dev, current.st_ino)):
                    continue
                decoded = decode_stream(stream, row["ext"], detected_format=row["detected_format"],
                                        max_pixels=settings.prefs.max_decode_pixels)
        except OSError:
            continue
        except DecodeError:
            failed_decode = True
            continue
        image = decoded.image
        image.thumbnail((max_px, max_px), Image.Resampling.LANCZOS)
        if image.mode == "RGBA":
            background = Image.new("RGB", image.size, "white")
            background.paste(image, mask=image.getchannel("A"))
            image = background
        output = io.BytesIO()
        image.save(output, "JPEG", quality=90)
        return Response(output.getvalue(), media_type="image/jpeg")
    if failed_decode:
        raise HTTPException(422, "Could not decode source preview")
    raise HTTPException(404, "No available source file")


@router.post("/files/override")
def override_files(body: OverrideRequest, conn=Depends(get_conn), settings=Depends(settings_dep)):
    engine = RuleEngine(conn, settings.prefs.min_image_dimension)
    roots = forbidden_roots(conn, settings.data_dir)
    updated = 0
    with transaction(conn):
        rows = conn.execute(
            """SELECT f.id,f.path,s.path AS root,c.width,c.height,c.exif_json
               FROM files f JOIN sources s ON s.id=f.source_id LEFT JOIN contents c ON c.id=f.content_id
               WHERE f.id IN (SELECT value FROM json_each(?))""", (json.dumps(body.file_ids),)
        ).fetchall()
        for row in rows:
            result = engine.evaluate(row["path"], override=body.action, root=row["root"],
                                     width=row["width"], height=row["height"], exif=json.loads(row["exif_json"] or "{}"))
            if forbidden(row["path"], roots):
                result.excluded, result.rule_id = True, "safety.forbidden"
                result.reason(result.rule_id, "exclude", "Application data or export destination")
            conn.execute(
                """UPDATE files SET override=?,excluded=?,exclusion_rule=?,origin=?,origin_score=?,origin_reasons=?
                   WHERE id=?""",
                (body.action, result.excluded, result.rule_id, result.origin, result.score,
                 json.dumps(result.reasons), row["id"]),
            )
            updated += 1
    return {"updated": updated}
