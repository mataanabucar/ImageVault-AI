"""Intelligent file naming for consolidation plans.

Only destination paths in ``export_items`` change: sources are never renamed or modified. Names
are applied while a plan is still a preview (state 'planned', no copy job). The copy engine then
publishes each item under its planned path with the existing exclusive-create, never-overwrite and
checksum-verification steps.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from ..api.schemas import NamingItem, NamingItemPatch, NamingOptions, NamingSummary
from ..config import get_settings
from ..db.database import transaction, utcnow
from ..ai.garments import garment_names_for
from ..export.paths import numbered
from . import describe
from .templates import (NameParts, TemplateError, finalize_stem, length_budget, render_fitting, sanitize_piece,
                        split_manual, template_text, validate_template)

COLLISION = "Collision with filename: "     # same note prefix the copy engine uses
_CHANGED = "changed since scan"
_ACTIVE = ("queued", "running", "paused", "cancelling", "interrupted")
_CHUNK = 500
_MIN_STEM = 8


class NamingError(ValueError):
    pass


class NamingBusy(RuntimeError):
    pass


# --------------------------------------------------------------------------- options/state
def options_of(export) -> NamingOptions:
    raw = export["naming_json"]
    return NamingOptions.model_validate_json(raw) if raw else NamingOptions()


def stats_of(export) -> dict | None:
    return json.loads(export["naming_stats_json"]) if export["naming_stats_json"] else None


def naming_job(conn, export) -> int | None:
    """ID of an active naming job for this export, if any."""
    stats = stats_of(export) or {}
    job_id = stats.get("job_id")
    if not job_id:
        return None
    row = conn.execute("SELECT state FROM jobs WHERE id=?", (job_id,)).fetchone()
    return job_id if row and row["state"] in _ACTIVE else None


def _export(conn, export_id):
    row = conn.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone()
    if row is None:
        raise KeyError(export_id)
    return row


def is_editable(conn, export) -> bool:
    if export["state"] != "planned" or export["job_id"] is not None:
        return False
    return not conn.execute("""SELECT 1 FROM export_items WHERE export_id=?
                               AND status IN ('copying','copied','verified','error') LIMIT 1""",
                            (export["id"],)).fetchone()


def require_editable(conn, export, *, job_id: int | None = None):
    if not is_editable(conn, export):
        raise NamingBusy("Filenames can only change before the copy starts")
    active = naming_job(conn, export)
    if active and active != job_id:
        raise NamingBusy(f"Filename generation job #{active} is still running")


def check_options(options: NamingOptions) -> str:
    try:
        text = template_text(options)
        validate_template(text)
    except TemplateError as exc:
        raise NamingError(str(exc)) from exc
    return text


def _effective_template(options: NamingOptions) -> str:
    text = check_options(options)
    if options.keep_original_name and "{original_name}" not in text:
        text += " {original_name}"
    if options.sequence == "always" and "{sequence}" not in text:
        text += " {sequence}"
    return text


# --------------------------------------------------------------------------- field values
def _date_parts(capture_time):
    if not capture_time or len(capture_time) < 10:
        return "", "", ""
    day = capture_time[:10]
    if not (day[:4].isdigit() and day[5:7].isdigit() and day[8:10].isdigit()):
        return "", "", ""
    return day, day[:4], day[5:7]


def primary_categories(conn, ids, *, include_rules=False) -> dict[int, list[str]]:
    """Content categories usable in names: user/AI assignments, not rejected, no system or
    path-rule categories (e.g. 'Downloaded images' describes provenance, not content)."""
    out: dict[int, list[str]] = {}
    for row in conn.execute(f"""
        SELECT a.content_id,c.name FROM content_categories a JOIN categories c ON c.id=a.category_id
        WHERE a.content_id IN ({','.join('?' * len(ids))}) AND a.state<>'rejected' AND c.enabled=1
          AND c.kind<>'system' AND (a.source<>'rule' OR ?)
        ORDER BY a.content_id,(a.source='user') DESC,(a.state='confirmed') DESC,a.score DESC,c.name
    """, (*ids, include_rules)):
        out.setdefault(row[0], []).append(row[1])
    return out


def identified_people(conn, ids) -> dict[int, str]:
    """Names the user gave to face clusters. Faces the user assigned by hand come first. A name
    is never guessed: unnamed clusters give nothing."""
    out: dict[int, list[str]] = {}
    for row in conn.execute(f"""
        SELECT f.content_id,fc.name FROM faces f JOIN face_clusters fc ON fc.id=f.cluster_id
        WHERE f.content_id IN ({','.join('?' * len(ids))}) AND f.ignored=0 AND length(trim(coalesce(fc.name,'')))>0
        ORDER BY f.content_id,f.user_assigned DESC,f.score DESC,fc.name
    """, ids):
        names = out.setdefault(row[0], [])
        if row[1].strip() not in names and len(names) < 2:
            names.append(row[1].strip())
    return {key: " ".join(names) for key, names in out.items()}


def _descriptions(conn, ids, generator):
    return {row["content_id"]: row for row in conn.execute(f"""
        SELECT * FROM content_descriptions WHERE generator=? AND content_id IN ({','.join('?' * len(ids))})
    """, (generator, *ids))}


def _generator(options):
    return describe.detailed_generator() if options.mode == "detailed" else describe.FAST_GENERATOR


# --------------------------------------------------------------------------- apply
def apply_names(conn, export_id: int, *, job_id: int | None = None) -> NamingSummary:
    """Recompute every planned item's filename from cached descriptions, then resolve collisions
    deterministically (manual names first, then plan order) against the plan and the disk."""
    from ..ai.text import cached_text

    export = _export(conn, export_id)
    require_editable(conn, export, job_id=job_id)
    options = options_of(export)
    template = _effective_template(options) if options.enabled else None
    generator = _generator(options)
    total = conn.execute("SELECT count(*) FROM export_items WHERE export_id=? AND status='planned'",
                         (export_id,)).fetchone()[0]
    width = max(3, len(str(total)))
    with transaction(conn):
        sequence = 0
        last = 0
        while True:
            rows = conn.execute("""
                SELECT i.id,i.content_id,i.src_path,i.dest_path,i.base_name,i.name_mode,i.name_override,
                       c.capture_time,c.blake3
                FROM export_items i JOIN contents c ON c.id=i.content_id
                WHERE i.export_id=? AND i.status='planned' AND i.id>? ORDER BY i.id LIMIT ?
            """, (export_id, last, _CHUNK)).fetchall()
            if not rows:
                break
            last = rows[-1]["id"]
            ids = sorted({r["content_id"] for r in rows})
            main = _descriptions(conn, ids, generator) if template else {}
            fast = (_descriptions(conn, ids, describe.FAST_GENERATOR)
                    if template and options.mode == "detailed" else main)
            cats = primary_categories(conn, ids) if template else {}
            people = identified_people(conn, ids) if template else {}
            garments = garment_names_for(conn, ids) if template and "{garment_type}" in template else {}
            if template and ("{description}" in template or "{text}" in template):
                for key in ids:
                    if key in main and main[key]["status"] == "error":
                        continue
                    ocr = cached_text(conn, key, "ocr", any_model=True)
                    caption = cached_text(conn, key, "caption") if options.mode == "detailed" else None
                    if caption is not None or ocr:
                        record = dict(main.get(key) or {})
                        description = describe.detailed_description(caption, ocr, options.max_words, bool(ocr)) if caption is not None else ""
                        main[key] = {"status": "ok", "ocr_text": ocr,
                                     "description": description or record.get("description") or describe.clean_ocr(ocr)}
            updates = []
            for row in rows:
                sequence += 1
                name, source = _name_for(row, template, options, main, fast, cats, people,
                                         str(sequence).zfill(width), garments)
                updates.append((name, source, row["id"]))
            conn.executemany("UPDATE export_items SET desired_name=?,name_source=? WHERE id=?", updates)
        _resolve_collisions(conn, export_id, options)
    return summary(conn, export_id)


def _name_for(row, template, options, main, fast, cats, people, sequence, garments=None) -> tuple[str, str]:
    """(full filename, source). Generated and manual names always end in the source file's own
    extension; 'original' keeps the name the layout planned."""
    base = row["base_name"] or Path(row["dest_path"]).name
    ext = Path(row["src_path"]).suffix
    if row["name_mode"] == "manual" and row["name_override"]:
        return row["name_override"] + ext, "manual"
    if row["name_mode"] == "original" or template is None:
        return base, "original"
    key = row["content_id"]
    budget = length_budget(str(Path(row["dest_path"]).parent), ext, options.max_length)
    if budget < _MIN_STEM:
        return base, "original"            # the destination folder path alone is already too long
    needs_text = "{description}" in template or "{text}" in template
    record, source = main.get(key), "generated"
    if needs_text and (record is None or record["status"] == "error"):
        backup = fast.get(key) if options.mode == "detailed" else None
        if backup is not None and backup["status"] != "error":
            record, source = backup, "fallback"
        else:
            return base, ("pending" if record is None else "fallback")
    description = (record["description"] if record else "") or ""
    original = Path(row["src_path"]).stem
    if not description and "{description}" in template:
        description, source = original, "fallback"     # nothing supported to say: keep the original name
    date, year, month = _date_parts(row["capture_time"])
    parts = NameParts(date=date, year=year, month=month, category=(cats.get(key) or [""])[0],
                      description=description, person=people.get(key, ""), original_name=original,
                      sequence=sequence, short_hash=(row["blake3"] or "")[:8],
                      text=describe.clean_ocr(record["ocr_text"]) if record and record["ocr_text"] else "",
                      garment_type=(garments or {}).get(key, ""))
    stem = render_fitting(template, parts, sep=options.separator, case=options.case, budget=budget)
    if not stem:
        return base, "fallback"
    return stem + ext, source


def _key(path) -> str:
    return os.path.normcase(str(path)).casefold()


def _resolve_collisions(conn, export_id, options):
    """Final names: manual names claim theirs first, then plan order. A name already used in the
    plan or present on disk gets a deterministic suffix (-1, -2 ... or the content's short hash)."""
    conn.execute("CREATE TEMP TABLE IF NOT EXISTS ws_naming_names(path TEXT PRIMARY KEY) WITHOUT ROWID")
    conn.execute("DELETE FROM ws_naming_names")
    hints: dict = {}
    conflicts = 0
    for manual in ("=", "<>"):
        last = 0
        while True:
            rows = conn.execute(f"""
                SELECT i.id,i.dest_path,i.desired_name,i.note,c.blake3
                FROM export_items i JOIN contents c ON c.id=i.content_id
                WHERE i.export_id=? AND i.status='planned' AND i.name_mode{manual}'manual' AND i.id>?
                ORDER BY i.id LIMIT ?
            """, (export_id, last, _CHUNK)).fetchall()
            if not rows:
                break
            updates = []
            for row in rows:
                last = row["id"]
                wanted = Path(row["dest_path"]).parent / (row["desired_name"] or Path(row["dest_path"]).name)
                final, collided = _free_name(conn, wanted, row["blake3"], options, hints)
                conn.execute("INSERT INTO ws_naming_names VALUES (?)", (_key(final),))
                note = COLLISION + wanted.name if collided else None
                if (row["note"] or "").startswith(_CHANGED):
                    note = f"{_CHANGED} | {note}" if note else _CHANGED
                conflicts += collided
                updates.append((str(final), note, row["id"]))
            conn.executemany("UPDATE export_items SET dest_path=?,note=? WHERE id=?", updates)
    conn.execute("UPDATE exports SET conflicts=? WHERE id=?", (conflicts, export_id))


def _taken(conn, path) -> bool:
    return bool(os.path.lexists(path)
                or conn.execute("SELECT 1 FROM ws_naming_names WHERE path=?", (_key(path),)).fetchone())


def _free_name(conn, wanted: Path, blake3: str, options, hints: dict | None = None) -> tuple[Path, bool]:
    """First free name: wanted, then (hash and) -1, -2, ... . ``hints`` remembers the last number found per
    base during one pass; names below it were already taken and stay taken, so results are identical while
    thousands of identical names stay linear instead of quadratic."""
    if not _taken(conn, wanted):
        return wanted, False
    base = wanted
    if options.enabled and options.collision_suffix == "hash" and blake3:
        base = wanted.with_name(f"{wanted.stem}{options.separator.strip() or '-'}{blake3[:8]}{wanted.suffix}")
        if not _taken(conn, base):
            return base, True
    key = _key(base)
    start = hints.get(key, 1) if hints is not None else 1
    for number in range(start, 10_000):
        candidate = numbered(base, number)
        if not _taken(conn, candidate):
            if hints is not None:
                hints[key] = number + 1
            return candidate, True
    raise FileExistsError(f"No available filename for {wanted}")


# --------------------------------------------------------------------------- user actions
def save_options(conn, export_id: int, options: NamingOptions) -> NamingSummary:
    check_options(options)
    export = _export(conn, export_id)
    require_editable(conn, export)
    with transaction(conn):
        conn.execute("UPDATE exports SET naming_json=? WHERE id=?", (options.model_dump_json(), export_id))
    return apply_names(conn, export_id)


def set_item_name(conn, export_id: int, item_id: int, patch: NamingItemPatch) -> NamingItem:
    export = _export(conn, export_id)
    require_editable(conn, export)
    item = conn.execute("SELECT * FROM export_items WHERE id=? AND export_id=? AND status='planned'",
                        (item_id, export_id)).fetchone()
    if item is None:
        raise KeyError(item_id)
    override = None
    if patch.mode == "manual":
        ext = Path(item["src_path"]).suffix
        try:
            stem = finalize_stem(sanitize_piece(split_manual(patch.name or "", ext), "_"), "_")
        except TemplateError as exc:
            raise NamingError(str(exc)) from exc
        if not stem:
            raise NamingError("Enter a filename (Windows-invalid characters are replaced)")
        budget = length_budget(str(Path(item["dest_path"]).parent), ext, 200)
        if len(stem) > budget:
            raise NamingError(f"Filename is too long for this destination folder (max {budget} characters)")
        override = stem
    with transaction(conn):
        conn.execute("UPDATE export_items SET name_mode=?,name_override=? WHERE id=?",
                     (patch.mode, override, item_id))
    apply_names(conn, export_id)
    return item_view(conn, export_id, item_id)


def restore_originals(conn, export_id: int) -> NamingSummary:
    """Turn AI naming off for this plan and discard manual names: every copy keeps the filename
    the layout planned."""
    export = _export(conn, export_id)
    require_editable(conn, export)
    options = options_of(export).model_copy(update={"enabled": False})
    with transaction(conn):
        conn.execute("UPDATE exports SET naming_json=? WHERE id=?", (options.model_dump_json(), export_id))
        conn.execute("UPDATE export_items SET name_mode='auto',name_override=NULL WHERE export_id=?", (export_id,))
    return apply_names(conn, export_id)


# --------------------------------------------------------------------------- views
def summary(conn, export_id: int) -> NamingSummary:
    export = _export(conn, export_id)
    counts = dict.fromkeys(("generated", "manual", "original", "fallback", "pending"), 0)
    for source, n in conn.execute("""SELECT coalesce(name_source,'original'),count(*) FROM export_items
                                     WHERE export_id=? AND status='planned' GROUP BY 1""", (export_id,)):
        counts[source if source in counts else "original"] += n
    collisions = conn.execute(f"""SELECT count(*) FROM export_items WHERE export_id=? AND status='planned'
                                  AND {_COLLIDED}""", (export_id, COLLISION)).fetchone()[0]
    return NamingSummary(export_id=export_id, editable=is_editable(conn, export) and not naming_job(conn, export),
                         naming=options_of(export), stats=stats_of(export), job_id=naming_job(conn, export),
                         items=sum(counts.values()), collisions=collisions, **counts)


_COLLIDED = "instr(coalesce(note,''),?)>0"
_FILTERS = {
    "all": ("1", ()), "collisions": (_COLLIDED, (COLLISION,)), "manual": ("name_source='manual'", ()),
    "generated": ("name_source='generated'", ()), "fallback": ("name_source='fallback'", ()),
    "pending": ("name_source='pending'", ()), "original": ("coalesce(name_source,'original')='original'", ()),
}


def list_items(conn, export_id: int, which: str = "all", offset: int = 0, limit: int = 100):
    export = _export(conn, export_id)
    options = options_of(export)
    where, args = _FILTERS.get(which, _FILTERS["all"])
    total = conn.execute(f"""SELECT count(*) FROM export_items WHERE export_id=? AND status='planned' AND {where}""",
                         (export_id, *args)).fetchone()[0]
    rows = conn.execute(f"""
        SELECT i.*,coalesce(d.description,f.description) AS description,d.ocr_text
        FROM export_items i
        LEFT JOIN content_descriptions d ON d.content_id=i.content_id AND d.generator=?
        LEFT JOIN content_descriptions f ON f.content_id=i.content_id AND f.generator=?
        WHERE i.export_id=? AND i.status='planned' AND {where}
        ORDER BY i.id LIMIT ? OFFSET ?
    """, (_generator(options), describe.FAST_GENERATOR, export_id, *args, limit, offset)).fetchall()
    return {"items": [_view(row) for row in rows], "total": total}


def item_view(conn, export_id: int, item_id: int) -> NamingItem:
    export = _export(conn, export_id)
    row = conn.execute("""
        SELECT i.*,coalesce(d.description,f.description) AS description,d.ocr_text FROM export_items i
        LEFT JOIN content_descriptions d ON d.content_id=i.content_id AND d.generator=?
        LEFT JOIN content_descriptions f ON f.content_id=i.content_id AND f.generator=?
        WHERE i.id=? AND i.export_id=?
    """, (_generator(options_of(export)), describe.FAST_GENERATOR, item_id, export_id)).fetchone()
    if row is None:
        raise KeyError(item_id)
    return _view(row)


def _view(row) -> NamingItem:
    dest = Path(row["dest_path"])
    return NamingItem(
        id=row["id"], content_id=row["content_id"], src_path=row["src_path"], original_name=Path(row["src_path"]).name,
        base_name=row["base_name"] or dest.name, desired_name=row["desired_name"] or dest.name, dest_name=dest.name,
        dest_folder=str(dest.parent), dest_path=str(dest), name_mode=row["name_mode"] or "auto",
        name_source=row["name_source"] or "original", description=row["description"], ocr_text=row["ocr_text"],
        collision=COLLISION in (row["note"] or ""), status=row["status"])


# --------------------------------------------------------------------------- generation job
def _store(conn, rows):
    conn.executemany("""
        INSERT INTO content_descriptions(content_id,generator,status,description,raw_caption,ocr_text,concepts_json,
                                         error,created_at)
        VALUES (?,?,?,?,?,?,?,?,?)
        ON CONFLICT(content_id,generator) DO UPDATE SET status=excluded.status,description=excluded.description,
          raw_caption=excluded.raw_caption,ocr_text=excluded.ocr_text,concepts_json=excluded.concepts_json,
          error=excluded.error,created_at=excluded.created_at
    """, rows)


def _row(key, generator, d: describe.Description, now):
    return (key, generator, d.status, d.description, d.raw_caption, d.ocr_text,
            json.dumps(d.concepts) if d.concepts is not None else None, d.error, now)


def _set_stats(conn, export_id, stats):
    with transaction(conn):
        conn.execute("UPDATE exports SET naming_stats_json=? WHERE id=?", (json.dumps(stats), export_id))


def _targets(conn, export_id, item_ids):
    sql = """SELECT DISTINCT i.content_id,c.thumb_path,c.people_count FROM export_items i
             JOIN contents c ON c.id=i.content_id WHERE i.export_id=? AND i.status='planned'"""
    args: tuple = (export_id,)
    if item_ids:
        sql += " AND i.id IN (SELECT value FROM json_each(?))"
        args += (json.dumps(item_ids),)
    return conn.execute(sql + " ORDER BY i.content_id", args).fetchall()


def generate(conn, ctx, export_id: int, *, force: bool = False, item_ids: list[int] | None = None,
             settings=None) -> dict:
    """Describe the selected unique export images (never omitted duplicate copies), cache the
    descriptions and re-apply filenames. Per-image AI failures fall back to the fast description
    or the original name; they never fail the job."""
    from ..ai.model_store import selected
    from ..ai.models import manager, model_lock
    from ..ai.service import embedding_key, _thumb

    export = _export(conn, export_id)
    require_editable(conn, export, job_id=ctx.job_id or None)
    options = options_of(export)
    targets = _targets(conn, export_id, item_ids)
    started = time.monotonic()
    stats = {"job_id": ctx.job_id or None, "state": "running", "mode": options.mode, "images": len(targets),
             "cached": 0, "generated": 0, "failed": 0, "ocr": 0, "concepts": False, "model": None,
             "device": None, "fp16": None, "batch_size": None, "model_error": None, "started_at": utcnow()}
    detailed = options.mode == "detailed"
    ctx.progress(0, len(targets) * (2 if detailed else 1), stage="describe")
    _set_stats(conn, export_id, stats)
    try:
        matrix = None
        with model_lock:
            model = embedding_key(conn)
            try:
                if conn.execute("SELECT 1 FROM embeddings WHERE model=? LIMIT 1", (model,)).fetchone():
                    matrix = describe.concept_matrix(conn, allow_model=True)
            except Exception as exc:  # no SigLIP available: categories and people only
                stats["model_error"] = f"concepts unavailable: {type(exc).__name__}: {exc}"
        stats["concepts"] = matrix is not None
        for start in range(0, len(targets), _CHUNK):
            ctx.check()
            chunk = targets[start:start + _CHUNK]
            ids = [r["content_id"] for r in chunk]
            cats = primary_categories(conn, ids)
            vectors = {}
            if matrix is not None:
                import numpy as np
                for row in conn.execute(f"""SELECT content_id,vector FROM embeddings WHERE model=?
                                            AND content_id IN ({','.join('?' * len(ids))})""", (model, *ids)):
                    vectors[row[0]] = np.frombuffer(row[1], np.float16).astype(np.float32)
            now = utcnow()
            rows = []
            for r in chunk:
                concepts = describe.top_concepts(vectors[r["content_id"]], matrix) if r["content_id"] in vectors else []
                text = describe.fast_description(concepts, cats.get(r["content_id"], []), r["people_count"],
                                                 options.max_words)
                rows.append(_row(r["content_id"], describe.FAST_GENERATOR,
                                 describe.Description("ok" if text else "empty", text, concepts=concepts), now))
            with transaction(conn):
                _store(conn, rows)
            if not detailed:
                stats["generated"] += sum(r[2] == "ok" for r in rows)
            ctx.progress(start + len(chunk), stage="describe")
        if detailed:
            _detailed(conn, ctx, targets, options, stats, force, _thumb, len(targets), settings or get_settings())
        stats["state"] = "completed"
    except BaseException as exc:
        stats["state"] = "cancelled" if type(exc).__name__ == "JobCancelled" else "failed"
        stats.setdefault("error", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if detailed:
            manager().unload(selected("captions", conn))
        stats["seconds"] = round(time.monotonic() - started, 2)
        work = stats["generated"] + stats["failed"]
        stats["images_per_second"] = round(work / stats["seconds"], 2) if work and stats["seconds"] else None
        stats["finished_at"] = utcnow()
        _set_stats(conn, export_id, stats)
    apply_names(conn, export_id, job_id=ctx.job_id or None)
    return stats


def _detailed(conn, ctx, targets, options, stats, force, load_thumb, offset, settings):
    from ..ai.model_store import selected
    from ..ai.models import manager, model_lock
    from ..ai.text import cached_text, store_text

    ids = [r["content_id"] for r in targets]
    cached = set()
    for start in range(0, len(ids), _CHUNK):
        part = ids[start:start + _CHUNK]
        cached |= {row[0] for row in conn.execute(f"""
            SELECT content_id FROM content_descriptions WHERE generator=? AND status IN ('ok','empty')
            AND content_id IN ({','.join('?' * len(part))})""", (describe.detailed_generator(), *part))}
    todo = [r for r in targets if force or r["content_id"] not in cached]
    stats["cached"] = len(targets) - len(todo)
    stats["model"] = selected("captions", conn)
    ctx.progress(offset + stats["cached"], stage="caption")
    if not todo:
        return
    try:
        if force or any(cached_text(conn, r["content_id"], "caption") is None for r in todo):
            manager().pick_device()
            describe.florence()
    except Exception as exc:
        stats["model_error"] = f"{type(exc).__name__}: {exc}"
        now = utcnow()
        with transaction(conn):
            _store(conn, [_row(r["content_id"], describe.detailed_generator(),
                               describe.Description("error", error=f"caption model unavailable: {exc}"), now)
                          for r in todo])
        stats["failed"] += len(todo)
        ctx.error(None, "caption", f"Caption model unavailable; fast descriptions used: {exc}")
        return
    stats.update(device=manager().device, fp16=manager().fp16)
    step = 32
    for start in range(0, len(todo), step):
        ctx.check()
        chunk = todo[start:start + step]
        ids = [r["content_id"] for r in chunk]
        cats = primary_categories(conn, ids)
        images, keys, results = [], [], {}
        for r in chunk:
            image = load_thumb(settings.data_dir, r["thumb_path"])
            if image is None:
                results[r["content_id"]] = describe.Description("error", error="thumbnail unavailable or unsupported")
            else:
                images.append(image)
                keys.append(r["content_id"])
        with model_lock:
            captions = _reuse_text(conn, keys, images, describe.caption_images, "caption", force)
            text_like = [i for i, (k, c) in enumerate(zip(keys, captions))
                         if c is not None and (settings.prefs.ocr_all_images or cached_text(conn, k, "ocr") is not None
                                               or describe.is_text_like(cats.get(k, []), c))]
            ocr = dict(zip(text_like, _reuse_text(conn, [keys[i] for i in text_like], [images[i] for i in text_like],
                                                describe.ocr_images, "ocr", force)))
        for i, (key, caption) in enumerate(zip(keys, captions)):
            if caption is None:
                results[key] = describe.Description("error", error="caption generation failed")
                continue
            recognised = ocr.get(i)
            text = describe.detailed_description(caption, recognised, options.max_words, i in ocr)
            results[key] = describe.Description("ok" if text else "empty", text, raw_caption=caption,
                                                ocr_text=(recognised or None))
        now = utcnow()
        with transaction(conn):
            _store(conn, [_row(k, describe.detailed_generator(), d, now) for k, d in results.items()])
            for i, key in enumerate(keys):
                if captions[i] is not None:
                    store_text(conn, key, "caption", captions[i])
                if ocr.get(i) is not None:
                    store_text(conn, key, "ocr", ocr[i])
        stats["generated"] += sum(d.status != "error" for d in results.values())
        stats["failed"] += sum(d.status == "error" for d in results.values())
        stats["ocr"] += sum(1 for v in ocr.values() if v)
        stats["batch_size"] = manager().batch_size
        for key, d in results.items():
            if d.status == "error":
                ctx.error(None, "caption", f"content {key}: {d.error}")
        ctx.progress(offset + stats["cached"] + start + len(chunk), stage="caption")


def _reuse_text(conn, ids, images, fn, kind, force):
    from ..ai.text import cached_text
    values = [None if force else cached_text(conn, cid, kind) for cid in ids]
    missing = [i for i, value in enumerate(values) if value is None]
    for i, value in zip(missing, _safe_batch(fn, [images[i] for i in missing])):
        values[i] = value
    return values


def _safe_batch(fn, images):
    """Run a batch; on failure retry one image at a time so one bad image never sinks the rest."""
    if not images:
        return []
    try:
        out = fn(images)
        if len(out) == len(images):
            return out
    except Exception:
        pass
    results = []
    for image in images:
        try:
            results.append(fn([image])[0])
        except Exception:
            results.append(None)
    return results
