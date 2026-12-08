"""Destination organization for managed archives and organized exports (v0.4.0 M2 + M3).

M2 maps an archive's ``organization_json`` onto the existing export layouts (category / date / person /
original / custom template, ``export.paths.relative_destination``). M3 adds the organization model
(docs/CONTRACT-v0.4.0.md "M3 contract"): one *primary* organizational category per image (manual override,
else the highest-priority organizational category assigned), an optional *subcategory* (an assigned child of
the primary), descriptive *tags*, and per-archive / library-default destination templates. The layout
``organized`` uses it; ``resolve_destinations``' signature is unchanged.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import PurePosixPath, PureWindowsPath
from string import Formatter
from types import SimpleNamespace
from typing import Iterable, NamedTuple

from .export.paths import _component, capture_datetime, relative_destination, validate_template
from .export.selection import categories, person

LAYOUTS = ("category", "date", "person", "original", "custom", "organized", "ai_organized")
DEFAULT = {"layout": "date", "template": None}
QUARANTINE_DIR = ".imagevault-quarantine"
STAGE_PREFIX = ".ivpart-"
_CHUNK = 500


def reserved_component(part: str) -> str | None:
    """Why ``part`` can never be an archive path component (None = acceptable): the executor's own staging
    names, the quarantine folder (any component starting with its name), Windows device names, or names
    Windows cannot represent (trailing dot/space, forbidden characters)."""
    folded = part.casefold()
    if not part or part in (".", ".."):
        return "empty path component"
    if folded.startswith(STAGE_PREFIX):
        return f"reserved name {part!r} (staging files)"
    if folded.startswith(QUARANTINE_DIR):
        return f"reserved name {part!r} (quarantine folder)"
    if part != part.rstrip(" ."):
        return f"invalid Windows name {part!r} (trailing space or dot)"
    if any(c in part for c in '<>:"|?*/\\') or any(ord(c) < 32 for c in part):
        return f"invalid Windows name {part!r} (forbidden character)"
    if PureWindowsPath(part).is_reserved():
        return f"reserved Windows device name {part!r}"
    return None


def safe_component(part: str) -> str:
    """Deterministically turn a reserved staging / quarantine / device name into an acceptable one."""
    if reserved_component(part) is not None and part not in ("", ".", ".."):
        candidate = "_" + part
        if reserved_component(candidate) is None:
            return candidate
    return part


class Destination(NamedTuple):
    dir: str          # POSIX relative directory inside the archive root ('' = root)
    base_name: str    # layout file name (the source name, or the custom template's last component)


def options(archive) -> dict:
    if isinstance(archive, dict) and "organization" in archive:
        data = archive["organization"]
    else:
        raw = archive["organization_json"]
        data = json.loads(raw) if raw else {}
    data = dict(data or {})
    out = dict(DEFAULT)
    out.update({k: v for k, v in data.items() if k in ("layout", "template", "fallback", "basis")})
    if out["layout"] not in LAYOUTS:
        raise ValueError(f"Unknown archive layout {out['layout']!r}")
    return out


def check(organization: dict | None) -> dict:
    """Validate and normalize an organization object (raises ValueError)."""
    data = options({"organization": organization or {}})
    validate_template(SimpleNamespace(**data))
    if data.get("basis") is not None and data["basis"] not in BASES:
        raise ValueError(f"organization basis must be one of {', '.join(BASES)}")
    if "basis" in data and data["basis"] is None:
        del data["basis"]
    if "fallback" in data:
        if data["fallback"] is None:
            del data["fallback"]
        else:
            data["fallback"] = check_template(data["fallback"])
    return data


def _request(archive):
    return SimpleNamespace(**options(archive))


def _safe_dir(parts: Iterable[str]) -> str:
    parts = [p for p in parts if p not in ("", ".")]
    # Never organize into the quarantine folder, a staging name or a device name (any level).
    return "/".join(safe_component(p) for p in parts)


def resolve_destinations(conn, archive, content_ids, *, file_ids: dict[int, int] | None = None) -> dict[int, Destination]:
    """``{content_id: Destination(dir, base_name)}`` for the given contents.

    ``file_ids`` optionally names the representative file per content (desired state passes the export
    selection's keeper); otherwise the content's first available file is used."""
    req = _request(archive)
    ids = list(dict.fromkeys(content_ids))
    out: dict[int, Destination] = {}
    if req.layout == "organized":
        for key, info in resolve(conn, ids, archive, file_ids=file_ids).items():
            if info.get("file_name") is not None:
                out[key] = Destination(info["rel_dir"], safe_component(_component(info["file_name"])))
        return out
    for start in range(0, len(ids), _CHUNK):
        chunk = ids[start:start + _CHUNK]
        marks = ",".join("?" * len(chunk))
        rows = conn.execute(f"""
            SELECT f.id AS file_id,f.content_id,f.name,f.rel_path,f.mtime_ns,c.capture_time,c.format
            FROM files f JOIN contents c ON c.id=f.content_id
            WHERE f.content_id IN ({marks}) AND f.status NOT IN ('missing','error')
            ORDER BY f.content_id,f.id
        """, chunk).fetchall()
        chosen: dict[int, object] = {}
        for row in rows:
            key = row["content_id"]
            wanted = (file_ids or {}).get(key)
            if key not in chosen or (wanted is not None and row["file_id"] == wanted):
                chosen[key] = row
        for key, row in chosen.items():
            if req.layout == "ai_organized":     # v0.5.0 Phase 1: external AI proposal + owner edits
                from .ai import external
                folder, stem = external.destination(conn, key, getattr(req, "template", None) or None)
                name = (stem + PurePosixPath(row["name"]).suffix.lower()) if stem else row["name"]
                out[key] = Destination(_safe_dir(_component(p) for p in folder.split("/")),
                                       safe_component(_component(name)))
                continue
            labels = categories(conn, key) if req.layout in ("category", "custom") else []
            who = person(conn, key) if req.layout in ("person", "custom") else "Unknown person"
            rel = PurePosixPath(*relative_destination(req, row, labels[0] if labels else "Uncategorized", who).parts)
            out[key] = Destination(_safe_dir(rel.parent.parts), safe_component(_component(rel.name)))
    return out


# ============================================================================== M3 organization model
DEFAULT_TEMPLATE = "{primary}/{sub}"
# Which categories may decide folders: "categories" = organizational built-in/custom categories (v0.4.0 M3);
# "hierarchy" = the hierarchical taxonomy (ai/hierarchy.py, kind 'taxonomy'); other categories become tags.
BASES = ("categories", "hierarchy")
DEFAULT_FALLBACK = "Unsorted"
TEMPLATE_FIELDS = ("primary", "sub", "year", "month", "person", "source_folder", "garment_type")
MAX_TAG = 100
_TIER = {"strong": 0, "possible": 1}


class OrganizationError(ValueError):
    """Invalid organization request (HTTP 422)."""


def tag_key(tag: str) -> str:
    """Case-insensitive, whitespace-collapsed tag identity."""
    return " ".join(str(tag).split()).casefold()


def clean_tag(tag) -> str:
    if not isinstance(tag, str):
        raise OrganizationError("A tag must be text")
    text = " ".join(tag.split())
    if not text or len(text) > MAX_TAG or any(ord(c) < 32 for c in text):
        raise OrganizationError(f"Tags must be 1-{MAX_TAG} printable characters")
    return text


def check_template(template) -> str:
    """Validate a destination template (raises OrganizationError): relative, '/'-separated, fields from
    TEMPLATE_FIELDS only (no format specs / conversions), no parent traversal, no drive or absolute path."""
    if not isinstance(template, str) or not template.strip() or len(template) > 512:
        raise OrganizationError("A destination template must be 1-512 characters")
    text = template.strip().replace("\\", "/")
    if text.startswith("/") or re.match(r"^[A-Za-z]:", text):
        raise OrganizationError("A destination template must be a relative folder path")
    try:
        parsed = list(Formatter().parse(text))
    except ValueError as exc:
        raise OrganizationError(f"Invalid destination template: {exc}") from None
    for _, field, spec, conversion in parsed:
        if field is None:
            continue
        if field not in TEMPLATE_FIELDS or spec or conversion:
            raise OrganizationError(
                f"Unknown template field {{{field}}}; use {', '.join('{' + f + '}' for f in TEMPLATE_FIELDS)}")
    for segment in text.split("/"):
        if segment.strip() in ("..", "."):
            raise OrganizationError("A destination template cannot contain '.' or '..' folders")
    return text


def render_template(template: str, values: dict) -> str:
    """Render each '/'-segment separately; segments that render empty are dropped ("{primary}/{sub}" without a
    sub = "{primary}"); every remaining segment is made a Windows-safe, non-reserved path component."""
    parts = []
    for segment in template.replace("\\", "/").split("/"):
        try:
            rendered = segment.format_map({k: ("" if v is None else str(v)) for k, v in values.items()})
        except (KeyError, ValueError, IndexError, AttributeError):
            return ""                                  # an invalid stored template -> caller falls back
        if not rendered.strip():
            continue
        parts.append(safe_component(_component(rendered)))
    return "/".join(p for p in parts if p not in ("", "."))


def _template_needs(template: str) -> set[str]:
    try:
        return {f for _, f, _, _ in Formatter().parse(template) if f}
    except ValueError:
        return set()


def _category_meta(conn) -> dict[int, dict]:
    return {r["id"]: dict(r) for r in conn.execute(
        "SELECT id,name,kind,enabled,organizational,priority,parent_id,description FROM categories")}


def _eligible(meta: dict | None, basis: str | None = None) -> bool:
    """May be a folder (primary or subcategory): exists, enabled, not a system category, organizational, and
    (when a basis is given) of the basis' kind: taxonomy nodes for "hierarchy", any other kind otherwise."""
    if not (meta and meta["enabled"] and meta["kind"] != "system" and meta["organizational"]):
        return False
    if basis is None:
        return True
    return (meta["kind"] == "taxonomy") == (basis == "hierarchy")


def _mappings(conn, archive_id) -> dict[int, str]:
    out: dict[int, str] = {}
    rows = conn.execute("""SELECT category_id,template,archive_id FROM destination_mappings
                           WHERE archive_id IS NULL OR archive_id=? ORDER BY archive_id IS NOT NULL""",
                        (archive_id if archive_id is not None else -1,)).fetchall()
    for r in rows:                     # library default first; the archive's own mapping overrides it
        out[r["category_id"]] = r["template"]
    return out


def library_basis(conn) -> str:
    row = conn.execute("SELECT value_json FROM settings WHERE key='organization_basis'").fetchone()
    value = json.loads(row[0]) if row else None
    return value if value in BASES else "categories"


def _archive_settings(archive, conn=None) -> tuple[int | None, str, str]:
    default_basis = library_basis(conn) if conn is not None else "categories"
    if archive is None:
        return None, DEFAULT_FALLBACK, default_basis
    try:
        data = options(archive)
    except (ValueError, KeyError, TypeError):
        data = {}
    archive_id = archive["id"] if not isinstance(archive, dict) or "id" in archive else None
    basis = data.get("basis") if data.get("basis") in BASES else default_basis
    return archive_id, data.get("fallback") or DEFAULT_FALLBACK, basis


def _rank(row, meta) -> tuple:
    manual = row["source"] == "user" or row["state"] == "confirmed"
    tier = 0 if manual else _TIER.get(row["decision"], 2)
    return (-(meta["priority"] or 0), 0 if manual else 1, tier, -(row["score"] or 0.0), row["category_id"])


def resolve(conn, content_ids, archive=None, *, file_ids: dict[int, int] | None = None,
            assume: tuple[int, dict[int, str | None]] | None = None, basis: str | None = None,
            automatic: bool = False) -> dict[int, dict]:
    """``{content_id: {primary_id, primary_name, sub_id, sub_name, tags: [{tag, source}], rel_dir, reason,
    conflict, file_id, file_name}}``.

    Primary: manual override (content_organization) -> highest ``priority`` organizational category assigned
    (manual-confirmed before AI, strong before possible) -> score -> category id -> archive fallback.
    Rejected assignments, system, disabled and non-organizational categories never decide a folder.
    ``assume=(category_id, {content_id: 'strong'|'possible'|None})`` evaluates a hypothetical automatic
    assignment of one category (preview); manual rows of that category are kept. Batched per chunk.

    Human hierarchy decisions (confirmed calibration labels, ``ai/manual_decisions.py``) are authoritative for
    taxonomy nodes: a confirmed subcategory, a fixed broad folder (no inferred child), a broad folder that permits
    inference, or Needs category review (fallback folder). ``automatic=True`` resolves the automatic prediction
    alone (``hierarchy_results`` + automatic category rows; no overrides or manual decisions) for comparison."""
    ids = list(dict.fromkeys(int(i) for i in content_ids))
    if not ids:
        return {}
    meta = _category_meta(conn)
    archive_id, fallback, archive_basis = _archive_settings(archive, conn)
    basis = basis if basis in BASES else archive_basis
    mappings = _mappings(conn, archive_id)
    out: dict[int, dict] = {}
    for start in range(0, len(ids), _CHUNK):
        chunk = ids[start:start + _CHUNK]
        out.update(_resolve_chunk(conn, chunk, meta, mappings, fallback, file_ids, assume, basis, automatic))
    return out


def _manual(row) -> bool:
    return row["source"] == "user" or row["state"] in ("confirmed", "rejected")


def _resolve_chunk(conn, chunk, meta, mappings, fallback, file_ids, assume, basis="categories",
                   automatic=False) -> dict[int, dict]:
    from .ai import manual_decisions as MD
    marks = ",".join("?" * len(chunk))
    overrides = {} if automatic else {r["content_id"]: r for r in conn.execute(
        f"SELECT * FROM content_organization WHERE content_id IN ({marks})", chunk)}
    keys = {cid: MD.node_key(m) for cid, m in meta.items()}
    by_key = {k: cid for cid, k in keys.items() if k}
    parents = {k: keys.get(meta[cid]["parent_id"]) for cid, k in keys.items() if k}
    decisions = {} if automatic else MD.load(conn, chunk)
    assigned: dict[int, list] = {}
    for r in conn.execute(f"""
            SELECT cc.content_id,cc.category_id,cc.score,cc.source,cc.state,ev.decision
            FROM content_categories cc LEFT JOIN category_evidence ev
              ON ev.content_id=cc.content_id AND ev.category_id=cc.category_id
            WHERE cc.content_id IN ({marks}) AND cc.state<>'rejected'""", chunk):
        if assume is not None and r["category_id"] == assume[0] and r["content_id"] in assume[1] \
                and not (r["source"] == "user" or r["state"] == "confirmed"):
            continue                                   # replaced by the hypothetical decision below
        if automatic and (_manual(r) or keys.get(r["category_id"])):
            continue                                   # automatic view: AI rows only; taxonomy from hierarchy_results
        assigned.setdefault(r["content_id"], []).append(dict(r))
    if automatic:
        for r in conn.execute(f"""SELECT content_id,root_key,sub_key,confidence FROM hierarchy_results
                                  WHERE content_id IN ({marks})""", chunk):
            for key in (r["root_key"], r["sub_key"]):
                if key in by_key:
                    assigned.setdefault(r["content_id"], []).append(
                        {"content_id": r["content_id"], "category_id": by_key[key], "score": r["confidence"],
                         "source": "hier", "state": "auto", "decision": None})
    if assume is not None:
        manual_rows = {(r["content_id"]) for r in conn.execute(
            f"""SELECT content_id FROM content_categories WHERE category_id=? AND content_id IN ({marks})
                AND (source='user' OR state IN ('confirmed','rejected'))""", (assume[0], *chunk))}
        for cid in chunk:
            decision = assume[1].get(cid)
            if decision in ("strong", "possible") and cid not in manual_rows:
                assigned.setdefault(cid, []).append({"content_id": cid, "category_id": assume[0], "score": 1.0,
                                                     "source": "ai", "state": "auto", "decision": decision})
    user_tags: dict[int, list] = {}
    for r in conn.execute(f"""SELECT content_id,tag,tag_key,source FROM content_tags WHERE content_id IN ({marks})
                              ORDER BY content_id,source='auto',tag_key""", chunk):
        user_tags.setdefault(r["content_id"], []).append(r)
    files: dict[int, object] = {}
    for row in conn.execute(f"""
            SELECT f.id AS file_id,f.content_id,f.name,f.rel_path,f.mtime_ns,c.capture_time
            FROM files f JOIN contents c ON c.id=f.content_id
            WHERE f.content_id IN ({marks}) AND f.status NOT IN ('missing','error') ORDER BY f.content_id,f.id
            """, chunk):
        key = row["content_id"]
        wanted = (file_ids or {}).get(key)
        if key not in files or (wanted is not None and row["file_id"] == wanted):
            files[key] = row
    people: dict[int, str] = {}
    templates_need = set().union(*(_template_needs(t) for t in (*mappings.values(), DEFAULT_TEMPLATE, fallback)))
    if "person" in templates_need:
        for r in conn.execute(f"""
                SELECT f.content_id,fc.name FROM faces f JOIN face_clusters fc ON fc.id=f.cluster_id
                WHERE f.content_id IN ({marks}) AND length(trim(coalesce(fc.name,'')))>0
                ORDER BY f.content_id,f.user_assigned DESC,fc.name,fc.id""", chunk):
            people.setdefault(r["content_id"], r["name"])
    garment_names: dict[int, str] = {}
    if "garment_type" in templates_need:
        from .ai.garments import garment_names_for
        garment_names = garment_names_for(conn, chunk)

    hier: dict[int, dict] = {}
    if basis == "hierarchy":
        hier = {r["content_id"]: dict(r) for r in conn.execute(
            f"SELECT content_id,status,reason FROM hierarchy_results WHERE content_id IN ({marks})", chunk)}
    out = {}
    for cid in chunk:
        decision = decisions.get(cid)
        rows = [r for r in assigned.get(cid, []) if meta.get(r["category_id"]) and meta[r["category_id"]]["enabled"]
                and meta[r["category_id"]]["kind"] != "system"
                and (_manual(r) or MD.allowed(decision, keys.get(r["category_id"]), parents))]
        candidates = sorted((r for r in rows if _eligible(meta[r["category_id"]], basis)),
                            key=lambda r: _rank(r, meta[r["category_id"]]))
        primary = sub = None
        conflict = False
        reason = ""
        override = overrides.get(cid)
        if override is not None and _eligible(meta.get(override["primary_category_id"])):
            primary = override["primary_category_id"]
            reason = "manual override"
        elif candidates:
            primary = candidates[0]["category_id"]
            top = candidates[0]
            if basis != "hierarchy" and len(candidates) > 1 \
                    and _rank(candidates[1], meta[candidates[1]["category_id"]])[:3] \
                    == _rank(top, meta[primary])[:3]:
                conflict = True                         # decided by score / id only
            how = "user-confirmed" if (top["source"] == "user" or top["state"] == "confirmed") \
                else (top["decision"] or "assigned")
            reason = f"priority {meta[primary]['priority'] or 0} ({how})"
        if primary is not None:
            wanted_sub = override["subcategory_id"] if override is not None and reason == "manual override" else None
            if wanted_sub is not None and _eligible(meta.get(wanted_sub)) and meta[wanted_sub]["parent_id"] == primary:
                sub = wanted_sub
            elif reason == "manual override":
                sub = None                             # a manual broad destination is fixed: no inferred child
            else:
                children = [r for r in candidates if meta[r["category_id"]]["parent_id"] == primary]
                sub = children[0]["category_id"] if children else None
        if basis == "hierarchy" and candidates and reason != "manual override":
            chain = {primary, sub, meta[primary]["parent_id"]}
            best_rank = _rank(candidates[0], meta[primary])[:3]
            conflict = any(r["category_id"] not in chain
                           and _rank(r, meta[r["category_id"]])[:3] == best_rank for r in candidates[1:])
        tags, seen = [], set()
        for r in user_tags.get(cid, []):
            if r["tag_key"] not in seen:
                seen.add(r["tag_key"])
                tags.append({"tag": r["tag"], "source": r["source"]})
        for r in sorted(rows, key=lambda r: (meta[r["category_id"]]["name"].casefold(), r["category_id"])):
            if r["category_id"] in (primary, sub):
                continue
            key = tag_key(meta[r["category_id"]]["name"])
            if key not in seen:
                seen.add(key)
                tags.append({"tag": meta[r["category_id"]]["name"], "source": "category"})
        frow = files.get(cid)
        values = {"primary": meta[primary]["name"] if primary else "", "sub": meta[sub]["name"] if sub else "",
                  "person": people.get(cid, "Unknown person"), "year": "", "month": "", "source_folder": "",
                  "garment_type": garment_names.get(cid, "")}
        if frow is not None:
            stamp = capture_datetime(frow["capture_time"], frow["mtime_ns"] or 0)
            values.update(year=f"{stamp.year:04}", month=f"{stamp.month:02}",
                          source_folder=PurePosixPath(frow["rel_path"].replace("\\", "/")).parent.name)
        rel_dir = ""
        if primary is not None:
            rel_dir = render_template(mappings.get(primary, DEFAULT_TEMPLATE), values)
            if not rel_dir:
                rel_dir = render_template(DEFAULT_TEMPLATE, values)
        if basis == "hierarchy" and primary is not None and reason != "manual override":
            h = hier.get(cid)
            if decision is not None and keys.get(primary):
                inferred = sub is not None and decision["node"] != keys.get(sub)
                reason = MD.reason(decision, inferred)
            elif candidates and (candidates[0]["source"] == "user" or candidates[0]["state"] == "confirmed"):
                reason = "hierarchy: confirmed by you"
            elif h is not None:
                reason = f"hierarchy {h['status']}: {h['reason']}"
        if not rel_dir:
            if primary is None:
                h = hier.get(cid) if basis == "hierarchy" else None
                if basis == "hierarchy" and decision is not None and decision["node"] == "review":
                    reason = "fallback: " + MD.reason(decision, False)
                elif h is None:
                    reason = ("fallback: not evaluated by the hierarchy" if basis == "hierarchy"
                              else "fallback: no organizational category assigned")
                else:
                    reason = f"fallback: {h['status']} - {h['reason']}"
            rel_dir = render_template(fallback, values) or DEFAULT_FALLBACK
        out[cid] = {"content_id": cid, "primary_id": primary, "primary_name": values["primary"] or None,
                    "sub_id": sub, "sub_name": values["sub"] or None, "tags": tags, "rel_dir": rel_dir,
                    "reason": reason, "conflict": conflict, "basis": basis,
                    "manual_decision": ({"node": decision["node"], "scope": decision["scope"]}
                                        if decision is not None and basis == "hierarchy" else None),
                    "override": ({"primary_category_id": override["primary_category_id"],
                                  "subcategory_id": override["subcategory_id"]} if override is not None else None),
                    "file_id": frow["file_id"] if frow is not None else None,
                    "file_name": frow["name"] if frow is not None else None}
    return out


# ----------------------------------------------------------------------------- iteration / preview
def iter_eligible(conn, archive=None, *, chunk: int = _CHUNK):
    """Yield lists of (content_id, file_id) eligible for the archive (its scope; export selection rules) or,
    without an archive, for the whole library. Uses desired.build_eligible's TEMP table (bounded memory)."""
    from .archive.desired import build_eligible
    build_eligible(conn, archive if archive is not None else {"scope_json": "{}"})
    last = -1
    while True:
        rows = conn.execute("SELECT content_id,file_id FROM arc_elig WHERE content_id>? ORDER BY content_id LIMIT ?",
                            (last, chunk)).fetchall()
        if not rows:
            return
        last = rows[-1][0]
        yield [(r[0], r[1]) for r in rows]


def preview(conn, archive=None, *, limit: int = 100) -> dict:
    """``{destinations: [{rel_dir, count}], unsorted, conflicts, total}`` for the eligible contents."""
    archive_id, fallback, _ = _archive_settings(archive, conn)
    counter: Counter = Counter()
    unsorted = conflicts = total = 0
    for rows in iter_eligible(conn, archive):
        resolved = resolve(conn, [r[0] for r in rows], archive, file_ids=dict(rows))
        for info in resolved.values():
            total += 1
            counter[info["rel_dir"]] += 1
            unsorted += info["primary_id"] is None
            conflicts += bool(info["conflict"])
    destinations = [{"rel_dir": k, "count": v} for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))]
    return {"archive_id": archive_id, "destinations": destinations[:max(0, int(limit))],
            "destination_count": len(destinations), "unsorted": unsorted, "conflicts": conflicts, "total": total}


def destination_impact(conn, category_id: int, decisions: dict[int, str | None]) -> list[dict]:
    """``[{rel_dir, before, after}]`` (library-default destinations) for the contents whose automatic
    assignment of ``category_id`` would change to ``decisions[cid]`` ('strong'|'possible'|None)."""
    before: Counter = Counter()
    after: Counter = Counter()
    ids = list(decisions)
    for start in range(0, len(ids), _CHUNK):
        chunk = ids[start:start + _CHUNK]
        for info in resolve(conn, chunk).values():
            before[info["rel_dir"]] += 1
        assumed = {cid: decisions[cid] for cid in chunk}
        for info in resolve(conn, chunk, assume=(category_id, assumed)).values():
            after[info["rel_dir"]] += 1
    out = [{"rel_dir": d, "before": before.get(d, 0), "after": after.get(d, 0)}
           for d in set(before) | set(after) if before.get(d, 0) != after.get(d, 0)]
    return sorted(out, key=lambda x: (-abs(x["after"] - x["before"]), x["rel_dir"]))


# ----------------------------------------------------------------------------- writes
def _require_contents(conn, content_ids) -> list[int]:
    ids = list(dict.fromkeys(int(i) for i in content_ids))
    found = set()
    for start in range(0, len(ids), _CHUNK):
        chunk = ids[start:start + _CHUNK]
        found.update(r[0] for r in conn.execute(
            f"SELECT id FROM contents WHERE id IN ({','.join('?' * len(chunk))})", chunk))
    missing = [i for i in ids if i not in found]
    if missing:
        raise KeyError(missing[0])
    return ids


def validate_override(conn, primary_id, sub_id) -> None:
    meta = _category_meta(conn)
    if primary_id is None:
        if sub_id is not None:
            raise OrganizationError("A subcategory needs a primary category")
        return
    if primary_id not in meta:
        raise OrganizationError(f"Category {primary_id} does not exist")
    if not _eligible(meta[primary_id]):
        raise OrganizationError(f"Category {meta[primary_id]['name']!r} cannot be a primary (folder) category: it "
                                "is disabled, a system category or not organizational")
    if sub_id is not None:
        if sub_id not in meta:
            raise OrganizationError(f"Category {sub_id} does not exist")
        if meta[sub_id]["parent_id"] != primary_id:
            raise OrganizationError(f"{meta[sub_id]['name']!r} is not a subcategory of {meta[primary_id]['name']!r}")
        if not _eligible(meta[sub_id]):
            raise OrganizationError(f"Category {meta[sub_id]['name']!r} cannot be a folder (not organizational)")


def set_override(conn, content_ids, primary_id, sub_id, *, note: str | None = None) -> int:
    """Manual primary/subcategory override; ``primary_id=None`` clears it (automatic resolution again).
    The caller holds no transaction; one is opened here."""
    from .db.database import transaction, utcnow
    validate_override(conn, primary_id, sub_id)
    ids = _require_contents(conn, content_ids)
    now = utcnow()
    with transaction(conn):
        if primary_id is None:
            conn.executemany("DELETE FROM content_organization WHERE content_id=?", ((i,) for i in ids))
        else:
            conn.executemany("""
                INSERT INTO content_organization(content_id,primary_category_id,subcategory_id,source,note,updated_at)
                VALUES (?,?,?,'user',?,?) ON CONFLICT(content_id) DO UPDATE SET
                  primary_category_id=excluded.primary_category_id,subcategory_id=excluded.subcategory_id,
                  source='user',note=excluded.note,updated_at=excluded.updated_at
            """, ((i, primary_id, sub_id, note, now) for i in ids))
    return len(ids)


def get_tags(conn, content_id: int) -> list[dict]:
    _require_contents(conn, [content_id])
    return resolve(conn, [content_id])[content_id]["tags"]


def add_tags(conn, content_ids, tags, *, source: str = "user") -> int:
    from .db.database import transaction, utcnow
    if source not in ("user", "auto"):
        raise OrganizationError("Tag source must be user or auto")
    clean = list({tag_key(t): t for t in reversed([clean_tag(t) for t in tags])}.values())[::-1]   # first wins
    ids = _require_contents(conn, content_ids)
    now = utcnow()
    with transaction(conn):
        # A user tag replaces an automatic one with the same key; an automatic one never replaces a user tag.
        upsert = ("ON CONFLICT(content_id,tag_key) DO UPDATE SET tag=excluded.tag,source='user'"
                  if source == "user" else "ON CONFLICT(content_id,tag_key) DO NOTHING")
        conn.executemany(f"INSERT INTO content_tags(content_id,tag,tag_key,source,created_at) VALUES (?,?,?,?,?) "
                         f"{upsert}", ((i, t, tag_key(t), source, now) for i in ids for t in clean))
    return len(ids) * len(clean)


def remove_tags(conn, content_ids, tags) -> int:
    from .db.database import transaction
    keys = list(dict.fromkeys(tag_key(t) for t in tags if isinstance(t, str) and tag_key(t)))
    ids = _require_contents(conn, content_ids)
    removed = 0
    with transaction(conn):
        for i in ids:
            for k in keys:
                removed += conn.execute("DELETE FROM content_tags WHERE content_id=? AND tag_key=?", (i, k)).rowcount
    return removed


def get_mappings(conn, archive_id: int | None) -> list[dict]:
    """The mappings stored for ``archive_id`` (None = library default) plus, for an archive, the inherited
    library defaults it does not override (``inherited: true``)."""
    rows = conn.execute("""SELECT m.category_id,m.template,m.archive_id,c.name FROM destination_mappings m
                           JOIN categories c ON c.id=m.category_id
                           WHERE m.archive_id IS NULL OR m.archive_id=? ORDER BY c.name COLLATE NOCASE,c.id""",
                        (archive_id if archive_id is not None else -1,)).fetchall()
    own = {r["category_id"] for r in rows if r["archive_id"] == archive_id and archive_id is not None}
    out = []
    for r in rows:
        if archive_id is None and r["archive_id"] is not None:
            continue
        if r["archive_id"] is None and r["category_id"] in own:
            continue
        out.append({"category_id": r["category_id"], "category_name": r["name"], "template": r["template"],
                    "inherited": archive_id is not None and r["archive_id"] is None})
    return out


def put_mappings(conn, archive_id: int | None, mappings: list[dict]) -> list[dict]:
    """Replace the mappings of ``archive_id`` (None = library default). Empty template entries are dropped."""
    from .db.database import transaction, utcnow
    meta = _category_meta(conn)
    clean: dict[int, str] = {}
    for m in mappings:
        cid = m.get("category_id")
        if cid not in meta:
            raise OrganizationError(f"Category {cid} does not exist")
        if not meta[cid]["organizational"] or meta[cid]["kind"] == "system":
            raise OrganizationError(f"Category {meta[cid]['name']!r} is not organizational (never a folder)")
        template = m.get("template")
        if template is None or not str(template).strip():
            continue
        clean[cid] = check_template(template)
    now = utcnow()
    with transaction(conn):
        if archive_id is None:
            conn.execute("DELETE FROM destination_mappings WHERE archive_id IS NULL")
        else:
            conn.execute("DELETE FROM destination_mappings WHERE archive_id=?", (archive_id,))
        conn.executemany("INSERT INTO destination_mappings(archive_id,category_id,template,updated_at) "
                         "VALUES (?,?,?,?)", ((archive_id, cid, t, now) for cid, t in clean.items()))
    return get_mappings(conn, archive_id)
