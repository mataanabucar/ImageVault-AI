"""Destination organization for managed archives (v0.4.0 M2 version).

M2 maps an archive's ``organization_json`` onto the existing export layouts (category / date / person /
original / custom template, ``export.paths.relative_destination``). M3 replaces the internals (primary
category, subcategories, destination mappings) but keeps ``resolve_destinations``' signature.
"""
from __future__ import annotations

import json
from pathlib import PurePosixPath, PureWindowsPath
from types import SimpleNamespace
from typing import Iterable, NamedTuple

from .export.paths import _component, relative_destination, validate_template
from .export.selection import categories, person

LAYOUTS = ("category", "date", "person", "original", "custom")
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
    out.update({k: v for k, v in data.items() if k in ("layout", "template")})
    if out["layout"] not in LAYOUTS:
        raise ValueError(f"Unknown archive layout {out['layout']!r}")
    return out


def check(organization: dict | None) -> dict:
    """Validate and normalize an organization object (raises ValueError)."""
    data = options({"organization": organization or {}})
    validate_template(SimpleNamespace(**data))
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
            labels = categories(conn, key) if req.layout in ("category", "custom") else []
            who = person(conn, key) if req.layout in ("person", "custom") else "Unknown person"
            rel = PurePosixPath(*relative_destination(req, row, labels[0] if labels else "Uncategorized", who).parts)
            out[key] = Destination(_safe_dir(rel.parent.parts), safe_component(_component(rel.name)))
    return out
