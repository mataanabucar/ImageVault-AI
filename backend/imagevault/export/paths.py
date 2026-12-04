"""Destination layout and containment checks."""
from __future__ import annotations

import os
import re
import stat
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from string import Formatter

from ..safety import (SafetyError, directory_identity, guarded_windows_directory, is_reparse, is_within, pin_directory,
                      validate_destination_root)


def _identity_chain(path):
    identities = {}
    for part in (*reversed(path.parents), path):
        try:
            identities[part] = directory_identity(part)
        except FileNotFoundError:
            if not identities:
                raise
            break
    return identities


def check_alias_overlap(root, others):
    destination = _identity_chain(root)
    for other in others:
        ancestry = _identity_chain(other)
        if destination.get(root) in ancestry.values() or ancestry.get(other) in destination.values():
            raise SafetyError(f"Export directory overlaps {other} through a filesystem alias")
        shared = set(destination.values()) & set(ancestry.values())
        if os.name == "nt" and not shared and (root.drive.startswith("\\\\") or other.drive.startswith("\\\\")):
            if next(reversed(destination.values()))[0] == next(reversed(ancestry.values()))[0]:
                raise SafetyError(f"Cannot establish separation from {other} across network shares")



def validate_root(conn, root: Path, settings) -> Path:
    if not root.is_absolute():
        raise SafetyError("Export destination must be an absolute path")
    if os.name == "nt" and (str(root).startswith(("\\\\?\\", "\\\\.\\")) or ":" in str(root)[2:]):
        raise SafetyError("Unsupported destination path namespace")
    root = Path(os.path.abspath(root))
    check_parents(root)
    canonical = root.resolve()
    sources = [Path(row[0]) for row in conn.execute("SELECT path FROM sources")]
    for destination, roots, data_dir in ((root, sources, settings.data_dir),
                                          (canonical, [p.resolve() for p in sources], settings.data_dir.resolve())):
        validate_destination_root(destination, sources=roots, data_dir=data_dir)
        for source in roots:
            if is_within(destination, source):
                raise SafetyError(f"Export destination {destination} is inside source {source}")
    check_alias_overlap(canonical, [settings.data_dir.resolve(), *(p.resolve() for p in sources)])
    from ..safety import refuse_managed_archive_overlap   # v0.4.0: exports never write into managed archives
    for candidate in (root, canonical):
        refuse_managed_archive_overlap(candidate, conn, settings.data_dir)
    # Long-form canonical path (8.3 short names expanded; reparse points in the chain were
    # rejected by check_parents) so handle final-path checks compare like with like.
    return canonical


def check_parents(folder: Path) -> None:
    """Reject traversable links and unexpected files along the destination path."""
    for parent in (*reversed(folder.parents), folder):
        try:
            info = parent.lstat()
        except FileNotFoundError:
            continue
        if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
            raise SafetyError(f"Export folder is a link or is not a directory: {parent}")


@contextmanager
def guarded_directory(folder: Path, *, create=False):
    if os.name == "nt":
        with guarded_windows_directory(folder, create=create):
            yield
        return
    with ExitStack() as pins:
        for parent in (*reversed(folder.parents), folder):
            try:
                pins.enter_context(pin_directory(parent))
            except FileNotFoundError:
                if not create or parent == Path(parent.anchor):
                    raise
                try:
                    parent.mkdir()
                except FileExistsError:
                    pass
                pins.enter_context(pin_directory(parent))
        yield


def _component(text: str) -> str:
    clean = re.sub(r'[<>:"|?*\x00-\x1f/\\]', "_", text).strip().rstrip(". ")
    if not clean or clean in {".", ".."}:
        return "_"
    if PureWindowsPath(clean).is_reserved():
        clean = "_" + clean
    if len(clean.encode("utf-16-le")) > 380:
        suffix = Path(clean).suffix[:20]
        clean = clean[:85] + suffix
    return clean


def capture_datetime(capture_time: str | None, mtime_ns: int) -> datetime:
    if capture_time:
        try:
            return datetime.fromisoformat(capture_time)
        except ValueError:
            pass
    return datetime.fromtimestamp(mtime_ns / 1e9, timezone.utc)


def relative_destination(req, row, category: str, person: str) -> Path:
    timestamp = capture_datetime(row["capture_time"], row["mtime_ns"])
    name = _component(row["name"])
    if req.layout == "custom":
        values = {
            "year": timestamp.year, "month": timestamp.month, "day": timestamp.day,
            "category": _component(category), "person": _component(person), "name": name,
            "stem": Path(name).stem, "ext": Path(name).suffix.lstrip("."),
            "format": _component(row["format"] or "unknown"), "content_id": row["content_id"],
        }
        rendered = _render(req.template, values)
        return Path(*(_component(part) for part in rendered))
    if req.layout == "original":
        parts = row["rel_path"].replace("\\", "/").split("/")
        return Path(*(_component(part) for part in parts[:-1]), name)
    if req.layout == "date":
        return Path(f"{timestamp.year:04}", f"{timestamp.month:02}", name)
    return Path(_component(category if req.layout == "category" else person), name)


def _render(template, values):
    if not template or len(template) > 512:
        raise ValueError("Custom layout requires a template of up to 512 characters")
    for _, field, spec, conversion in Formatter().parse(template):
        if field is None:
            continue
        if field not in values or conversion or not re.fullmatch(r"(?:0?[1-9][0-9]?d?)?", spec):
            raise ValueError("Invalid custom layout field or format")
        if spec and not isinstance(values[field], int):
            raise ValueError("Only numeric custom layout fields support padding")
    rendered = template.format_map(values).replace("\\", "/")
    parts = rendered.split("/")
    if any(part in {"", ".", ".."} or ":" in part for part in parts):
        raise ValueError("Custom layout must produce a relative file path without parent traversal")
    return parts


def validate_template(req):
    if req.layout == "custom":
        relative_destination(req, {"name": "photo.jpg", "capture_time": "2000-01-01", "mtime_ns": 0,
                                   "format": "jpeg", "content_id": 1}, "Uncategorized", "Unknown")


def numbered(path: Path, number: int) -> Path:
    return path.with_name(f"{path.stem}-{number}{path.suffix}") if number else path
