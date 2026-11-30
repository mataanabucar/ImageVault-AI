"""Filesystem safety guards (lead-owned). Implements S-1, S-6, S-7, S-8.

Every module that touches the filesystem MUST go through these helpers:
- Reading source files: ``open_source_readonly``.
- Writing anything outside the app data dir: only ``export`` via ``create_new_file``.
- Never call os.remove / unlink / shutil.rmtree / os.replace on any path that is not
  inside the app data dir. ``assert_app_owned`` enforces that for cleanup of
  app-owned temp files.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import BinaryIO, Iterable


class SafetyError(RuntimeError):
    """Raised when an operation would violate a mandatory safety requirement."""


def norm(p: str | os.PathLike) -> str:
    """Normalized absolute, case-folded path for containment comparisons (Windows)."""
    return os.path.normcase(os.path.abspath(os.fspath(p))).rstrip("\\/") or os.path.normcase(os.path.abspath(os.fspath(p)))


def is_within(child: str | os.PathLike, parent: str | os.PathLike) -> bool:
    c, p = norm(child), norm(parent)
    if c == p:
        return True
    p_sep = p if p.endswith(os.sep) else p + os.sep
    return c.startswith(p_sep)


def open_source_readonly(path: str | os.PathLike) -> BinaryIO:
    """S-1: the ONLY way to open a source file. Binary read-only, no write handle."""
    return open(path, "rb", buffering=0)


def validate_source_root(path: str | os.PathLike, *, data_dir: str | os.PathLike,
                         destinations: Iterable[str | os.PathLike]) -> None:
    """S-7: reject sources that overlap the app data dir or any export destination."""
    if is_within(path, data_dir):
        raise SafetyError(f"Source {path!r} is inside the application data directory")
    # A source that *contains* the data dir is allowed (e.g. C:\); the scanner prunes the
    # data dir and every destination via ``forbidden_scan_roots``.
    for d in destinations:
        if is_within(path, d) or is_within(d, path):
            raise SafetyError(f"Source {path!r} overlaps export destination {d!r}")


def validate_destination_root(dest: str | os.PathLike, *, sources: Iterable[str | os.PathLike],
                              data_dir: str | os.PathLike) -> None:
    """S-7: a destination may not equal or contain any source root, nor overlap the data dir.

    A destination *inside* a source (e.g. source ``D:\\``, dest ``D:\\Library``) is allowed:
    it is registered as an export root and the scanner always prunes it
    (see ``forbidden_scan_roots``).
    """
    for s in sources:
        if is_within(s, dest):
            raise SafetyError(f"Destination {dest!r} contains (or equals) source {s!r}")
    if is_within(dest, data_dir) or is_within(data_dir, dest):
        raise SafetyError(f"Destination {dest!r} overlaps the application data directory")


def forbidden_scan_roots(conn, data_dir: str | os.PathLike) -> list[str]:
    """Directories the scanner must never descend into: app data dir + every export root."""
    roots = [norm(data_dir)]
    try:
        for (d,) in conn.execute("SELECT DISTINCT dest_root FROM exports"):
            roots.append(norm(d))
    except Exception:  # table may not exist in exotic test setups
        pass
    return roots


def create_new_file(path: str | os.PathLike) -> BinaryIO:
    """S-6: exclusive-create. Raises FileExistsError instead of overwriting."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return open(path, "xb")


def assert_app_owned(path: str | os.PathLike, data_dir: str | os.PathLike) -> None:
    """Guard for any deletion: only app-owned files under the data dir may be removed."""
    if not is_within(path, data_dir):
        raise SafetyError(f"Refusing to modify non-app-owned path {path!r}")
