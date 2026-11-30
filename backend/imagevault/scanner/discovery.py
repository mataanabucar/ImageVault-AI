"""Iterative filesystem walking without following Windows reparse points."""
from __future__ import annotations

import os
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .. import safety


class UnsafePath(OSError):
    pass


def is_reparse(info):
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def checked_stat(path):
    path = Path(path)
    for ancestor in reversed(path.parents):
        if is_reparse(ancestor.lstat()):
            raise UnsafePath(f"Reparse point: {ancestor}")
    info = path.lstat()
    if is_reparse(info):
        raise UnsafePath(f"Reparse point: {path}")
    return info


def canonical_path(path):
    path = os.fspath(path)
    if os.name == "nt" and os.path.splitdrive(path) == (path, ""):
        path += os.sep
    return os.path.realpath(path)


def forbidden_roots(conn, data_dir):
    roots = safety.forbidden_scan_roots(conn, data_dir)
    return roots + [canonical_path(root) for root in roots]


def forbidden(path, roots):
    return any(safety.is_within(path, root) for root in roots)


@dataclass(frozen=True)
class DiscoveredFile:
    path: str
    info: os.stat_result


def walk(root, ctx, should_prune, on_error):
    # One open iterator per depth avoids storing every sibling in wide directories.
    with ExitStack() as cleanup:
        stack = []

        def enter(path):
            try:
                if should_prune(path):
                    return
                info = os.lstat(path)
                if is_reparse(info) or not stat.S_ISDIR(info.st_mode):
                    return
                iterator = os.scandir(path)
            except OSError as exc:
                on_error(path, exc)
                return
            stack.append((path, iterator))

        cleanup.callback(lambda: [iterator.close() for _, iterator in stack])
        enter(root)
        while stack:
            ctx.check()
            directory, iterator = stack[-1]
            try:
                entry = next(iterator)
            except StopIteration:
                iterator.close()
                stack.pop()
                continue
            except OSError as exc:
                on_error(directory, exc)
                iterator.close()
                stack.pop()
                continue
            try:
                if entry.is_symlink():
                    continue
                info = entry.stat(follow_symlinks=False)
                if is_reparse(info):
                    continue
            except OSError as exc:
                on_error(entry.path, exc)
                continue
            if stat.S_ISDIR(info.st_mode):
                enter(entry.path)
            elif stat.S_ISREG(info.st_mode):
                yield DiscoveredFile(entry.path, info)
