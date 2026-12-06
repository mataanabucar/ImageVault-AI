"""Iterative filesystem walking without following Windows reparse points."""
from __future__ import annotations

import os
import stat
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

from .. import safety
from .identity import CloudOnlyFile, UnsafePath, directory_identity, is_cloud_tag, is_reparse, open_directory, requires_cloud_download


def checked_stat(path):
    path = Path(path)
    for part in (*reversed(path.parents), path):
        info = part.lstat()
        if not is_reparse(info):
            continue
        cloud = is_cloud_tag(getattr(info, "st_reparse_tag", 0))
        if not cloud or not stat.S_ISDIR(info.st_mode):
            raise UnsafePath(f"Reparse point: {part}")
        if requires_cloud_download(getattr(info, "st_file_attributes", 0)):
            raise CloudOnlyFile(f"Skipped cloud-only directory: {part}")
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


def boundary_chain(path):
    """Collect existing ancestor identities, including the directory if present."""
    path = os.fspath(path)
    if os.name == "nt" and os.path.splitdrive(path) == (path, ""):
        path += os.sep
    leaf = Path(path)
    chain = {}
    for part in (leaf, *leaf.parents):
        try:
            chain[part] = directory_identity(part)
        except FileNotFoundError:
            # A planned destination can have components that do not exist yet.
            continue
    return chain.get(leaf), set(chain.values())


def boundary_identities(roots):
    identities = set()
    for root in roots:
        try:
            identities.add(directory_identity(root))
        except FileNotFoundError:
            continue
    return identities


@dataclass(frozen=True)
class DiscoveredFile:
    path: str
    info: os.stat_result


def walk(root, ctx, should_prune, on_error, root_chain):
    # One open iterator per depth avoids storing every sibling in wide directories.
    with ExitStack() as cleanup:
        stack = []

        def enter(path, ancestors):
            resources = ExitStack()
            try:
                identities = ancestors
                if path != root:
                    identity = resources.enter_context(open_directory(path, pin=True))
                    identities = ancestors | {identity}
                if should_prune(path, identities):
                    resources.close()
                    return
                iterator = resources.enter_context(os.scandir(path))
            except OSError as exc:
                resources.close()
                on_error(path, exc)
                return
            except BaseException:
                resources.close()
                raise
            stack.append((path, iterator, identities, resources))

        def close_remaining():
            while stack:
                stack.pop()[3].close()

        cleanup.callback(close_remaining)
        enter(root, set(root_chain.values()))
        while stack:
            ctx.check()
            directory, iterator, identities, resources = stack[-1]
            try:
                entry = next(iterator)
            except StopIteration:
                resources.close()
                stack.pop()
                continue
            except OSError as exc:
                on_error(directory, exc)
                resources.close()
                stack.pop()
                continue
            try:
                if entry.is_symlink():
                    continue
                info = entry.stat(follow_symlinks=False)
                attributes = getattr(info, "st_file_attributes", 0)
                cloud = is_cloud_tag(getattr(info, "st_reparse_tag", 0))
                if is_reparse(info) and not cloud:
                    continue
                if stat.S_ISDIR(info.st_mode) and requires_cloud_download(attributes):
                    on_error(entry.path, CloudOnlyFile("Skipped cloud-only directory"))
                    continue
            except OSError as exc:
                on_error(entry.path, exc)
                continue
            if stat.S_ISDIR(info.st_mode):
                enter(entry.path, identities)
            elif stat.S_ISREG(info.st_mode):
                yield DiscoveredFile(entry.path, info)
