"""Directory context, lossless-WebP detection and active project/website asset protection.

All checks are read-only (directory listings, a 4 KB header read via open_source_readonly).
Protection means: never proposed for bulk archive exclusion by default and never listed in
removal/quarantine plans. It never changes how a source file is treated on disk (nothing is
ever modified there).
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import PureWindowsPath

from ..safety import is_within, open_source_readonly

BLOCKY_THRESHOLD = 1.15  # quality.score.blockiness: ~1.0 never compressed; JPEG q95 ≈ 1.25

ARCHIVAL_SEGMENTS = frozenset({
    "originals", "original", "masters", "master", "archive", "archives", "archival", "raw", "raws",
    "dcim", "camera", "camera roll", "camera uploads", "negatives", "scans", "source", "sources",
    "high res", "high-res", "hires", "full res", "full-res", "fullres", "print", "prints",
})
# Web delivery folders: evidence of web optimization (and lower archival fidelity).
WEB_SEGMENTS = frozenset({
    "public", "static", "assets", "wwwroot", "htdocs", "public_html", "dist", "build", "wp-content",
    "uploads", "web", "website", "site", "www", "social", "instagram", "facebook", "email", "web export",
    "optimized", "optimised",
})
# Generic derivative folders: lower archival fidelity, but not specifically "web".
DERIVATIVE_SEGMENTS = WEB_SEGMENTS | frozenset({
    "thumbnails", "thumbs", "thumb", "resized", "compressed", "export", "exports",
    "low res", "low-res", "lowres", "previews", "preview",
})
WEB_ROOT_SEGMENTS = frozenset({"wwwroot", "htdocs", "public_html", "wp-content"})
PROJECT_MARKERS = frozenset({
    "package.json", "composer.json", "wp-config.php", "next.config.js", "next.config.mjs", "vite.config.js",
    "vite.config.ts", "angular.json", "gatsby-config.js", "astro.config.mjs", "nuxt.config.ts",
    "nuxt.config.js", "svelte.config.js", "gemfile", "manage.py", "pubspec.yaml", "cargo.toml",
    "project.godot", ".git", "hugo.toml", "_config.yml", "netlify.toml", "vercel.json", "firebase.json",
})
PROJECT_SUFFIXES = (".csproj", ".sln", ".uproject", ".xcodeproj", ".code-workspace")
_MAX_DEPTH = 24


def _segments(path: str, root: str | None) -> list[str]:
    try:
        rel = os.path.relpath(path, root) if root and is_within(path, root) else path
    except ValueError:
        rel = path
    return [p.lower() for p in PureWindowsPath(rel).parts[:-1]]


def path_context(path: str, root: str | None = None) -> dict:
    segs = _segments(path, root)
    return {"archival": any(s in ARCHIVAL_SEGMENTS for s in segs),
            "derivative": any(s in DERIVATIVE_SEGMENTS for s in segs),
            "web": any(s in WEB_SEGMENTS for s in segs)}


@lru_cache(maxsize=8192)
def _dir_marker(directory: str) -> str | None:
    try:
        with os.scandir(directory) as it:
            for entry in it:
                name = entry.name.lower()
                if name in PROJECT_MARKERS or name.endswith(PROJECT_SUFFIXES):
                    return entry.name
    except OSError:
        return None
    return None


def protection(path: str, root: str | None = None) -> tuple[bool, str | None]:
    """Is this file part of an active website/project? Looks for project markers in ancestor
    folders up to (and including) the source root, or a web-root folder name."""
    for seg in _segments(path, root):
        if seg in WEB_ROOT_SEGMENTS:
            return True, f"Inside web root folder '{seg}'"
    directory = os.path.dirname(path)
    stop = os.path.normcase(os.path.abspath(root)) if root else None
    for _ in range(_MAX_DEPTH):
        marker = _dir_marker(directory)
        if marker:
            return True, f"Active project/website asset ({marker} in {os.path.basename(directory) or directory})"
        if stop is None or os.path.normcase(os.path.abspath(directory)) == stop:
            break
        parent = os.path.dirname(directory)
        if parent == directory:
            break
        directory = parent
    return False, None


@lru_cache(maxsize=8192)
def webp_lossless(path: str) -> bool | None:
    """True for VP8L (lossless) WebP, False for VP8 (lossy), None if unknown/unreadable."""
    try:
        with open_source_readonly(path) as handle:
            head = handle.read(4096)
    except OSError:
        return None
    if head[:4] != b"RIFF" or head[8:12] != b"WEBP":
        return None
    lossy, lossless = head.find(b"VP8 "), head.find(b"VP8L")
    if lossless >= 0 and (lossy < 0 or lossless < lossy):
        return True
    return False if lossy >= 0 else None


def content_context(files: list[dict], fmt: str | None) -> dict:
    """Aggregate per-content context from its indexed files (dicts with path, source_root)."""
    archival = derivative = web = False
    protected, reason = False, None
    lossless_webp = None
    for f in files:
        ctx = path_context(f["path"], f.get("source_root"))
        archival |= ctx["archival"]
        derivative |= ctx["derivative"]
        web |= ctx["web"]
        if not protected:
            protected, reason = protection(f["path"], f.get("source_root"))
        if fmt == "webp" and lossless_webp is None:
            lossless_webp = webp_lossless(f["path"])
    return {"archival": archival, "derivative": derivative and not archival, "web": web and not archival,
            "protected": protected,
            "protected_reason": reason, "webp_lossless": bool(lossless_webp)}


def clear_caches() -> None:
    _dir_marker.cache_clear()
    webp_lossless.cache_clear()
