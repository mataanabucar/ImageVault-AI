"""Path rules, overrides and explainable user-origin classification."""
from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass, field

from .. import safety
from ..db.database import utcnow

_BUILTINS = (
    ("windows", "dir_name", "Windows", "prune", "Windows system directory"),
    ("program_files", "dir_name", "Program Files*", "prune", "Installed program files"),
    ("program_data", "path_regex", r"/programdata/[^/]+(?:/|$)", "prune", "Machine-wide application data"),
    ("recycle", "dir_name", "$Recycle.Bin", "prune", "Recycle Bin"),
    ("system_volume", "dir_name", "System Volume Information", "prune", "System volume data"),
    ("browser_cache", "path_regex", r"/(?:chrome|chromium|edge|firefox|mozilla)/.*/(?:cache|cache2|code cache|gpucache)(?:/|$)|/(?:cache2|code cache|gpucache)(?:/|$)", "prune", "Browser or application cache"),
    ("temp", "dir_name", "Temp", "prune", "Temporary files"),
    ("tmp", "dir_name", "tmp", "prune", "Temporary files"),
    ("node", "dir_name", "node_modules", "prune", "JavaScript dependencies"),
    ("python", "dir_name", "site-packages", "prune", "Python dependencies"),
    ("git", "dir_name", ".git", "prune", "Git internals"),
    ("thumbnails", "dir_name", ".thumbnails", "prune", "Thumbnail cache"),
    ("thumbcache", "dir_name", "thumbcache_*.db", "prune", "Thumbnail cache"),
    ("thumbs_db", "name_regex", r"^(?:thumbs|thumbcache_.*)\.db$", "exclude", "Thumbnail database"),
    ("steam", "dir_name", "steamapps", "prune", "Steam installation assets"),
    ("steam_cache", "path_regex", r"/steam/(?:appcache|depotcache|package)(?:/|$)", "prune", "Steam cache"),
    ("game_assets", "path_regex", r"/(?:epic games|gog games|xboxgames|game assets)/[^/]+(?:/|$)", "prune", "Installed game assets"),
    ("package_icons", "path_regex", r"/appdata/local/packages/[^/]+/localstate/(?:icons?|appicons|iconcache|assets/icons)(?:/|$)", "prune", "Packaged app icons"),
)
_USER_PATH = re.compile(
    r"/(?:pictures|desktop|documents|downloads|onedrive[^/]*|dropbox|google drive|dcim|camera(?: roll)?|"
    r"backups?|windows\.old/users|old profiles?|telegram desktop|whatsapp|screenshots?)(?:/|$)"
)
_USER_NAME = re.compile(r"^(?:img[_-]?\d+|dsc[f_-]|pxl[_-]|screenshot|whatsapp image|photo[_-]?\d+)", re.I)


def seed_rules(conn):
    created = utcnow()
    conn.executemany(
        """INSERT OR IGNORE INTO rules(id, kind, pattern, action, description, builtin, created_at)
           VALUES (?, ?, ?, ?, ?, 1, ?)""",
        [(f"builtin.{key}", kind, pattern, action, description, created)
         for key, kind, pattern, action, description in _BUILTINS],
    )


def normalize_path(path):
    return os.path.normpath(os.path.abspath(path))


def validate_pattern(kind, pattern):
    if not pattern.strip():
        raise ValueError("Rule pattern is empty")
    if kind in ("path_regex", "name_regex"):
        re.compile(pattern, re.I)
    if kind == "min_dimension" and int(pattern) < 1:
        raise ValueError("Minimum dimension must be positive")


@dataclass
class Evaluation:
    score: float = 0.5
    origin: str = "uncertain"
    excluded: bool = False
    pruned: bool = False
    rule_id: str | None = None
    reasons: list[dict] = field(default_factory=list)

    def reason(self, rule_id, effect, detail):
        self.reasons.append(dict(rule_id=rule_id, effect=effect, detail=detail))


class RuleEngine:
    def __init__(self, conn, min_dimension):
        self.rules = []
        for row in conn.execute("SELECT * FROM rules WHERE enabled=1 ORDER BY builtin DESC, created_at, id"):
            rule = dict(row)
            try:
                validate_pattern(rule["kind"], rule["pattern"])
            except (ValueError, re.error):
                continue
            if rule["kind"].endswith("_regex"):
                rule["regex"] = re.compile(rule["pattern"], re.I)
            self.rules.append(rule)
        self.overrides = {safety.norm(row["path"]): row["action"]
                          for row in conn.execute("SELECT path, action FROM folder_overrides")}
        self.include_folders = [path for path, action in self.overrides.items() if action == "include"]
        self.min_dimension = min_dimension

    def has_include_below(self, path, conn):
        if any(safety.is_within(folder, path) for folder in self.include_folders):
            return True
        prefix = safety.norm(path).rstrip("\\/") + os.sep
        return conn.execute(
            """SELECT 1 FROM files WHERE override='include'
               AND substr(path_lc,1,length(?))=? LIMIT 1""", (prefix, prefix)
        ).fetchone() is not None

    def evaluate(self, path, *, directory=False, override=None, width=None, height=None, exif=None, root=None):
        result = Evaluation()
        normalized = path.replace("\\", "/").lower()
        parts = normalized.rstrip("/").split("/")
        name = parts[-1]
        directories = parts if directory else parts[:-1]
        dir_paths = ["/".join(directories[:i + 1]) for i in range(len(directories))]
        first = len(root.replace("\\", "/").rstrip("/").split("/")) - 1 if root else 0
        rule_dirs = directories[first:]
        dir_paths = dir_paths[first:]
        if _USER_PATH.search("/" + "/".join(directories) + "/"):
            result.score += 0.25
            result.reason("origin.path", "boost", "Personal folder or backup path")
        if not directory and _USER_NAME.search(name):
            result.score += 0.18
            result.reason("origin.filename", "boost", "Camera or screenshot filename")
        if exif and any(exif.get(key) for key in ("Make", "Model", "DateTimeOriginal")):
            result.score += 0.22
            result.reason("origin.exif", "boost", "Camera or capture metadata")
        if width and height and min(width, height) < self.min_dimension:
            result.score -= 0.18
            result.reason("origin.dimensions", "penalize", "Very small image dimensions")

        for rule in self.rules:
            kind, action = rule["kind"], rule["action"]
            pattern = rule["pattern"].replace("\\", "/").lower()
            if kind == "dir_name":
                matched = any(fnmatch.fnmatchcase(part, pattern) for part in rule_dirs)
            elif kind == "path_glob":
                candidates = dir_paths if action == "prune" else [*dir_paths, normalized]
                matched = any(fnmatch.fnmatchcase(candidate, pattern) for candidate in candidates)
            elif kind == "path_regex":
                candidates = dir_paths if action == "prune" else [*dir_paths, normalized]
                matched = any(rule["regex"].search(candidate) for candidate in candidates)
            elif kind == "name_regex":
                candidates = rule_dirs if action == "prune" else [name]
                matched = any(rule["regex"].search(candidate) for candidate in candidates)
            elif kind == "ext":
                matched = not directory and os.path.splitext(name)[1].lstrip(".") == pattern.lstrip(".")
            else:
                matched = bool(width and height and min(width, height) < int(pattern))
            if not matched:
                continue
            result.reason(rule["id"], action, rule["description"])
            if action == "boost":
                result.score += abs(rule["weight"])
            elif action == "penalize":
                result.score -= abs(rule["weight"])
            elif action == "uncertain":
                result.score = 0.5
            elif action == "include":
                result.excluded = result.pruned = False
                result.rule_id = None
                result.score = max(0.5, result.score)
            else:
                result.excluded = True
                if action == "prune" or not result.pruned:
                    result.rule_id = rule["id"]
                result.pruned |= directory and action == "prune"
                result.score = min(result.score, 0.2)

        folder = safety.norm(path if directory else os.path.dirname(path))
        while folder:
            if folder in self.overrides:
                action = self.overrides[folder]
                result.excluded = result.pruned = action == "exclude"
                result.pruned &= directory
                result.rule_id = "override.folder" if result.excluded else None
                if action == "include":
                    result.score = max(0.5, result.score)
                result.reason("override.folder", action, folder)
                break
            # norm('C:\\') strips the trailing separator on Windows.
            parent = os.path.dirname(folder)
            if parent == folder:
                break
            folder = safety.norm(parent) if parent else ""
        if override:
            result.excluded = override == "exclude"
            result.pruned = False
            result.rule_id = "override.file" if result.excluded else None
            if override == "include":
                result.score = max(0.5, result.score)
            result.reason("override.file", override, "File override")
        result.score = max(0.0, min(1.0, result.score))
        result.origin = "user" if result.score >= 0.65 else "system" if result.score <= 0.3 else "uncertain"
        return result
