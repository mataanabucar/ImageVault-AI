"""Desired state of a managed archive (v0.4.0 M2).

Eligible content = archive scope (C5) ∩ not excluded ∩ duplicate keepers (the export selection rules, D-8 /
D-14), one representative file per content. Directory from ``organization.resolve_destinations``; filename
from naming (cached descriptions only), **sticky**: an existing entry keeps its filename unless its naming
inputs digest changed. Paths follow the Windows name rules of the export planner; collisions are resolved
deterministically (content id order) against the desired set and the archive's own entries. A target held by
an untracked or unknown file is never renumbered around silently: it is flagged ``blocked`` (the planner turns
it into a conflict).

Everything is materialized in TEMP tables (bounded memory):
  arc_elig(content_id, file_id, ...)          eligible contents and their representative file
  arc_desired(content_id, rel_path, ...)      final desired paths (see ``desired_state``)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
from typing import Iterator, NamedTuple

from ..api.schemas import ImageQuery, NamingOptions
from ..export.paths import _component, numbered
from ..export.selection import apply_groups, matching_files, restrict_selection, selection_rows
from .. import organization as org
from .managed import filename_overrides, rel_key

_CHUNK = 500
QUARANTINE_DIR = org.QUARANTINE_DIR
MAX_PATH = 259                     # longest full path the executor may create (Windows MAX_PATH - 1)
QUARANTINE_TAG_MAX = 20            # "<plan id>" / "<plan id>-undo" quarantine sub-folder
STAGE_NAME_LEN = len(org.STAGE_PREFIX) + 32
_SUFFIX_RESERVE = 10               # collision suffix room ("-9999" / "-<hash8>")
KEPT = "kept:"                     # name_digest prefix: the name was kept (sticky), not computed from the digest


def rel_budget(root) -> int:
    """Longest root-relative path whose full path, quarantine path
    (``<root>/.imagevault-quarantine/<tag>/<rel>``) and staging name all fit MAX_PATH."""
    base = len(str(root).rstrip("\\/")) + 1
    return MAX_PATH - base - (len(QUARANTINE_DIR) + 1 + QUARANTINE_TAG_MAX + 1)


def path_problem(root, rel: str) -> str | None:
    """Why ``rel`` must not become an archive target (None = fine): reserved/invalid names or a full,
    quarantine or staging path longer than MAX_PATH."""
    parts = PurePosixPath(rel.replace("\\", "/")).parts
    if not parts:
        return "empty target path"
    for part in parts:
        reason = org.reserved_component(part)
        if reason:
            return reason
    if len("/".join(parts)) > rel_budget(root):
        return f"path too long for Windows (its quarantine path would exceed {MAX_PATH} characters)"
    parent = "/".join(parts[:-1])
    if len(str(root).rstrip("\\/")) + 1 + (len(parent) + 1 if parent else 0) + STAGE_NAME_LEN > MAX_PATH:
        return f"folder too deep for Windows (staging path would exceed {MAX_PATH} characters)"
    return None


def fit_name(root, folder: str, name: str) -> str:
    """Deterministically shorten ``name`` (stem + ``~`` + 8-char hash + suffix) so the target, its collision
    variants and its quarantine path fit MAX_PATH. Returns ``name`` unchanged when it already fits or when
    the folder alone is too deep (``path_problem`` then makes it a conflict)."""
    budget = rel_budget(root) - _SUFFIX_RESERVE
    used = len(folder) + 1 if folder else 0
    if used + len(name) <= budget:
        return name
    path = PurePosixPath(name)
    suffix = path.suffix if len(path.suffix) <= 16 else ""
    stem = name[:-len(suffix)] if suffix else name
    tag = "~" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    keep = budget - used - len(suffix) - len(tag)
    if keep < 1:
        return name
    short = stem[:keep].rstrip(" .") + tag + suffix
    return org.safe_component(short)


def _name_matches(current: str, computed: str, separator: str) -> bool:
    """``current`` is ``computed`` itself or one of its deterministic variants (collision number / hash
    suffix): the name was produced from the computed name."""
    a, b = current.casefold(), computed.casefold()
    if a == b:
        return True
    stem, suffix = PurePosixPath(b).stem, PurePosixPath(b).suffix
    if suffix and not a.endswith(suffix):
        return False
    middle = a[:len(a) - len(suffix)] if suffix else a
    if not middle.startswith(stem):
        return False
    rest = middle[len(stem):]
    sep = re.escape(separator.casefold())
    return re.fullmatch(rf"(?:(?:-|{sep})[0-9a-f]{{8}})?(?:-\d+)?", rest) is not None


class DesiredItem(NamedTuple):
    content_id: int
    file_id: int
    rel_path: str
    blake3: str
    size: int
    reason: str


def naming_options(archive) -> NamingOptions | None:
    raw = archive["naming_json"]
    if not raw:
        return None
    options = NamingOptions.model_validate_json(raw)
    return options if options.enabled else None


def _digest(*parts) -> str:
    return hashlib.sha256("\x00".join(map(str, parts)).encode("utf-8")).hexdigest()[:32]


# ----------------------------------------------------------------------------- eligibility
def build_eligible(conn, archive) -> int:
    """TEMP arc_elig: one row per eligible content (copy_rank 1 representative, not omitted)."""
    if conn.execute("PRAGMA temp_store").fetchone()[0] != 1:
        conn.execute("PRAGMA temp_store=FILE")
    matching_files(conn, ImageQuery())
    restrict_selection(conn, json.loads(archive["scope_json"] or "{}") or None)
    apply_groups(conn)
    conn.execute("DROP TABLE IF EXISTS temp.arc_elig")
    conn.execute("""CREATE TEMP TABLE arc_elig(content_id INTEGER PRIMARY KEY, file_id INTEGER, blake3 TEXT,
                    size INTEGER, src_path TEXT, name TEXT, rel_path TEXT, mtime_ns INTEGER, capture_time TEXT,
                    format TEXT, source_root TEXT, file_size INTEGER)""")
    previous, batch, total = None, [], 0
    for row in selection_rows(conn):
        if row["content_id"] == previous:
            continue
        previous = row["content_id"]
        if row["visual_omit"] or row["exact_omit"]:
            continue
        batch.append((row["content_id"], row["id"], row["blake3"], row["byte_size"], row["path"], row["name"],
                      row["rel_path"], row["mtime_ns"], row["capture_time"], row["format"], row["source_root"],
                      row["size"]))
        if len(batch) >= _CHUNK:
            conn.executemany("INSERT INTO arc_elig VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", batch)
            total += len(batch)
            batch = []
    if batch:
        conn.executemany("INSERT INTO arc_elig VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", batch)
        total += len(batch)
    for table in ("ws_b_export_selection",):
        conn.execute(f"DROP TABLE IF EXISTS temp.{table}")
    return total


# ----------------------------------------------------------------------------- names
class _Namer:
    """Filenames from naming options using cached descriptions only (no inference)."""

    def __init__(self, conn, archive):
        self.conn = conn
        self.root = archive["root"]
        self.options = naming_options(archive)
        self.template = None
        self.options_key = "original"
        if self.options is not None:
            from ..naming.service import _effective_template
            self.template = _effective_template(self.options)
            self.options_key = self.options.model_dump_json()

    def names(self, rows, dirs) -> dict[int, tuple[str, str]]:
        """{content_id: (computed filename, name_digest)} for one chunk."""
        out = {}
        if self.template is None:
            for row in rows:
                base = dirs[row["content_id"]].base_name
                out[row["content_id"]] = (base, _digest("original", base))
            return out
        from ..ai.text import cached_text
        from ..naming import describe
        from ..naming.service import _descriptions, _generator, _name_for, identified_people, primary_categories

        options, template = self.options, self.template
        ids = sorted(row["content_id"] for row in rows)
        generator = _generator(options)
        main = _descriptions(self.conn, ids, generator)
        fast = _descriptions(self.conn, ids, describe.FAST_GENERATOR) if options.mode == "detailed" else main
        cats = primary_categories(self.conn, ids)
        people = identified_people(self.conn, ids)
        from ..ai.garments import garment_names_for
        garments = garment_names_for(self.conn, ids) if "{garment_type}" in template else {}
        if "{description}" in template or "{text}" in template:     # same text sources as naming.apply_names
            for key in ids:
                if key in main and main[key]["status"] == "error":
                    continue
                ocr = cached_text(self.conn, key, "ocr", any_model=True)
                caption = cached_text(self.conn, key, "caption") if options.mode == "detailed" else None
                if caption is not None or ocr:
                    record = dict(main.get(key) or {})
                    text = describe.detailed_description(caption, ocr, options.max_words, bool(ocr)) if caption is not None else ""
                    main[key] = {"status": "ok", "ocr_text": ocr,
                                 "description": text or record.get("description") or describe.clean_ocr(ocr)}
        for row in rows:
            key = row["content_id"]
            dest = dirs[key]
            fake = {"base_name": dest.base_name, "src_path": row["src_path"], "name_mode": "auto",
                    "name_override": None, "content_id": key, "capture_time": row["capture_time"],
                    "blake3": row["blake3"],
                    "dest_path": str(Path(self.root, *PurePosixPath(dest.dir).parts, dest.base_name))}
            # {sequence} is the content id: stable across plans, so adding images never renames others.
            name, _source = _name_for(fake, template, options, main, fast, cats, people, str(key).zfill(6), garments)
            name = org.safe_component(_component(name))
            out[key] = (name, _digest(self.options_key, name))
        return out


# ----------------------------------------------------------------------------- desired paths
def build_desired(conn, archive, *, check_disk: bool = True, verified: bool = False) -> dict:
    """Materialize TEMP arc_desired for ``archive`` (requires the archive's entries; reads the disk only to
    detect unknown files at target paths when ``check_disk``). With ``verified`` (the planner built TEMP
    arc_actual first) only entries verified intact can be replaced. Returns counters."""
    eligible = build_eligible(conn, archive)
    archive_id = archive["id"]
    root = Path(archive["root"])
    conn.execute("DROP TABLE IF EXISTS temp.arc_desired")
    conn.execute("""CREATE TEMP TABLE arc_desired(content_id INTEGER PRIMARY KEY, file_id INTEGER, blake3 TEXT,
                    size INTEGER, rel_path TEXT, rel_key TEXT, name_digest TEXT, computed_name TEXT,
                    entry_id INTEGER, entry_rel TEXT, entry_digest TEXT, q_entry_id INTEGER, q_entry_rel TEXT,
                    replaces_entry_id INTEGER, blocked TEXT, reason TEXT, target_digest TEXT)""")
    conn.execute("DROP TABLE IF EXISTS temp.arc_names")
    conn.execute("CREATE TEMP TABLE arc_names(key TEXT PRIMARY KEY, kind TEXT, owner INTEGER) WITHOUT ROWID")
    # Primary (lowest id) non-quarantined entry per content; extras are duplicates the planner quarantines.
    conn.execute("DROP TABLE IF EXISTS temp.arc_primary")
    conn.execute("""CREATE TEMP TABLE arc_primary AS
                    SELECT content_id,min(id) AS entry_id FROM archive_entries
                    WHERE archive_id=? AND state<>'quarantined' AND content_id IS NOT NULL GROUP BY content_id""",
                 (archive_id,))
    conn.execute("CREATE UNIQUE INDEX temp.arc_primary_c ON arc_primary(content_id)")
    conn.execute("""INSERT OR IGNORE INTO arc_names SELECT rel_key,'entry',id FROM archive_entries
                    WHERE archive_id=? AND state<>'quarantined'""", (archive_id,))
    # arc_names stores casefolded keys; untracked rel_paths are stored as found.
    for (key,) in conn.execute("SELECT rel_path FROM archive_untracked WHERE archive_id=? AND status<>'claimed'",
                               (archive_id,)).fetchall():
        conn.execute("INSERT OR IGNORE INTO arc_names VALUES (?,'untracked',NULL)", (rel_key(key),))

    replaced = _pair_replacements(conn, archive_id, verified)
    namer = _Namer(conn, archive)
    collision_hash = bool(namer.options and namer.options.collision_suffix == "hash")
    separator = (namer.options.separator.strip() or "-") if namer.options else "-"

    stats = {"eligible": eligible, "blocked": 0, "renumbered": 0}
    last = -1
    while True:
        rows = conn.execute("""
            SELECT e.*,p.entry_id,pe.rel_path AS entry_rel,pe.name_digest AS entry_digest,
                   (SELECT q.id FROM archive_entries q WHERE q.archive_id=? AND q.content_id=e.content_id
                    AND q.state='quarantined' ORDER BY q.id DESC LIMIT 1) AS q_entry_id
            FROM arc_elig e LEFT JOIN arc_primary p ON p.content_id=e.content_id
            LEFT JOIN archive_entries pe ON pe.id=p.entry_id
            WHERE e.content_id>? ORDER BY e.content_id LIMIT ?
        """, (archive_id, last, _CHUNK)).fetchall()
        if not rows:
            break
        last = rows[-1]["content_id"]
        ids = [row["content_id"] for row in rows]
        dirs = org.resolve_destinations(conn, archive, ids, file_ids={r["content_id"]: r["file_id"] for r in rows})
        names = namer.names(rows, dirs)
        overrides = filename_overrides(conn, archive_id, ids)
        for key, name in overrides.items():
            filename = name + PurePosixPath(dirs[key].base_name).suffix
            names[key] = (filename, "manual:" + _digest(filename))
        out = []
        for row in rows:
            key = row["content_id"]
            computed, digest = names[key]
            q_rel = q_digest = None
            if row["q_entry_id"] is not None:
                q = conn.execute("SELECT rel_path,name_digest FROM archive_entries WHERE id=?",
                                 (row["q_entry_id"],)).fetchone()
                q_rel, q_digest = q["rel_path"], q["name_digest"]
            sticky_rel, sticky_digest = (row["entry_rel"], row["entry_digest"]) if row["entry_id"] else (q_rel, q_digest)
            folder = dirs[key].dir
            name, target_digest = fit_name(root, folder, computed), digest
            if sticky_rel is not None and (sticky_digest in (digest, KEPT + digest)
                                           or sticky_digest is None and key not in overrides):
                # Sticky: unchanged naming inputs keep the existing name. Its digest is recorded only when the
                # name really was produced from these inputs; otherwise it is marked as merely kept (S5).
                name = PurePosixPath(sticky_rel.replace("\\", "/")).name
                if sticky_digest is not None:
                    target_digest = sticky_digest
                elif not _name_matches(name, computed, separator):
                    target_digest = KEPT + digest
            wanted = f"{folder}/{name}" if folder else name
            owner_ok = {row["entry_id"], replaced.get(key)} - {None}
            final, blocked, renumbered = _assign(conn, root, wanted, owner_ok, check_disk=check_disk,
                                                 hash_suffix=(row["blake3"] or "")[:8] if collision_hash else None,
                                                 separator=separator)
            current = row["entry_rel"] if row["entry_id"] else None
            if not blocked and (current is None or rel_key(final) != rel_key(current)):
                blocked = path_problem(root, final)       # a new target must be a valid, short enough path
            stats["blocked"] += bool(blocked)
            stats["renumbered"] += renumbered
            out.append((key, row["file_id"], row["blake3"], row["size"], final, rel_key(final), digest, computed,
                        row["entry_id"], row["entry_rel"], row["entry_digest"], row["q_entry_id"], q_rel,
                        replaced.get(key), blocked, "eligible", target_digest))
        conn.executemany("INSERT INTO arc_desired VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", out)
    return stats


def _pair_replacements(conn, archive_id, verified=False) -> dict[int, int]:
    """{new content_id: replaced entry_id}: an active entry whose content is no longer eligible, paired with an
    eligible member of the same (non-dismissed) duplicate group that has no entry at all (the group's
    representative changed). Deterministic: lowest entry id, then lowest content id."""
    pairs: dict[int, int] = {}
    taken: set[int] = set()
    rows = conn.execute(f"""
        SELECT x.id AS entry_id,
               (SELECT min(m2.content_id) FROM dup_members m JOIN dup_groups g ON g.id=m.group_id
                JOIN dup_members m2 ON m2.group_id=g.id AND m2.content_id<>m.content_id
                JOIN arc_elig e ON e.content_id=m2.content_id
                WHERE m.content_id=x.content_id AND g.status<>'dismissed'
                AND NOT EXISTS (SELECT 1 FROM archive_entries y WHERE y.archive_id=x.archive_id
                                AND y.content_id=m2.content_id)) AS partner
        FROM archive_entries x
        WHERE x.archive_id=? AND x.state='active' AND x.content_id IS NOT NULL
          AND x.content_id NOT IN (SELECT content_id FROM arc_elig)
          AND x.id IN (SELECT entry_id FROM arc_primary)
          {"AND x.id IN (SELECT entry_id FROM arc_actual WHERE status='ok')" if verified else ""}
        ORDER BY x.id
    """, (archive_id,)).fetchall()
    for row in rows:
        if row["partner"] is not None and row["partner"] not in taken:
            pairs[row["partner"]] = row["entry_id"]
            taken.add(row["partner"])
    return pairs


def _assign(conn, root, wanted, owners, *, check_disk, hash_suffix, separator) -> tuple[str, str | None, int]:
    """Final rel path for ``wanted``: (path, blocked reason or None, renumbered flag)."""
    def state(candidate):
        row = conn.execute("SELECT kind,owner FROM arc_names WHERE key=?", (rel_key(candidate),)).fetchone()
        if row is not None:
            if row["kind"] == "entry" and row["owner"] in owners:
                return "own"
            return row["kind"]
        if check_disk and os.path.lexists(Path(root, *PurePosixPath(candidate).parts)):
            return "unknown"
        return "free"

    def claim(candidate):
        conn.execute("INSERT OR REPLACE INTO arc_names VALUES (?,'desired',NULL)", (rel_key(candidate),))

    first = state(wanted)
    if first in ("own", "free"):
        claim(wanted)
        return wanted, None, 0
    if first in ("untracked", "unknown"):
        # Never step around a foreign file at the exact target: the user decides (claim / move it away).
        claim(wanted)
        return wanted, ("untracked file at target" if first == "untracked" else "unknown file at target"), 0
    path = PurePosixPath(wanted)
    if hash_suffix:
        candidate = str(path.with_name(f"{path.stem}{separator}{hash_suffix}{path.suffix}"))
        if state(candidate) in ("own", "free"):
            claim(candidate)
            return candidate, None, 1
        path = PurePosixPath(candidate)
    for number in range(1, 10_000):
        candidate = str(numbered(Path(path), number)).replace("\\", "/")
        if state(candidate) in ("own", "free"):
            claim(candidate)
            return candidate, None, 1
    raise FileExistsError(f"No available filename for {wanted}")


def desired_state(conn, archive, *, check_disk: bool = True) -> Iterator[DesiredItem]:
    """Contract iterator: (content_id, file_id, rel_path, blake3, size, reason) per eligible content."""
    build_desired(conn, archive, check_disk=check_disk)
    last = -1
    while True:
        rows = conn.execute("""SELECT * FROM arc_desired WHERE content_id>? ORDER BY content_id LIMIT ?""",
                            (last, _CHUNK)).fetchall()
        if not rows:
            return
        last = rows[-1]["content_id"]
        for row in rows:
            yield DesiredItem(row["content_id"], row["file_id"], row["rel_path"], row["blake3"], row["size"],
                              row["blocked"] or row["reason"])
