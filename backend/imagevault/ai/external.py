"""External (hosted) vision analysis: Phase 1 personal organization workflow.

A hosted multimodal agent (Claude or Codex) inspects reduced, EXIF-stripped copies of already-indexed images and
returns one JSON record per image. This module only prepares those copies, validates and imports the records,
and derives a proposed folder assignment from a consolidated hierarchy. It never trains anything, never writes
human labels and never touches a source file except through ``safety.open_source_readonly``.

Work directory (inside the library data dir): ``external_vision/``
  manifest.json            one entry per content: hash ref, copy, batch, status, attempts, errors
  PROMPT.md                the compact, versioned analysis instructions
  images/<content_id>.jpg  reduced copy: EXIF/GPS/ICC dropped, orientation applied, no source path or name
  batches/batch-NNN.json   what one agent call receives: [{content_id, ref, image}] (pending items only)
  results/batch-NNN-aK.jsonl  what the agent returned for attempt K
  usage.jsonl              measured usage per dispatched batch
  taxonomy.json            consolidated folder hierarchy + category -> folder map (written after analysis)
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from ..db.database import transaction, utcnow

PROMPT_VERSION = "ext-v1"
RESOLUTION = 1024
JPEG_QUALITY = 85
WORK = "external_vision"

IMAGE_TYPES = ("photo", "screenshot", "document", "graphic_design", "illustration", "3d_render", "collage",
               "meme", "other")
UNCERTAINTY = ("low", "medium", "high")
SENSITIVITY = ("personal_document", "financial", "medical", "intimate", "other_personal")
_STEM = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_FIELDS = {"content_id", "ref", "description", "primary_subject", "image_type", "category", "subcategory", "tags",
           "objects", "context", "suggested_filename", "alternatives", "uncertainty", "uncertainty_note",
           "sensitivity"}

PROMPT = f"""# ImageVault external image analysis ({PROMPT_VERSION})

You are organizing a personal iPhone photo collection. For EACH item in the batch file, open the image file with
your image-viewing tool and LOOK at the pixels. Describe only what is visible. Do not infer content from the file
name, the ID, or any earlier classification (none is given to you on purpose).

Write one JSON object per line (JSONL) to the results path you were given, in batch order, exactly these keys:

- "content_id": int, copied from the batch file
- "ref": string, copied from the batch file (integrity check)
- "description": 1-3 concise sentences of what is visibly there (subject, setting, notable details)
- "primary_subject": short noun phrase
- "image_type": one of {list(IMAGE_TYPES)}
- "category": a broad, human folder-style category YOU think fits this collection (e.g. "Electric Bicycles",
  "Home Projects", "Food", "Pets", "Receipts & Paperwork"). Free-form, Title Case, <= 40 chars, no slashes.
- "subcategory": a more specific folder-style label, or null
- "tags": 3-12 lowercase searchable tags (objects, materials, activity, setting, style)
- "objects": relevant visible objects (<= 12), [] if not useful
- "context": the activity or project the image seems to document (e.g. "e-bike battery repair"), or null
- "suggested_filename": lowercase-hyphenated descriptive stem, <= 60 chars, no extension, no date, no personal names
- "alternatives": up to 3 objects {{"category", "subcategory", "reason"}} for genuinely plausible other placements, []
  if none
- "uncertainty": "low" | "medium" | "high" (how sure you are of category/subcategory, not of the description)
- "uncertainty_note": one short sentence on what is ambiguous, or null
- "sensitivity": null, or one of {list(SENSITIVITY)} when the image shows private material (IDs, account/financial
  details, medical info, intimate content, private correspondence)

Rules:
- Image type, visual subject and organizational category are different things: an e-bike repair close-up is
  image_type "photo", tagged electronics/repair, category "Electric Bicycles".
- Do not guess people's identities, exact locations, brand ownership or how something was manufactured unless the
  image itself shows clear evidence (e.g. a legible logo or sign). Say "a person", "a street", etc.
- Do not transcribe personal identifiers (names, addresses, phone/account numbers) into any field; summarize
  ("a shipping label", "a bank statement").
- Omit nothing required; use null / [] where not applicable rather than forcing an attribute.
- If a detail is too small to read, say so in uncertainty_note instead of guessing.
- Output only the JSONL lines, valid JSON, one per image. No markdown fences.
"""


# ---------------------------------------------------------------------------------------------- work dir

def work_dir(data_dir: Path) -> Path:
    return Path(data_dir) / WORK


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def load_manifest(data_dir: Path) -> dict:
    path = work_dir(data_dir) / "manifest.json"
    if not path.exists():
        return {"prompt_version": PROMPT_VERSION, "resolution": RESOLUTION, "items": {}, "batches": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_manifest(data_dir: Path, manifest: dict) -> None:
    manifest["updated_at"] = utcnow()
    _write_json(work_dir(data_dir) / "manifest.json", manifest)


# ---------------------------------------------------------------------------------------------- prepare

def _diverse_order(ids: list[int], emb: dict[int, np.ndarray], first: int, seed: int) -> list[int]:
    """Farthest-point sample of ``first`` ids (visual diversity), then the rest unchanged."""
    have = [c for c in ids if c in emb]
    if len(have) <= first:
        return ids
    m = np.stack([emb[c] for c in have])
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(len(have)))]
    dist = 1.0 - m @ m[chosen[0]]
    while len(chosen) < first:
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, 1.0 - m @ m[nxt])
    head = [have[i] for i in chosen]
    rest = [c for c in ids if c not in set(head)]
    return head + rest


def _make_copy(src_path: str, dest: Path) -> tuple[int, int]:
    from PIL import Image, ImageOps

    from ..safety import open_source_readonly
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:
        pass
    with open_source_readonly(src_path) as fh:
        im = Image.open(fh)
        im = ImageOps.exif_transpose(im)
        im.load()
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.getchannel("A"))
        im = bg
    elif im.mode != "RGB":
        im = im.convert("RGB")
    im.thumbnail((RESOLUTION, RESOLUTION), Image.LANCZOS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    im.save(tmp, "JPEG", quality=JPEG_QUALITY, optimize=True)   # no exif=, no icc_profile= -> metadata dropped
    os.replace(tmp, dest)
    return im.size


def prepare(conn, data_dir: Path, *, first_batch: int = 40, batch_size: int = 40, seed: int = 20261208,
            exclude: dict[int, str] | None = None, include_protected: bool = False) -> dict:
    """Plan batches over every analysable content (idempotent; keeps statuses of existing entries) and write the
    reduced copies. Protected evaluation images are recorded as excluded unless ``include_protected``."""
    from ..learning.data import embeddings, protected_ids

    data_dir = Path(data_dir)
    man = load_manifest(data_dir)
    items: dict[str, dict] = man["items"]
    exclude = dict(exclude or {})
    ids, mat = embeddings(conn)
    protected = {} if include_protected else protected_ids(conn, ids, mat)
    emb = {c: mat[i] for i, c in enumerate(ids)}
    rows = conn.execute("""
        SELECT c.id, c.blake3, c.capture_time,
               (SELECT f.path FROM files f WHERE f.content_id=c.id AND f.status<>'missing' ORDER BY f.excluded, f.id
                LIMIT 1) AS path
        FROM contents c WHERE c.decode_status='ok' ORDER BY coalesce(c.capture_time, c.created_at), c.id""").fetchall()
    order = _diverse_order([r["id"] for r in rows if r["id"] not in protected and r["id"] not in exclude],
                           emb, first_batch, seed)
    by_id = {r["id"]: r for r in rows}
    next_batch = max([v.get("batch") or 0 for v in items.values()] + [0])
    unassigned = [c for c in order if str(c) not in items or items[str(c)].get("status") == "excluded"]
    fresh = []
    for c in unassigned:
        fresh.append(c)
    # batch numbers: first new batch gets ``first_batch`` items when nothing existed yet
    pos, sizes = 0, []
    while pos < len(fresh):
        size = first_batch if (next_batch == 0 and not sizes) else batch_size
        sizes.append(fresh[pos:pos + size])
        pos += size
    for n, chunk in enumerate(sizes, start=next_batch + 1):
        for c in chunk:
            r = by_id[c]
            items[str(c)] = {"content_id": c, "hash": r["blake3"], "ref": r["blake3"][:12],
                             "image": f"images/{c}.jpg", "batch": n, "status": "pending", "attempts": 0,
                             "errors": []}
    owner = {k: v if str(v).startswith("excluded by owner") else f"excluded by owner: {v}" for k, v in exclude.items()}
    for c, why in {**{k: f"protected: {v}" for k, v in protected.items()}, **owner}.items():
        r = by_id.get(c)
        if r is None:
            continue
        prev = items.get(str(c), {})
        if prev.get("status") == "done":
            continue                         # already analysed before the exclusion; keep the record
        items[str(c)] = {"content_id": c, "hash": r["blake3"], "ref": r["blake3"][:12], "image": None,
                         "batch": None, "status": "excluded", "reason": why, "attempts": 0, "errors": []}
        stale = work_dir(data_dir) / "images" / f"{c}.jpg"
        if stale.exists():
            stale.unlink()                   # app-owned reduced copy only
    made = failed = 0
    for key, it in items.items():
        if it["status"] == "excluded" or it["status"] == "done":
            continue
        dest = work_dir(data_dir) / it["image"]
        if dest.exists():
            continue
        r = by_id.get(int(key))
        try:
            if r is None or not r["path"]:
                raise FileNotFoundError("no available source file")
            _make_copy(r["path"], dest)
            made += 1
        except Exception as exc:              # unreadable / cloud-only: leave pending with an error, never hydrate
            it["errors"].append(f"copy: {type(exc).__name__}: {exc}")
            it["status"] = "copy_failed"
            failed += 1
    (work_dir(data_dir) / "PROMPT.md").write_text(PROMPT, encoding="utf-8")
    man.update(prompt_version=PROMPT_VERSION, resolution=RESOLUTION)
    save_manifest(data_dir, man)
    return {"copies_made": made, "copy_failed": failed, **status(data_dir)}


def status(data_dir: Path) -> dict:
    man = load_manifest(data_dir)
    from collections import Counter
    st = Counter(v["status"] for v in man["items"].values())
    batches = Counter(v["batch"] for v in man["items"].values() if v["status"] not in ("done", "excluded")
                      and v["batch"])
    return {"items": len(man["items"]), "by_status": dict(st),
            "open_batches": sorted(batches), "batch_log": man.get("batches", {})}


def write_batch(data_dir: Path, batch: int, *, provider: str, model: str) -> dict:
    """Write the agent input for ``batch`` (only items not done yet) and record the dispatch."""
    data_dir = Path(data_dir)
    man = load_manifest(data_dir)
    todo = [v for v in man["items"].values() if v["batch"] == batch and v["status"] in ("pending", "retry")]
    todo.sort(key=lambda v: v["content_id"])
    log = man.setdefault("batches", {}).setdefault(str(batch), {"attempts": []})
    attempt = len(log["attempts"]) + 1
    wd = work_dir(data_dir)
    payload = {"batch": batch, "attempt": attempt, "prompt": "PROMPT.md", "prompt_version": PROMPT_VERSION,
               "results": f"results/batch-{batch:03d}-a{attempt}.jsonl",
               "items": [{"content_id": v["content_id"], "ref": v["ref"], "image": v["image"]} for v in todo]}
    _write_json(wd / "batches" / f"batch-{batch:03d}.json", payload)
    log["attempts"].append({"attempt": attempt, "provider": provider, "model": model, "items": len(todo),
                            "results": payload["results"], "dispatched_at": utcnow()})
    for v in todo:
        v["attempts"] = v.get("attempts", 0) + 1
    save_manifest(data_dir, man)
    return payload


def log_usage(data_dir: Path, batch: int, **usage) -> None:
    path = work_dir(data_dir) / "usage.jsonl"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"batch": batch, "logged_at": utcnow(), **usage}) + "\n")


# ---------------------------------------------------------------------------------------------- validation

def _label(v, *, maxlen=40, allow_none=False) -> str | None:
    if v is None and allow_none:
        return None
    if not isinstance(v, str) or not v.strip() or len(v.strip()) > maxlen or "/" in v or "\\" in v:
        raise ValueError(f"invalid folder-style label {v!r}")
    return v.strip()


def validate_record(rec: dict, expected: dict | None) -> tuple[dict, list[str]]:
    """Return (clean record, warnings) or raise ValueError with the first schema problem."""
    if not isinstance(rec, dict):
        raise ValueError("record is not a JSON object")
    warnings = [f"unknown key dropped: {k}" for k in rec if k not in _FIELDS]
    if expected is None:
        raise ValueError(f"content_id {rec.get('content_id')!r} is not part of any prepared batch")
    if rec.get("ref") != expected["ref"]:
        raise ValueError(f"ref mismatch for content {expected['content_id']} (hash check failed)")
    out = {"content_id": expected["content_id"], "ref": expected["ref"]}
    for key, lo, hi in (("description", 10, 700), ("primary_subject", 2, 120)):
        v = rec.get(key)
        if not isinstance(v, str) or not lo <= len(v.strip()) <= hi:
            raise ValueError(f"{key} missing or out of range")
        out[key] = v.strip()
    if rec.get("image_type") not in IMAGE_TYPES:
        raise ValueError(f"invalid image_type {rec.get('image_type')!r}")
    out["image_type"] = rec["image_type"]
    out["category"] = _label(rec.get("category"))
    out["subcategory"] = _label(rec.get("subcategory"), allow_none=True)
    tags = rec.get("tags")
    if not isinstance(tags, list) or not 1 <= len(tags) <= 20 or not all(isinstance(t, str) and t.strip() for t in tags):
        raise ValueError("tags must be 1-20 strings")
    out["tags"] = list(dict.fromkeys(t.strip().lower()[:40] for t in tags))
    objs = rec.get("objects", [])
    if not isinstance(objs, list) or not all(isinstance(o, str) for o in objs):
        raise ValueError("objects must be a list of strings")
    out["objects"] = [o.strip()[:60] for o in objs if o.strip()][:25]
    ctx = rec.get("context")
    if ctx is not None and not isinstance(ctx, str):
        raise ValueError("context must be a string or null")
    out["context"] = (ctx or "").strip()[:200] or None
    stem = rec.get("suggested_filename")
    if not isinstance(stem, str):
        raise ValueError("suggested_filename missing")
    stem = re.sub(r"\.(jpe?g|png|heic|webp)$", "", stem.strip().lower())
    if not _STEM.match(stem) or len(stem) > 60:
        fixed = re.sub(r"[^a-z0-9]+", "-", stem).strip("-")[:60].strip("-")
        if not fixed:
            raise ValueError(f"invalid suggested_filename {stem!r}")
        warnings.append(f"suggested_filename normalized: {stem!r} -> {fixed!r}")
        stem = fixed
    out["suggested_filename"] = stem
    alts = rec.get("alternatives", [])
    if not isinstance(alts, list) or len(alts) > 5:
        raise ValueError("alternatives must be a list (<= 5)")
    out["alternatives"] = []
    for a in alts:
        if not isinstance(a, dict):
            raise ValueError("alternative is not an object")
        out["alternatives"].append({"category": _label(a.get("category")),
                                    "subcategory": _label(a.get("subcategory"), allow_none=True),
                                    "reason": str(a.get("reason") or "")[:200]})
    if rec.get("uncertainty") not in UNCERTAINTY:
        raise ValueError(f"invalid uncertainty {rec.get('uncertainty')!r}")
    out["uncertainty"] = rec["uncertainty"]
    note = rec.get("uncertainty_note")
    out["uncertainty_note"] = note.strip()[:300] if isinstance(note, str) and note.strip() else None
    sens = rec.get("sensitivity")
    if sens not in (None, *SENSITIVITY):
        raise ValueError(f"invalid sensitivity {sens!r}")
    out["sensitivity"] = sens
    return out, warnings


def import_results(conn, data_dir: Path) -> dict:
    """Validate every results file and import valid records (idempotent). Missing / invalid items become 'retry';
    a conflicting duplicate inside one attempt rejects both copies. Later attempts supersede earlier ones."""
    data_dir = Path(data_dir)
    man = load_manifest(data_dir)
    items = man["items"]
    by_content = {int(k): v for k, v in items.items()}
    report = {"files": 0, "valid": 0, "imported": 0, "invalid": [], "duplicates": [], "unknown": [],
              "missing": [], "warnings": []}
    chosen: dict[int, tuple[dict, dict]] = {}
    for bkey, log in sorted(man.get("batches", {}).items(), key=lambda kv: int(kv[0])):
        for att in log["attempts"]:
            path = work_dir(data_dir) / att["results"]
            sent = set(att.get("content_ids") or [])
            if not path.exists():
                att["state"] = "no_results"
                continue
            report["files"] += 1
            seen: dict[int, dict] = {}
            bad: set[int] = set()
            for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                line = line.strip()
                if not line or line.startswith("```"):
                    continue
                try:
                    raw = json.loads(line)
                    cid = int(raw.get("content_id")) if isinstance(raw, dict) else None
                except Exception as exc:
                    report["invalid"].append({"file": att["results"], "line": lineno, "error": f"JSON: {exc}"})
                    continue
                exp = by_content.get(cid)
                if exp is None or exp.get("batch") != int(bkey):
                    report["unknown"].append({"file": att["results"], "line": lineno, "content_id": cid})
                    continue
                try:
                    rec, warns = validate_record(raw, exp)
                except ValueError as exc:
                    report["invalid"].append({"file": att["results"], "line": lineno, "content_id": cid,
                                              "error": str(exc)})
                    exp.setdefault("errors", []).append(f"a{att['attempt']}: {exc}")
                    bad.add(cid)
                    continue
                if cid in seen and seen[cid] != rec:
                    report["duplicates"].append({"file": att["results"], "content_id": cid})
                    bad.add(cid)
                    continue
                seen[cid] = rec
                report["warnings"] += [f"{cid}: {w}" for w in warns]
            for cid, rec in seen.items():
                if cid not in bad:
                    chosen[cid] = (rec, {"batch": int(bkey), **att})
                    report["valid"] += 1
            att["state"] = "imported"
    now = utcnow()
    with transaction(conn):
        for cid, (rec, att) in chosen.items():
            exp = by_content[cid]
            row = conn.execute("SELECT blake3 FROM contents WHERE id=?", (cid,)).fetchone()
            if row is None or row[0] != exp["hash"]:
                report["invalid"].append({"content_id": cid, "error": "content hash changed since preparation"})
                exp["status"] = "stale"
                continue
            full = {**rec, "provider": att["provider"], "model": att["model"], "prompt_version": PROMPT_VERSION,
                    "resolution": RESOLUTION, "batch": att["batch"], "attempt": att["attempt"]}
            conn.execute("""
                INSERT INTO external_analyses(content_id,content_hash,provider,model,prompt_version,batch,resolution,
                    image_type,category,subcategory,description,tags_json,suggested_name,uncertainty,record_json,
                    imported_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(content_hash,provider,model,prompt_version) DO UPDATE SET
                    content_id=excluded.content_id,batch=excluded.batch,image_type=excluded.image_type,
                    category=excluded.category,subcategory=excluded.subcategory,description=excluded.description,
                    tags_json=excluded.tags_json,suggested_name=excluded.suggested_name,
                    uncertainty=excluded.uncertainty,record_json=excluded.record_json,imported_at=excluded.imported_at
            """, (cid, exp["hash"], att["provider"], att["model"], PROMPT_VERSION, att["batch"], RESOLUTION,
                  rec["image_type"], rec["category"], rec["subcategory"], rec["description"],
                  json.dumps(rec["tags"]), rec["suggested_filename"], rec["uncertainty"],
                  json.dumps(full, ensure_ascii=False), now))
            exp["status"] = "done"
            report["imported"] += 1
        _refresh_search(conn, list(chosen))
    for cid, exp in by_content.items():
        if exp["status"] in ("pending", "retry") and exp.get("attempts", 0) > 0:
            dispatched = any(a.get("state") == "imported" for a in
                             man.get("batches", {}).get(str(exp["batch"]), {}).get("attempts", []))
            if dispatched:
                exp["status"] = "retry"
                report["missing"].append(cid)
    save_manifest(data_dir, man)
    report.update(status=status(data_dir)["by_status"])
    return report


def search_text(conn, content_id: int) -> str | None:
    rows = conn.execute("""SELECT description, tags_json, record_json FROM external_analyses WHERE content_id=?
                           ORDER BY imported_at DESC LIMIT 1""", (content_id,)).fetchall()
    if not rows:
        return None
    desc, tags, rec = rows[0]
    r = json.loads(rec)
    parts = [desc, " ".join(json.loads(tags)), r.get("primary_subject") or "", " ".join(r.get("objects") or []),
             r.get("context") or "", r.get("category") or "", r.get("subcategory") or ""]
    return " ".join(p for p in parts if p)


def _refresh_search(conn, ids) -> None:
    from .text import refresh_index
    if ids and conn.execute("SELECT 1 FROM sqlite_master WHERE name='search_fts'").fetchone():
        refresh_index(conn, ids)


# ---------------------------------------------------------------------------------------------- organization

def latest(conn) -> dict[int, dict]:
    out = {}
    for cid, rec in conn.execute("SELECT content_id, record_json FROM external_analyses ORDER BY imported_at"):
        out[cid] = json.loads(rec)
    return out


def human_decisions(conn) -> set[int]:
    ids = {r[0] for r in conn.execute("SELECT content_id FROM content_organization")}
    ids |= {r[0] for r in conn.execute(
        "SELECT content_id FROM calibration_items WHERE status='confirmed' AND split='calibration'")}
    ids |= {r[0] for r in conn.execute("SELECT content_id FROM content_categories WHERE source='user' OR "
                                       "state IN ('confirmed','rejected')")}
    return ids


def _date_prefix(capture_time: str | None) -> str:
    if not capture_time:
        return ""
    try:
        return datetime.fromisoformat(capture_time).strftime("%Y-%m-%d") + "-"
    except ValueError:
        return ""


ACTIVE_KEY = "external_taxonomy_version"


def active_version(conn) -> str | None:
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (ACTIVE_KEY,)).fetchone()
    return json.loads(row[0]) if row else None


def clean_folder(path: str) -> str:
    """Validate an owner-supplied folder path (POSIX, relative, Windows-safe components)."""
    from ..organization import reserved_component
    if not isinstance(path, str):
        raise ValueError("folder must be a string")
    parts = [p.strip() for p in path.replace("\\", "/").split("/") if p.strip()]
    if not parts or len(parts) > 8:
        raise ValueError("folder must have 1-8 levels")
    for part in parts:
        why = reserved_component(part)
        if why or len(part) > 80:
            raise ValueError(f"invalid folder name {part!r}: {why or 'longer than 80 characters'}")
    return "/".join(parts)


def clean_stem(stem: str) -> str:
    if not isinstance(stem, str):
        raise ValueError("filename must be a string")
    s = re.sub(r"\.(jpe?g|png|heic|webp|gif|tiff?)$", "", stem.strip(), flags=re.I)
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "-", s).strip(" .-")
    if not s or len(s) > 120:
        raise ValueError("filename must be 1-120 characters")
    from ..organization import reserved_component
    if reserved_component(s):
        raise ValueError(f"invalid filename {s!r}")
    return s


def _renamer(conn):
    renames = sorted(conn.execute("SELECT from_path, to_path FROM external_folder_renames").fetchall(),
                     key=lambda r: -len(r[0]))

    def apply(folder: str | None) -> str | None:
        if not folder:
            return folder
        for old, new in renames:
            if folder == old or folder.startswith(old + "/"):
                return new + folder[len(old):]
        return folder
    return apply


def assign(conn, data_dir: Path) -> dict:
    """Apply taxonomy.json (+ owner edits and folder renames) to the imported intelligence ->
    external_assignments for the taxonomy version, which becomes the active one. Proposal only; the AI records in
    external_analyses are never modified, so any number of re-assignments needs no new analysis."""
    tax = json.loads((work_dir(data_dir) / "taxonomy.json").read_text(encoding="utf-8"))
    version = tax["version"]
    cmap = {k.lower(): v for k, v in tax["map"].items()}
    overrides = {int(k): v for k, v in tax.get("overrides", {}).items()}
    name_overrides = {int(k): v for k, v in tax.get("name_overrides", {}).items()}
    private = tax.get("private_folder", "Private")
    recs = latest(conn)
    human = human_decisions(conn)
    edits = {r["content_id"]: r for r in conn.execute("SELECT * FROM external_edits")}
    rename = _renamer(conn)
    caps = dict(conn.execute("SELECT id, capture_time FROM contents"))
    man = load_manifest(data_dir)
    now = utcnow()
    counts: dict[str, int] = {}
    with transaction(conn):
        conn.execute("DELETE FROM external_assignments WHERE taxonomy_version=?", (version,))
        for key, it in man["items"].items():
            cid = int(key)
            rec = recs.get(cid)
            stem = folder = None
            if cid in human:
                status_, reason = "human", "an existing human decision is kept"
            elif rec is None:
                status_ = "not_analysed"
                reason = it.get("reason") or f"not analysed ({it['status']})"
            else:
                date = _date_prefix(caps.get(cid))
                stem = date + (name_overrides.get(cid) or rec["suggested_filename"])
                ov = overrides.get(cid)
                cat, sub = rec["category"], rec.get("subcategory") or ""
                folder = ov or cmap.get(f"{cat}|{sub}".lower()) or cmap.get(f"{cat}|*".lower())
                if rec.get("sensitivity"):
                    stem = f"{date}private-{cid:04d}"          # neutral: no credential / medical / place words
                if rec.get("sensitivity") and not ov:
                    folder = private
                    status_, reason = "assigned", f"private: {rec['sensitivity']}"
                elif folder is None:
                    status_, reason = "unresolved", f"no folder for {cat} / {sub or '-'}"
                elif rec["uncertainty"] == "high" and not ov:
                    status_, reason = "unresolved", "high uncertainty: " + (rec.get("uncertainty_note") or "")
                else:
                    status_, reason = "assigned", "consolidation override" if ov else f"{cat} / {sub or '-'}"
            folder = rename(folder)
            ed = edits.get(cid)
            if ed is not None:                       # owner edits always win (and survive every regeneration)
                if ed["folder"]:
                    folder, status_ = rename(ed["folder"]), "assigned"
                    reason = f"owner: moved here (was {reason})"
                if ed["file_stem"]:
                    stem = ed["file_stem"]
            if status_ == "unresolved" and folder:
                reason = f"{reason} | suggested: {folder}"
            conn.execute("INSERT INTO external_assignments VALUES (?,?,?,?,?,?,?)",
                         (cid, version, folder if status_ == "assigned" else None, status_, reason, stem, now))
            counts[status_] = counts.get(status_, 0) + 1
        conn.execute("INSERT INTO settings(key,value_json) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET "
                     "value_json=excluded.value_json", (ACTIVE_KEY, json.dumps(version)))
    return {"version": version, **counts}


def set_destination(conn, content_ids: list[int], folder: str | None) -> int:
    """Owner: move images (individually or as a group) to ``folder``; None restores the proposal."""
    folder = clean_folder(folder) if folder is not None else None
    now = utcnow()
    with transaction(conn):
        for cid in content_ids:
            conn.execute("""INSERT INTO external_edits(content_id,folder,file_stem,updated_at) VALUES (?,?,NULL,?)
                            ON CONFLICT(content_id) DO UPDATE SET folder=excluded.folder,
                            updated_at=excluded.updated_at""", (cid, folder, now))
        conn.execute("DELETE FROM external_edits WHERE folder IS NULL AND file_stem IS NULL")
    return len(content_ids)


def set_name(conn, content_id: int, stem: str | None) -> None:
    """Owner: edit the proposed filename stem; None restores the proposal."""
    stem = clean_stem(stem) if stem is not None else None
    with transaction(conn):
        conn.execute("""INSERT INTO external_edits(content_id,folder,file_stem,updated_at) VALUES (?,NULL,?,?)
                        ON CONFLICT(content_id) DO UPDATE SET file_stem=excluded.file_stem,
                        updated_at=excluded.updated_at""", (content_id, stem, utcnow()))
        conn.execute("DELETE FROM external_edits WHERE folder IS NULL AND file_stem IS NULL")


def rename_folder(conn, old: str, new: str) -> dict:
    """Owner: rename (or merge) a folder and everything below it. Chained renames collapse (A->B, B->C = A->C)."""
    old, new = clean_folder(old), clean_folder(new)
    if old == new:
        return {"renamed": 0}
    if new.startswith(old + "/"):
        raise ValueError("a folder cannot be moved inside itself")
    now = utcnow()

    def moved(path):
        return new + path[len(old):] if path == old or path.startswith(old + "/") else path
    with transaction(conn):
        for frm, to in conn.execute("SELECT from_path, to_path FROM external_folder_renames").fetchall():
            if moved(to) != to:
                conn.execute("UPDATE external_folder_renames SET to_path=?, updated_at=? WHERE from_path=?",
                             (moved(to), now, frm))
        conn.execute("""INSERT INTO external_folder_renames VALUES (?,?,?) ON CONFLICT(from_path) DO UPDATE SET
                        to_path=excluded.to_path, updated_at=excluded.updated_at""", (old, new, now))
        n = 0
        for cid, folder in conn.execute("SELECT content_id, folder FROM external_edits WHERE folder IS NOT NULL"
                                        ).fetchall():
            if moved(folder) != folder:
                conn.execute("UPDATE external_edits SET folder=?, updated_at=? WHERE content_id=?",
                             (moved(folder), now, cid))
                n += 1
    return {"renamed": 1, "owner_edits_moved": n}


def regenerate(conn, data_dir: Path, settings, *, dest_root: str | None = None) -> dict:
    """Re-apply taxonomy + owner edits and refresh the dry-run copy plan (older AI plans become 'superseded' and
    can no longer be executed). Uses only stored intelligence: never calls a vision provider."""
    from ..api.schemas import ExportRequest
    from ..export.service import plan_export
    counts = assign(conn, data_dir)
    last = conn.execute("SELECT dest_root FROM exports WHERE layout='ai_organized' ORDER BY id DESC LIMIT 1"
                        ).fetchone()
    dest = dest_root or (last[0] if last else None)
    out = {"assignment": counts, "plan": None}
    if dest:
        eid = plan_export(conn, ExportRequest(dest_root=dest, layout="ai_organized", template=counts["version"],
                                              dry_run=True), settings)
        with transaction(conn):
            conn.execute("""UPDATE exports SET state='superseded' WHERE layout='ai_organized' AND state='planned'
                            AND id<>? AND job_id IS NULL""", (eid,))
        out["plan"] = dict(conn.execute("""SELECT id, state, dry_run, dest_root, files_planned, bytes_planned,
                                         conflicts FROM exports WHERE id=?""", (eid,)).fetchone())
    return out


def destination(conn, content_id: int, version: str | None = None) -> tuple[str, str | None]:
    """(relative folder, file stem or None) for the 'ai_organized' layout (exports and managed archives)."""
    version = version or active_version(conn)
    row = conn.execute("SELECT folder, status, file_stem FROM external_assignments WHERE content_id=? AND "
                       "taxonomy_version=?", (content_id, version)).fetchone()
    if row is None:
        return "Needs Review/Not Analysed", None
    if row["status"] == "human":
        from .. import organization
        info = organization.resolve(conn, [content_id])[content_id]
        return info["rel_dir"] or "Needs Review", row["file_stem"]
    if row["status"] == "not_analysed":
        return "Needs Review/Not Analysed", row["file_stem"]
    if row["status"] != "assigned" or not row["folder"]:
        return "Needs Review/Unresolved", row["file_stem"]
    return row["folder"], row["file_stem"]


def digest_rows(conn):
    """Inputs of the 'ai_organized' layout, for managed-archive dirty tracking."""
    version = active_version(conn)
    yield ("version", version)
    yield from conn.execute("SELECT content_id, folder, status, file_stem FROM external_assignments "
                            "WHERE taxonomy_version=? ORDER BY content_id", (version,))


# ---------------------------------------------------------------------------------------------- review views

def exception_group(status_: str, reason: str | None, rec: dict | None) -> str | None:
    """Group label for an image that is not simply assigned (None = assigned)."""
    reason = reason or ""
    if status_ == "assigned":
        return None
    if status_ == "human":
        return "Existing human decision (kept)"
    if status_ == "not_analysed":
        if reason.startswith("protected"):
            return "Protected evaluation images (not sent, not analysed)"
        if reason.startswith("excluded by owner"):
            return "Kept private by owner (not sent)"
        return "Not analysed (copy or analysis failed)"
    if reason.startswith("high uncertainty") and rec:
        return f"Uncertain: {rec.get('category')}"
    if reason.startswith("no folder") and rec:
        return f"No folder yet: {rec.get('category')}"
    return "Unresolved"


def taxonomy(data_dir: Path) -> dict | None:
    path = work_dir(data_dir) / "taxonomy.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def review_rows(conn, data_dir: Path) -> list[dict]:
    """Every content in the manifest with its assignment, intelligence and duplicate context (bounded: one library)."""
    version = active_version(conn)
    recs = latest(conn)
    edits = {r["content_id"]: dict(r) for r in conn.execute("SELECT * FROM external_edits")}
    assigned = {}
    if version:
        for r in conn.execute("SELECT * FROM external_assignments WHERE taxonomy_version=?", (version,)):
            assigned[r["content_id"]] = dict(r)
    dups: dict[int, list[dict]] = {}
    for gid, cid, role, kind, st in conn.execute(
            "SELECT m.group_id, m.content_id, m.role, g.kind, g.status FROM dup_members m "
            "JOIN dup_groups g ON g.id=m.group_id"):
        dups.setdefault(cid, []).append({"group_id": gid, "role": role, "kind": kind, "status": st})
    fmt = dict(conn.execute("SELECT id, format FROM contents"))
    names = dict(conn.execute("SELECT content_id, name FROM files WHERE status<>'missing' GROUP BY content_id"))
    man = load_manifest(data_dir)
    out = []
    for key, it in man["items"].items():
        cid = int(key)
        a = assigned.get(cid, {})
        rec = recs.get(cid)
        st = a.get("status") or ("not_analysed" if rec is None else "unassigned")
        ext = Path(names.get(cid) or "").suffix.lower() or (".jpg" if fmt.get(cid) == "jpeg" else f".{fmt.get(cid)}")
        stem = a.get("file_stem")
        out.append({
            "content_id": cid, "thumb_url": f"/api/thumbs/{cid}", "analysis_status": it["status"],
            "status": st, "folder": a.get("folder"), "reason": a.get("reason") or it.get("reason"),
            "group": exception_group(st, a.get("reason") or it.get("reason"), rec) if st != "unassigned" else None,
            "file_name": (stem + ext) if stem else None, "file_stem": stem, "original_name": names.get(cid),
            "edited": {k: edits[cid][k] for k in ("folder", "file_stem") if edits.get(cid, {}).get(k)} or None,
            "duplicates": dups.get(cid, []),
            **({k: rec.get(k) for k in ("description", "primary_subject", "image_type", "category", "subcategory",
                                         "tags", "objects", "context", "alternatives", "uncertainty",
                                         "uncertainty_note", "sensitivity", "provider", "model",
                                         "prompt_version")} if rec else {}),
        })
    return out


def usage_summary(data_dir: Path) -> dict:
    path = work_dir(data_dir) / "usage.jsonl"
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []
    rows = list({(r["batch"], r.get("attempt", 1)): r for r in rows}.values())     # last entry per dispatch wins
    tok = sum(r.get("tokens") or 0 for r in rows)
    sec = sum(r.get("seconds") or 0 for r in rows)
    img = sum(r.get("images") or 0 for r in rows)
    return {"dispatches": len(rows), "tokens": tok, "agent_seconds": round(sec, 1), "images": img,
            "tokens_per_image": round(tok / img) if img else None,
            "images_per_agent_minute": round(img / (sec / 60), 1) if sec else None}
