"""User-managed garment taxonomy (v0.4.0 calibration enhancement). Lead-owned.

Garment types live in the library database (``garment_types``) instead of a hardcoded list:

* every enabled, non-merged type is one value of the hierarchy's ``garment_type`` attribute (ai/hierarchy.py),
  scored with SigLIP prompts from its explicit prompts or, when it has none, from its name and synonyms;
* types may have a parent garment category (``parent_key``); when no single type is confident the parent's
  aggregated score (its own + all descendants) may still decide the image at the category level;
* the key is stable: renaming changes ``name`` only, so labels, assignments and archive digests stay valid;
* merging rewrites labels and assignments to the target and keeps the source row (``merged_into``) so old
  references still resolve;
* per-image results are in ``content_garment_types``: ``source='user'`` rows come from confirmed labels and
  are never replaced by re-evaluation; ``source='auto'`` rows are rewritten on every evaluation.

Types marked ``shared`` are also written to an app-level registry (``garment-types.json`` next to
``libraries.json``); every library imports / updates shared types from it when the type list is loaded.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from threading import Lock

from ..db.database import transaction, utcnow

MAX_NAME = 60
MAX_SYNONYMS = 12
MAX_PROMPTS = 8
REGISTRY_FILE = "garment-types.json"
_registry_lock = Lock()

# (key, name, parent, synonyms, prompts). The first eight keys / prompts are the v0.4.0 built-in values, so
# existing labels and cached prompt embeddings stay valid.
DEFAULTS: list[tuple[str, str, str | None, list[str], list[str]]] = [
    ("tops", "Tops", None, ["top", "blouse", "shirt"], ["a top or blouse", "a casual shirt"]),
    ("layers", "Outerwear and layers", None, ["outerwear", "layering piece"],
     ["an open front layering piece worn over a top", "outerwear"]),
    ("one_pieces", "Dresses and one-pieces", None, ["one-piece"], ["a one-piece outfit"]),
    ("swim", "Swim and beachwear", None, ["beachwear"], ["swimwear or beachwear"]),
    ("tshirt", "T-shirt", "tops", ["tee", "t shirt"], ["a T-shirt", "a short sleeve t-shirt"]),
    ("hoodie", "Hoodie / sweatshirt / long sleeve", "tops", ["sweatshirt", "long sleeve", "crewneck"],
     ["a hoodie", "a sweatshirt", "a long sleeve shirt"]),
    ("tank", "Tank top", "tops", ["sleeveless top"], ["a tank top", "a sleeveless top"]),
    ("dress", "Dress / skirt", "one_pieces", ["skirt", "sundress"], ["a dress", "a skirt"]),
    ("bottoms", "Pants / shorts", None, ["pants", "shorts", "leggings", "joggers"],
     ["pants or joggers", "shorts", "leggings"]),
    ("jacket", "Jacket / denim", "layers", ["denim jacket", "jeans"], ["a jacket", "a denim jacket", "jeans"]),
    ("swimwear", "Swimwear", "swim", ["bikini", "swimsuit"], ["a bikini", "a swimsuit"]),
    ("accessory", "Accessory", None, ["socks", "hat", "bandana", "tote bag"],
     ["socks", "a hat or beanie", "a bandana or scarf", "a tote bag"]),
    ("kimono", "Kimono", "layers", ["kimono cardigan", "kimono robe"],
     ["a kimono style cardigan with wide sleeves", "an open front kimono jacket"]),
    ("cardigan", "Cardigan", "layers", ["knit cardigan"], ["a cardigan sweater", "an open front knit cardigan"]),
    ("duster", "Duster", "layers", ["duster cardigan", "long cardigan"],
     ["a long duster cardigan reaching the knees", "a long flowing open front duster"]),
    ("shrug", "Shrug", "layers", ["bolero"], ["a cropped shrug covering only the shoulders and arms",
                                              "a cropped bolero shrug"]),
    ("tunic", "Tunic", "tops", ["tunic top"], ["a long tunic top", "a loose tunic blouse"]),
    ("halter_top", "Halter Top", "tops", ["halter neck"], ["a halter top tied behind the neck",
                                                          "a halter neck top"]),
    ("camisole", "Camisole", "tops", ["cami", "spaghetti strap top"],
     ["a camisole with thin spaghetti straps", "a cami top"]),
    ("romper", "Romper", "one_pieces", ["playsuit"], ["a romper, a one-piece outfit with shorts", "a playsuit"]),
    ("jumpsuit", "Jumpsuit", "one_pieces", ["overalls"], ["a jumpsuit, a one-piece outfit with long pants",
                                                         "a one-piece jumpsuit"]),
    ("swim_coverup", "Swimwear Cover-up", "swim", ["cover-up", "beach cover up", "sarong"],
     ["a swimsuit cover-up", "a sheer beach cover-up worn over swimwear"]),
]
ORIGINAL_KEYS = ("tshirt", "hoodie", "tank", "dress", "bottoms", "jacket", "swimwear", "accessory")


class GarmentError(ValueError):
    """Invalid garment type request (HTTP 422)."""


# ----------------------------------------------------------------------------- helpers
def _clean_text(value, what: str, limit: int = MAX_NAME) -> str:
    if not isinstance(value, str):
        raise GarmentError(f"{what} must be text")
    text = " ".join(value.split())
    if not text or len(text) > limit or any(ord(c) < 32 for c in text):
        raise GarmentError(f"{what} must be 1-{limit} printable characters")
    return text


def _clean_list(values, what: str, limit: int, item_limit: int = 120) -> list[str]:
    out: list[str] = []
    for v in values or []:
        t = _clean_text(v, what, item_limit)
        if t.casefold() not in {x.casefold() for x in out}:
            out.append(t)
    if len(out) > limit:
        raise GarmentError(f"At most {limit} {what.lower()} values")
    return out


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
    return s[:40] or "type"


def derived_prompts(name: str, synonyms: list[str]) -> list[str]:
    """SigLIP prompts for a type without explicit prompts: its name and first synonyms as a garment phrase."""
    out = []
    for term in [name, *synonyms[:3]]:
        t = term.strip().lower()
        if not t:
            continue
        plural = t.endswith("s") and not t.endswith("ss")
        out.append(f"a photo of {t}" if plural else f"a photo of {'an' if t[0] in 'aeiou' else 'a'} {t}")
    return list(dict.fromkeys(out))


def _row(r) -> dict:
    d = dict(r)
    d["synonyms"] = json.loads(d.pop("synonyms_json") or "[]")
    d["prompts"] = json.loads(d.pop("prompts_json") or "[]")
    for k in ("builtin", "enabled", "shared"):
        d[k] = bool(d[k])
    return d


def ensure_defaults(conn) -> None:
    """Seed the default types once per library (deleted / renamed defaults are not re-created)."""
    if conn.execute("SELECT 1 FROM settings WHERE key='garment_types_seeded'").fetchone():
        return
    now = utcnow()
    with transaction(conn):
        conn.executemany(
            """INSERT OR IGNORE INTO garment_types(key,name,parent_key,synonyms_json,prompts_json,builtin,enabled,
                                                   shared,created_at,updated_at) VALUES (?,?,?,?,?,1,1,0,?,?)""",
            [(k, n, p, json.dumps(s), json.dumps(pr), now, now) for k, n, p, s, pr in DEFAULTS])
        conn.execute("INSERT OR REPLACE INTO settings(key,value_json) VALUES ('garment_types_seeded','true')")


def all_types(conn) -> list[dict]:
    ensure_defaults(conn)
    return [_row(r) for r in conn.execute(
        "SELECT key,name,parent_key,synonyms_json,prompts_json,builtin,enabled,shared,merged_into FROM garment_types "
        "ORDER BY id")]


def active(conn) -> list[dict]:
    """Scored types (enabled, not merged) in a stable order, each with its effective prompts."""
    out = []
    for t in all_types(conn):
        if t["enabled"] and not t["merged_into"]:
            t["effective_prompts"] = t["prompts"] or derived_prompts(t["name"], t["synonyms"])
            out.append(t)
    return out


def parents(conn) -> dict[str, str | None]:
    """{key: parent key} for every non-merged type (disabled parents still group their children)."""
    return {t["key"]: t["parent_key"] for t in all_types(conn) if not t["merged_into"]}


def ancestors(key: str | None, parent_map: dict[str, str | None]) -> list[str]:
    out, seen = [], set()
    cur = parent_map.get(key) if key else None
    while cur and cur not in seen:
        out.append(cur)
        seen.add(cur)
        cur = parent_map.get(cur)
    return out


def descendants(key: str, parent_map: dict[str, str | None]) -> set[str]:
    return {k for k in parent_map if key in ancestors(k, parent_map)}


def resolve_key(conn, key: str | None) -> str | None:
    """Follow merges; None when the key is unknown."""
    seen = set()
    while key and key not in seen:
        seen.add(key)
        row = conn.execute("SELECT merged_into FROM garment_types WHERE key=?", (key,)).fetchone()
        if row is None:
            return None
        if not row[0]:
            return key
        key = row[0]
    return None


def names(conn) -> dict[str, str]:
    return {t["key"]: t["name"] for t in all_types(conn)}


def digest(conn) -> str:
    """Changes whenever anything that affects scoring changes (types, prompts, parents)."""
    payload = [(t["key"], t["parent_key"], t["effective_prompts"]) for t in active(conn)]
    return hashlib.sha1(json.dumps(payload).encode()).hexdigest()[:12]


def garment_names_for(conn, content_ids) -> dict[int, str]:
    """{content_id: garment type name} (manual or automatic) - archive folders and filenames."""
    ids = [int(i) for i in content_ids]
    if not ids:
        return {}
    return {r[0]: r[1] for r in conn.execute(
        """SELECT g.content_id, t.name FROM content_garment_types g JOIN garment_types t ON t.key=g.type_key
           WHERE g.content_id IN (SELECT value FROM json_each(?))""", (json.dumps(ids),))}


# ----------------------------------------------------------------------------- management
def _get(conn, key: str) -> dict:
    row = conn.execute("SELECT key,name,parent_key,synonyms_json,prompts_json,builtin,enabled,shared,merged_into "
                       "FROM garment_types WHERE key=?", (key,)).fetchone()
    if row is None:
        raise KeyError(key)
    return _row(row)


def _check_name(conn, name: str, own_key: str | None = None) -> None:
    for k, n in conn.execute("SELECT key,name FROM garment_types WHERE merged_into IS NULL"):
        if k != own_key and n.casefold() == name.casefold():
            raise GarmentError(f'A garment type named "{n}" already exists')


def _check_parent(conn, key: str | None, parent: str | None) -> str | None:
    if parent in (None, ""):
        return None
    row = conn.execute("SELECT merged_into FROM garment_types WHERE key=?", (parent,)).fetchone()
    if row is None or row[0]:
        raise GarmentError("Unknown parent garment category")
    if key is not None:
        pm = parents(conn)
        if parent == key or key in ancestors(parent, pm):
            raise GarmentError("A garment type cannot be its own parent or descendant")
    return parent


def create(conn, name: str, *, parent_key: str | None = None, synonyms=None, prompts=None,
           shared: bool = False) -> dict:
    ensure_defaults(conn)
    name = _clean_text(name, "Name")
    _check_name(conn, name)
    parent_key = _check_parent(conn, None, parent_key)
    syn = _clean_list(synonyms, "Synonyms", MAX_SYNONYMS, MAX_NAME)
    pr = _clean_list(prompts, "Prompts", MAX_PROMPTS)
    base = key = slug(name)
    n = 2
    while conn.execute("SELECT 1 FROM garment_types WHERE key=?", (key,)).fetchone():
        key = f"{base}_{n}"
        n += 1
    now = utcnow()
    with transaction(conn):
        conn.execute("""INSERT INTO garment_types(key,name,parent_key,synonyms_json,prompts_json,builtin,enabled,shared,
                                                  created_at,updated_at) VALUES (?,?,?,?,?,0,1,?,?,?)""",
                     (key, name, parent_key, json.dumps(syn), json.dumps(pr), int(bool(shared)), now, now))
    return _get(conn, key)


def update(conn, key: str, *, name=None, parent_key=..., synonyms=None, prompts=None, enabled=None,
           shared=None) -> dict:
    cur = _get(conn, key)
    if cur["merged_into"]:
        raise GarmentError("This type was merged; edit the type it was merged into")
    sets, args = [], []
    if name is not None:
        name = _clean_text(name, "Name")
        _check_name(conn, name, key)
        sets.append("name=?"), args.append(name)
    if parent_key is not ...:
        sets.append("parent_key=?"), args.append(_check_parent(conn, key, parent_key))
    if synonyms is not None:
        sets.append("synonyms_json=?"), args.append(json.dumps(_clean_list(synonyms, "Synonyms", MAX_SYNONYMS, MAX_NAME)))
    if prompts is not None:
        sets.append("prompts_json=?"), args.append(json.dumps(_clean_list(prompts, "Prompts", MAX_PROMPTS)))
    if enabled is not None:
        sets.append("enabled=?"), args.append(int(bool(enabled)))
    if shared is not None:
        sets.append("shared=?"), args.append(int(bool(shared)))
    if sets:
        with transaction(conn):
            conn.execute(f"UPDATE garment_types SET {', '.join(sets)}, updated_at=? WHERE key=?", (*args, utcnow(), key))
    return _get(conn, key)


def _relabel(conn, source: str, target: str | None) -> None:
    """Rewrite calibration labels (garment_type) from source to target (None = drop the value)."""
    for cid, raw in conn.execute("SELECT content_id,label_json FROM calibration_items WHERE label_json LIKE ?",
                                 (f'%"{source}"%',)).fetchall():
        label = json.loads(raw)
        if label.get("garment_type") != source:
            continue
        if target:
            label["garment_type"] = target
        else:
            label.pop("garment_type")
        conn.execute("UPDATE calibration_items SET label_json=?, updated_at=? WHERE content_id=?",
                     (json.dumps(label) if label else None, utcnow(), cid))


def merge(conn, source: str, target: str) -> dict:
    """Merge ``source`` into ``target``: labels and per-image assignments move to the target, the source's
    name and synonyms become target synonyms, its children move to the target (or, when the target is one of
    them, to the source's parent). The source row is kept (merged_into) so old references resolve."""
    src, dst = _get(conn, source), _get(conn, target)
    if source == target:
        raise GarmentError("Choose a different type to merge into")
    if src["merged_into"] or dst["merged_into"]:
        raise GarmentError("Merged types cannot be merged again")
    syn = _clean_list([*dst["synonyms"], src["name"], *src["synonyms"]], "Synonyms", 10 ** 6, MAX_NAME)
    syn = [s for s in syn if s.casefold() != dst["name"].casefold()][:MAX_SYNONYMS * 2]
    now = utcnow()
    pm = parents(conn)
    with transaction(conn):
        new_parent = dst["parent_key"]
        if new_parent == source or source in ancestors(target, pm):
            new_parent = src["parent_key"]                     # target was below the source
        conn.execute("UPDATE garment_types SET parent_key=?, synonyms_json=?, updated_at=? WHERE key=?",
                     (new_parent, json.dumps(syn), now, target))
        conn.execute("UPDATE garment_types SET parent_key=?, updated_at=? WHERE parent_key=? AND key<>?",
                     (target, now, source, target))
        conn.execute("UPDATE garment_types SET merged_into=?, enabled=0, updated_at=? WHERE key=?", (target, now, source))
        conn.execute("UPDATE garment_types SET merged_into=?, updated_at=? WHERE merged_into=?", (target, now, source))
        conn.execute("UPDATE content_garment_types SET type_key=?, updated_at=? WHERE type_key=?", (target, now, source))
        _relabel(conn, source, target)
    return _get(conn, target)


def delete(conn, key: str) -> None:
    """Delete a custom type that nobody has confirmed (otherwise merge it); children move to its parent."""
    t = _get(conn, key)
    if t["builtin"]:
        raise GarmentError("Default types cannot be deleted; disable or rename them instead")
    used = conn.execute("SELECT count(*) FROM content_garment_types WHERE type_key=? AND source='user'", (key,)).fetchone()[0]
    labelled = sum(1 for (raw,) in conn.execute("SELECT label_json FROM calibration_items WHERE label_json LIKE ?",
                                                (f'%"{key}"%',)) if json.loads(raw).get("garment_type") == key)
    if used or labelled:
        raise GarmentError(f"{max(used, labelled)} confirmed label(s) use this type; merge it into another type instead")
    with transaction(conn):
        conn.execute("UPDATE garment_types SET parent_key=?, updated_at=? WHERE parent_key=?", (t["parent_key"], utcnow(), key))
        conn.execute("DELETE FROM content_garment_types WHERE type_key=?", (key,))
        conn.execute("DELETE FROM garment_types WHERE key=? OR merged_into=?", (key, key))


def usage(conn) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for k, src, n in conn.execute("SELECT type_key, source, count(*) FROM content_garment_types GROUP BY 1,2"):
        out.setdefault(k, {"auto": 0, "user": 0})[src] = n
    return out


def listing(conn) -> list[dict]:
    """Types in tree order (parents before children) with depth and usage counts."""
    types = [t for t in all_types(conn) if not t["merged_into"]]
    use = usage(conn)
    by_parent: dict[str | None, list[dict]] = {}
    keys = {t["key"] for t in types}
    for t in types:
        by_parent.setdefault(t["parent_key"] if t["parent_key"] in keys else None, []).append(t)
    out: list[dict] = []

    def walk(parent, depth, seen):
        for t in sorted(by_parent.get(parent, []), key=lambda x: x["name"].casefold()):
            if t["key"] in seen:
                continue
            t.update(depth=depth, images=use.get(t["key"], {"auto": 0, "user": 0}),
                     effective_prompts=t["prompts"] or derived_prompts(t["name"], t["synonyms"]),
                     has_children=bool(by_parent.get(t["key"])))
            out.append(t)
            walk(t["key"], depth + 1, seen | {t["key"]})
    walk(None, 0, frozenset())
    return out


# ----------------------------------------------------------------------------- shared registry
def registry_path(app_dir) -> Path:
    return Path(app_dir) / REGISTRY_FILE


def read_registry(app_dir) -> list[dict]:
    path = registry_path(app_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [d for d in data.get("types", []) if isinstance(d, dict) and isinstance(d.get("key"), str)] \
        if isinstance(data, dict) else []


def _write_registry(app_dir, types: list[dict]) -> None:
    from ..export.paths import guarded_directory
    app_dir = Path(app_dir)
    with guarded_directory(app_dir, create=True):
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=app_dir, prefix=".garment-types-",
                                         suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            try:
                json.dump({"version": 1, "types": types}, stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(temp, registry_path(app_dir))
            finally:
                stream.close()
                temp.unlink(missing_ok=True)


def publish(conn, app_dir) -> int:
    """Write this library's shared types into the registry (other libraries' entries are kept; an entry of
    this library that is no longer shared is removed only when this library published it)."""
    mine = {t["key"]: t for t in all_types(conn) if t["shared"] and not t["merged_into"]}
    unshared = {t["key"] for t in all_types(conn) if not t["shared"] or t["merged_into"]}
    with _registry_lock:
        current = read_registry(app_dir)
        kept = [d for d in current if d["key"] not in mine and d["key"] not in unshared]
        entries = [{"key": t["key"], "name": t["name"], "parent_key": t["parent_key"],    # dropped on import when absent there
                    "synonyms": t["synonyms"], "prompts": t["prompts"]} for t in mine.values()]
        strip = lambda ds: sorted((json.dumps({k: v for k, v in d.items() if k != "updated_at"}, sort_keys=True)
                                   for d in ds))
        if strip(kept + entries) != strip(current):            # write only when the shared set changes
            _write_registry(app_dir, kept + [{**e, "updated_at": utcnow()} for e in entries])
    return len(entries)


def import_shared(conn, app_dir) -> int:
    """Create or update this library's copies of shared types (by key). Local unshared types with the same
    key are left alone. Returns the number of types created or changed."""
    entries = read_registry(app_dir)
    if not entries:
        return 0
    ensure_defaults(conn)
    now = utcnow()
    changed = 0
    with transaction(conn):
        for d in entries:
            try:
                name = _clean_text(d.get("name"), "Name")
                syn = _clean_list(d.get("synonyms"), "Synonyms", MAX_SYNONYMS, MAX_NAME)
                pr = _clean_list(d.get("prompts"), "Prompts", MAX_PROMPTS)
            except GarmentError:
                continue
            row = conn.execute("SELECT shared,name,synonyms_json,prompts_json,parent_key,merged_into FROM garment_types "
                               "WHERE key=?", (d["key"],)).fetchone()
            parent = d.get("parent_key")
            if parent and not conn.execute("SELECT 1 FROM garment_types WHERE key=?", (parent,)).fetchone():
                parent = None
            if row is None:
                if conn.execute("SELECT 1 FROM garment_types WHERE merged_into IS NULL AND lower(name)=lower(?)",
                                (name,)).fetchone():
                    continue                                   # a local type already has that name
                conn.execute("""INSERT INTO garment_types(key,name,parent_key,synonyms_json,prompts_json,builtin,enabled,
                                    shared,created_at,updated_at) VALUES (?,?,?,?,?,0,1,1,?,?)""",
                             (d["key"], name, parent, json.dumps(syn), json.dumps(pr), now, now))
                changed += 1
            elif row["shared"] and not row["merged_into"] and (
                    row["name"], json.loads(row["synonyms_json"]), json.loads(row["prompts_json"]), row["parent_key"]) \
                    != (name, syn, pr, parent):
                conn.execute("""UPDATE garment_types SET name=?,synonyms_json=?,prompts_json=?,parent_key=?,updated_at=?
                                WHERE key=?""", (name, json.dumps(syn), json.dumps(pr), parent, now, d["key"]))
                changed += 1
    return changed


__all__ = ["DEFAULTS", "GarmentError", "active", "all_types", "create", "update", "merge", "delete", "listing",
           "parents", "ancestors", "descendants", "resolve_key", "digest", "garment_names_for", "publish",
           "import_shared", "read_registry"]
