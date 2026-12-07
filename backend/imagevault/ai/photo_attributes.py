"""User-configurable photography attributes (v0.4.0 calibration enhancement). Lead-owned.

Separates *who is in the picture* from *how it is photographed*:

* ``person_presence`` - no person / single / multiple / body part only (+ label-only "Uncertain"). Decided by
  the stored person detector and faces exactly like the hierarchy's person evidence; SigLIP only splits single
  from multiple when the detector cannot, and scores user-added values.
* ``framing``, ``focus``, ``view_angle``, ``presentation``, ``face`` - closed-set SigLIP attributes (softmax
  within the attribute, nudged by confirmed calibration examples). "Not applicable" framing / "Not visible"
  face take the no-person probability, so they never contradict person presence.
* custom attributes (key prefix ``x_``) and custom values of any attribute: scored from their prompts, or from
  prompts derived from the name and synonyms.

Values without prompts (``label_only``) are reviewer choices such as "Uncertain" that are never predicted and
never used as reference examples. Keys are stable (renaming changes ``name`` only); merging rewrites labels and
per-image rows and keeps the source row (``merged_into``) so old references still resolve.

Per-image results are in ``content_photo_attributes``: ``source='user'`` rows come from confirmed labels and
are never replaced by re-evaluation; ``source='auto'`` rows are rewritten on every evaluation.

These attributes describe the photograph. They never weaken person exclusions (garment-only categories still
exclude any reliable person evidence regardless of framing or face visibility), and a cropped model is not a
body / detail crop unless the *focus* is the body or a detail (see ``hierarchy.classify_one``).
"""
from __future__ import annotations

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
MAX_ATTRIBUTES = 24
MAX_VALUES = 40
REGISTRY_FILE = "photo-attributes.json"
_registry_lock = Lock()

PERSON_VALUES = ("garment_worn", "model", "body_feature")      # focus values that need a person
DETAIL_FOCUS = ("body_feature", "garment_detail")             # focus values that make a body / detail crop

# attribute: (key, name, description, optional, template, values)
# value: (key, name, synonyms, prompts)  - empty prompts = label-only
_V = tuple[str, str, list[str], list[str]]
DEFAULTS: list[tuple[str, str, str, bool, str, list[_V]]] = [
    ("person_presence", "Person presence", "Who is in the picture, independent of framing", False, "a photo of {}", [
        ("none", "No person", ["no people", "product only"],
         ["a product photo with no person", "clothing laid out with no people", "a scene with no people in it"]),
        ("single", "Single person", ["one person", "solo model"],
         ["a photo of one person", "a single model posing alone"]),
        ("multiple", "Multiple people", ["group", "two people", "couple"],
         ["a photo of two or more people", "a group of people together"]),
        ("body_part", "Body part only", ["hands", "legs", "feet"],
         ["a cropped photo showing only part of a body such as an arm, hand or leg",
          "a close-up of hands or feet with no face or torso"]),
        ("uncertain", "Uncertain", [], []),
    ]),
    ("framing", "Person framing", "How much of the person is inside the frame", True, "a {} photo of a person", [
        ("full_body", "Full body", ["head to toe", "full length"],
         ["a full body photo of a person from head to toe", "a full length fashion photo showing the outfit and shoes"]),
        ("three_quarter", "Three-quarter body", ["knee up"],
         ["a three-quarter length photo of a person from the head to the knees", "a photo of a model cropped at the knees"]),
        ("upper_body", "Upper body", ["waist up", "half body"],
         ["an upper body photo of a person from the waist up", "a waist up photo of a model"]),
        ("lower_body", "Lower body", ["waist down", "legs"],
         ["a photo of a person's lower body from the waist down, legs and feet", "a photo of a person's hips and legs only"]),
        ("cropped", "Cropped model / partial body", ["headless crop", "torso crop", "catalog crop"],
         ["a cropped fashion catalog photo of a model with the head cut off by the frame",
          "a photo of a model's torso wearing a garment, face out of frame"]),
        ("headshot", "Headshot / portrait", ["portrait", "head and shoulders"],
         ["a headshot portrait of a person's face", "a close portrait of a person's head and shoulders"]),
        ("close_up", "Close-up / body detail", ["macro", "detail"],
         ["an extreme close-up of part of a body", "a macro close-up of skin, a hand or a shoulder"]),
        ("not_applicable", "Not applicable", ["no person"], ["a photo with no person in it"]),
    ]),
    ("focus", "Photographic focus", "What the photograph is about", True, "a photo focused on {}", [
        ("garment_worn", "Garment being worn", ["on model", "fit"],
         ["a fashion photo focused on the garment a model is wearing", "a catalog photo showing how a shirt fits on a person"]),
        ("model", "Model appearance or pose", ["pose", "beauty"],
         ["a portrait focused on a person's face, hair and pose", "a photo of a model posing, about the person not the clothes"]),
        ("garment_detail", "Garment or fabric detail", ["fabric", "texture", "dye detail"],
         ["a close-up of fabric texture and dye pattern", "a detail shot of a garment's print, seam or fabric"]),
        ("body_feature", "Body part or physical feature", ["tattoo", "hands", "skin"],
         ["a close-up photo of a body part such as hands, legs, feet or a tattoo",
          "a photo focused on a person's skin or body, not on clothing"]),
        ("lifestyle", "Lifestyle or environment", ["scenery", "setting"],
         ["a lifestyle photo of people in a real-world environment", "a scenic photo where the setting is the subject"]),
        ("product", "Standalone product", ["product shot", "packshot"],
         ["a product photo of a garment with no person", "a single item of clothing presented on its own"]),
    ]),
    ("view_angle", "View angle", "Direction the subject is photographed from", True, "a photo taken from the {}", [
        ("front", "Front", ["front view"], ["a photo taken from the front, facing the camera", "the front view of a garment"]),
        ("back", "Back", ["back view", "rear"], ["a photo taken from behind showing the back", "the back view of a shirt"]),
        ("side", "Side", ["profile", "side view"], ["a side profile view", "a photo taken from the side"]),
        ("three_quarter_front", "Three-quarter front", ["angled front"],
         ["a three-quarter front view, turned slightly to the side", "a person angled partly toward the camera"]),
        ("three_quarter_back", "Three-quarter back", ["over the shoulder"],
         ["a three-quarter back view, looking over the shoulder", "a person turned partly away from the camera"]),
        ("overhead", "Overhead", ["top-down", "bird's eye"],
         ["a photo taken from directly above, top-down view", "an overhead shot looking straight down"]),
        ("other", "Other / uncertain", [], []),
    ]),
    ("presentation", "Garment presentation", "How the garment is shown", True, "a garment shown {}", [
        ("flat_lay", "Flat lay", ["laid flat"], ["a garment laid flat on a surface, flat lay",
                                                 "a flat lay of clothing photographed from above"]),
        ("hanging", "Hanging", ["on hanger", "on rack"], ["a garment hanging on a hanger",
                                                          "clothing hanging on a rack or wall"]),
        ("worn", "Worn", ["on body", "on model"], ["a garment worn by a person", "a person wearing the clothing"]),
        ("mannequin", "Mannequin", ["dress form"], ["a garment displayed on a mannequin", "clothing on a dress form"]),
        ("ghost_mannequin", "Ghost mannequin", ["invisible mannequin", "hollow man"],
         ["a ghost mannequin product photo, a garment shaped as if worn with no visible body",
          "an invisible mannequin product shot of a shirt"]),
        ("folded", "Folded", ["stacked"], ["a folded garment", "a stack of folded shirts"]),
        ("other", "Other", [], []),
    ]),
    ("face", "Face visibility", "Whether a face can be seen", True, "a photo where the face is {}", [
        ("full", "Fully visible", ["face visible"], ["a photo where a person's whole face is clearly visible",
                                                     "a person looking at the camera, face fully visible"]),
        ("partial", "Partially visible", ["half face", "cropped face"],
         ["a person's face partly hidden, cropped or turned away", "a photo showing only part of a face, such as the chin or mouth"]),
        ("not_visible", "Not visible", ["faceless", "no face"],
         ["a photo with no face visible", "a person seen with the head out of frame or from behind"]),
    ]),
]
BUILTIN_KEYS = tuple(a[0] for a in DEFAULTS)
INTERNAL_KEYS = ("person", "person_split", "person_probe", "garment", "garment_type", "dye", "composition",
                 "graphic_type", "node", "note")


class AttributeError_(ValueError):
    """Invalid photo attribute request (HTTP 422)."""


# ----------------------------------------------------------------------------- helpers
def _clean_text(value, what: str, limit: int = MAX_NAME) -> str:
    if not isinstance(value, str):
        raise AttributeError_(f"{what} must be text")
    text = " ".join(value.split())
    if not text or len(text) > limit or any(ord(c) < 32 for c in text):
        raise AttributeError_(f"{what} must be 1-{limit} printable characters")
    return text


def _clean_list(values, what: str, limit: int, item_limit: int = 120) -> list[str]:
    out: list[str] = []
    for v in values or []:
        t = _clean_text(v, what, item_limit)
        if t.casefold() not in {x.casefold() for x in out}:
            out.append(t)
    if len(out) > limit:
        raise AttributeError_(f"At most {limit} {what.lower()} values")
    return out


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")[:40] or "value"


def derived_prompts(template: str | None, name: str, synonyms: list[str]) -> list[str]:
    tpl = template if template and "{}" in template else "a photo of {}"
    return list(dict.fromkeys(tpl.replace("{}", t.strip().lower()) for t in [name, *synonyms[:3]] if t.strip()))


def ensure_defaults(conn) -> None:
    """Seed the built-in attributes once per library, then migrate existing person labels once."""
    if not conn.execute("SELECT 1 FROM settings WHERE key='photo_attributes_seeded'").fetchone():
        now = utcnow()
        with transaction(conn):
            for pos, (key, name, desc, optional, tpl, values) in enumerate(DEFAULTS):
                conn.execute("""INSERT OR IGNORE INTO photo_attributes(key,name,description,position,optional,template,
                                    builtin,enabled,shared,created_at,updated_at) VALUES (?,?,?,?,?,?,1,1,0,?,?)""",
                             (key, name, desc, pos, int(optional), tpl, now, now))
                conn.executemany(
                    """INSERT OR IGNORE INTO photo_attribute_values(attribute_key,key,name,synonyms_json,prompts_json,
                           label_only,position,builtin,enabled,created_at,updated_at) VALUES (?,?,?,?,?,?,?,1,1,?,?)""",
                    [(key, vk, vn, json.dumps(syn), json.dumps(pr), int(not pr), i, now, now)
                     for i, (vk, vn, syn, pr) in enumerate(values)])
            conn.execute("INSERT OR REPLACE INTO settings(key,value_json) VALUES ('photo_attributes_seeded','true')")
    if not conn.execute("SELECT 1 FROM settings WHERE key='photo_attributes_label_migration'").fetchone():
        migrate_person_labels(conn)


# Legacy ``person`` label -> new attributes. Only what the old label states is carried over: "Whole person /
# model" does not say whether one or several people are visible, nor how they are framed, so it adds nothing
# (the legacy value is kept and still teaches the whole-person / body-part split).
_LEGACY = {"none": {"person_presence": "none", "framing": "not_applicable"},
           "body_part": {"person_presence": "body_part"},
           "person": {}}


def migrate_person_labels(conn) -> dict:
    now = utcnow()
    report = {"labels": 0, "migrated": 0, "kept_legacy_only": 0}
    with transaction(conn):
        rows = conn.execute("SELECT content_id, label_json, status FROM calibration_items "
                            "WHERE label_json IS NOT NULL").fetchall()
        for cid, raw, status in rows:
            label = json.loads(raw)
            legacy = label.get("person")
            if legacy is None:
                continue
            report["labels"] += 1
            add = {k: v for k, v in _LEGACY.get(legacy, {}).items() if k not in label}
            if not add:
                report["kept_legacy_only"] += 1
                continue
            label.update(add)
            conn.execute("UPDATE calibration_items SET label_json=? WHERE content_id=?", (json.dumps(label), cid))
            if status == "confirmed":
                sync_manual(conn, cid, label, now)
            report["migrated"] += 1
        conn.execute("INSERT OR REPLACE INTO settings(key,value_json) VALUES ('photo_attributes_label_migration',?)",
                     (json.dumps({**report, "at": now}),))
    return report


def _value_row(r) -> dict:
    d = dict(r)
    d["synonyms"] = json.loads(d.pop("synonyms_json") or "[]")
    d["prompts"] = json.loads(d.pop("prompts_json") or "[]")
    for k in ("builtin", "enabled", "label_only"):
        d[k] = bool(d[k])
    return d


def all_attributes(conn) -> list[dict]:
    """Every attribute (enabled or not) with every value (merged ones included), in display order."""
    ensure_defaults(conn)
    vals: dict[str, list] = {}
    for r in conn.execute("SELECT * FROM photo_attribute_values ORDER BY attribute_key, position, rowid"):
        vals.setdefault(r["attribute_key"], []).append(_value_row(r))
    out = []
    for r in conn.execute("SELECT * FROM photo_attributes ORDER BY position, rowid"):
        a = dict(r)
        for k in ("builtin", "enabled", "shared", "optional"):
            a[k] = bool(a[k])
        a["values"] = vals.get(a["key"], [])
        for v in a["values"]:
            v["effective_prompts"] = [] if v["label_only"] else (v["prompts"] or derived_prompts(a["template"], v["name"], v["synonyms"]))
        out.append(a)
    return out


def active(conn) -> list[dict]:
    """Enabled attributes with their enabled, non-merged values."""
    return [{**a, "values": [v for v in a["values"] if v["enabled"] and not v["merged_into"]]}
            for a in all_attributes(conn) if a["enabled"]]


def scored(conn) -> dict[str, list[tuple[str, str, list[str]]]]:
    """Hierarchy attribute definitions: {attribute: [(value, name, prompts)]} for values that can be predicted
    (an attribute needs two such values to say anything)."""
    out = {}
    for a in active(conn):
        vals = [(v["key"], v["name"], v["effective_prompts"]) for v in a["values"] if v["effective_prompts"]]
        if len(vals) >= 2:
            out[a["key"]] = vals
    return out


def label_values(conn) -> dict[str, list[str]]:
    """{attribute: values a reviewer may choose (label-only ones included)}."""
    return {a["key"]: [v["key"] for v in a["values"]] for a in active(conn)}


def label_only(conn) -> set[tuple[str, str]]:
    return {(a["key"], v["key"]) for a in all_attributes(conn) for v in a["values"] if v["label_only"]}


def resolve_value(conn, attr: str, value: str) -> str | None:
    seen = set()
    while value and value not in seen:
        seen.add(value)
        row = conn.execute("SELECT merged_into, enabled FROM photo_attribute_values WHERE attribute_key=? AND key=?",
                           (attr, value)).fetchone()
        if row is None:
            return None
        if not row[0]:
            return value
        value = row[0]
    return None


def clean_label_values(conn, label: dict) -> dict:
    """Validate the photo attribute part of a calibration label -> {attribute: value key}."""
    allowed = label_values(conn)
    out = {}
    for k, v in label.items():
        if k in INTERNAL_KEYS or v in (None, "", "unsure"):
            continue
        if k not in allowed:
            if conn.execute("SELECT 1 FROM photo_attributes WHERE key=?", (k,)).fetchone():
                continue                       # a disabled attribute: its old label value is simply not stored
            raise AttributeError_(f"Unknown attribute {k!r}")
        key = resolve_value(conn, k, v) if isinstance(v, str) else None
        if key is None or key not in allowed[k]:
            raise AttributeError_(f"{k} must be one of {allowed[k]} or unsure")
        out[k] = key
    return out


def legacy_person(presence: str | None) -> str | None:
    """The legacy whole-person / body-part label implied by a person presence value (None = no implication)."""
    return {"single": "person", "multiple": "person", "body_part": "body_part", "none": "none"}.get(presence or "")


# ----------------------------------------------------------------------------- evidence (pure)
def evidence_adjust(d: dict[str, dict[str, float]], *, present: float, body_share: float, n_people: int,
                    faces: int) -> dict[str, dict[str, float]]:
    """Combine SigLIP attribute distributions with the detector / face evidence the hierarchy already uses.
    ``present`` is the hierarchy's person probability (unchanged here, so person exclusions are unaffected)."""
    out = {k: dict(v) for k, v in d.items()}
    pp = out.get("person_presence")
    if pp:
        base = {"none", "single", "multiple", "body_part"}
        rest = 1.0 - sum(p for v, p in pp.items() if v not in base)       # user-added presence values keep their share
        if n_people >= 2:
            multi = 0.9
        elif n_people == 1:
            multi = 0.15
        else:
            s, m = pp.get("single", 0.0), pp.get("multiple", 0.0)
            multi = m / (s + m) if s + m > 0 else 0.5
        whole = present * (1 - body_share)
        ev = {"none": 1 - present, "body_part": present * body_share, "single": whole * (1 - multi),
              "multiple": whole * multi}
        out["person_presence"] = _norm({v: (ev[v] * rest if v in ev else p) for v, p in pp.items()})
    fr = out.get("framing")
    if fr and "not_applicable" in fr:
        others = {v: p for v, p in fr.items() if v != "not_applicable"}
        s = sum(others.values()) or 1.0
        out["framing"] = {**{v: present * p / s for v, p in others.items()}, "not_applicable": 1 - present}
    fc = out.get("face")
    if fc and "not_visible" in fc:
        vis = {v: p for v, p in fc.items() if v != "not_visible"}
        if faces > 0:
            vmass = 0.95
        else:
            if "full" in vis:
                vis["full"] *= 0.5                       # no face detected: a fully visible face is less likely
            sv = sum(vis.values())
            vmass = present * (sv / (sv + fc["not_visible"]) if sv + fc["not_visible"] > 0 else 0.0)
        s = sum(vis.values()) or 1.0
        out["face"] = {**{v: vmass * p / s for v, p in vis.items()}, "not_visible": 1 - vmass}
    fo = out.get("focus")
    if fo:
        out["focus"] = _norm({v: p * (present if v in PERSON_VALUES else 1.0) for v, p in fo.items()})
    return out


def _norm(d: dict[str, float]) -> dict[str, float]:
    s = sum(d.values())
    return {k: v / s for k, v in d.items()} if s > 0 else d


# ----------------------------------------------------------------------------- per-image rows
def decided(result_attrs: dict, keys) -> dict[str, tuple[str, float]]:
    """{attribute: (value, confidence)} for confident values (same threshold as the hierarchy display)."""
    from .hierarchy import ATTR_DECIDED
    out = {}
    garment = (result_attrs.get("garment") or {}).get("yes", 1.0)
    for k in keys:
        d = result_attrs.get(k)
        if not d or (k == "presentation" and garment < 0.5):
            continue
        v = max(d, key=d.get)
        if d[v] >= ATTR_DECIDED:
            out[k] = (v, round(float(d[v]), 4))
    return out


def write_auto(conn, ids: list[int], results: list[dict], keys, now: str, suppress=frozenset()) -> None:
    """Replace this chunk's automatic rows (user rows are kept). ``suppress`` = (content_id, attribute) pairs a
    reviewer marked unknown / not applicable: no automatic value is stored for them."""
    js = json.dumps(ids)
    conn.execute("DELETE FROM content_photo_attributes WHERE source='auto' "
                 "AND content_id IN (SELECT value FROM json_each(?))", (js,))
    conn.executemany("""INSERT INTO content_photo_attributes(content_id,attribute_key,value_key,source,confidence,
                        updated_at) VALUES (?,?,?,'auto',?,?) ON CONFLICT(content_id,attribute_key) DO NOTHING""",
                     [(cid, a, v, c, now) for cid, r in zip(ids, results)
                      for a, (v, c) in decided(r["attributes"], keys).items() if (cid, a) not in suppress])


def sync_manual(conn, cid: int, label: dict | None, now: str, suppress=frozenset()) -> None:
    """Confirmed attribute labels are manual rows; attributes without a label fall back to the stored automatic
    decision of the last evaluation."""
    keys = [r[0] for r in conn.execute("SELECT key FROM photo_attributes")]
    conn.execute("DELETE FROM content_photo_attributes WHERE content_id=? AND source='user'", (cid,))
    label = label or {}
    conn.executemany("""INSERT INTO content_photo_attributes(content_id,attribute_key,value_key,source,confidence,
                        updated_at) VALUES (?,?,?,'user',NULL,?) ON CONFLICT(content_id,attribute_key) DO UPDATE SET
                        value_key=excluded.value_key, source='user', confidence=NULL, updated_at=excluded.updated_at""",
                     [(cid, k, label[k], now) for k in keys if label.get(k)])
    if suppress:
        conn.execute("DELETE FROM content_photo_attributes WHERE content_id=? AND attribute_key IN "
                     "(SELECT value FROM json_each(?))", (cid, json.dumps(sorted(suppress))))
    missing = [k for k in keys if not label.get(k) and k not in suppress]
    row = conn.execute("SELECT json_extract(result_json,'$.attributes') FROM hierarchy_results WHERE content_id=?",
                       (cid,)).fetchone()
    if missing and row and row[0]:
        conn.executemany("""INSERT INTO content_photo_attributes(content_id,attribute_key,value_key,source,confidence,
                            updated_at) VALUES (?,?,?,'auto',?,?) ON CONFLICT(content_id,attribute_key) DO NOTHING""",
                         [(cid, a, v, c, now) for a, (v, c) in decided(json.loads(row[0]), missing).items()])


def search_values(conn, q: str) -> list[tuple[str, str, str]]:
    """(attribute, value, name) whose name or a synonym appears as words in the query, e.g. "flat lay"."""
    text = " ".join(re.findall(r"[a-z0-9]+", (q or "").casefold()))
    if not text:
        return []
    out = []
    for a in active(conn):
        for v in a["values"]:
            if v["label_only"]:
                continue
            for term in [v["name"], *v["synonyms"]]:
                t = " ".join(re.findall(r"[a-z0-9]+", term.casefold()))
                if len(t) >= 4 and re.search(rf"(^| ){re.escape(t)}( |$)", text):
                    out.append((a["key"], v["key"], v["name"]))
                    break
    return out


# ----------------------------------------------------------------------------- management
def _attr(conn, key: str) -> dict:
    for a in all_attributes(conn):
        if a["key"] == key:
            return a
    raise KeyError(key)


def _value(conn, attr: str, key: str) -> dict:
    for v in _attr(conn, attr)["values"]:
        if v["key"] == key:
            return v
    raise KeyError(f"{attr}/{key}")


def _confirmed_uses(conn, attr: str, value: str | None = None) -> int:
    if value is None:
        return conn.execute(f"""SELECT count(*) FROM calibration_items WHERE status='confirmed' AND label_json IS NOT NULL
                                AND json_extract(label_json, ?) IS NOT NULL""", (f'$."{attr}"',)).fetchone()[0]
    return conn.execute("""SELECT count(*) FROM calibration_items WHERE status='confirmed' AND label_json IS NOT NULL
                           AND json_extract(label_json, ?)=?""", (f'$."{attr}"', value)).fetchone()[0]


def create_attribute(conn, name: str, *, description: str | None = None, optional: bool = True,
                     template: str | None = None, values=None, shared: bool = False) -> dict:
    name = _clean_text(name, "Name")
    if len(all_attributes(conn)) >= MAX_ATTRIBUTES:
        raise AttributeError_(f"At most {MAX_ATTRIBUTES} attributes")
    if conn.execute("SELECT 1 FROM photo_attributes WHERE lower(name)=lower(?)", (name,)).fetchone():
        raise AttributeError_(f"An attribute named {name!r} already exists")
    key = base = "x_" + slug(name)
    n = 2
    while conn.execute("SELECT 1 FROM photo_attributes WHERE key=?", (key,)).fetchone() or key in INTERNAL_KEYS:
        key, n = f"{base}_{n}", n + 1
    tpl = _clean_text(template, "Template", 120) if template else "a photo showing {}"
    now = utcnow()
    with transaction(conn):
        pos = conn.execute("SELECT coalesce(max(position),0)+1 FROM photo_attributes").fetchone()[0]
        conn.execute("""INSERT INTO photo_attributes(key,name,description,position,optional,template,builtin,enabled,
                        shared,created_at,updated_at) VALUES (?,?,?,?,?,?,0,1,?,?,?)""",
                     (key, name, _clean_text(description, "Description", 200) if description else None, pos,
                      int(optional), tpl, int(shared), now, now))
    for v in values or []:
        create_value(conn, key, v)
    return _attr(conn, key)


def update_attribute(conn, key: str, *, name=None, description=None, optional=None, enabled=None, shared=None,
                     template=None) -> dict:
    _attr(conn, key)
    sets, args = [], []
    if name is not None:
        name = _clean_text(name, "Name")
        if conn.execute("SELECT 1 FROM photo_attributes WHERE lower(name)=lower(?) AND key<>?", (name, key)).fetchone():
            raise AttributeError_(f"An attribute named {name!r} already exists")
        sets.append("name=?"), args.append(name)
    if description is not None:
        sets.append("description=?"), args.append(_clean_text(description, "Description", 200) if description else None)
    if template is not None:
        sets.append("template=?"), args.append(_clean_text(template, "Template", 120))
    for col, val in (("optional", optional), ("enabled", enabled), ("shared", shared)):
        if val is not None:
            sets.append(f"{col}=?"), args.append(int(bool(val)))
    if sets:
        with transaction(conn):
            conn.execute(f"UPDATE photo_attributes SET {', '.join(sets)}, updated_at=? WHERE key=?", (*args, utcnow(), key))
    return _attr(conn, key)


def delete_attribute(conn, key: str) -> None:
    a = _attr(conn, key)
    if a["builtin"]:
        raise AttributeError_("Built-in attributes cannot be deleted; disable them instead")
    if _confirmed_uses(conn, key):
        raise AttributeError_("Confirmed labels use this attribute; disable it instead (labels are kept)")
    with transaction(conn):
        conn.execute("DELETE FROM content_photo_attributes WHERE attribute_key=?", (key,))
        conn.execute("DELETE FROM photo_attribute_values WHERE attribute_key=?", (key,))
        conn.execute("DELETE FROM photo_attributes WHERE key=?", (key,))


def create_value(conn, attr: str, data: dict | str) -> dict:
    a = _attr(conn, attr)
    data = {"name": data} if isinstance(data, str) else dict(data)
    name = _clean_text(data.get("name"), "Name")
    if len(a["values"]) >= MAX_VALUES:
        raise AttributeError_(f"At most {MAX_VALUES} values per attribute")
    if any(v["name"].casefold() == name.casefold() and not v["merged_into"] for v in a["values"]):
        raise AttributeError_(f"{a['name']} already has a value named {name!r}")
    syn = _clean_list(data.get("synonyms"), "Synonyms", MAX_SYNONYMS, MAX_NAME)
    pr = _clean_list(data.get("prompts"), "Prompts", MAX_PROMPTS)
    key = base = slug(name)
    n = 2
    while any(v["key"] == key for v in a["values"]):
        key, n = f"{base}_{n}", n + 1
    now = utcnow()
    with transaction(conn):
        conn.execute("""INSERT INTO photo_attribute_values(attribute_key,key,name,synonyms_json,prompts_json,label_only,
                        position,builtin,enabled,created_at,updated_at) VALUES (?,?,?,?,?,?,?,0,1,?,?)""",
                     (attr, key, name, json.dumps(syn), json.dumps(pr), int(bool(data.get("label_only"))),
                      len(a["values"]), now, now))
    return _value(conn, attr, key)


def update_value(conn, attr: str, key: str, *, name=None, synonyms=None, prompts=None, enabled=None,
                 label_only=None) -> dict:
    a = _attr(conn, attr)
    v = _value(conn, attr, key)
    if v["merged_into"]:
        raise AttributeError_("This value was merged; edit the value it was merged into")
    sets, args = [], []
    if name is not None:
        name = _clean_text(name, "Name")
        if any(x["name"].casefold() == name.casefold() and x["key"] != key and not x["merged_into"] for x in a["values"]):
            raise AttributeError_(f"{a['name']} already has a value named {name!r}")
        sets.append("name=?"), args.append(name)
    if synonyms is not None:
        sets.append("synonyms_json=?"), args.append(json.dumps(_clean_list(synonyms, "Synonyms", MAX_SYNONYMS, MAX_NAME)))
    if prompts is not None:
        sets.append("prompts_json=?"), args.append(json.dumps(_clean_list(prompts, "Prompts", MAX_PROMPTS)))
    if enabled is not None:
        sets.append("enabled=?"), args.append(int(bool(enabled)))
    if label_only is not None:
        sets.append("label_only=?"), args.append(int(bool(label_only)))
    if sets:
        with transaction(conn):
            conn.execute(f"UPDATE photo_attribute_values SET {', '.join(sets)}, updated_at=? WHERE attribute_key=? AND key=?",
                         (*args, utcnow(), attr, key))
            if enabled is False:
                conn.execute("DELETE FROM content_photo_attributes WHERE source='auto' AND attribute_key=? AND value_key=?",
                             (attr, key))
    return _value(conn, attr, key)


def merge_value(conn, attr: str, source: str, target: str) -> dict:
    if source == target:
        raise AttributeError_("Cannot merge a value into itself")
    src, dst = _value(conn, attr, source), _value(conn, attr, target)
    if src["merged_into"] or dst["merged_into"]:
        raise AttributeError_("Merged values cannot be merged again")
    path = f'$."{attr}"'
    now = utcnow()
    with transaction(conn):
        conn.execute("""UPDATE calibration_items SET label_json=json_set(label_json, ?, ?), updated_at=?
                        WHERE label_json IS NOT NULL AND json_extract(label_json, ?)=?""", (path, target, now, path, source))
        conn.execute("UPDATE content_photo_attributes SET value_key=?, updated_at=? WHERE attribute_key=? AND value_key=?",
                     (target, now, attr, source))
        syn = list(dict.fromkeys([*dst["synonyms"], src["name"], *src["synonyms"]]))[:MAX_SYNONYMS]
        conn.execute("UPDATE photo_attribute_values SET synonyms_json=?, updated_at=? WHERE attribute_key=? AND key=?",
                     (json.dumps(syn), now, attr, target))
        conn.execute("UPDATE photo_attribute_values SET merged_into=?, enabled=0, updated_at=? WHERE attribute_key=? AND key=?",
                     (target, now, attr, source))
    return _value(conn, attr, target)


def delete_value(conn, attr: str, key: str) -> None:
    v = _value(conn, attr, key)
    if v["builtin"]:
        raise AttributeError_("Built-in values cannot be deleted; disable them instead")
    if _confirmed_uses(conn, attr, key):
        raise AttributeError_("Confirmed labels use this value; merge it into another value instead")
    with transaction(conn):
        conn.execute("DELETE FROM content_photo_attributes WHERE attribute_key=? AND value_key=?", (attr, key))
        conn.execute("DELETE FROM photo_attribute_values WHERE attribute_key=? AND key=?", (attr, key))


def listing(conn) -> list[dict]:
    """all_attributes + per-value image counts {auto, user}."""
    counts: dict = {}
    for a, v, src, n in conn.execute("""SELECT attribute_key, value_key, source, count(*) FROM content_photo_attributes
                                        GROUP BY attribute_key, value_key, source"""):
        counts.setdefault((a, v), {"auto": 0, "user": 0})[src] = n
    out = all_attributes(conn)
    for a in out:
        for v in a["values"]:
            v["images"] = counts.get((a["key"], v["key"]), {"auto": 0, "user": 0})
    return out


# ----------------------------------------------------------------------------- shared registry
def registry_path(app_dir) -> Path:
    return Path(app_dir) / REGISTRY_FILE


def read_registry(app_dir) -> list[dict]:
    try:
        data = json.loads(registry_path(app_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [d for d in data.get("attributes", []) if isinstance(d, dict) and isinstance(d.get("key"), str)] \
        if isinstance(data, dict) else []


def _write_registry(app_dir, attributes: list[dict]) -> None:
    from ..export.paths import guarded_directory
    app_dir = Path(app_dir)
    with guarded_directory(app_dir, create=True):
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=app_dir, prefix=".photo-attributes-",
                                         suffix=".tmp", delete=False) as stream:
            temp = Path(stream.name)
            try:
                json.dump({"version": 1, "attributes": attributes}, stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
                os.replace(temp, registry_path(app_dir))
            finally:
                stream.close()
                temp.unlink(missing_ok=True)


def _entry(a: dict) -> dict:
    return {"key": a["key"], "name": a["name"], "description": a["description"], "optional": a["optional"],
            "template": a["template"],
            "values": [{"key": v["key"], "name": v["name"], "synonyms": v["synonyms"], "prompts": v["prompts"],
                        "label_only": v["label_only"]} for v in a["values"] if not v["merged_into"]]}


def publish(conn, app_dir) -> int:
    """Write this library's shared attributes (definition + values) into the app-level registry."""
    attrs = all_attributes(conn)
    mine = {a["key"]: _entry(a) for a in attrs if a["shared"]}
    unshared = {a["key"] for a in attrs if not a["shared"]}
    with _registry_lock:
        current = read_registry(app_dir)
        kept = [d for d in current if d["key"] not in mine and d["key"] not in unshared]
        strip = lambda ds: sorted(json.dumps({k: v for k, v in d.items() if k != "updated_at"}, sort_keys=True) for d in ds)
        if strip(kept + list(mine.values())) != strip(current):
            _write_registry(app_dir, kept + [{**e, "updated_at": utcnow()} for e in mine.values()])
    return len(mine)


def import_shared(conn, app_dir) -> int:
    """Create missing shared attributes and add missing values to existing ones (by key). Existing values are
    renamed / re-prompted only for attributes this library also shares. Returns the number of changes."""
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
            except AttributeError_:
                continue
            row = conn.execute("SELECT shared FROM photo_attributes WHERE key=?", (d["key"],)).fetchone()
            if row is None:
                if conn.execute("SELECT 1 FROM photo_attributes WHERE lower(name)=lower(?)", (name,)).fetchone():
                    continue
                pos = conn.execute("SELECT coalesce(max(position),0)+1 FROM photo_attributes").fetchone()[0]
                conn.execute("""INSERT INTO photo_attributes(key,name,description,position,optional,template,builtin,
                                enabled,shared,created_at,updated_at) VALUES (?,?,?,?,?,?,0,1,1,?,?)""",
                             (d["key"], name, d.get("description"), pos, int(bool(d.get("optional", True))),
                              d.get("template"), now, now))
                changed += 1
                update_existing = True
            else:
                update_existing = bool(row[0])
            for i, v in enumerate(d.get("values") or []):
                try:
                    vname = _clean_text(v.get("name"), "Name")
                    syn = _clean_list(v.get("synonyms"), "Synonyms", MAX_SYNONYMS, MAX_NAME)
                    pr = _clean_list(v.get("prompts"), "Prompts", MAX_PROMPTS)
                except AttributeError_:
                    continue
                if not isinstance(v.get("key"), str):
                    continue
                cur = conn.execute("""SELECT name,synonyms_json,prompts_json,merged_into FROM photo_attribute_values
                                      WHERE attribute_key=? AND key=?""", (d["key"], v["key"])).fetchone()
                if cur is None:
                    conn.execute("""INSERT INTO photo_attribute_values(attribute_key,key,name,synonyms_json,prompts_json,
                                    label_only,position,builtin,enabled,created_at,updated_at) VALUES (?,?,?,?,?,?,?,0,1,?,?)""",
                                 (d["key"], v["key"], vname, json.dumps(syn), json.dumps(pr),
                                  int(bool(v.get("label_only"))), 100 + i, now, now))
                    changed += 1
                elif update_existing and not cur["merged_into"] and \
                        (cur["name"], json.loads(cur["synonyms_json"]), json.loads(cur["prompts_json"])) != (vname, syn, pr):
                    conn.execute("""UPDATE photo_attribute_values SET name=?,synonyms_json=?,prompts_json=?,updated_at=?
                                    WHERE attribute_key=? AND key=?""", (vname, json.dumps(syn), json.dumps(pr), now,
                                                                         d["key"], v["key"]))
                    changed += 1
    return changed


__all__ = ["DEFAULTS", "BUILTIN_KEYS", "AttributeError_", "ensure_defaults", "migrate_person_labels",
           "all_attributes", "active", "scored", "label_values", "label_only", "resolve_value", "clean_label_values",
           "legacy_person", "evidence_adjust", "decided", "write_auto", "sync_manual", "search_values",
           "create_attribute", "update_attribute", "delete_attribute", "create_value", "update_value", "merge_value",
           "delete_value", "listing", "publish", "import_shared", "read_registry"]
