"""Hierarchical image understanding (v0.4.0 classification refinement). Lead-owned.

Four separate layers, each stored and shown on its own:

1. **Detected content** - stored detector boxes (COCO person), YuNet faces, cached Florence-2 caption.
2. **Visual attributes** - closed-set attributes (person presence, garment presence / type, dye or pattern,
   composition, graphic type). Each value has several SigLIP prompts; the value distribution is a softmax
   *within the attribute* (values are mutually exclusive, so a relative score is meaningful here - unlike
   free-standing categories, which compete with an open background). Person presence is decided by the
   detector and faces; SigLIP only splits "whole person" from "body part" and backs up a missing detector.
   Confirmed calibration labels (``calibration_items``, split ``calibration`` only) nudge attribute logits
   towards visually similar confirmed examples (leave-one-out for the examples themselves).
3. **Semantic classification** - a fixed taxonomy (broad parents, specific children). A child is only chosen
   when its own confidence clears ``SUB_MIN``; otherwise the image keeps the reliable broad parent
   (``status='broad'``). When no parent is confident the image is ``ambiguous``.
4. **Organizational destination** - taxonomy nodes are categories of kind ``taxonomy`` (organizational,
   parent_id = hierarchy). Assignments are written with ``source='hier'`` (automatic, replaced on every
   evaluation; never touches manual rows). Archives opt in with ``organization.basis = 'hierarchy'``.

Nothing here infers brand ownership or provenance: "hand-dyed" describes a visible dye pattern only.
Confidences are uncalibrated model scores, never probabilities of correctness (R-E4); measured precision /
recall come only from human-confirmed held-out labels (``metrics``).
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import warnings
from dataclasses import dataclass

import numpy as np

from ..db.database import transaction, utcnow

HIERARCHY_VERSION = 1
SUB_MIN = 0.60            # a specific child needs this confidence
ROOT_MIN = 0.55           # a broad parent needs this confidence ...
ROOT_MARGIN = 0.15        # ... and this lead over the next parent
ATTR_DECIDED = 0.60       # attribute value shown as decided (else "uncertain")
DYE_EVIDENCE = 0.35       # a dye-based subcategory needs one dye / pattern value at least this strong
KNN_SCALE = 40.0          # image-image cosine -> logit units for calibration examples
KNN_TOP = 3
KNN_FULL_WEIGHT_AT = 12   # examples per attribute for full calibration weight
_PERSON_WORDS = re.compile(r"\b(person|people|man|men|woman|women|girl|boy|lady|guy|model|child|kid|baby|"
                           r"someone|wearing|selfie|portrait|hand|hands|arm|arms|leg|legs)s?\b", re.I)

# ----------------------------------------------------------------------------- attributes
# attribute -> [(value, label, prompts)]
ATTRIBUTES: dict[str, list[tuple[str, str, list[str]]]] = {
    "person_split": [   # only splits detected people; presence comes from the detector
        ("person", "Whole person / model", ["a photo of a person or fashion model", "a model posing for a photo",
                                             "a person wearing clothes, face visible"]),
        ("body_part", "Body part only", ["a cropped photo showing only part of a body such as an arm, hand, leg "
                                         "or torso", "a close-up of a torso wearing a shirt, head not visible",
                                         "hands holding a garment"]),
    ],
    "person_probe": [   # backup when the detector found nobody
        ("present", "Person visible", ["a photo of a person", "a person wearing clothes",
                                       "part of a human body, an arm, hand or leg"]),
        ("none", "No person", ["a photo of clothing with no person", "a product photo of an object",
                               "a logo or graphic", "a landscape or a room with no people"]),
    ],
    "garment": [
        ("yes", "Garment visible", ["a photo of clothing", "a T-shirt, hoodie or dress", "a cropped t-shirt",
                                    "a person wearing a colorful shirt", "a garment laid flat or on a hanger",
                                    "a person wearing swimwear or a bikini", "a product photo of a hoodie"]),
        ("no", "No garment", ["a logo or text graphic", "a landscape or scenery", "a screenshot or document",
                              "food on a plate", "an animal", "a car or vehicle", "furniture or a room interior"]),
    ],
    "garment_type": [
        ("tshirt", "T-shirt", ["a T-shirt", "a short sleeve t-shirt"]),
        ("hoodie", "Hoodie / sweatshirt / long sleeve", ["a hoodie", "a sweatshirt", "a long sleeve shirt"]),
        ("tank", "Tank top", ["a tank top", "a sleeveless top"]),
        ("dress", "Dress / skirt", ["a dress", "a skirt"]),
        ("bottoms", "Pants / shorts", ["pants or joggers", "shorts", "leggings"]),
        ("jacket", "Jacket / denim", ["a jacket", "a denim jacket", "jeans"]),
        ("swimwear", "Swimwear", ["a bikini", "a swimsuit"]),
        ("accessory", "Accessory", ["socks", "a hat or beanie", "a bandana or scarf", "a tote bag"]),
    ],
    "dye": [
        ("ice_dye", "Ice dye", ["an ice dyed shirt with an irregular crystalline watercolor dye pattern",
                                "ice dye fabric with speckled marbled colors"]),
        ("tie_dye", "Tie-dye", ["a tie-dye shirt with a spiral pattern", "a classic rainbow tie dye shirt",
                                "a crumpled tie dye pattern"]),
        ("solid", "Solid color", ["a solid single color shirt", "plain solid color clothing"]),
        ("graphic_print", "Graphic print", ["a T-shirt with a printed graphic or logo",
                                            "a shirt with text printed on it"]),
        ("pattern", "Regular pattern", ["striped fabric", "plaid or checkered fabric",
                                        "polka dot or floral printed fabric", "camouflage fabric"]),
    ],
    "composition": [
        ("isolated_product", "Isolated product", ["a product photo of a garment on a plain white background",
                                                  "a flat lay of clothing on a surface",
                                                  "a shirt hanging on a hanger", "clothing on a mannequin"]),
        ("studio_catalog", "Studio / catalog", ["a studio catalog photo of a model on a plain backdrop",
                                                "an e-commerce fashion photo of a model on a white background"]),
        ("lifestyle", "Lifestyle", ["a candid lifestyle photo of a person outdoors",
                                    "a person wearing clothes in a real-world setting, street or nature",
                                    "a casual photo of people at home or at an event"]),
        ("graphic", "Graphic / text design", ["a logo", "a marketing graphic with text",
                                              "a promotional banner or poster", "a social media advertisement with text"]),
        ("collage", "Collage / multi-photo layout", ["a collage of several photos",
                                                     "a grid of multiple photos side by side",
                                                     "several photos of the same outfit combined in one image"]),
        ("other_photo", "Other photo", ["a photo of an everyday object", "a landscape photo", "a screenshot"]),
    ],
    "graphic_type": [
        ("logo", "Logo / wordmark", ["a logo", "a wordmark or brand mark on a plain background"]),
        ("marketing", "Marketing composition", ["a marketing graphic with text", "a promotional banner or poster",
                                                "a collage of several photos", "a sale advertisement",
                                                "a grid of multiple photos side by side"]),
    ],
}
HAND_DYED = ("ice_dye", "tie_dye")
OTHER_FABRIC = ("solid", "graphic_print", "pattern")

# Labels a reviewer can give (attribute -> allowed values). ``person`` / ``garment`` are the shown attributes.
LABEL_VALUES = {
    "person": ["person", "body_part", "none"],
    "garment": ["yes", "no"],
    "garment_type": [v for v, _, _ in ATTRIBUTES["garment_type"]],
    "dye": [v for v, _, _ in ATTRIBUTES["dye"]],
    "composition": [v for v, _, _ in ATTRIBUTES["composition"]],
    "graphic_type": [v for v, _, _ in ATTRIBUTES["graphic_type"]],
}
VALUE_LABELS = {a: {v: lab for v, lab, _ in vals} for a, vals in ATTRIBUTES.items()}
VALUE_LABELS["person"] = {"person": "Whole person / model", "body_part": "Body part only", "none": "No person"}

# ----------------------------------------------------------------------------- taxonomy
@dataclass(frozen=True)
class Node:
    key: str
    name: str
    parent: str | None
    folder: str               # default destination folder segment


TAXONOMY: list[Node] = [
    Node("garment_products", "Garment Product Photography", None, "01 Garment Product Photography"),
    Node("garment_products/hand_dyed", "Hand-Dyed Garments", "garment_products", "Hand-Dyed Garments"),
    Node("garment_products/other", "Other Garments", "garment_products", "Other Garments"),
    Node("people_apparel", "People and Apparel Photography", None, "02 People and Apparel Photography"),
    Node("people_apparel/hand_dyed", "Models in Hand-Dyed Garments", "people_apparel", "Models in Hand-Dyed Garments"),
    Node("people_apparel/other_clothing", "Models in Other Clothing", "people_apparel", "Models in Other Clothing"),
    Node("people_apparel/body_detail", "Body and Detail Crops", "people_apparel", "Body and Detail Crops"),
    Node("graphics_marketing", "Graphics and Marketing", None, "03 Graphics and Marketing"),
    Node("graphics_marketing/logos", "Logos", "graphics_marketing", "Logos"),
    Node("graphics_marketing/marketing", "Marketing Compositions", "graphics_marketing", "Marketing Compositions"),
    Node("other", "Other Images", None, "04 Other Images"),
]
NODES = {n.key: n for n in TAXONOMY}
ROOTS = [n.key for n in TAXONOMY if n.parent is None]


def prompt_texts() -> list[str]:
    return list(dict.fromkeys(p for vals in ATTRIBUTES.values() for _, _, ps in vals for p in ps))


def taxonomy_digest(label_digest: str = "") -> str:
    payload = {"v": HIERARCHY_VERSION, "attrs": ATTRIBUTES, "nodes": [n.__dict__ for n in TAXONOMY],
               "thr": [SUB_MIN, ROOT_MIN, ROOT_MARGIN, KNN_SCALE], "labels": label_digest}
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- scoring (pure)
@dataclass
class Detected:
    """Layer 1 for one content."""
    people_count: int | None = None              # detector count (boxes >= 0.6); None = detector never ran
    person_boxes: list | None = None             # [(score, bbox)] >= 0.3
    faces: int = 0
    caption: str | None = None

    def as_dict(self) -> dict:
        strong = [s for s, _ in (self.person_boxes or []) if s >= 0.6]
        weak = [s for s, _ in (self.person_boxes or []) if s < 0.6]
        return {"people_count": self.people_count, "person_score": round(max(strong), 3) if strong else None,
                "uncertain_person_boxes": len(weak), "faces": self.faces, "caption": self.caption}


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def attribute_logits(emb: np.ndarray, vectors: dict[str, np.ndarray], scale: float, bias: float) -> dict[str, np.ndarray]:
    """{attribute: (N, V) value logits} - best prompt per value."""
    out = {}
    for attr, values in ATTRIBUTES.items():
        cols = []
        for _, _, prompts in values:
            mat = np.stack([vectors[p] for p in prompts])
            mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
            cols.append((emb @ mat.T).max(axis=1) * scale + bias)
        out[attr] = np.stack(cols, axis=1)
    return out


@dataclass
class References:
    """Confirmed calibration examples: attribute -> (content ids (R,), embeddings (R, D), value index (R,))."""
    by_attr: dict

    @property
    def count(self) -> int:
        return len({int(i) for ids, _, _ in self.by_attr.values() for i in ids})


def knn_adjust(logits: dict[str, np.ndarray], emb: np.ndarray, ids: list[int], refs: References | None) -> dict:
    """Shift attribute logits towards the values of visually similar confirmed examples (leave-one-out)."""
    if refs is None:
        return logits
    out = dict(logits)
    for attr, (rids, remb, rval) in refs.by_attr.items():
        if attr not in out or len(rids) < 2 or len(set(rval.tolist())) < 2:
            continue
        sims = emb @ remb.T                                     # (N, R)
        same = np.asarray(ids)[:, None] == np.asarray(rids)[None, :]
        sims = np.where(same, -np.inf, sims)
        V = out[attr].shape[1]
        s = np.full((len(emb), V), np.nan)
        for v in range(V):
            cols = sims[:, rval == v]
            if cols.shape[1] == 0:
                continue
            k = min(KNN_TOP, cols.shape[1])
            top = -np.sort(-cols, axis=1)[:, :k]
            top = np.where(np.isfinite(top), top, np.nan)
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)       # leave-one-out can empty a value's slice
                s[:, v] = np.nanmean(top, axis=1) if k else np.nan
        have = ~np.isnan(s)
        if have.sum(axis=1).max(initial=0) < 2:
            continue
        neutral = np.nanmean(np.where(have, s, np.nan), axis=1, keepdims=True)
        s = np.where(have, s, neutral)
        s = np.nan_to_num(s - np.nanmax(s, axis=1, keepdims=True), nan=0.0)
        weight = min(1.0, len(rids) / KNN_FULL_WEIGHT_AT)
        out[attr] = out[attr] + weight * KNN_SCALE * s
    return out


def _dist(attr: str, probs: np.ndarray) -> dict[str, float]:
    return {v: round(float(p), 4) for (v, _, _), p in zip(ATTRIBUTES[attr], probs)}


def _top(d: dict[str, float]) -> tuple[str, float]:
    k = max(d, key=d.get)
    return k, d[k]


def classify_one(det: Detected, probs: dict[str, np.ndarray]) -> dict:
    """Layers 2-3 for one content from its attribute distributions (rows of attribute softmaxes)."""
    split = _dist("person_split", probs["person_split"])
    probe = _dist("person_probe", probs["person_probe"])
    boxes = det.person_boxes or []
    strong = [s for s, _ in boxes if s >= 0.6]
    weak = [s for s, _ in boxes if 0.3 <= s < 0.6]
    exclusions: dict[str, list[str]] = {k: [] for k in NODES}
    # --- person presence (detector first)
    if det.people_count is None:
        present = min(0.9, probe["present"])
        person_note = "detector has not analyzed this image"
    elif strong or (det.people_count or 0) > 0:
        present = max(0.9, max(strong) if strong else 0.9)
        person_note = f"person detected ({max(strong):.2f})" if strong else f"{det.people_count} person(s) counted"
    elif weak:
        present = 0.5
        person_note = f"{len(weak)} uncertain person box(es) ({max(weak):.2f})"
    else:
        present = min(0.3, probe["present"] * 0.5)
        person_note = "no person detected"
    if det.caption and _PERSON_WORDS.search(det.caption):
        present = max(present, 0.5)
        person_note += f'; caption mentions a person ("{det.caption[:60]}")'
    if det.faces > 0:
        body_share = 0.05
    else:
        body_share = split["body_part"]
    person = {"person": present * (1 - body_share), "body_part": present * body_share, "none": 1 - present}
    garment = _dist("garment", probs["garment"])
    if present >= 0.9 and det.faces == 0 and split["body_part"] >= 0.5:
        garment = {"yes": max(garment["yes"], 0.7), "no": 1 - max(garment["yes"], 0.7)}
    comp = _dist("composition", probs["composition"])
    gtype = _dist("garment_type", probs["garment_type"])
    dye = _dist("dye", probs["dye"])
    graphic = _dist("graphic_type", probs["graphic_type"])
    attrs = {"person": person, "garment": garment, "garment_type": gtype, "dye": dye, "composition": comp,
             "graphic_type": graphic}
    # --- layer 3: broad parents (exclusive by construction)
    g = comp["graphic"] + comp["collage"]
    roots = {
        "graphics_marketing": g,
        "people_apparel": (1 - g) * present,
        "garment_products": (1 - g) * (1 - present) * garment["yes"],
        "other": (1 - g) * (1 - present) * garment["no"],
    }
    if present >= 0.5:
        exclusions["garment_products"].append(f"Person evidence: {person_note}")
        exclusions["other"].append(f"Person evidence: {person_note}")
    if present < 0.5:
        exclusions["people_apparel"].append(f"No reliable person: {person_note}")
    if g < 0.3:
        exclusions["graphics_marketing"].append(f"Not a graphic or marketing composition ({g:.2f})")
    ranked = sorted(roots.items(), key=lambda kv: -kv[1])
    (root, rconf), (second, sconf) = ranked[0], ranked[1]
    reason = ""
    status = "ambiguous"
    sub = None
    sub_conf = None
    children: dict[str, float] = {}
    if rconf >= ROOT_MIN and rconf - sconf >= ROOT_MARGIN:
        status = "broad"
        hand = sum(dye[v] for v in HAND_DYED)
        other_fabric = sum(dye[v] for v in OTHER_FABRIC)
        if max(dye.values()) < DYE_EVIDENCE:
            # No single dye/pattern value stands out: group sums would only reflect how many values a group has.
            hand = other_fabric = min(hand, other_fabric)
        if root == "people_apparel":
            whole = person["person"] / max(present, 1e-6)
            children = {"people_apparel/body_detail": 1 - whole,
                        "people_apparel/hand_dyed": whole * garment["yes"] * hand,
                        "people_apparel/other_clothing": whole * garment["yes"] * other_fabric}
        elif root == "garment_products":
            children = {"garment_products/hand_dyed": hand, "garment_products/other": other_fabric}
        elif root == "graphics_marketing":
            children = {"graphics_marketing/logos": graphic["logo"], "graphics_marketing/marketing": graphic["marketing"]}
        if children:
            best = max(children, key=children.get)
            sub_conf = children[best]
            if sub_conf >= SUB_MIN:
                sub, status = best, "specific"
                reason = f"{NODES[best].name} ({sub_conf:.2f})"
            else:
                reason = (f"{NODES[root].name} ({rconf:.2f}); specific subcategory uncertain - best "
                          f"{NODES[best].name} {sub_conf:.2f} < {SUB_MIN:.2f}")
        else:
            reason = f"{NODES[root].name} ({rconf:.2f})"
        for key, conf in children.items():
            if key != sub:
                exclusions[key].append(f"Confidence {conf:.2f} below {SUB_MIN:.2f}")
    else:
        reason = (f"Ambiguous: {NODES[root].name} {rconf:.2f} vs {NODES[second].name} {sconf:.2f}"
                  if rconf >= ROOT_MIN else f"No broad category is confident (best {NODES[root].name} {rconf:.2f})")
    rounded = {a: {k: round(float(v), 4) for k, v in d.items()} for a, d in attrs.items()}
    return {"root": root if status != "ambiguous" else None, "sub": sub, "status": status,
            "confidence": round(float(sub_conf if sub else rconf), 4), "root_candidate": root,
            "root_scores": {k: round(float(v), 4) for k, v in roots.items()},
            "child_scores": {k: round(float(v), 4) for k, v in children.items()},
            "attributes": rounded, "detected": det.as_dict(), "person_note": person_note,
            "exclusions": {k: v for k, v in exclusions.items() if v}, "reason": reason}


def decided_attributes(attrs: dict) -> dict:
    """{attribute: value | 'uncertain'} for display / metrics. garment_type / dye only when a garment is visible."""
    out = {}
    for a, d in attrs.items():
        if a in ("garment_type", "dye") and attrs["garment"]["yes"] < 0.5:
            out[a] = None
            continue
        if a == "graphic_type" and attrs["composition"]["graphic"] + attrs["composition"].get("collage", 0) < 0.5:
            out[a] = None
            continue
        v, p = _top(d)
        out[a] = v if p >= ATTR_DECIDED else "uncertain"
    return out


# ----------------------------------------------------------------------------- database
def ensure_taxonomy(conn) -> dict[str, int]:
    """Create / repair the taxonomy categories (kind 'taxonomy', organizational) and their default library
    destination mappings (only when the category has none). Returns {node key: category id}."""
    now = utcnow()
    ids: dict[str, int] = {}
    with transaction(conn):
        for n in TAXONOMY:
            row = conn.execute("SELECT id FROM categories WHERE kind='taxonomy' AND description=?",
                               (f"taxonomy:{n.key}",)).fetchone()
            if row is None:
                name = n.name
                if conn.execute("SELECT 1 FROM categories WHERE name=?", (name,)).fetchone():
                    name = f"{n.name} (hierarchy)"
                cur = conn.execute(
                    """INSERT INTO categories(name,kind,prompts_json,threshold,color,enabled,created_at,description,
                                              organizational,priority,parent_id)
                       VALUES (?,'taxonomy','[]',0,?,1,?,?,1,?,?)""",
                    (name, "#2a9d8f" if n.parent is None else "#52b69a", now, f"taxonomy:{n.key}",
                     0, ids.get(n.parent) if n.parent else None))
                ids[n.key] = cur.lastrowid
            else:
                ids[n.key] = row[0]
                conn.execute("UPDATE categories SET organizational=1, parent_id=? WHERE id=?",
                             (ids.get(n.parent) if n.parent else None, row[0]))
        for n in TAXONOMY:
            if n.parent is None and not conn.execute(
                    "SELECT 1 FROM destination_mappings WHERE archive_id IS NULL AND category_id=?", (ids[n.key],)).fetchone():
                conn.execute("INSERT INTO destination_mappings(archive_id,category_id,template,updated_at) VALUES (NULL,?,?,?)",
                             (ids[n.key], f"{n.folder}/{{sub}}", now))
    return ids


def node_ids(conn) -> dict[str, int]:
    return {r[1].removeprefix("taxonomy:"): r[0] for r in conn.execute(
        "SELECT id, description FROM categories WHERE kind='taxonomy' AND description LIKE 'taxonomy:%'")}


def _detected(conn, ids: list[int]) -> dict[int, Detected]:
    from .text import cached_text
    js = json.dumps(ids)
    out = {r[0]: Detected(r[1], []) for r in conn.execute(
        "SELECT id, people_count FROM contents WHERE id IN (SELECT value FROM json_each(?))", (js,))}
    for cid, score, bbox in conn.execute(
            """SELECT content_id, score, bbox_json FROM detections WHERE label='person' AND score>=0.3
               AND content_id IN (SELECT value FROM json_each(?))""", (js,)):
        if cid in out:
            out[cid].person_boxes.append((float(score), json.loads(bbox)))
    for cid, n in conn.execute("SELECT content_id, count(*) FROM faces WHERE content_id IN (SELECT value FROM json_each(?)) "
                               "GROUP BY content_id", (js,)):
        if cid in out:
            out[cid].faces = n
    for cid in ids:
        if cid in out:
            out[cid].caption = cached_text(conn, cid, "caption", any_model=True)
    return out


def _label_rows(conn, split: str | None = "calibration"):
    where = "status='confirmed' AND label_json IS NOT NULL" + (" AND split=?" if split else "")
    return conn.execute(f"SELECT content_id, label_json FROM calibration_items WHERE {where} ORDER BY content_id",
                        (split,) if split else ()).fetchall()


def load_references(conn, model: str) -> tuple[References | None, str]:
    """Calibration-split confirmed labels -> per-attribute example embeddings. Held-out labels never teach."""
    rows = _label_rows(conn, "calibration")
    digest = hashlib.sha1(json.dumps([(r[0], r[1]) for r in rows]).encode()).hexdigest()[:12]
    if not rows:
        return None, digest
    vecs = {r[0]: np.frombuffer(r[1], np.float16).astype(np.float32) for r in conn.execute(
        "SELECT content_id, vector FROM embeddings WHERE model=? AND content_id IN (SELECT value FROM json_each(?))",
        (model, json.dumps([r[0] for r in rows])))}
    attr_map = {"garment": "garment", "garment_type": "garment_type", "dye": "dye", "composition": "composition",
                "graphic_type": "graphic_type"}
    by_attr: dict = {}
    for cid, raw in rows:
        label = json.loads(raw)
        if cid not in vecs:
            continue
        v = vecs[cid] / max(float(np.linalg.norm(vecs[cid])), 1e-8)
        person = label.get("person")
        if person in ("person", "body_part"):
            by_attr.setdefault("person_split", []).append((cid, v, 0 if person == "person" else 1))
        for la, attr in attr_map.items():
            value = label.get(la)
            names = [x for x, _, _ in ATTRIBUTES[attr]]
            if value in names:
                by_attr.setdefault(attr, []).append((cid, v, names.index(value)))
    refs = References({a: (np.array([x[0] for x in xs]), np.stack([x[1] for x in xs]), np.array([x[2] for x in xs]))
                       for a, xs in by_attr.items()})
    return refs, digest


def _space(conn, need_model: bool):
    from . import service
    model = service.embedding_key(conn)
    params = service._logit_cache(conn, need_model=need_model)
    vectors = service._text_vectors(conn, prompt_texts(), need_model=need_model)
    if params is None or vectors is None:
        raise RuntimeError("Prompt embeddings are not cached yet; run the hierarchy evaluation once with the model")
    return model, vectors, float(params[0]), float(params[1])


def classify_chunk(conn, ids: list[int], emb: np.ndarray, vectors, scale, bias, refs) -> list[dict]:
    logits = knn_adjust(attribute_logits(emb, vectors, scale, bias), emb, ids, refs)
    probs = {a: _softmax(l) for a, l in logits.items()}
    det = _detected(conn, ids)
    return [classify_one(det.get(cid, Detected()), {a: p[i] for a, p in probs.items()}) for i, cid in enumerate(ids)]


def evaluate(conn, ctx=None, *, need_model: bool = True, content_ids=None) -> dict:
    """Re-evaluate layers 2-4 from cached embeddings, detections, faces and captions (no image inference) and
    write ``hierarchy_results`` + automatic taxonomy assignments (``source='hier'``)."""
    from .service import iter_embeddings
    nodes = ensure_taxonomy(conn)
    model, vectors, scale, bias = _space(conn, need_model)
    refs, label_digest = load_references(conn, model)
    digest = taxonomy_digest(label_digest)
    total = conn.execute("SELECT count(*) FROM embeddings WHERE model=?", (model,)).fetchone()[0]
    counts = {"specific": 0, "broad": 0, "ambiguous": 0}
    done = 0
    tax_ids = json.dumps(list(nodes.values()))
    for ids, mat in iter_embeddings(conn, chunk=1024, content_ids=content_ids):
        if ctx is not None:
            ctx.check()
        ids = [int(i) for i in ids]
        results = classify_chunk(conn, ids, np.asarray(mat, np.float32), vectors, scale, bias, refs)
        now = utcnow()
        with transaction(conn):
            conn.executemany(
                """INSERT INTO hierarchy_results(content_id,model,digest,root_key,sub_key,status,confidence,reason,
                                                 result_json,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)
                   ON CONFLICT(content_id) DO UPDATE SET model=excluded.model,digest=excluded.digest,
                     root_key=excluded.root_key,sub_key=excluded.sub_key,status=excluded.status,
                     confidence=excluded.confidence,reason=excluded.reason,result_json=excluded.result_json,
                     updated_at=excluded.updated_at""",
                ((cid, model, digest, r["root"], r["sub"], r["status"], r["confidence"], r["reason"],
                  json.dumps(r, separators=(",", ":")), now) for cid, r in zip(ids, results)))
            conn.execute(f"""DELETE FROM content_categories WHERE source='hier' AND state='auto'
                             AND content_id IN (SELECT value FROM json_each(?))
                             AND category_id IN (SELECT value FROM json_each(?))""", (json.dumps(ids), tax_ids))
            rows = []
            for cid, r in zip(ids, results):
                counts[r["status"]] += 1
                for key in (r["root"], r["sub"]):
                    if key:
                        rows.append((cid, nodes[key], r["confidence"], now))
            conn.executemany("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                                VALUES (?,?,?,'hier','auto',?) ON CONFLICT(content_id,category_id) DO NOTHING""", rows)
        done += len(ids)
        if ctx is not None:
            ctx.progress(done, total, stage="hierarchy")
    state = {"digest": digest, "model": model, "evaluated_at": utcnow(), "images": done, "counts": counts,
             "reference_examples": refs.count if refs else 0}
    from .service import _cache_put
    _cache_put(conn, "hierarchy_state", state)
    return state


def state(conn) -> dict | None:
    from .service import _cache_get
    return _cache_get(conn, "hierarchy_state")


# ----------------------------------------------------------------------------- calibration set
CHALLENGE_SET = [3, 14, 26, 61, 42, 56, 162, 163, 167, 169, 175, 180, 161, 174, 178, 179, 313, 484, 618, 823,
                 177, 168, 171, 173, 25, 220, 326, 780]


def seed_calibration(conn, challenge: list[int] | None = None, random_size: int = 60, seed: int = 4041) -> dict:
    """Challenge set (boundary cases; calibration split) + a reproducible random sample split half calibration /
    half held-out. Existing items and their labels are kept."""
    existing = {r[0] for r in conn.execute("SELECT content_id FROM calibration_items")}
    valid = {r[0] for r in conn.execute("SELECT content_id FROM embeddings")}
    challenge = [c for c in (challenge if challenge is not None else CHALLENGE_SET) if c in valid]
    pos = conn.execute("SELECT coalesce(max(position),0) FROM calibration_items").fetchone()[0]
    now = utcnow()
    rows = []
    for cid in challenge:
        if cid not in existing:
            pos += 1
            rows.append((cid, "challenge", "calibration", pos, now))
            existing.add(cid)
    have_random = conn.execute("SELECT count(*) FROM calibration_items WHERE sample='random'").fetchone()[0]
    pool = sorted(valid - existing)
    rng = random.Random(seed)
    pick = rng.sample(pool, min(max(0, random_size - have_random), len(pool)))
    for i, cid in enumerate(pick):
        pos += 1
        split = "holdout" if (have_random + i) % 2 == 0 else "calibration"
        rows.append((cid, "random", split, pos, now))
    with transaction(conn):
        conn.executemany("""INSERT OR IGNORE INTO calibration_items(content_id,sample,split,position,status,updated_at)
                            VALUES (?,?,?,?,'pending',?)""", rows)
    return {"added": len(rows), "total": conn.execute("SELECT count(*) FROM calibration_items").fetchone()[0]}


def _clean_label(label: dict) -> dict:
    out = {}
    for k, allowed in LABEL_VALUES.items():
        v = label.get(k)
        if v in (None, "", "unsure"):
            continue
        if v not in allowed:
            raise ValueError(f"{k} must be one of {allowed} or unsure")
        out[k] = v
    node = label.get("node")
    if node not in (None, "", "unsure"):
        if node not in NODES and node != "review":
            raise ValueError(f"node must be one of {list(NODES)} or 'review' / 'unsure'")
        out["node"] = node
    if label.get("note"):
        out["note"] = str(label["note"])[:500]
    return out


def save_label(conn, content_ids: list[int], label: dict, *, status: str = "confirmed", merge: bool = False) -> int:
    """Store a human label (one or many items: bulk). Confirmed node labels become manual taxonomy decisions
    (``content_categories`` source 'user', state 'confirmed') that the archive organization honours; the
    automatic prediction is kept separately for evaluation."""
    if status not in ("confirmed", "skipped", "pending"):
        raise ValueError("status must be confirmed, skipped or pending")
    clean = _clean_label(label or {})
    nodes = node_ids(conn) or ensure_taxonomy(conn)
    now = utcnow()
    n = 0
    with transaction(conn):
        for cid in dict.fromkeys(int(c) for c in content_ids):
            row = conn.execute("SELECT label_json FROM calibration_items WHERE content_id=?", (cid,)).fetchone()
            if row is None:
                if not conn.execute("SELECT 1 FROM contents WHERE id=?", (cid,)).fetchone():
                    raise KeyError(cid)
                pos = conn.execute("SELECT coalesce(max(position),0)+1 FROM calibration_items").fetchone()[0]
                conn.execute("""INSERT INTO calibration_items(content_id,sample,split,position,status,updated_at)
                                VALUES (?,'manual','calibration',?,'pending',?)""", (cid, pos, now))
                row = (None,)
            merged = {**(json.loads(row[0]) if (merge and row[0]) else {}), **clean}
            conn.execute("UPDATE calibration_items SET label_json=?, status=?, updated_at=? WHERE content_id=?",
                         (json.dumps(merged) if merged else None, status, now, cid))
            # manual taxonomy decision mirrors the confirmed node label
            conn.execute(f"""DELETE FROM content_categories WHERE content_id=? AND source='user'
                             AND category_id IN (SELECT value FROM json_each(?))""", (cid, json.dumps(list(nodes.values()))))
            node = merged.get("node") if status == "confirmed" else None
            if node and node in NODES:
                chain = [node] + ([NODES[node].parent] if NODES[node].parent else [])
                for key in chain:
                    conn.execute("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                                    VALUES (?,?,NULL,'user','confirmed',?) ON CONFLICT(content_id,category_id) DO UPDATE
                                    SET source='user',state='confirmed',updated_at=excluded.updated_at""",
                                 (cid, nodes[key], now))
            n += 1
    return n


def _destination_for(conn, cid: int, archive) -> str | None:
    from ..organization import resolve
    return resolve(conn, [cid], archive).get(cid, {}).get("rel_dir")


def calibration_items(conn, *, sample: str | None = None, split: str | None = None, status: str | None = None,
                      archive=None, limit: int = 200, offset: int = 0) -> dict:
    """Items with prediction, decided attributes, exclusion reasons, custom-category evidence and destination."""
    where, args = ["1=1"], []
    for col, val in (("sample", sample), ("split", split), ("status", status)):
        if val:
            where.append(f"ci.{col}=?")
            args.append(val)
    w = " AND ".join(where)
    total = conn.execute(f"SELECT count(*) FROM calibration_items ci WHERE {w}", args).fetchone()[0]
    rows = conn.execute(f"""SELECT ci.*, h.result_json, h.status AS hstatus, h.digest FROM calibration_items ci
                            LEFT JOIN hierarchy_results h ON h.content_id=ci.content_id
                            WHERE {w} ORDER BY ci.position LIMIT ? OFFSET ?""", [*args, limit, offset]).fetchall()
    from ..organization import resolve
    ids = [r["content_id"] for r in rows]
    dest = resolve(conn, ids, archive) if ids else {}
    evid: dict[int, list] = {}
    if ids:
        for r in conn.execute("""SELECT ce.content_id, c.id, c.name, ce.decision, ce.score, ce.hard_reasons_json
                                 FROM category_evidence ce JOIN categories c ON c.id=ce.category_id
                                 WHERE c.kind='custom' AND c.enabled=1 AND ce.rules_digest=c.rules_digest
                                   AND ce.content_id IN (SELECT value FROM json_each(?)) ORDER BY c.priority DESC, c.id""",
                              (json.dumps(ids),)):
            evid.setdefault(r[0], []).append({"category_id": r[1], "name": r[2], "decision": r[3],
                                              "score": r[4], "hard_reasons": format_reasons(r[5])})
    items = []
    for r in rows:
        result = json.loads(r["result_json"]) if r["result_json"] else None
        d = dest.get(r["content_id"], {})
        items.append({"content_id": r["content_id"], "sample": r["sample"], "split": r["split"],
                      "position": r["position"], "status": r["status"],
                      "label": json.loads(r["label_json"]) if r["label_json"] else None,
                      "prediction": result, "decided": decided_attributes(result["attributes"]) if result else None,
                      "categories": evid.get(r["content_id"], []),
                      "destination": {"rel_dir": d.get("rel_dir"), "reason": d.get("reason"),
                                      "primary": d.get("primary_name"), "sub": d.get("sub_name")},
                      "thumb_url": f"/api/thumbs/{r['content_id']}",
                      "preview_url": f"/api/contents/{r['content_id']}/preview"})
    progress = {k: v for k, v in conn.execute("SELECT status, count(*) FROM calibration_items GROUP BY status")}
    return {"items": items, "total": total, "limit": limit, "offset": offset, "progress": progress}


def format_reasons(raw) -> list[str]:
    """Hard reasons as readable text (they are stored as {rule, detail} objects)."""
    data = json.loads(raw) if isinstance(raw, str) else (raw or [])
    out = []
    for h in data:
        if isinstance(h, dict):
            detail = h.get("detail") or h.get("reason") or ""
            out.append(f"{h.get('rule')}: {detail}" if h.get("rule") else str(detail))
        else:
            out.append(str(h))
    return out


# ----------------------------------------------------------------------------- metrics
def _pr(pairs: list[tuple[str | None, str]], classes: list[str]) -> list[dict]:
    """pairs: (predicted or None = abstained, truth). Precision = correct / predicted-as; recall = correct /
    truth-is (abstentions count as misses)."""
    out = []
    for c in classes:
        tp = sum(1 for p, t in pairs if p == c and t == c)
        pred = sum(1 for p, _ in pairs if p == c)
        truth = sum(1 for _, t in pairs if t == c)
        if pred == 0 and truth == 0:
            continue
        out.append({"class": c, "name": NODES[c].name if c in NODES else c, "correct": tp, "predicted": pred,
                    "actual": truth, "precision": round(tp / pred, 4) if pred else None,
                    "recall": round(tp / truth, 4) if truth else None})
    return out


def metrics(conn) -> dict:
    """Measured from human-confirmed labels only. ``holdout`` = random sample never used as reference
    examples (population estimate); ``challenge`` = boundary set (calibration examples; leave-one-out
    predictions; not a population estimate)."""
    st = state(conn) or {}
    lib = {k: v for k, v in conn.execute("SELECT status, count(*) FROM hierarchy_results GROUP BY status")}
    total = sum(lib.values())
    coverage = {"images": total, "specific": lib.get("specific", 0), "broad": lib.get("broad", 0),
                "ambiguous": lib.get("ambiguous", 0),
                "organized_share": round((lib.get("specific", 0) + lib.get("broad", 0)) / total, 4) if total else None,
                "specific_share": round(lib.get("specific", 0) / total, 4) if total else None}
    groups = {}
    for name, where in (("holdout", "ci.split='holdout'"), ("challenge", "ci.sample='challenge'"),
                        ("random_calibration", "ci.sample='random' AND ci.split='calibration'")):
        rows = conn.execute(f"""SELECT ci.label_json, h.result_json FROM calibration_items ci
                                JOIN hierarchy_results h ON h.content_id=ci.content_id
                                WHERE ci.status='confirmed' AND ci.label_json IS NOT NULL AND {where}""").fetchall()
        root_pairs, leaf_pairs, attr = [], [], {}
        for lab, res in rows:
            lab, res = json.loads(lab), json.loads(res)
            node = lab.get("node")
            if node:
                truth_root = "review" if node == "review" else (NODES[node].parent or node)
                root_pairs.append((res["root"], truth_root))
                pred_leaf = res["sub"] or res["root"]
                leaf_pairs.append((pred_leaf, node))
            dec = decided_attributes(res["attributes"])
            for a in LABEL_VALUES:
                if a in lab:
                    pv = dec.get(a)
                    s = attr.setdefault(a, {"labelled": 0, "correct": 0, "uncertain": 0})
                    s["labelled"] += 1
                    s["correct"] += pv == lab[a]
                    s["uncertain"] += pv in (None, "uncertain")
        for s in attr.values():
            s["accuracy"] = round(s["correct"] / s["labelled"], 4) if s["labelled"] else None
        auto = [p for p, _ in leaf_pairs if p]
        groups[name] = {"confirmed": len(rows), "labelled_nodes": len(leaf_pairs),
                        "automatic": len(auto), "abstained": len(leaf_pairs) - len(auto),
                        "root": _pr(root_pairs, ROOTS), "node": _pr(leaf_pairs, list(NODES)),
                        "attributes": attr}
    return {"state": st, "coverage": coverage, "samples": groups,
            "note": "Precision and recall are measured only from human-confirmed labels. Held-out items are never "
                    "used as reference examples; challenge-set figures describe boundary cases, not the library."}


def review_queue(conn, status: str, limit: int = 50, offset: int = 0, node: str | None = None) -> dict:
    """Hierarchy review lanes: ``ambiguous`` (no broad category) or ``broad`` (specific subcategory uncertain)."""
    args: list = [status]
    extra = ""
    if node:
        extra = " AND (root_key=? OR json_extract(result_json,'$.root_candidate')=?)"
        args += [node, node]
    total = conn.execute(f"SELECT count(*) FROM hierarchy_results WHERE status=?{extra}", args).fetchone()[0]
    rows = conn.execute(f"""SELECT content_id, root_key, confidence, reason FROM hierarchy_results WHERE status=?{extra}
                            ORDER BY confidence DESC, content_id LIMIT ? OFFSET ?""", [*args, limit, offset]).fetchall()
    return {"total": total, "items": [dict(r) for r in rows]}


__all__ = ["ATTRIBUTES", "TAXONOMY", "NODES", "classify_one", "evaluate", "ensure_taxonomy", "seed_calibration",
           "save_label", "calibration_items", "metrics", "format_reasons", "review_queue", "state"]
