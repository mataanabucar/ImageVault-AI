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
from . import domains as D
from . import manual_decisions as MD

HIERARCHY_VERSION = 5
SUB_MIN = 0.60            # a specific child needs this confidence
ROOT_MIN = 0.55           # a broad parent needs this confidence ...
ROOT_MARGIN = 0.15        # ... and this lead over the next parent
UNIVERSAL_ROOT_MIN = 0.49
UNIVERSAL_ROOT_MARGIN = 0.12
ATTR_DECIDED = 0.60       # attribute value shown as decided (else "uncertain")
DYE_EVIDENCE = 0.35       # a dye-based subcategory needs one dye / pattern value at least this strong
KNN_SCALE = 40.0          # image-image cosine -> logit units for calibration examples
KNN_TOP = 3
KNN_FULL_WEIGHT_AT = 12   # examples per attribute for full calibration weight
DETAIL_FOCUS_FULL = 0.5   # body / detail focus at which a partial body counts fully as a body / detail crop
LAYOUT_SEAM_MIN = 0.75    # a multi-photo layout (collage) needs a full-length panel seam (ai/layout.py)
# Reference learning (confirmed calibration-split examples; held-out labels never teach). Frozen configuration
# of the December 7, 2026 learning review (docs/REFERENCE-LEARNING-v0.4.0.md); evaluated alternatives are kept
# switchable for diagnostics. Universal profiles only; the legacy fashion profile keeps its original learning.
KNN_MIN_SIM = 0.0         # absolute similarity gate (0 = off; 0.60-0.75 lost the recovered garment cutouts)
KNN_LOCAL_SUPPORT = False # domain-local weighting (moved fabric swatches into Hand-Dyed Garments; not adopted)
COMPOSITION_WEIGHT = 1.0  # bounded composition learning (0.25-0.5 moved swatches into Hand-Dyed; not adopted)
LEARNING_MAPPINGS: tuple[str, ...] = ("digital_type",)   # descriptive fields that also teach scorer targets
BROAD_LEARNING = True     # broad-domain stage: confirmed examples of *any* domain may correct the broad domain
BROAD_MIN_SIM = 0.75      # ... only from a close example (cosine)
BROAD_MARGIN = 0.05       # ... that is clearly closer than the best example of any other domain (else abstain)
BROAD_SUPPORT = 2         # ... with at least this many examples of the domain at or above BROAD_MIN_SIM
BROAD_SCALE = 20.0        # logit shift per unit of margin
BROAD_SEMANTIC_FLOOR = 0.0  # zero-shot plausibility gate (did not separate good from bad matches; off)
BROAD_TYPICAL_SINGLE = True   # one example suffices when it is *typical* (its own zero-shot semantics agree with
                              # its label); a *corrective* example (label contradicts its look) needs BROAD_SUPPORT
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
_LEGACY_ROOTS = {n.key for n in TAXONOMY if n.parent is None}
TAXONOMY.extend(Node(key, title, None, title) for key, title in D.DOMAIN_NAMES.items()
                if key not in _LEGACY_ROOTS and key != "fashion")
TAXONOMY.extend(Node(f"{root}/{key}", title, root, title) for root, children in D.CHILDREN.items()
                for key, title, _ in children)
NODES = {n.key: n for n in TAXONOMY}
A_BROAD_KEYS = [k for k, _, _ in D.SCORING_ATTRIBUTES["broad_domain"]]
ROOTS = [n.key for n in TAXONOMY if n.parent is None]


def attributes_for(conn) -> tuple[dict, dict]:
    """(attributes, garment parent map) for one library: ``garment_type`` values come from the user-managed
    garment taxonomy (ai/garments.py); every type added after the v0.4.0 built-ins also contributes its first
    prompt to "garment visible", so a new kind of garment is recognised as clothing at all."""
    from . import garments
    types = garments.active(conn)
    attrs = dict(ATTRIBUTES)
    if types:
        attrs["garment_type"] = [(t["key"], t["name"], t["effective_prompts"]) for t in types]
        extra = [t["effective_prompts"][0] for t in types
                 if t["key"] not in garments.ORIGINAL_KEYS and t["effective_prompts"]]
        yes = [v for v in ATTRIBUTES["garment"] if v[0] == "yes"][0]
        attrs["garment"] = [(yes[0], yes[1], list(dict.fromkeys([*yes[2], *extra])))] + \
                           [v for v in ATTRIBUTES["garment"] if v[0] != "yes"]
    from . import photo_attributes
    for key, vals in photo_attributes.scored(conn).items():     # person presence, framing, focus, ... + custom
        if key not in attrs:
            attrs[key] = vals
    return attrs, garments.parents(conn)


def prompt_texts(attrs: dict | None = None) -> list[str]:
    return list(dict.fromkeys(p for vals in (attrs or ATTRIBUTES).values() for _, _, ps in vals for p in ps))


def learning_config() -> dict:
    return {"knn_min_sim": KNN_MIN_SIM, "local_support": KNN_LOCAL_SUPPORT, "composition_weight": COMPOSITION_WEIGHT,
            "mappings": list(LEARNING_MAPPINGS), "broad": BROAD_LEARNING, "broad_min_sim": BROAD_MIN_SIM,
            "broad_margin": BROAD_MARGIN, "broad_support": BROAD_SUPPORT, "broad_scale": BROAD_SCALE,
            "broad_semantic_floor": BROAD_SEMANTIC_FLOOR, "broad_typical_single": BROAD_TYPICAL_SINGLE}


def taxonomy_digest(label_digest: str = "", attrs: dict | None = None, gt_parents: dict | None = None,
                    profile: dict | None = None) -> str:
    payload = {"v": HIERARCHY_VERSION, "attrs": attrs or ATTRIBUTES, "gtp": gt_parents or {},
               "nodes": [n.__dict__ for n in TAXONOMY], "profile": profile,
               "thr": [SUB_MIN, ROOT_MIN, ROOT_MARGIN, UNIVERSAL_ROOT_MIN, UNIVERSAL_ROOT_MARGIN, KNN_SCALE,
                       DETAIL_FOCUS_FULL, LAYOUT_SEAM_MIN], "labels": label_digest}
    if profile is not None and not profile.get("legacy_fashion"):
        payload["learning"] = learning_config()                 # universal profiles only (fashion digests unchanged)
    return hashlib.sha1(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


# ----------------------------------------------------------------------------- scoring (pure)
@dataclass
class Detected:
    """Layer 1 for one content."""
    people_count: int | None = None              # detector count (boxes >= 0.6); None = detector never ran
    person_boxes: list | None = None             # [(score, bbox)] >= 0.3
    faces: int = 0
    caption: str | None = None
    panel_seam: float | None = None              # layout evidence; None = not measured
    objects: dict | None = None
    categories: dict | None = None
    ocr: str | None = None
    mask: bool = False
    camera: bool = False

    def as_dict(self) -> dict:
        strong = [s for s, _ in (self.person_boxes or []) if s >= 0.6]
        weak = [s for s, _ in (self.person_boxes or []) if s < 0.6]
        return {"people_count": self.people_count, "person_score": round(max(strong), 3) if strong else None,
                "uncertain_person_boxes": len(weak), "faces": self.faces, "caption": self.caption,
                "panel_seam": self.panel_seam, "ocr_excerpt": self.ocr[:360] if self.ocr else None,
                "mask_geometry": self.mask, "objects": self.objects or {}}


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def attribute_logits(emb: np.ndarray, vectors: dict[str, np.ndarray], scale: float, bias: float,
                     attrs: dict | None = None) -> dict[str, np.ndarray]:
    """{attribute: (N, V) value logits} - best prompt per value."""
    out = {}
    for attr, values in (attrs or ATTRIBUTES).items():
        cols = []
        for _, _, prompts in values:
            mat = np.stack([vectors[p] for p in prompts])
            mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-8)
            cols.append((emb @ mat.T).max(axis=1) * scale + bias)
        out[attr] = np.stack(cols, axis=1)
    return out


# Descriptive label fields -> scorer targets they also teach (attribute, value). A value the reviewer gave for the
# scorer attribute itself always wins over a mapped one. ``node`` maps a confirmed subcategory to its child scorer.
MAPPED_TARGETS: dict[str, dict[str, tuple[str, str]]] = {
    "digital_type": {"Screenshot": ("child_screens", "screenshot"), "Digital reference": ("child_screens", "reference"),
                     "Book page": ("child_documents", "book"), "Scanned document": ("child_documents", "scan"),
                     "Diagram": ("child_documents", "diagram")},
    "human_representation": {"Real person": ("visual_representation", "photograph"),
                             "Visible body part": ("visual_representation", "photograph"),
                             "Garment silhouette": ("visual_representation", "template"),
                             "Template or mask": ("visual_representation", "template"),
                             "Mannequin": ("visual_representation", "mannequin"),
                             "Ghost mannequin": ("visual_representation", "ghost"),
                             "Illustrated person": ("visual_representation", "graphic_person"),
                             "Graphic representation": ("visual_representation", "graphic_person")},
    # (Template / Illustration -> art children was evaluated and not adopted: it removed Illustrations from clear
    # cartoon illustrations; templates stay decided by mask geometry.)
    "graphic_subject": {"Logo": ("graphic_type", "logo"), "Marketing composition": ("graphic_type", "marketing"),
                        "Texture": ("garment", "no")},                     # a fabric swatch is not a garment
    "garment_visibility": {"Entire garment": ("garment", "yes"), "Most of garment": ("garment", "yes"),
                           "Part of garment": ("garment", "yes")},
    "product_presentation": {"Isolated product": ("composition", "isolated_product")},
}


def mapped_values(label: dict, enabled=None) -> dict[str, tuple[str, str]]:
    """{scorer attribute: (scorer value, source field)} implied by descriptive fields and a confirmed subcategory."""
    enabled = LEARNING_MAPPINGS if enabled is None else enabled
    out: dict[str, tuple[str, str]] = {}
    states = label.get("_field_states") or {}
    for field in enabled:
        if field == "node":
            node = label.get("node")
            if node in NODES and NODES[node].parent and f"child_{NODES[node].parent}" in D.SCORING_ATTRIBUTES:
                out.setdefault(f"child_{NODES[node].parent}", (node.split("/", 1)[1], "node"))
            continue
        hit = MAPPED_TARGETS.get(field, {}).get(label.get(field)) if field not in states else None
        if hit:
            out.setdefault(hit[0], (hit[1], field))
    return out


@dataclass
class References:
    """Confirmed calibration examples: attribute -> (content ids (R,), embeddings (R, D), value index (R,)).
    ``domains`` = example scope; ``broad`` = (ids, embeddings, broad-domain value index) for the broad stage;
    ``groups`` = duplicate groups per example (independent evaluation excludes same-group neighbours)."""
    by_attr: dict
    domains: dict | None = None
    broad: tuple | None = None
    groups: dict | None = None
    sources: dict | None = None               # (cid, attr) -> label field that taught it (mapped targets)

    @property
    def count(self) -> int:
        return len({int(i) for ids, _, _ in self.by_attr.values() for i in ids})


def _blocked(ids, rids, refs: References | None, independent: set | None) -> np.ndarray:
    """(N, R) True where example r may not inform image n: the image itself and, for images under independent
    evaluation (calibration items), examples from the same duplicate group."""
    mask = np.asarray(ids)[:, None] == np.asarray(rids)[None, :]
    groups = (refs.groups if refs else None) or {}
    if independent and groups:
        for i, cid in enumerate(ids):
            mine = groups.get(int(cid)) if int(cid) in independent else None
            if mine:
                mask[i] |= np.array([bool(mine & groups.get(int(r), set())) for r in rids])
    return mask


def knn_adjust(logits: dict[str, np.ndarray], emb: np.ndarray, ids: list[int], refs: References | None,
               scopes: list[str] | None = None, *, independent: set | None = None, trace: dict | None = None) -> dict:
    """Shift attribute logits towards the values of visually similar confirmed examples (leave-one-out).
    ``trace`` (optional) collects {row: {attr: [example ids used]}} for diagnostics."""
    if refs is None:
        return logits
    out = dict(logits)
    for attr, (rids, remb, rval) in refs.by_attr.items():
        if attr not in out or attr == "broad_domain" and refs.broad is not None:
            continue                                            # the broad stage owns the broad domain
        if len(rids) < 2 or len(set(rval.tolist())) < 2:
            continue
        sims = emb @ remb.T                                     # (N, R)
        allowed = ~_blocked(ids, rids, refs, independent)
        if scopes is not None:
            example_scopes = [refs.domains.get(int(cid)) if refs.domains else None for cid in rids]
            allowed &= np.asarray(scopes, dtype=object)[:, None] == np.asarray(example_scopes, dtype=object)[None, :]
        local = allowed.sum(axis=1)                             # examples available to each image (its domain)
        if KNN_MIN_SIM > 0:
            allowed &= sims >= KNN_MIN_SIM
        sims = np.where(allowed, sims, -np.inf)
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
        eligible = have.sum(axis=1) >= 2
        neutral = np.divide(np.nansum(s, axis=1, keepdims=True), np.maximum(have.sum(axis=1, keepdims=True), 1))
        s = np.where(have, s, neutral)
        s = np.nan_to_num(s - np.nanmax(s, axis=1, keepdims=True), nan=0.0)
        if KNN_LOCAL_SUPPORT:
            weight = np.minimum(1.0, local / KNN_FULL_WEIGHT_AT)[:, None]
        else:
            weight = min(1.0, len(rids) / KNN_FULL_WEIGHT_AT)
        if attr == "composition":
            weight = weight * COMPOSITION_WEIGHT
        out[attr] = out[attr] + weight * KNN_SCALE * np.where(eligible[:, None], s, 0)
        if trace is not None:
            for i in np.nonzero(eligible)[0]:
                order = np.argsort(-sims[i])[:KNN_TOP * 2]
                used = [int(rids[j]) for j in order if np.isfinite(sims[i, j])]
                if used:
                    trace.setdefault(int(i), {})[attr] = used
    return out


def broad_reference_adjust(logits: dict[str, np.ndarray], emb: np.ndarray, ids: list[int], refs: References | None,
                           *, independent: set | None = None, typical: np.ndarray | None = None
                           ) -> tuple[dict, dict[int, dict]]:
    """Broad-domain stage (before domain-specific refinement): a confirmed example of *any* domain can correct the
    broad domain, but only when it is close (``BROAD_MIN_SIM``), supported (``BROAD_SUPPORT``) and clearly closer
    than every example of another domain (``BROAD_MARGIN``); otherwise the stage abstains. It shifts the semantic
    broad-domain logits only: detector-based person rules and other hard exclusions in the router still apply.
    ``typical`` (R,) bool: the example's own zero-shot broad domain equals its label (see BROAD_TYPICAL_SINGLE).
    Returns (logits, {row: {domain, similarity, margin, examples}})."""
    if refs is None or refs.broad is None or "broad_domain" not in logits:
        return logits, {}
    rids, remb, rval = refs.broad
    if len(rids) < 2:
        return logits, {}
    sims = np.where(_blocked(ids, rids, refs, independent), -np.inf, emb @ remb.T)
    values = sorted(set(rval.tolist()))
    best = np.full((len(ids), len(values)), -np.inf)
    support = np.zeros((len(ids), len(values)), int)
    typical_hit = np.zeros((len(ids), len(values)), bool)
    for j, v in enumerate(values):
        cols = sims[:, rval == v]
        best[:, j] = cols.max(axis=1)
        support[:, j] = (cols >= BROAD_MIN_SIM).sum(axis=1)
        if typical is not None:
            typical_hit[:, j] = ((cols >= BROAD_MIN_SIM) & typical[rval == v][None, :]).any(axis=1)
    order = np.argsort(-best, axis=1)
    semantic = _softmax(logits["broad_domain"])                # zero-shot plausibility of each domain
    out = dict(logits)
    shift = np.zeros_like(out["broad_domain"])
    info: dict[int, dict] = {}
    for i in range(len(ids)):
        top = order[i, 0]
        s1 = best[i, top]
        s2 = best[i, order[i, 1]] if len(values) > 1 else -1.0
        margin = s1 - (s2 if np.isfinite(s2) else -1.0)
        enough = support[i, top] >= BROAD_SUPPORT or (BROAD_TYPICAL_SINGLE and typical_hit[i, top])
        if not (np.isfinite(s1) and s1 >= BROAD_MIN_SIM and margin >= BROAD_MARGIN and enough):
            continue
        v = values[top]
        if semantic[i, v] < BROAD_SEMANTIC_FLOOR:
            continue                                            # unverified: the image itself does not look like it
        shift[i, v] = BROAD_SCALE * margin
        cols = np.nonzero(rval == v)[0]
        near = cols[np.argsort(-sims[i, cols])][:3]
        info[i] = {"domain": A_BROAD_KEYS[v] if v < len(A_BROAD_KEYS) else v, "similarity": round(float(s1), 4),
                   "margin": round(float(margin), 4), "examples": [int(rids[j]) for j in near if sims[i, j] >= BROAD_MIN_SIM]}
    out["broad_domain"] = out["broad_domain"] + shift
    return out, info


def _dist(attr: str, probs: np.ndarray, attrs: dict | None = None) -> dict[str, float]:
    return {v: round(float(p), 4) for (v, _, _), p in zip((attrs or ATTRIBUTES)[attr], probs)}


def garment_decision(gtype: dict[str, float], garment_yes: float, gt_parents: dict | None) -> dict:
    """Hierarchical garment type: the most likely type when it is confident; otherwise the closest parent
    garment category whose aggregated score (own + descendants) is confident; otherwise uncertain."""
    from .garments import ancestors
    if garment_yes < 0.5 or not gtype:
        return {"key": None, "level": "none", "confidence": None}
    pm = gt_parents or {}
    k, p = _top(gtype)
    if p >= ATTR_DECIDED:
        return {"key": k, "level": "type", "confidence": round(float(p), 4)}
    agg = dict(gtype)
    for key, prob in gtype.items():
        for a in ancestors(key, pm):
            agg[a] = agg.get(a, 0.0) + prob
    groups = {v for v in pm.values() if v}
    for a in ancestors(k, pm):
        if agg.get(a, 0.0) >= ATTR_DECIDED:
            return {"key": a, "level": "group", "confidence": round(float(agg[a]), 4), "best_type": k}
    best = max((a for a in agg if a in groups), key=lambda a: agg[a], default=None)
    if best is not None and agg[best] >= ATTR_DECIDED:
        return {"key": best, "level": "group", "confidence": round(float(agg[best]), 4), "best_type": k}
    return {"key": None, "level": "uncertain", "confidence": round(float(p), 4), "best_type": k}


def _top(d: dict[str, float]) -> tuple[str, float]:
    k = max(d, key=d.get)
    return k, d[k]


def classify_one(det: Detected, probs: dict[str, np.ndarray], attrs_def: dict | None = None,
                 gt_parents: dict | None = None, profile: dict | None = None) -> dict:
    """Layers 2-3 for one content from its attribute distributions (rows of attribute softmaxes)."""
    A = attrs_def or ATTRIBUTES

    def _dist(attr, row):                     # values of this library's attribute definition
        return {v: round(float(x), 4) for (v, _, _), x in zip(A[attr], row)}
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
    if det.panel_seam is not None and det.panel_seam < LAYOUT_SEAM_MIN and comp.get("collage", 0.0) > 0:
        # A multi-photo layout has straight panel seams; without one, collage evidence (often reference
        # similarity to collages of the same garments) is discounted and the composition renormalised.
        col = comp["collage"]
        rest = 1.0 - col
        if rest > 1e-6:
            comp = {k: (0.0 if k == "collage" else v / rest) for k, v in comp.items()}
            if col >= 0.3:
                exclusions["graphics_marketing"].append(
                    f"Collage evidence {col:.2f} discounted: no panel seam in the layout check "
                    f"({det.panel_seam:.2f} < {LAYOUT_SEAM_MIN:.2f})")
    gtype = _dist("garment_type", probs["garment_type"])
    dye = _dist("dye", probs["dye"])
    graphic = _dist("graphic_type", probs["graphic_type"])
    attrs = {"person": person, "garment": garment, "garment_type": gtype, "dye": dye, "composition": comp,
             "graphic_type": graphic}
    # --- photography attributes (user-configurable); they describe the photo and never change ``present``
    photo = {k: _dist(k, probs[k]) for k in A if k not in ATTRIBUTES and k not in D.SCORING_ATTRIBUTES and k in probs}
    if photo:
        from .photo_attributes import evidence_adjust
        n_people = max(len(strong), det.people_count or 0)
        attrs.update(evidence_adjust(photo, present=present, body_share=body_share, n_people=n_people,
                                     faces=det.faces))
    focus = attrs.get("focus")
    detail_focus = (sum(focus.get(v, 0.0) for v in ("body_feature", "garment_detail"))
                    if focus and ("body_feature" in focus or "garment_detail" in focus) else None)
    universal = profile is not None and not profile["legacy_fashion"] and "broad_domain" in probs
    if universal:
        from . import domain_routing
        return domain_routing.route(det, probs, A, attrs, exclusions, present, person_note, gt_parents, profile)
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
            if detail_focus is not None:
                # A crop is a body / detail crop only when the photo is *about* the body or a detail; a cropped
                # model whose focus is the worn garment stays with the models.
                # Full weight once the focus is at least as likely the body / a detail as anything else.
                body_detail = (1 - whole) * min(1.0, detail_focus / DETAIL_FOCUS_FULL)
                if 1 - whole >= 0.5 and detail_focus < DETAIL_FOCUS_FULL:
                    exclusions["people_apparel/body_detail"].append(
                        f"Partial body, but the photo's focus is the garment or the model "
                        f"(body / detail focus {detail_focus:.2f} < {DETAIL_FOCUS_FULL:.2f})")
                whole = 1 - body_detail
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
            "attributes": rounded, "garment_type": garment_decision(gtype, garment["yes"], gt_parents),
            "detected": det.as_dict(), "person_note": person_note,
            "exclusions": {k: v for k, v in exclusions.items() if v}, "reason": reason}


def decided_attributes(attrs: dict, gdec: dict | None = None) -> dict:
    """{attribute: value | 'uncertain'} for display / metrics. garment_type / dye only when a garment is visible.
    ``gdec`` = the hierarchical garment decision (type, or parent garment category when the type is uncertain)."""
    out = {}
    for a, d in attrs.items():
        if a == "garment_type" and gdec is not None:
            out[a] = gdec.get("key") or (None if gdec.get("level") == "none" else "uncertain")
            continue
        if a in ("garment_type", "dye", "presentation") and attrs["garment"]["yes"] < 0.5:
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
    for cid, exif in conn.execute(
        "SELECT id, exif_json FROM contents WHERE exif_json IS NOT NULL AND id IN (SELECT value FROM json_each(?))", (js,)
    ):
        meta = json.loads(exif)
        out[cid].camera = bool(meta and (meta.get("DateTimeOriginal") or (meta.get("Make") and meta.get("Model"))))
    for cid, label, score in conn.execute(
        """SELECT content_id,label,max(score) FROM detections WHERE label<>'person' AND score>=0.45
           AND content_id IN (SELECT value FROM json_each(?)) GROUP BY content_id,label""", (js,)
    ):
        if out[cid].objects is None:
            out[cid].objects = {}
        out[cid].objects[label] = float(score)
    for cid, name, score in conn.execute(
        """SELECT cc.content_id,c.name,max(cc.score)
           FROM content_categories cc JOIN categories c ON c.id=cc.category_id
           WHERE c.kind='builtin' AND c.enabled=1 AND cc.state IN ('auto','confirmed')
           AND cc.content_id IN (SELECT value FROM json_each(?)) GROUP BY cc.content_id,c.name""", (js,)
    ):
        if out[cid].categories is None:
            out[cid].categories = {}
        out[cid].categories[name] = float(score if score is not None else 1.0)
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
            out[cid].ocr = cached_text(conn, cid, "ocr", any_model=True)
    from .layout import seams
    for cid, s in seams(conn, ids).items():
        if cid in out:
            out[cid].panel_seam = float(s)
    return out


def _label_rows(conn, split: str | None = "calibration"):
    where = "status='confirmed' AND label_json IS NOT NULL" + (" AND split=?" if split else "")
    return conn.execute(f"SELECT content_id, label_json FROM calibration_items WHERE {where} ORDER BY content_id",
                        (split,) if split else ()).fetchall()


def _labels_digest(rows) -> str:
    return hashlib.sha1(json.dumps([(r[0], r[1]) for r in rows]).encode()).hexdigest()[:12]


def current_digest(conn) -> str:
    """The digest an evaluation would write now (taxonomy, garment types, prompts, calibration labels)."""
    profile = D.load_profile(conn)
    attrs, gtp = evaluation_attributes(conn, profile)
    return taxonomy_digest(_labels_digest(_label_rows(conn, "calibration")), attrs, gtp, profile)


def load_references(conn, model: str, attrs: dict | None = None) -> tuple[References | None, str]:
    """Calibration-split confirmed labels -> per-attribute example embeddings. Held-out labels never teach.
    Confirmed garment types (including newly added ones) become positive examples of their type."""
    from .photo_attributes import legacy_person
    A = attrs or ATTRIBUTES
    rows = _label_rows(conn, "calibration")
    digest = _labels_digest(rows)
    if not rows:
        return None, digest
    vecs = {r[0]: np.frombuffer(r[1], np.float16).astype(np.float32) for r in conn.execute(
        "SELECT content_id, vector FROM embeddings WHERE model=? AND content_id IN (SELECT value FROM json_each(?))",
        (model, json.dumps([r[0] for r in rows])))}
    attr_map = {"garment": "garment", "garment_type": "garment_type", "dye": "dye", "composition": "composition",
                "graphic_type": "graphic_type", **{k: k for k in A if k not in ATTRIBUTES}}
    by_attr: dict = {}
    scopes = {}
    broad: list = []
    sources: dict = {}
    broad_keys = [x for x, _, _ in A["broad_domain"]] if "broad_domain" in A else []
    for cid, raw in rows:
        label = json.loads(raw)
        if label.get("_provenance") == "ai_assisted" or cid not in vecs:
            continue
        scope = label.get("broad_domain")
        node = NODES.get(label.get("node"))
        if not scope and node:
            scope = node.parent or node.key
        if scope in D.FASHION_ROOTS or (not scope and (label.get("garment_type") or label.get("dye"))):
            scope = "fashion"
        scopes[cid] = scope
        v = vecs[cid] / max(float(np.linalg.norm(vecs[cid])), 1e-8)
        person = label.get("person") or legacy_person(label.get("person_presence"))
        if person in ("person", "body_part"):
            by_attr.setdefault("person_split", []).append((cid, v, 0 if person == "person" else 1))
        states = label.get("_field_states") or {}
        taught = set()
        for la, attr in attr_map.items():
            value = label.get(la)
            if la in states or (la, value) in MD.UNKNOWN_VALUES:
                continue                         # unknown / not applicable never teaches
            names = [x for x, _, _ in A[attr]]
            if value in names:
                if BROAD_LEARNING and attr == "broad_domain":
                    continue                     # taught by the broad stage below
                by_attr.setdefault(attr, []).append((cid, v, names.index(value)))
                taught.add(attr)
        for attr, (value, field) in mapped_values(label).items():
            names = [x for x, _, _ in A.get(attr, ())]
            if attr in taught or attr in states or value not in names:
                continue                         # the reviewer's own value for the scorer attribute wins
            by_attr.setdefault(attr, []).append((cid, v, names.index(value)))
            sources[(cid, attr)] = field
        domain = label.get("broad_domain")
        if BROAD_LEARNING and domain in broad_keys:
            broad.append((cid, v, broad_keys.index(domain)))
    groups: dict = {}
    for gid, member in conn.execute(
            "SELECT group_id, content_id FROM dup_members WHERE content_id IN (SELECT value FROM json_each(?))",
            (json.dumps([r[0] for r in rows]),)):
        groups.setdefault(member, set()).add(gid)
    refs = References({a: (np.array([x[0] for x in xs]), np.stack([x[1] for x in xs]), np.array([x[2] for x in xs]))
                       for a, xs in by_attr.items()}, scopes,
                      broad=(np.array([x[0] for x in broad]), np.stack([x[1] for x in broad]),
                             np.array([x[2] for x in broad])) if broad else None,
                      groups=groups, sources=sources)
    return refs, digest


def _space(conn, need_model: bool, attrs: dict | None = None):
    from . import service
    model = service.embedding_key(conn)
    params = service._logit_cache(conn, need_model=need_model)
    attrs = attrs or ATTRIBUTES
    domain_keys = D.SCORING_ATTRIBUTES.keys()
    base = {key: values for key, values in attrs.items() if key not in domain_keys}
    domain = {key: values for key, values in attrs.items() if key not in base}
    vectors = service._text_vectors(conn, prompt_texts(base), need_model=need_model)
    if vectors is not None and domain:
        more = service._text_vectors(conn, prompt_texts(domain), need_model=need_model)
        vectors = None if more is None else {**vectors, **more}
    if params is None or vectors is None:
        raise RuntimeError("Prompt embeddings are not cached yet; run the hierarchy evaluation once with the model")
    return model, vectors, float(params[0]), float(params[1])


def evaluation_attributes(conn, profile):
    attrs, parents = attributes_for(conn)
    if not profile["legacy_fashion"]:
        attrs.update(D.SCORING_ATTRIBUTES)
    return attrs, parents


def classify_chunk(conn, ids: list[int], emb: np.ndarray, vectors, scale, bias, refs,
                   attrs: dict | None = None, gt_parents: dict | None = None,
                   profile: dict | None = None, *, compare=False):
    from ..config import get_settings
    logits = attribute_logits(emb, vectors, scale, bias, attrs)
    detections = _detected(conn, ids)
    universal = profile is not None and not profile["legacy_fashion"]
    if universal:
        candidates = [cid for cid, score in zip(ids, _softmax(logits["visual_representation"]))
                      if score[1] >= 0.12 or (cid in detections and detections[cid].people_count)]
        for cid, mask in D.thumbnail_masks(conn, candidates, get_settings().data_dir).items():
            if cid in detections:
                detections[cid].mask = mask

    def score(raw):
        probabilities = {a: _softmax(values) for a, values in raw.items()}
        return [classify_one(detections.get(cid, Detected()), {a: p[i] for a, p in probabilities.items()},
                             attrs, gt_parents, profile) for i, cid in enumerate(ids)]

    zero = score(logits) if universal or compare else None
    broad_info: dict = {}
    trace: dict = {}
    independent = _independent(conn, ids, refs) if universal else set()     # legacy fashion profile unchanged
    if universal:
        if not refs or "reference_learning" not in profile["rules"]:
            return (zero, zero) if compare else zero
        typical = None
        if BROAD_LEARNING and refs.broad is not None and BROAD_TYPICAL_SINGLE:
            own = attribute_logits(refs.broad[1], vectors, scale, bias, {"broad_domain": attrs["broad_domain"]})
            typical = own["broad_domain"].argmax(axis=1) == refs.broad[2]
        base, broad_info = broad_reference_adjust(logits, emb, ids, refs, independent=independent, typical=typical)
        stage = score(base) if broad_info else zero         # the broad stage decides the scope of refinement
        scopes = [r["broad_domain"] for r in stage]
    else:
        base, scopes = logits, None
    adjusted = score(knn_adjust(base, emb, ids, refs, scopes, independent=independent, trace=trace))
    for i, r in enumerate(adjusted):
        learned = {}
        if i in broad_info:
            learned["broad"] = {**broad_info[i], "zero_shot_domain": zero[i]["broad_domain"],
                                "changed": zero[i]["broad_domain"] != stage[i]["broad_domain"]}
        if i in trace:
            learned["attributes"] = trace[i]
        if learned:
            r["learning"] = learned
    return (adjusted, zero) if compare else adjusted


def _independent(conn, ids, refs) -> set:
    """Calibration items among ``ids``: their predictions are evaluation data, so same-duplicate-group examples
    are excluded (the image itself always is)."""
    if not refs or not refs.groups:
        return set()
    return {r[0] for r in conn.execute("SELECT content_id FROM calibration_items WHERE content_id IN "
                                       "(SELECT value FROM json_each(?))", (json.dumps([int(i) for i in ids]),))}


def evaluate(conn, ctx=None, *, need_model: bool = True, content_ids=None) -> dict:
    """Re-evaluate layers 2-4 from cached embeddings, detections, faces and captions (no image inference) and
    write ``hierarchy_results`` + automatic taxonomy assignments (``source='hier'``)."""
    from .service import iter_embeddings
    nodes = ensure_taxonomy(conn)
    profile = D.load_profile(conn)
    attrs, gtp = evaluation_attributes(conn, profile)
    model, vectors, scale, bias = _space(conn, need_model, attrs)
    refs, label_digest = load_references(conn, model, attrs)
    digest = taxonomy_digest(label_digest, attrs, gtp, profile)
    try:                                   # layout evidence from app-owned thumbnails (cheap, cached)
        from ..config import get_settings
        from .layout import ensure as ensure_layout
        ensure_layout(conn, get_settings().data_dir, None if content_ids is None else list(content_ids))
    except Exception:                      # missing thumbnails / settings: classify without layout evidence
        pass
    total = conn.execute("SELECT count(*) FROM embeddings WHERE model=?", (model,)).fetchone()[0]
    counts = {"specific": 0, "broad": 0, "ambiguous": 0}
    contributing: set[int] = set()
    broad_adjusted = 0
    done = 0
    tax_ids = json.dumps(list(nodes.values()))
    domain_keys = D.SCORING_ATTRIBUTES.keys()
    photo_keys = [k for k in attrs if k not in ATTRIBUTES and k not in domain_keys]
    for ids, mat in iter_embeddings(conn, chunk=1024, content_ids=content_ids):
        if ctx is not None:
            ctx.check()
        ids = [int(i) for i in ids]
        results = classify_chunk(conn, ids, np.asarray(mat, np.float32), vectors, scale, bias, refs, attrs, gtp, profile)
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
                learned = r.get("learning") or {}
                if (learned.get("broad") or {}).get("changed"):
                    broad_adjusted += 1
                if learned.get("broad"):
                    contributing.update(learned["broad"].get("examples", ()))
                for used in (learned.get("attributes") or {}).values():
                    contributing.update(used)
                for key in (r["root"], r["sub"]):
                    if key:
                        rows.append((cid, nodes[key], r["confidence"], now))
            conn.executemany("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                                VALUES (?,?,?,'hier','auto',?) ON CONFLICT(content_id,category_id) DO NOTHING""", rows)
            # automatic garment types; manual ('user') rows from confirmed labels are kept as they are
            conn.execute("""DELETE FROM content_garment_types WHERE source='auto'
                            AND content_id IN (SELECT value FROM json_each(?))""", (json.dumps(ids),))
            hidden = MD.suppressed(conn, ids)
            conn.executemany("""INSERT INTO content_garment_types(content_id,type_key,source,level,confidence,updated_at)
                                VALUES (?,?,'auto',?,?,?) ON CONFLICT(content_id) DO NOTHING""",
                             [(cid, r["garment_type"]["key"], r["garment_type"]["level"],
                               r["garment_type"]["confidence"], now)
                              for cid, r in zip(ids, results)
                              if r["garment_type"].get("key") and (cid, "garment_type") not in hidden])
            from .photo_attributes import write_auto
            write_auto(conn, ids, results, photo_keys, now, suppress=hidden)
        done += len(ids)
        if ctx is not None:
            ctx.progress(done, total, stage="hierarchy")
    learning_on = bool(refs) and ("reference_learning" in profile["rules"] or profile["legacy_fashion"])
    state = {"digest": digest, "model": model, "evaluated_at": utcnow(), "images": done, "counts": counts,
             "reference_examples": refs.count if refs and "reference_learning" in profile["rules"] else 0,
             "reference_contributing": sorted(contributing) if learning_on else [],
             "broad_adjusted": broad_adjusted, "profiles": profile["selected"],
             "learning_config": learning_config() if not profile["legacy_fashion"] else None}
    if content_ids is None:
        state["learning_set"] = learning_agreement(conn)
    from .service import _cache_put
    from ..learning.activation import reapply_if_active      # v0.5.0: an explicitly activated learned overlay
    overlay = reapply_if_active(conn, content_ids)
    if overlay is not None:
        state["learned_overlay"] = overlay
    from ..learning.hybrid import reapply_if_active as reapply_hybrid   # v0.5.0: an activated hybrid run
    hybrid = reapply_hybrid(conn, content_ids)
    if hybrid is not None:
        state["hybrid_overlay"] = hybrid
    _cache_put(conn, "hierarchy_state", state)
    if content_ids is None:
        _append_history(conn, state)
    return state


HISTORY_KEY = "hierarchy_learning_history"


def learning_agreement(conn) -> dict:
    """Automatic agreement with the human-verified *learning* labels (calibration split, node labelled). Learning
    items are predicted leave-one-out (never their own example), but these are development figures - not an
    estimate of library accuracy (that needs the held-out sample)."""
    rows = conn.execute("""SELECT ci.label_json, h.result_json FROM calibration_items ci
                           JOIN hierarchy_results h ON h.content_id=ci.content_id
                           WHERE ci.split='calibration' AND ci.status='confirmed' AND ci.label_json IS NOT NULL""").fetchall()
    items = broad = domain = exact = 0
    for lab, res in rows:
        lab, res = json.loads(lab), json.loads(res)
        node = lab.get("node")
        if lab.get("_provenance") == "ai_assisted" or not node:
            continue
        items += 1
        truth_root = "review" if node == "review" else (NODES[node].parent or node)
        broad += (res["root"] or "review") == truth_root
        exact += (res["sub"] or res["root"] or "review") == node
        if "broad_domain" in res:
            predicted = "review" if res["status"] == "ambiguous" else res["broad_domain"]
            domain += predicted == (lab.get("broad_domain") or ("review" if node == "review" else
                                    ("fashion" if truth_root in D.FASHION_ROOTS else truth_root)))
    return {"items": items, "broad": broad, "domain": domain, "exact": exact}


def _append_history(conn, state: dict) -> None:
    from .service import _cache_get, _cache_put
    hist = _cache_get(conn, HISTORY_KEY) or []
    hist.append({k: state.get(k) for k in ("evaluated_at", "digest", "images", "counts", "reference_examples",
                                           "broad_adjusted", "learning_set", "learning_config")}
                | {"reference_contributing": len(state.get("reference_contributing") or [])})
    _cache_put(conn, HISTORY_KEY, hist[-30:])


def state(conn) -> dict | None:
    from .service import _cache_get
    return _cache_get(conn, "hierarchy_state")


# ----------------------------------------------------------------------------- calibration set
CHALLENGE_SET = [3, 14, 26, 61, 42, 56, 162, 163, 167, 169, 175, 180, 161, 174, 178, 179, 313, 484, 618, 823,
                 177, 168, 171, 173, 25, 220, 326, 780]


def prepare_supervised_trial(conn, ids):
    """Tag an existing set of pending learning items without changing their split or labels."""
    from .service import _cache_put
    ids = [int(cid) for cid in ids]
    if not 12 <= len(ids) <= 20 or len(set(ids)) != len(ids):
        raise ValueError("Select 12 to 20 distinct trial images")
    with transaction(conn):
        eligible = {r[0] for r in conn.execute(
            """SELECT content_id FROM calibration_items
               WHERE split='calibration' AND status='pending' AND content_id IN (SELECT value FROM json_each(?))""",
            (json.dumps(ids),))}
        if eligible != set(ids):
            raise ValueError("Trial images must be pending learning items")
        _cache_put(conn, "calibration_supervised_trial", ids)
    return len(ids)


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


def _label_fields(conn=None) -> set[str]:
    fields = {*LABEL_VALUES, *D.LABELS}
    if conn is not None:
        from .photo_attributes import label_values
        fields.update(label_values(conn))
    return fields


def _clean_label(label: dict, conn=None) -> dict:
    """Validate a reviewer label. ``field_states`` = {field: 'unknown' | 'not_applicable'} (stored as
    ``_field_states``; the field then has no value) and ``node_scope`` = 'fixed' | 'infer' for a broad destination
    (stored as ``_node_scope``) are explicit; an omitted field stays unset (never read as unknown)."""
    from . import manual_decisions as MD
    label = dict(label or {})
    states = label.pop("field_states", None) or {}
    scope = label.pop("node_scope", None)
    for reserved in [k for k in label if k.startswith("_")]:
        label.pop(reserved)                      # provenance / states are only set through their own inputs
    if not isinstance(states, dict):
        raise ValueError("field_states must map fields to 'unknown' or 'not_applicable'")
    fields = _label_fields(conn)
    for k, v in states.items():
        if k not in fields:
            raise ValueError(f"Unknown label field {k!r}")
        if v not in MD.FIELD_STATES:
            raise ValueError(f"{k}: state must be one of {list(MD.FIELD_STATES)}")
        if label.get(k) not in (None, "", "unsure"):
            raise ValueError(f"{k} has both a value and the state {v!r}")
    if scope not in (None, "", *MD.NODE_SCOPES):
        raise ValueError(f"node_scope must be one of {list(MD.NODE_SCOPES)}")
    out = {}
    for k, allowed in LABEL_VALUES.items():
        v = label.get(k)
        if v in (None, "", "unsure"):
            continue
        if k == "garment_type" and conn is not None:
            from .garments import resolve_key
            key = resolve_key(conn, v) if isinstance(v, str) else None
            if key is None:
                raise ValueError(f"Unknown garment type {v!r}; add it first")
            out[k] = key
            continue
        if v not in allowed:
            raise ValueError(f"{k} must be one of {allowed} or unsure")
        out[k] = v
    if conn is not None:
        from .photo_attributes import clean_label_values, legacy_person
        out.update(clean_label_values(conn, {key: value for key, value in label.items()
                                           if key != "broad_domain" and key not in D.LABELS}))
        implied = legacy_person(out.get("person_presence"))
        if implied:
            out["person"] = implied                 # keeps the whole-person / body-part split learning
        elif "person_presence" in label:
            out.pop("person", None)                 # uncertain / custom presence: no legacy implication
    broad = label.get("broad_domain")
    if broad not in (None, "", "unsure"):
        if broad not in D.DOMAIN_NAMES and broad != "review":
            raise ValueError("Unknown broad content type")
        out["broad_domain"] = broad
    for key, values in D.LABELS.items():
        value = label.get(key)
        if value not in (None, "", "unsure"):
            if value not in values:
                raise ValueError(f"Unknown value for {key}")
            out[key] = value
    node = label.get("node")
    if node not in (None, "", "unsure"):
        if node not in NODES and node != "review":
            raise ValueError(f"node must be one of {list(NODES)} or 'review' / 'unsure'")
        out["node"] = node
    if label.get("note"):
        out["note"] = str(label["note"])[:500]
    if states:
        out["_field_states"] = dict(sorted(states.items()))
        if "person_presence" in states:
            out.pop("person", None)
    if scope and out.get("node") in NODES and NODES[out["node"]].parent is None:
        out["_node_scope"] = scope               # only meaningful for a broad (root) destination
    return out


def save_label(conn, content_ids: list[int], label: dict, *, status: str = "confirmed", merge: bool = False,
               provenance: str = "human") -> int:
    """Store a human label (one or many items: bulk). Confirmed node labels become manual taxonomy decisions
    (``content_categories`` source 'user', state 'confirmed') that the archive organization honours; the
    automatic prediction is kept separately for evaluation."""
    if status not in ("confirmed", "skipped", "pending"):
        raise ValueError("status must be confirmed, skipped or pending")
    clean = _clean_label(label or {}, conn)
    if provenance not in ("human", "ai_assisted"):
        raise ValueError("Unknown label provenance")
    nodes = node_ids(conn)
    if not nodes.keys() >= NODES.keys():
        nodes = ensure_taxonomy(conn)
    now = utcnow()
    n = 0
    with transaction(conn):
        for cid in dict.fromkeys(int(c) for c in content_ids):
            row = conn.execute("SELECT label_json,split FROM calibration_items WHERE content_id=?", (cid,)).fetchone()
            if row is None:
                if not conn.execute("SELECT 1 FROM contents WHERE id=?", (cid,)).fetchone():
                    raise KeyError(cid)
                pos = conn.execute("SELECT coalesce(max(position),0)+1 FROM calibration_items").fetchone()[0]
                conn.execute("""INSERT INTO calibration_items(content_id,sample,split,position,status,updated_at)
                                VALUES (?,'manual','calibration',?,'pending',?)""", (cid, pos, now))
                row = (None, "calibration")
            if provenance == "ai_assisted" and row[1] == "holdout":
                raise ValueError("Held-out labels require independent human verification")
            old = json.loads(row[0]) if (merge and row[0]) else {}
            merged = {**old, **clean}
            if "person_presence" in clean and "person" not in clean:
                merged.pop("person", None)          # e.g. presence -> 'uncertain': drop the stale legacy implication
            # explicit states and values exclude each other; the latest input wins per field
            states = {k: v for k, v in (old.get("_field_states") or {}).items() if k not in clean}
            states.update(clean.get("_field_states") or {})
            for k in states:
                merged.pop(k, None)
            merged.pop("_field_states", None)
            if states:
                merged["_field_states"] = dict(sorted(states.items()))
            if "node" in clean and "_node_scope" not in clean:
                merged.pop("_node_scope", None)
            if "person_presence" in states:
                merged.pop("person", None)
            if provenance == "ai_assisted":
                merged["_provenance"] = provenance
            elif not merge:
                merged.pop("_provenance", None)
            conn.execute("UPDATE calibration_items SET label_json=?, status=?, updated_at=? WHERE content_id=?",
                         (json.dumps(merged) if merged else None, status, now, cid))
            # manual taxonomy decision mirrors the confirmed node label; the automatic prediction of the last
            # evaluation is restored underneath it (resolution filters it by the decision, ai/manual_decisions.py)
            conn.execute(f"""DELETE FROM content_categories WHERE content_id=? AND source='user'
                             AND category_id IN (SELECT value FROM json_each(?))""", (cid, json.dumps(list(nodes.values()))))
            auto = conn.execute("SELECT root_key, sub_key, confidence FROM hierarchy_results WHERE content_id=?",
                                (cid,)).fetchone()
            for key in (auto[0], auto[1]) if auto else ():
                if key in nodes:
                    conn.execute("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                                    VALUES (?,?,?,'hier','auto',?) ON CONFLICT(content_id,category_id) DO NOTHING""",
                                 (cid, nodes[key], auto[2], now))
            node = merged.get("node") if status == "confirmed" else None
            if node and node in NODES:
                chain = [node] + ([NODES[node].parent] if NODES[node].parent else [])
                for key in chain:
                    conn.execute("""INSERT INTO content_categories(content_id,category_id,score,source,state,updated_at)
                                    VALUES (?,?,NULL,'user','confirmed',?) ON CONFLICT(content_id,category_id) DO UPDATE
                                    SET source='user',state='confirmed',updated_at=excluded.updated_at""",
                                 (cid, nodes[key], now))
            states = (merged.get("_field_states") or {}) if status == "confirmed" else {}
            _sync_manual_garment(conn, cid, merged.get("garment_type") if status == "confirmed" else None, now,
                                 suppress="garment_type" in states)
            from .photo_attributes import sync_manual
            sync_manual(conn, cid, merged if status == "confirmed" else None, now, suppress=set(states))
            n += 1
    return n


def _sync_manual_garment(conn, cid: int, key: str | None, now: str, *, suppress: bool = False) -> None:
    """A confirmed garment type label is a manual assignment that re-evaluation never replaces; removing the
    label restores the automatic decision stored with the last evaluation. A garment type the reviewer marked
    unknown / not applicable has no automatic value either (``suppress``)."""
    conn.execute("DELETE FROM content_garment_types WHERE content_id=? AND source='user'", (cid,))
    if suppress:
        conn.execute("DELETE FROM content_garment_types WHERE content_id=?", (cid,))
        return
    if key:
        conn.execute("""INSERT INTO content_garment_types(content_id,type_key,source,level,confidence,updated_at)
                        VALUES (?,?,'user','type',NULL,?) ON CONFLICT(content_id) DO UPDATE SET
                        type_key=excluded.type_key, source='user', level='type', confidence=NULL,
                        updated_at=excluded.updated_at""", (cid, key, now))
        return
    row = conn.execute("SELECT json_extract(result_json,'$.garment_type') FROM hierarchy_results WHERE content_id=?",
                       (cid,)).fetchone()
    g = json.loads(row[0]) if row and row[0] else None
    if g and g.get("key"):
        conn.execute("""INSERT INTO content_garment_types(content_id,type_key,source,level,confidence,updated_at)
                        VALUES (?,?,'auto',?,?,?) ON CONFLICT(content_id) DO NOTHING""",
                     (cid, g["key"], g.get("level"), g.get("confidence"), now))


def _destination_for(conn, cid: int, archive) -> str | None:
    from ..organization import resolve
    return resolve(conn, [cid], archive).get(cid, {}).get("rel_dir")


def calibration_items(conn, *, sample: str | None = None, split: str | None = None, status: str | None = None,
                      archive=None, limit: int = 200, offset: int = 0) -> dict:
    """Items with prediction, decided attributes, exclusion reasons, custom-category evidence and destination."""
    where, args = ["1=1"], []
    trial_sample = sample == "trial"
    if trial_sample:
        from .service import _cache_get
        where.append("ci.split='calibration' AND ci.content_id IN (SELECT value FROM json_each(?))")
        args.append(json.dumps(_cache_get(conn, "calibration_supervised_trial") or []))
        sample = None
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
    auto_dest = resolve(conn, ids, archive, automatic=True) if ids else {}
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
        blind = r["split"] == "holdout" and r["status"] != "confirmed"
        result = json.loads(r["result_json"]) if r["result_json"] and not blind else None
        d = {} if blind else dest.get(r["content_id"], {})
        items.append({"content_id": r["content_id"], "sample": r["sample"], "split": r["split"],
                      "position": r["position"], "status": r["status"],
                      "label": {k: v for k, v in json.loads(r["label_json"]).items() if not k.startswith("_")}
                               if r["label_json"] else None,
                      "field_states": (json.loads(r["label_json"]).get("_field_states") or {}) if r["label_json"] else {},
                      "node_scope": (json.loads(r["label_json"]).get("_node_scope") if r["label_json"] else None),
                      "provenance": (json.loads(r["label_json"]).get("_provenance", "human")
                                     if r["label_json"] and r["status"] == "confirmed" else None),
                      "prediction": result,
                      "decided": decision_for(result) if result else None,
                      "categories": [] if blind else evid.get(r["content_id"], []),
                      "destination": {"rel_dir": d.get("rel_dir"), "reason": d.get("reason"),
                                      "primary": d.get("primary_name"), "sub": d.get("sub_name"),
                                      "manual_decision": d.get("manual_decision")},
                      "automatic_destination": None if blind else {
                          "rel_dir": auto_dest.get(r["content_id"], {}).get("rel_dir"),
                          "reason": auto_dest.get(r["content_id"], {}).get("reason")},
                      "thumb_url": f"/api/thumbs/{r['content_id']}",
                      "preview_url": f"/api/contents/{r['content_id']}/preview"})
    if trial_sample:
        progress = {k: v for k, v in conn.execute(
            "SELECT status,count(*) FROM calibration_items WHERE content_id IN (SELECT value FROM json_each(?)) GROUP BY status",
            (args[0],))}
    else:
        progress = {k: v for k, v in conn.execute("SELECT status, count(*) FROM calibration_items GROUP BY status")}
    return {"items": items, "total": total, "limit": limit, "offset": offset, "progress": progress}


def decision_for(result, *, scoped=True):
    decided = decided_attributes(result["attributes"], result.get("garment_type"))
    if "broad_domain" in result:
        domain = result["broad_domain"]
        group = D.GROUP_BY_DOMAIN.get(domain)
        allowed = {"person", *D.GROUPS["universal"], *D.GROUPS.get(group, ())}
        if scoped:
            decided = {key: value for key, value in decided.items() if key in allowed or key.startswith("x_")}
        decided.update(result.get("context_attributes", {}), broad_domain=domain)
    return decided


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
    for name, where in (("holdout", "ci.split='holdout' AND ci.sample<>'fresh'"), ("challenge", "ci.sample='challenge'"),
                        ("random_calibration", "ci.sample='random' AND ci.split='calibration'"),
                        ("fresh_holdout", "ci.sample='fresh'"), ("targeted", "ci.sample IN ('targeted','manual')")):
        rows = conn.execute(f"""SELECT ci.label_json, h.result_json FROM calibration_items ci
                                JOIN hierarchy_results h ON h.content_id=ci.content_id
                                WHERE ci.status='confirmed' AND ci.label_json IS NOT NULL AND {where}""").fetchall()
        root_pairs, leaf_pairs, attr = [], [], {}
        from .garments import ancestors, parents as _gparents
        from .photo_attributes import label_only
        gpm = _gparents(conn)
        unsure = label_only(conn) | MD.UNKNOWN_VALUES
        for lab, res in rows:
            lab, res = json.loads(lab), json.loads(res)
            if lab.get("_provenance") == "ai_assisted":
                continue
            node = lab.get("node")
            if node:
                truth_root = "review" if node == "review" else (NODES[node].parent or node)
                root_pairs.append((res["root"] or "review", truth_root))
                pred_leaf = res["sub"] or res["root"] or "review"
                leaf_pairs.append((pred_leaf, node))
            dec = decision_for(res, scoped=False)
            for a in [*LABEL_VALUES, *(k for k in dec if k not in LABEL_VALUES)]:
                if a in lab and (a, lab[a]) not in unsure:
                    pv = dec.get(a)
                    s = attr.setdefault(a, {"labelled": 0, "correct": 0, "uncertain": 0})
                    s["labelled"] += 1
                    if a == "garment_type":
                        # a predicted type under a labelled parent category is correct; a predicted parent of the
                        # labelled type is a correct-but-broad abstention (counted as uncertain, not correct)
                        s["correct"] += pv == lab[a] or (pv is not None and lab[a] in ancestors(pv, gpm))
                        s["uncertain"] += pv in (None, "uncertain") or (pv in ancestors(lab[a], gpm))
                        continue
                    s["correct"] += pv == lab[a]
                    s["uncertain"] += pv in (None, "uncertain")
        for s in attr.values():
            s["accuracy"] = round(s["correct"] / s["labelled"], 4) if s["labelled"] else None
        auto = [p for p, _ in leaf_pairs if p and p != "review"]
        groups[name] = {"confirmed": sum(json.loads(r[0]).get("_provenance") != "ai_assisted" for r in rows),
                        "ai_assisted": sum(json.loads(r[0]).get("_provenance") == "ai_assisted" for r in rows), "labelled_nodes": len(leaf_pairs),
                        "automatic": len(auto), "abstained": len(leaf_pairs) - len(auto),
                        "root": _pr(root_pairs, [*ROOTS, "review"]), "node": _pr(leaf_pairs, [*NODES, "review"]),
                        "attributes": attr}
    from .calibration_review import CONTAMINATION_KEY, _settings_get
    return {"state": st, "coverage": coverage, "samples": groups,
            "holdout_used_for_selection": _settings_get(conn, CONTAMINATION_KEY),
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
