"""Structured category rules engine (v0.3.1, docs/CONTRACT-v0.4.0.md C1). Pure: numpy only, no DB, no models.

A category is evaluated per content in a fixed order that every code path shares:

1. Detector constraints (``people``, ``objects``; COCO labels). An unknown result (detector never ran, or
   ``detector_version`` too old for a non-person label) caps the decision at ``review`` (reason ``unknown``);
   it is never treated as absence. Ambiguous person evidence under ``people.max`` (a 0.3-0.6 person box,
   a small or cropped low-score box, or semantic body/model evidence close to the positive evidence) caps
   the decision at ``review``: it can never be ``strong`` or ``possible``.
2. Hard semantic ``exclude`` (and ``context.exclude`` unless context is ``off``): ``rejected`` with a hard
   reason; near-ties cap at ``review``.
3. Required groups: AND across groups, OR within a group. Each group is scored on an absolute scale against
   a fixed background vocabulary (naming/describe.CONCEPTS), never against the other categories. The
   category base score is the weakest group; a group below ``threshold - band`` fails the category and
   nothing later can undo that.
4. Soft evidence: ``prefer``, ``avoid``, context boost (capped), learned / explicit reference examples,
   Florence-2 caption keywords (verification). Soft evidence never undoes a hard rejection or a failed group.
5. Tier: ``strong`` / ``possible`` (>= threshold) / ``review`` (band below threshold, or uncertainty) /
   ``rejected``.

Score units and threshold calibration
-------------------------------------
For a group, ``raw = sigmoid(l_best - m_bg)``: ``l_best`` is the SigLIP logit (``scale*cos + bias``) of the
group's best prompt and ``m_bg`` the log-mean-exp of the 3 strongest background concepts (concepts that are
near-synonyms of the group's own prompts, text cosine >= 0.9, are left out so a prompt never competes with
itself). ``raw = 0.5`` means "as good as the best generic description of the image".

Category thresholds were relative softmax shares in v0.1-v0.3 (built-ins 0.10-0.86, custom default 0.5,
typical custom 0.3-0.5). Scores are reported in the same 0..1 "threshold units" through the fixed affine map
``score = clip((raw - 0.30) / 0.50, 0, 1)``, i.e. ``threshold t <=> raw = 0.30 + 0.5 t``:

==========  ===========  ==================================================
threshold   raw share    meaning
==========  ===========  ==================================================
0.15        0.375        prompt may lose a little to the best background
0.42        0.51         prompt must at least tie the best background
0.50        0.55         prompt must beat the background
0.86        0.73         prompt must clearly beat the background
==========  ===========  ==================================================

Groups compete with the background, so a generic prompt ("a garment") loses to more specific concepts
("shirt", "tank top"): list concrete alternatives in one OR group (["a shirt", "a tank top", "a dress",
"shorts"]); every alternative masks its own synonyms. Measured on a copy of a real 5.3k-image library
(custom "Ice dyes" category, threshold 0.42): legacy 2,296 matches incl. models; rules {require: garment
prompts, people.max 0, exclude model/person} 1,882 (people rejected, review 26); adding the group of garment
alternatives removes logo/screenshot graphics (10/10 sampled) and keeps 1,607.

With the map above, existing custom thresholds keep their meaning ("higher = stricter", ~0.4-0.5 = "clearly this") without a
global threshold change. ``sensitivity`` shifts one category's effective threshold (strict +0.05, loose
-0.05) and its review band. Scores are uncalibrated model scores, never probabilities (R-E4).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

import numpy as np

RULES_SCORING_VERSION = 3

SENSITIVITY = {
    #            threshold shift, review band, strong margin, body margin (cos), exclude near-tie (cos)
    "strict":   {"shift": 0.05, "band": 0.06, "strong": 0.20, "body": 0.030, "near": 0.015},
    "balanced": {"shift": 0.00, "band": 0.08, "strong": 0.15, "body": 0.020, "near": 0.010},
    "loose":    {"shift": -0.05, "band": 0.10, "strong": 0.12, "body": 0.010, "near": 0.005},
}
RAW_OFFSET, RAW_SPAN = 0.30, 0.50
SYNONYM_COS = 0.90
BACKGROUND_TOP = 3
PERSON_COUNT_MIN = 0.6          # people_count / hard person evidence (unchanged since v0.2)
DETECTION_MIN = 0.3             # stored detections (detector_version 2)
OBJECT_PRESENT = 0.6
SMALL_BOX_AREA = 0.05
BODY_SHARE_MIN = 0.40
EXCLUDE_SHARE = 0.50
EXCLUDE_NEAR_SHARE = 0.40
PREFER_WEIGHT = 0.10
AVOID_SLOPE, AVOID_OFFSET, AVOID_CAP = 8.0, 0.10, 0.35
CONTEXT_STEP, CONTEXT_CAP = 0.015, 0.04
LEARNED_WEIGHT, LEARNED_BASELINE, LEARNED_CAP = 0.5, 0.55, 0.15
CAPTION_STEP, CAPTION_CAP = 0.035, 0.10

# Semantic person/body probes: "is there a (partial) human in this picture?" (scored like a group).
BODY_PROMPTS = ["a photo of a person", "a model wearing clothes", "a person wearing a shirt",
                "a woman or man posing for a photo", "a person's arm, leg or torso", "a human body"]
_PERSON_WORDS = re.compile(r"\b(person|people|man|men|woman|women|girl|boy|lady|guy|model|child|kid|"
                           r"baby|someone|wearing|selfie|portrait)s?\b", re.I)

DEFAULT_RULES = {
    "require": [], "prefer": [], "exclude": [], "avoid": [],
    "people": {"min": None, "max": None},
    "objects": {"require": [], "exclude": []},
    "context": {"mode": "off", "include": [], "exclude": []},
    "sensitivity": "balanced", "verification": "balanced",
    "references": {"positive": [], "negative": []},
}
_STOP_WORDS = set("photo image picture several with from people person group plain background close large small "
                  "or in of a an the any no and on".split())


# ----------------------------------------------------------------------------- rules documents
def _texts(values, name) -> list[str]:
    if values is None:
        return []
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"{name} must be a list of strings")
    return [v.strip() for v in values if v.strip()]


def _count(value, name):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer or null")
    return value


def normalize_rules(rules: dict | None) -> dict:
    """Validate a ``rules_json`` document and fill defaults. Raises ValueError with a readable message."""
    rules = dict(rules or {})
    unknown = set(rules) - set(DEFAULT_RULES)
    if unknown:
        raise ValueError(f"unknown rule fields: {', '.join(sorted(unknown))}")
    require = rules.get("require") or []
    if not isinstance(require, list):
        raise ValueError("require must be a list of prompt groups")
    groups = []
    for group in require:
        group = _texts([group] if isinstance(group, str) else group, "require group")
        if group:
            groups.append(group)
    people = rules.get("people") or {}
    objects = rules.get("objects") or {}
    context = rules.get("context") or {}
    references = rules.get("references") or {}
    out = {
        "require": groups,
        "prefer": _texts(rules.get("prefer"), "prefer"),
        "exclude": _texts(rules.get("exclude"), "exclude"),
        "avoid": _texts(rules.get("avoid"), "avoid"),
        "people": {"min": _count(people.get("min"), "people.min"), "max": _count(people.get("max"), "people.max")},
        "objects": {"require": [v.casefold() for v in _texts(objects.get("require"), "objects.require")],
                    "exclude": [v.casefold() for v in _texts(objects.get("exclude"), "objects.exclude")]},
        "context": {"mode": context.get("mode") or "off",
                    "include": _texts(context.get("include"), "context.include"),
                    "exclude": _texts(context.get("exclude"), "context.exclude")},
        "sensitivity": rules.get("sensitivity") or "balanced",
        "verification": rules.get("verification") or "balanced",
        "references": {k: [int(v) for v in (references.get(k) or [])] for k in ("positive", "negative")},
    }
    if out["context"]["mode"] not in ("off", "boost", "require"):
        raise ValueError("context.mode must be off, boost or require")
    if out["sensitivity"] not in SENSITIVITY:
        raise ValueError("sensitivity must be strict, balanced or loose")
    if out["verification"] not in ("fast", "balanced", "advanced"):
        raise ValueError("verification must be fast, balanced or advanced")
    p = out["people"]
    if p["min"] is not None and p["max"] is not None and p["min"] > p["max"]:
        raise ValueError("people.min must not exceed people.max")
    return out


def synthesize_rules(prompts: list[str], negatives: list[str]) -> dict:
    """Legacy custom category (rules_json NULL): every prompt is one OR group; negatives are soft ``avoid``.
    Folder/filename words stay weak evidence as before (context boost, gated by the use_path_context pref)."""
    rules = normalize_rules({"require": [list(prompts)] if prompts else [], "avoid": list(negatives)})
    rules["context"]["mode"] = "boost"
    return rules


def effective_rules(kind: str, prompts, negatives, rules_json: str | dict | None) -> dict | None:
    """Rules the engine evaluates, or None for a built-in on measured legacy scoring (D-21)."""
    if isinstance(rules_json, str):
        rules_json = json.loads(rules_json) if rules_json.strip() else None
    if rules_json is None:
        return None if kind == "builtin" else synthesize_rules(prompts, negatives)
    rules = normalize_rules(rules_json)
    if not rules["require"] and prompts:
        # A rules document without "Must show" groups (e.g. the rules editor's draft of a built-in) keeps the
        # category's prompts as its positive evidence. Before v0.4.0 refinement the prompts were dropped and
        # every image scored 1.0 (Product photography preview: 1,388 / 1,388 strong).
        rules["require"] = [list(prompts)]
    return rules


def rules_digest(kind: str, prompts, negatives, rules_json: str | dict | None, threshold: float,
                 legacy_version: int = 2) -> str:
    """Hash of everything that changes a category's decisions (prompts, negatives, rules, threshold, version)."""
    rules = effective_rules(kind, prompts or [], negatives or [], rules_json)
    payload = {"v": RULES_SCORING_VERSION if rules is not None else f"legacy{legacy_version}",
               "prompts": list(prompts or []), "negatives": list(negatives or []), "rules": rules,
               "threshold": round(float(threshold), 6)}
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def rule_texts(rules: dict) -> list[str]:
    """Every prompt that needs a text embedding (stable order, unique)."""
    out = [t for g in rules["require"] for t in g] + rules["prefer"] + rules["exclude"] + rules["avoid"]
    return list(dict.fromkeys(out))


def words(value: str) -> set[str]:
    found = re.findall(r"[^\W\d_]{3,}", value.casefold())
    return {w.removesuffix("s") if len(w) > 4 else w for w in found if w not in _STOP_WORDS}


# ----------------------------------------------------------------------------- compiled inputs
@dataclass
class Space:
    """Fixed background vocabulary + body probes in the active embedding space."""
    concepts: np.ndarray          # (B, D) normalized
    body: np.ndarray              # (K, D) normalized
    scale: float
    bias: float


@dataclass
class Detections:
    """Stored detector output for one content. version None = v0.2/0.3 (only person boxes >= 0.6 stored)."""
    people_count: int | None
    version: int | None = None
    objects: list = field(default_factory=list)    # [(label, score, [x0,y0,x1,y1])]


@dataclass
class Item:
    detections: Detections | None = None
    path_words: set | None = None       # None = path context not used
    caption: str | None = None


@dataclass
class Evaluation:
    decision: str
    score: float | None
    hard_reasons: list = field(default_factory=list)
    signals: list = field(default_factory=list)


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


@dataclass
class Compiled:
    id: int
    name: str
    threshold: float
    rules: dict
    digest: str = ""
    groups: list = field(default_factory=list)        # [(P,D)]
    prefer: np.ndarray | None = None
    exclude: np.ndarray | None = None
    avoid: np.ndarray | None = None
    positives: np.ndarray | None = None              # reference centroids (D,)
    negatives: np.ndarray | None = None
    reference_count: int = 0

    @property
    def verification(self) -> str:
        return self.rules["verification"]


def compile_category(cat_id: int, name: str, threshold: float, rules: dict, vectors: dict[str, np.ndarray],
                     digest: str = "") -> Compiled:
    """vectors: prompt text -> embedding (missing texts raise KeyError)."""
    def mat(texts):
        return _unit(np.stack([vectors[t] for t in texts])) if texts else None
    return Compiled(cat_id, name, float(threshold), rules, digest, [mat(g) for g in rules["require"]],
                    mat(rules["prefer"]), mat(rules["exclude"]), mat(rules["avoid"]))


def set_references(cat: Compiled, positives: np.ndarray | None, negatives: np.ndarray | None) -> None:
    def centroid(m):
        return None if m is None or not len(m) else _unit(np.asarray(m, np.float32).mean(0))
    cat.positives, cat.negatives = centroid(positives), centroid(negatives)
    cat.reference_count = (0 if positives is None else len(positives)) + (0 if negatives is None else len(negatives))


# ----------------------------------------------------------------------------- scoring
def to_units(raw):
    return np.clip((np.asarray(raw, np.float64) - RAW_OFFSET) / RAW_SPAN, 0.0, 1.0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))


def _share(emb: np.ndarray, mat: np.ndarray, space: Space, bg_logits: np.ndarray):
    """(raw share vs background, best logit, best cosine) for a prompt set."""
    cos = emb @ mat.T
    best_cos = cos.max(axis=1)
    best = best_cos * space.scale + space.bias
    if not len(space.concepts):
        return _sigmoid(best), best, best_cos
    keep = (space.concepts @ mat.T).max(axis=1) < SYNONYM_COS
    sub = bg_logits[:, keep]
    if sub.shape[1] == 0:
        return _sigmoid(best), best, best_cos
    k = min(BACKGROUND_TOP, sub.shape[1])
    top = np.partition(sub, -k, axis=1)[:, -k:]
    peak = top.max(axis=1, keepdims=True)
    m = peak[:, 0] + np.log(np.exp(top - peak).mean(axis=1))
    return _sigmoid(best - m), best, best_cos


def _box_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _cropped(b):
    return b[0] <= 0.01 or b[1] <= 0.01 or b[2] >= 0.99 or b[3] >= 0.99


def _detector(rules: dict, det: Detections | None, body_close: bool, body_detail: str):
    """Hard reasons, review caps and signals from the detector constraints (step 1)."""
    hard, caps, signals = [], [], []
    people, objects = rules["people"], rules["objects"]
    wants_people = people["min"] is not None or people["max"] is not None
    if not wants_people and not objects["require"] and not objects["exclude"]:
        return hard, caps, signals
    if det is None or det.people_count is None:
        caps.append({"rule": "unknown", "detail": "Object detector has not analyzed this image"})
        return hard, caps, signals
    persons = [(s, b) for label, s, b in det.objects if label == "person"]
    count = det.people_count
    weak = [(s, b) for s, b in persons if DETECTION_MIN <= s < PERSON_COUNT_MIN]
    if wants_people:
        signals.append({"kind": "detector", "label": f"Person detector counted {count}", "value": count})
        if people["max"] is not None and count > people["max"]:
            hard.append({"rule": "people.max", "detail": f"{count} people detected (allowed {people['max']})"})
        elif people["max"] is not None and count == people["max"]:
            if weak:
                small = sum(_box_area(b) < SMALL_BOX_AREA or _cropped(b) for _, b in weak)
                caps.append({"rule": "people.ambiguous",
                             "detail": f"{len(weak)} uncertain person box(es) (score 0.3-0.6"
                                       + (f", {small} small or cropped" if small else "") + ")"})
            if body_close:
                caps.append({"rule": "people.ambiguous", "detail": body_detail})
        if people["min"] is not None and count < people["min"]:
            if count + len(weak) >= people["min"]:
                caps.append({"rule": "people.ambiguous", "detail": "Uncertain person boxes could reach people.min"})
            else:
                hard.append({"rule": "people.min", "detail": f"{count} people detected (needs {people['min']})"})
    labels = [v for v in objects["require"] + objects["exclude"] if v != "person"]
    if labels and (det.version or 0) < 2:
        caps.append({"rule": "unknown", "detail": "Image was analyzed by an older detector (objects unknown)"})
        labels = []
    best: dict[str, float] = {}
    for label, s, _ in det.objects:
        best[label] = max(best.get(label, 0.0), s)
    if "person" in objects["require"] + objects["exclude"]:
        best["person"] = max(best.get("person", 0.0), 1.0 if count else 0.0)
    for label in objects["exclude"]:
        if label != "person" and label not in labels:
            continue
        s = best.get(label, 0.0)
        if s >= OBJECT_PRESENT:
            hard.append({"rule": "objects.exclude", "detail": f"{label} detected ({s:.2f})"})
        elif s >= DETECTION_MIN:
            caps.append({"rule": "objects.ambiguous", "detail": f"possible {label} ({s:.2f})"})
    for label in objects["require"]:
        if label != "person" and label not in labels:
            continue
        s = best.get(label, 0.0)
        if s < DETECTION_MIN:
            hard.append({"rule": "objects.require", "detail": f"no {label} detected"})
        elif s < OBJECT_PRESENT:
            caps.append({"rule": "objects.ambiguous", "detail": f"uncertain {label} ({s:.2f})"})
    return hard, caps, signals


def evaluate(cat: Compiled, emb: np.ndarray, space: Space, items: list[Item],
             bg_logits: np.ndarray | None = None) -> list[Evaluation]:
    """Evaluate one category for a batch of L2-normalized embeddings (N, D)."""
    emb = np.asarray(emb, np.float32)
    n = len(emb)
    rules = cat.rules
    sens = SENSITIVITY[rules["sensitivity"]]
    scale = space.scale
    if bg_logits is None:
        bg_logits = emb @ space.concepts.T * scale + space.bias if len(space.concepts) else np.zeros((n, 0))
    thr = cat.threshold + sens["shift"]
    # Step 3 inputs (vectorized; applied in order below).
    group_scores, group_logits = [], []
    for g in cat.groups:
        raw, best, _ = _share(emb, g, space, bg_logits)
        group_scores.append(to_units(raw))
        group_logits.append(best)
    # Without required groups only explicit positive constraints (people.min, objects.require, positive
    # reference examples) can support a match; a rules document with none of them matches nothing.
    has_positive = (rules["people"]["min"] is not None or bool(rules["objects"]["require"])
                    or cat.positives is not None)
    base = np.min(group_scores, axis=0) if group_scores else (np.ones(n) if has_positive else np.zeros(n))
    pos_logit = np.max(group_logits, axis=0) if group_logits else np.full(n, -np.inf)
    pos_cos = (pos_logit - space.bias) / scale if group_logits else np.full(n, -1.0)
    body_close = np.zeros(n, bool)
    body_logit = np.full(n, -np.inf)
    people = rules["people"]
    if people["max"] is not None and len(space.body) and group_logits:
        body_raw, body_logit, _ = _share(emb, space.body, space, bg_logits)
        body_close = (body_raw >= BODY_SHARE_MIN) & (body_logit >= pos_logit - sens["body"] * scale)
    ex = None
    if cat.exclude is not None:
        ex_raw, ex_logit, _ = _share(emb, cat.exclude, space, bg_logits)
        ex = (ex_raw, ex_logit)
    prefer = _share(emb, cat.prefer, space, bg_logits)[0] if cat.prefer is not None else None
    avoid_cos = (emb @ cat.avoid.T).max(axis=1) if cat.avoid is not None else None
    learned = None
    if cat.positives is not None or cat.negatives is not None:
        pos = emb @ cat.positives if cat.positives is not None else None
        neg = emb @ cat.negatives if cat.negatives is not None else None
        if pos is not None:
            ref = np.maximum(neg, LEARNED_BASELINE) if neg is not None else LEARNED_BASELINE
            learned = LEARNED_WEIGHT * (pos - ref)
        else:
            learned = -LEARNED_WEIGHT * np.maximum(neg - LEARNED_BASELINE, 0)
        learned = np.clip(learned, -LEARNED_CAP, LEARNED_CAP)
    context = rules["context"]
    include_terms = set().union(*(words(t) for t in context["include"])) if context["include"] else \
        words(cat.name + " " + " ".join(t for g in rules["require"] for t in g))
    exclude_terms = set().union(*(words(t) for t in context["exclude"])) if context["exclude"] else set()
    caption_terms = words(" ".join(t for g in rules["require"] for t in g)) | words(cat.name)

    out = []
    for i in range(n):
        item = items[i] if i < len(items) else Item()
        hard, caps, signals = [], [], []
        # 1. detector constraints
        detail = "Body or model evidence is close to the category evidence"
        h, c, s = _detector(rules, item.detections, bool(body_close[i]), detail)
        hard += h; caps += c; signals += s
        # 2. hard semantic exclusions
        if ex is not None:
            ex_raw, ex_logit = ex[0][i], ex[1][i]
            margin = ex_logit - pos_logit[i]
            signals.append({"kind": "exclude", "label": "Excluded prompts", "value": round(float(to_units(ex_raw)), 4)})
            if ex_raw >= EXCLUDE_SHARE and margin >= 0:
                hard.append({"rule": "exclude", "detail": "Image matches an excluded description better than the category"})
            elif ex_raw >= EXCLUDE_NEAR_SHARE and margin >= -sens["near"] * scale:
                caps.append({"rule": "exclude.near", "detail": "Excluded description is almost as close as the category"})
        if context["mode"] != "off" and item.path_words is not None and exclude_terms & item.path_words:
            hard.append({"rule": "context.exclude", "detail": "Folder or file name has an excluded word: "
                                                              + ", ".join(sorted(exclude_terms & item.path_words))})
        if context["mode"] == "require" and item.path_words is not None and not include_terms & item.path_words:
            hard.append({"rule": "context.require", "detail": "Folder or file name has none of the required words"})
        if item.caption and people["max"] == 0 and _PERSON_WORDS.search(item.caption):
            hard.append({"rule": "caption.people", "detail": f"Caption mentions a person: \"{item.caption[:80]}\""})
        # 3. required groups (absolute scale; the weakest group decides)
        score = float(base[i])
        for k, gs in enumerate(group_scores):
            signals.append({"kind": "group", "label": f"Required group {k + 1}", "value": round(float(gs[i]), 4)})
        signals.insert(0, {"kind": "prompt", "label": "Required prompts (weakest group)", "delta": round(score, 4)})
        failed = bool(group_scores) and score < thr - sens["band"]
        # 4. soft evidence (never undoes 1-3)
        soft = 0.0
        if prefer is not None:
            d = PREFER_WEIGHT * max(0.0, 2 * float(prefer[i]) - 1)
            soft += d
            signals.append({"kind": "prefer", "label": "Preferred prompts", "delta": round(d, 4)})
        if avoid_cos is not None:
            d = -float(np.clip((avoid_cos[i] - pos_cos[i]) * AVOID_SLOPE + AVOID_OFFSET, 0, AVOID_CAP))
            soft += d
            signals.append({"kind": "negative", "label": "Avoided (negative) prompts", "delta": round(d, 4)})
        if context["mode"] != "off" and item.path_words is not None:
            hits = include_terms & item.path_words
            d = min(CONTEXT_CAP, CONTEXT_STEP * len(hits))
            if d:
                soft += d
                signals.append({"kind": "path", "label": "Folder and filename keywords", "delta": round(d, 4)})
        if learned is not None:
            d = float(learned[i])
            soft += d
            signals.append({"kind": "examples", "label": "Confirmed and rejected examples", "delta": round(d, 4)})
        if item.caption:
            d = min(CAPTION_CAP, CAPTION_STEP * len(words(item.caption) & caption_terms))
            soft += d
            signals.append({"kind": "advanced", "label": "Florence-2 caption keywords", "delta": round(d, 4)})
        final = float(np.clip(score + soft, 0.0, 1.0))
        # 5. tier
        if hard:
            decision = "rejected"
        elif failed:
            decision = "rejected"
            signals.append({"kind": "group_failed", "label": "A required group is too weak", "value": round(score, 4)})
        elif final >= thr + sens["strong"]:
            decision = "strong"
        elif final >= thr:
            decision = "possible"
        elif final >= thr - sens["band"]:
            decision = "review"
        else:
            decision = "rejected"
        if caps and decision in ("strong", "possible"):
            decision = "review"
        for cap in caps:
            signals.append({"kind": "uncertain", "label": cap["detail"], "rule": cap["rule"], "value": 0})
        out.append(Evaluation(decision, round(final, 6), hard, signals))
    return out


def background_logits(emb: np.ndarray, space: Space) -> np.ndarray:
    return emb @ space.concepts.T * space.scale + space.bias if len(space.concepts) else np.zeros((len(emb), 0))


# ----------------------------------------------------------------------------- legacy built-ins
def legacy_decision(score: float, threshold: float, passed: bool) -> str:
    """Tier for built-ins on measured legacy scoring (D-21): passed comes from threshold + people rules."""
    if passed:
        return "strong" if score >= threshold + SENSITIVITY["balanced"]["strong"] else "possible"
    return "review" if score >= threshold * 0.7 else "rejected"


def needs_verification(cat: Compiled, global_mode: str) -> bool:
    v = cat.verification
    return v == "advanced" or (global_mode == "advanced" and v != "fast")


__all__ = ["BODY_PROMPTS", "Compiled", "Detections", "Evaluation", "Item", "Space", "compile_category",
           "effective_rules", "evaluate", "legacy_decision", "normalize_rules", "rule_texts", "rules_digest",
           "set_references", "synthesize_rules", "to_units", "words"]
