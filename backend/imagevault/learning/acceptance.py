"""Acceptance rules for teacher labels (pure functions; no I/O).

A teacher label becomes a *provisional* training example only when independent evidence supports it:

* ``multi_model``      teacher's broad domain == the trusted classifier's decided root (or its zero-shot
                       candidate when it abstained), and no detector conflict.
* ``teacher_verified`` teacher disagrees with the trusted classifier, but a focused forced-choice pass asked in
                       both orders consistently prefers the teacher's destination, the teacher was confident, and
                       there is no detector conflict.
* ``unresolved``       everything else that is not clearly wrong: low teacher confidence, inconsistent
                       verification, or a person-detector conflict. Queued for a person; never trained on.
* ``rejected``         invalid output, or verification prefers the trusted prediction over the teacher's own
                       answer (the teacher contradicted itself).

Hard rule: a confident person detection is never overridden because the image resembles a garment, template,
texture or product. Agreement between models is not a probability of correctness.
"""
from __future__ import annotations

from dataclasses import dataclass, field

NO_PERSON_ROOTS = {"garment_products", "textures", "products", "technology", "vehicles", "food", "nature",
                   "documents", "renders"}
PERSON_ROOTS = {"personal", "people_apparel"}
CONFIDENT_PERSON = 0.6

WEIGHTS = {"human_verified": 1.0, "human_group": 0.8, "multi_model": 0.5, "teacher_verified": 0.35}


@dataclass
class Verdict:
    provenance: str
    status: str
    weight: float
    reason: str
    agreement: dict = field(default_factory=dict)


def person_evidence(pred: dict) -> str:
    """'confident' | 'uncertain' | 'none' from stored detector evidence."""
    score = pred.get("person_score") or 0.0
    if (pred.get("people_count") or 0) > 0 and score >= CONFIDENT_PERSON:
        return "confident"
    if score >= 0.3 or (pred.get("uncertain_person_boxes") or 0) > 0:
        return "uncertain"
    return "none"


def teacher_says_person(t: dict) -> str:
    a = t["attributes"]
    pp, hr = a.get("person_presence"), a.get("human_representation")
    if pp in ("single", "multiple", "body_part") or hr in ("real_person", "body_part"):
        return "yes"
    if pp == "none" and hr not in ("uncertain", None):
        return "no"
    return "unclear"


def trusted_root(pred: dict) -> tuple[str | None, bool]:
    """(root, decided). When the trusted classifier abstained, its zero-shot candidate is returned with
    decided=False."""
    if pred.get("root"):
        return pred["root"], True
    return pred.get("root_candidate"), False


def checks_needed(t: dict, pred: dict) -> dict:
    """Which focused verification passes are worth their cost for this image."""
    root, _ = trusted_root(pred)
    pe = person_evidence(pred)
    tp = teacher_says_person(t)
    return {"pair": bool(root) and root != t["broad_domain"],
            "person": (pe == "confident" and tp != "yes") or (pe == "none" and tp == "yes"
                                                               and t["broad_domain"] in PERSON_ROOTS)
                      or bool(pred.get("person_conflict"))}


def decide(t: dict | None, pred: dict, verification: dict | None = None, *, min_confidence: str = "medium") -> Verdict:
    if not t:
        return Verdict("ai_teacher", "rejected", 0.0, "invalid teacher output")
    v = verification or {}
    root, decided = trusted_root(pred)
    pe, tp = person_evidence(pred), teacher_says_person(t)
    agreement = {"teacher": t["destination"], "teacher_root": t["broad_domain"], "teacher_confidence": t["confidence"],
                 "trusted": pred.get("node"), "trusted_root": root, "trusted_decided": decided,
                 "detector_person": pe, "teacher_person": tp, "trusted_person_conflict": bool(pred.get("person_conflict"))}
    if "pair" in v:
        agreement["verify_pair"] = v["pair"].get("winner")
    if "person" in v:
        agreement["verify_person"] = v["person"].get("answer")
    rank = {"low": 0, "medium": 1, "high": 2}

    # 1. person safety (never auto-resolved)
    if pred.get("person_conflict"):
        return Verdict("unresolved", "pending", 0.0, "trusted classifier reports conflicting person evidence",
                       agreement)
    if pe == "confident" and t["broad_domain"] in NO_PERSON_ROOTS | {"art"} and tp != "yes":
        return Verdict("unresolved", "pending", 0.0,
                       "person detector is confident but the teacher describes no person", agreement)
    if pe == "none" and tp == "yes" and t["broad_domain"] in PERSON_ROOTS and v.get("person", {}).get("answer") != "yes":
        return Verdict("unresolved", "pending", 0.0, "teacher reports a person that the detector did not find and "
                       "verification did not confirm", agreement)
    if rank[t["confidence"]] < rank[min_confidence]:
        return Verdict("unresolved", "pending", 0.0, f"teacher confidence {t['confidence']}", agreement)

    # 2. agreement with the trusted classifier
    if root == t["broad_domain"]:
        w = WEIGHTS["multi_model"] if decided else WEIGHTS["multi_model"] * 0.8
        return Verdict("multi_model", "accepted", w,
                       "teacher agrees with the trusted classifier" + ("" if decided else " (zero-shot candidate)"),
                       agreement)

    # 3. disagreement -> forced-choice verification
    pair = v.get("pair")
    if not pair:
        return Verdict("unresolved", "pending", 0.0, "disagreement not verified", agreement)
    winner = pair.get("winner")
    if winner is None:
        return Verdict("unresolved", "pending", 0.0, "verification inconsistent across option orders", agreement)
    if winner.split("/")[0] == t["broad_domain"]:
        if t["confidence"] != "high":
            return Verdict("unresolved", "pending", 0.0, "verified disagreement but teacher confidence is not high",
                           agreement)
        return Verdict("teacher_verified", "accepted", WEIGHTS["teacher_verified"],
                       "teacher disagrees with the trusted classifier; verified in both option orders", agreement)
    return Verdict("ai_teacher", "rejected", 0.0, "verification preferred the trusted prediction over the "
                   "teacher's own answer", agreement)


def trainable_attributes(t: dict) -> tuple[dict, list[str]]:
    """Attribute values usable for attribute classifiers; unknown / not-applicable fields are excluded."""
    excluded = set(t.get("uncertain_fields") or []) | set(t.get("not_applicable_fields") or [])
    out = {}
    for k, val in (t.get("attributes") or {}).items():
        if k in excluded or val in (None, "uncertain", "unknown", "unclear", "not_applicable"):
            excluded.add(k)
            continue
        out[k] = val
    return out, sorted(excluded)
