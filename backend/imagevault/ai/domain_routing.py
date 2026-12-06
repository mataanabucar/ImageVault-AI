"""Broad routing and domain-specific decisions inside the hierarchy scorer."""
from __future__ import annotations

import re

from . import domains as D
from . import hierarchy as H

_FASHION_CONTEXT = re.compile(r"\b(?:fashion catalog|garment for sale|clothing product photo|fashion editorial)\b", re.I)
_PERSONAL_CONTEXT = re.compile(r"\b(?:selfie|family photo|family gathering|birthday party|wedding photo)\b", re.I)
_SCREEN_TEXT = re.compile(r"\b(?:sign in|log in|settings|file edit|search results|download|view cart|menu)\b", re.I)
_DIGITAL = {"art", "documents", "graphics_marketing", "renders", "screens", "textures"}


def _sub_scores(root, attrs, probs, definitions, clothing_weight, det):
    if root in D.FASHION_ROOTS:
        dye = attrs["dye"]
        hand = sum(dye[v] for v in H.HAND_DYED)
        other = sum(dye[v] for v in H.OTHER_FABRIC)
        if max(dye.values()) < H.DYE_EVIDENCE:
            hand = other = min(hand, other)
        if root == "garment_products":
            return {f"{root}/hand_dyed": hand, f"{root}/other": other}
        # Dye is specific only once fashion focus has been established.
        fabric = {"people_apparel/hand_dyed": hand * clothing_weight,
                  "people_apparel/other_clothing": other * clothing_weight}
        if hand * clothing_weight >= H.SUB_MIN:
            return fabric
    if root == "graphics_marketing":
        graphic = attrs["graphic_type"]
        return {f"{root}/logos": graphic["logo"], f"{root}/marketing": graphic["marketing"]}
    key = f"child_{root}"
    if key not in probs:
        return {}
    scores = {f"{root}/{k}": v for k, v in H._dist(key, probs[key], definitions).items()}
    if root == "art" and not det.mask:
        # Template prompts often match product cutouts. Geometry is required for this specific destination.
        scores.pop("art/templates", None)
    if root == "personal":
        if det.people_count is not None and det.people_count > 1:
            scores["personal/group"] = min(1.0, scores["personal/group"] + 0.18)
        if _PERSONAL_CONTEXT.search(det.caption or "") and "selfie" in (det.caption or "").lower():
            scores["personal/portrait"] = max(scores["personal/portrait"], 0.72)
    if root == "screens" and len(det.ocr or "") >= 20 and _SCREEN_TEXT.search(det.ocr or ""):
        scores["screens/screenshot"] = min(1.0, scores["screens/screenshot"] + 0.14)
    return scores


def route(det, probs, definitions, attrs, exclusions, present, person_note, garment_parents, profile):
    # The semantic distribution is shared across domains. Context can corroborate a score.
    # It cannot turn person detection into fashion evidence or relax the garment-only guard.
    semantic = H._dist("broad_domain", probs["broad_domain"], definitions)
    representation = H._dist("visual_representation", probs["visual_representation"], definitions)
    scores = dict(semantic)
    garment = attrs["garment"]["yes"]
    comp, focus = attrs["composition"], attrs.get("focus", {})
    dye = sum(attrs["dye"][v] for v in H.HAND_DYED)
    caption = det.caption or ""
    detector_person = bool(det.faces or (det.people_count or 0) > 0 or
                           any(score >= 0.6 for score, _ in (det.person_boxes or ())))
    body_evidence = focus.get("body_feature", 0) >= 0.50 or (
        attrs["person"]["body_part"] >= 0.55 and not det.mask)
    # A silhouette must independently look like a mask at pixel level and to the semantic model.
    mask_agrees = det.mask and representation["template"] >= 0.30
    mask_clear = (mask_agrees and representation["template"] >= 0.55 and not det.faces and not body_evidence
                  and not H._PERSON_WORDS.search(caption))
    human_conflict = (detector_person or present >= 0.50 or body_evidence) and (
        mask_agrees or representation["template"] >= 0.68 or representation["graphic_person"] >= 0.62 or
        representation["mannequin"] >= 0.72 or representation["ghost"] >= 0.72)
    person_block = detector_person or present >= 0.50 or body_evidence or det.people_count is None
    isolated_person_conflict = (detector_person or present >= 0.50) and not det.faces and comp["isolated_product"] >= 0.84
    real_person = detector_person or body_evidence
    clothing_weight = garment
    catalog_focus = focus.get("garment_worn", 0) + focus.get("garment_detail", 0)
    catalog = (semantic["fashion"] >= 0.27 and garment >= 0.62 and
               (catalog_focus >= 0.53 or (comp["studio_catalog"] >= 0.60 and catalog_focus >= 0.26)))
    catalog |= bool(_FASHION_CONTEXT.search(caption) and garment >= 0.58 and not _PERSONAL_CONTEXT.search(caption))
    catalog &= "catalog_context" in profile["rules"]
    dyed_product = (garment >= 0.88 and dye >= 0.78 and
                    (comp["isolated_product"] >= 0.44 or focus.get("product", 0) >= 0.60)
                    and comp["graphic"] + comp["collage"] < 0.45 and not det.mask)
    isolated = garment >= 0.70 and (comp["isolated_product"] >= 0.46 or focus.get("product", 0) >= 0.55)

    cached = det.categories or {}
    for key, _, categories, _ in D.DOMAINS:
        relevant = max((cached.get(name, 0) for name in categories if name not in ("Wallpapers", "Product photography")), default=0)
        if semantic[key] >= 0.10:
            scores[key] += 0.19 * relevant
    if "object_context" in profile["rules"]:
        objects = det.objects or {}
        for key, labels in D.OBJECT_DOMAINS.items():
            evidence = max((objects.get(label, 0.0) for label in labels), default=0.0)
            if semantic[key] >= 0.12 and evidence >= 0.60:
                scores[key] += 0.20 * evidence
    if "digital_context" in profile["rules"]:
        if len(det.ocr or "") >= 36:
            scores["documents"] += 0.12 * (semantic["documents"] >= 0.12)
            scores["screens"] += 0.12 * (semantic["screens"] >= 0.12 and bool(_SCREEN_TEXT.search(det.ocr)))
        if semantic["graphics_marketing"] >= 0.12:
            scores["graphics_marketing"] += 0.18 * (comp["graphic"] + comp["collage"])
    if real_person and not human_conflict and not catalog:
        # Give personal evidence room to win while keeping documentary subjects and digital representations.
        personal_context = max(semantic["personal"], comp["lifestyle"], focus.get("model", 0),
                               float(bool(_PERSONAL_CONTEXT.search(caption))))
        if personal_context >= 0.30:
            scores["personal"] = max(scores["personal"], 0.41 + 0.33 * personal_context)
    if catalog and real_person:
        scores["fashion"] = max(scores["fashion"], 0.48 + 0.37 * catalog_focus)
    elif not person_block and (dyed_product or isolated):
        scores["fashion"] = max(scores["fashion"], 0.93 if dyed_product else 0.48 + 0.31 * comp["isolated_product"])
        if dyed_product and representation["template"] >= 0.25:
            scores["art"] *= 0.65  # patterned fabric and an isolated garment corroborate the cutout's subject
    else:
        scores["fashion"] *= 0.55
        if person_block:
            exclusions["garment_products"].append(f"Person evidence: {person_note}")
    if person_block:
        exclusions["garment_products"] = list(dict.fromkeys(
            [*exclusions["garment_products"], f"Person evidence: {person_note}"]))
    if not real_person:
        scores["personal"] *= 0.63
    elif scores["personal"] >= 0.55:
        scores["other"] *= 0.55
    if not (catalog and real_person) and person_block:
        scores["fashion"] = min(scores["fashion"], 0.34)
    if representation["template"] >= 0.68 and not dyed_product:
        scores["fashion"] = min(scores["fashion"], 0.30)
    if det.camera:
        for key in ("documents", "screens", "renders"):
            scores[key] *= 0.89
    for key in D.priorities(profile):
        if scores[key] >= 0.30:
            scores[key] += 0.05
    # Unknowns should abstain. Profiles do not grant permission to override conflicting person evidence.
    ranked = sorted(scores, key=scores.get, reverse=True)
    winner, second = ranked[:2]
    confidence = min(1.0, scores[winner])
    domain, root, sub = winner, None, None
    child_scores = {}
    status = "ambiguous"
    if mask_clear:
        domain, root, sub = "art", "art", "art/templates"
        child_scores = {sub: representation["template"]}
        status = "specific"
        reason = "Garment template supported by two-tone silhouette geometry and semantic evidence"
        confidence = representation["template"]
    elif human_conflict or isolated_person_conflict:
        reason = f"Conflicting person and {'isolated product' if isolated_person_conflict else 'graphic or silhouette'} evidence ({person_note})"
    elif (real_person and winner in _DIGITAL and scores[winner] < 0.77 and
          (det.faces or semantic["personal"] >= 0.15) and scores["personal"] >= 0.40):
        reason = f"People and {D.DOMAIN_NAMES[winner].lower()} evidence need review"
    elif scores[winner] >= H.UNIVERSAL_ROOT_MIN and scores[winner] - scores[second] >= H.UNIVERSAL_ROOT_MARGIN:
        root = winner
        if winner == "fashion":
            root = "people_apparel" if person_block else "garment_products"
        child_scores = _sub_scores(root, attrs, probs, definitions, clothing_weight, det)
        status = "broad"
        if child_scores:
            best = max(child_scores, key=child_scores.get)
            next_score = max((score for k, score in child_scores.items() if k != best), default=0)
            if child_scores[best] >= H.SUB_MIN and child_scores[best] - next_score >= 0.12:
                sub, status, confidence = best, "specific", child_scores[best]
        reason = f"{H.NODES[sub or root].name} ({confidence:.2f})"
    else:
        reason = (f"Needs review: {D.DOMAIN_NAMES[winner]} {scores[winner]:.2f}, "
                  f"{D.DOMAIN_NAMES[second]} {scores[second]:.2f}")
    if status == "ambiguous":
        domain = "review"

    context = {}
    if det.camera:
        context["image_origin"] = "Camera photograph"
    elif cached.get("Downloaded images", 0) >= 0.5:
        context["image_origin"] = "Downloaded"
    if det.ocr and det.ocr.strip():
        context["text_presence"] = "Text present"
    if mask_clear:
        context.update(graphic_subject="Template or mask", human_representation="Garment silhouette", person_presence="none")
    elif human_conflict or isolated_person_conflict:
        context.update(human_representation="Uncertain", person_presence="uncertain")
    elif real_person:
        context["human_representation"] = "Visible body part" if body_evidence and not det.faces else "Real person"
    elif representation["ghost"] >= 0.65:
        context["human_representation"] = "Ghost mannequin"
    elif representation["mannequin"] >= 0.65:
        context["human_representation"] = "Mannequin"
    elif representation["graphic_person"] >= 0.65 and root in _DIGITAL:
        context["human_representation"] = "Illustrated person"
    if winner in _DIGITAL and status != "ambiguous":
        context["environment"] = "Digital canvas"
    if root == "documents":
        context["digital_type"] = {"documents/book": "Book page", "documents/diagram": "Diagram"}.get(sub, "Scanned document")
    elif root == "screens" and sub:
        context["digital_type"] = "Screenshot" if sub.endswith("screenshot") else "Digital reference"
    if root == "technology":
        context.update(object_type="Electronic device", equipment="Electronics")
    elif root == "vehicles":
        context["object_type"] = "Vehicle"
    elif root == "food":
        context["object_type"] = "Food or drink"
    if root in D.FASHION_ROOTS and comp["isolated_product"] >= 0.78 and focus.get("garment_detail", 0) < 0.25:
        context["garment_visibility"] = "Most of garment"
    if root == "personal":
        activity = {"personal/events": "Event or celebration", "personal/portrait": "Posed portrait",
                    "personal/casual": "Everyday activity"}.get(sub)
        if activity:
            context["activity"] = activity
    if root == "graphics_marketing" and sub:
        context["graphic_subject"] = "Logo" if sub.endswith("logos") else "Marketing composition"
    elif root == "textures":
        context["graphic_subject"] = "Texture"
    elif sub == "art/illustrations":
        context["graphic_subject"] = "Illustration"
    if root in D.FASHION_ROOTS:
        garment_decision = H.garment_decision(attrs["garment_type"], garment, garment_parents)
    else:
        garment_decision = H.garment_decision(attrs["garment_type"], 0.0, garment_parents)
    candidate = "people_apparel" if winner == "fashion" and person_block else (
        "garment_products" if winner == "fashion" else winner)
    root_scores = {key: round(min(value, 1.0), 4) for key, value in scores.items() if key != "fashion"}
    root_scores["people_apparel" if person_block else "garment_products"] = round(min(scores["fashion"], 1.0), 4)
    return {"root": root, "sub": sub, "status": status, "confidence": round(float(confidence), 4),
            "broad_domain": domain, "root_candidate": candidate, "root_scores": root_scores,
            "child_scores": {k: round(v, 4) for k, v in child_scores.items()},
            "attributes": attrs, "context_attributes": context, "visual_representation": representation,
            "garment_type": garment_decision, "detected": det.as_dict(),
            "person_note": person_note, "exclusions": {k: v for k, v in exclusions.items() if v}, "reason": reason}
