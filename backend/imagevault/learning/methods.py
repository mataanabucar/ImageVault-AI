"""Teacher methodology variants (v0.5.0 study). Each method returns a validated teacher label (teacher.validate
format) or None, plus a trace. All run on a grammar-constrained llama.cpp backend (teacher.LlamaCppBackend).

single         one structured pass (PROMPT_VERSION teacher-v1)
staged         stage 1: image kind + broad domain with evidence; stage 2: attributes for that domain
evidence_first free visible-content description, then structured classification given the description
focused        closed multiple-choice decision tree (image kind -> subject); attributes from a single pass
reconcile      independent single pass, then a second pass that sees *raw* detector / OCR evidence (never the
               trusted classifier's prediction) and may revise
The image is always the same app-owned thumbnail unless a caller passes a higher-resolution rendering.
"""
from __future__ import annotations

import json

from . import teacher as T

METHODS_VERSION = "methods-v2"   # v2: bounded evidence strings (stage-1 repetition), fallback

IMAGE_KINDS = {
    "camera_photo": "a camera photograph of a real scene, person or object",
    "screenshot": "a screenshot or screen capture of software, a website, an app or a phone",
    "document": "a scanned or photographed document, printed page, form or technical diagram",
    "illustration": "a drawing, painting, cartoon, emoji, clipart or other illustration",
    "logo_or_marketing": "a logo, wordmark, banner, advertisement or promotional design with text",
    "silhouette_template": "a flat garment silhouette, outline, template or mask (not a real garment)",
    "render": "a 3D render, CAD viewport or computer-generated product mockup",
    "texture": "a full-frame texture, fabric swatch or repeating pattern without a distinct subject",
}
KIND_TO_DOMAIN = {"screenshot": "screens", "document": "documents", "illustration": "art",
                  "logo_or_marketing": "graphics_marketing", "silhouette_template": "art", "render": "renders",
                  "texture": "textures"}
PHOTO_SUBJECTS = {
    "everyday_people": ("personal", "real people in everyday life (selfie, family, friends, event, group)"),
    "person_modelling_clothing": ("people_apparel", "a person modelling clothing where the clothing is the focus"),
    "clothing_without_person": ("garment_products", "a real clothing item shown without anyone wearing it"),
    "animal": ("animals", "an animal or pet"),
    "vehicle": ("vehicles", "a vehicle"),
    "food": ("food", "food or drink"),
    "electronics": ("technology", "electronics, a computer or a component"),
    "other_product": ("products", "another physical object or product"),
    "home_diy": ("home", "a home interior, renovation, DIY project or tools in use"),
    "nature": ("nature", "a landscape, plants, flowers or sky"),
    "place": ("travel", "a town, street, building or landmark"),
}


def _chat(be: T.LlamaCppBackend, image: bytes, text: str, schema: dict | None, max_tokens: int,
          system: str | None = None) -> str:
    msgs = ([{"role": "system", "content": system}] if system else []) + \
           [{"role": "user", "content": [be._img(image), {"type": "text", "text": text}]}]
    return be._chat(msgs, schema=schema, max_tokens=max_tokens)


def single(be, image: bytes, **_) -> tuple[dict | None, dict]:
    r = be.classify(image)
    return r.label, {"raw": r.raw[:600], "error": r.error}


def _stage2(be, image: bytes, broad: str, extra: str = "") -> dict | None:
    """Attributes and specific category with the broad domain fixed (schema enum restricted to it)."""
    schema = T.json_schema()
    schema["properties"]["broad_domain"] = {"type": "string", "enum": [broad]}
    kids = sorted(T.CHILDREN.get(broad, {})) + ["none"]
    schema["properties"]["specific_category"] = {"type": "string", "enum": kids}
    raw = _chat(be, image, f"The broad_domain of this image is {broad}. {extra}" + T.USER_PROMPT, schema, 700,
                T.system_prompt())
    obj, _ = T.parse_json(raw)
    lab, _ = T.validate(obj)
    return lab


def staged(be, image: bytes, **_) -> tuple[dict | None, dict]:
    s = {"type": "string"}
    schema = {"type": "object", "properties": {
        "evidence": {"type": "array", "items": {"type": "string", "maxLength": 140}, "maxItems": 4},
        "image_kind": {"type": "string", "enum": list(IMAGE_KINDS)},
        "broad_domain": {"type": "string", "enum": list(T.DOMAINS)},
        "alternative": {"type": "string", "enum": list(T.DOMAINS)}},
        "required": ["evidence", "image_kind", "broad_domain", "alternative"]}
    kinds = "\n".join(f"- {k}: {v}" for k, v in IMAGE_KINDS.items())
    doms = "\n".join(f"- {k}: {v}" for k, v in T.DOMAINS.items())
    raw = _chat(be, image, f"First list up to 4 short pieces of visible evidence. Then decide what kind of image "
                           f"this is:\n{kinds}\nThen choose the broad_domain:\n{doms}\nand the most plausible "
                           f"alternative domain. Return JSON.", schema, 300)
    obj, _ = T.parse_json(raw)
    if not obj or obj.get("broad_domain") not in T.DOMAINS:          # degenerate stage 1: one structured pass
        r = be.classify(image)
        return r.label, {"stage1": raw[:400], "fallback": "single", "error": r.error}
    lab = _stage2(be, image, obj["broad_domain"])
    if lab:
        lab["evidence"] = [str(e)[:200] for e in obj.get("evidence", [])][:4] or lab["evidence"]
        lab["image_kind"] = obj.get("image_kind")
    return lab, {"stage1": obj}


def evidence_first(be, image: bytes, **_) -> tuple[dict | None, dict]:
    desc = _chat(be, image, "Describe only what is visible in this image in 2-3 factual sentences: what kind of "
                            "image it is (photo, screenshot, scan, illustration, render...), the main subject, any "
                            "people or body parts, clothing, text and background. Do not guess brands or identities.",
                 None, 160).strip()
    raw = _chat(be, image, f"Visible content (written by you): {desc}\n" + T.USER_PROMPT, T.json_schema(), 700,
                T.system_prompt())
    obj, _ = T.parse_json(raw)
    lab, err = T.validate(obj)
    if lab:
        lab["visible_content"] = desc[:400]
    return lab, {"description": desc, "error": err}


def focused(be, image: bytes, **_) -> tuple[dict | None, dict]:
    trace = {}
    kinds = list(IMAGE_KINDS)
    q = "What kind of image is this?\n" + "\n".join(f"{k}: {v}" for k, v in IMAGE_KINDS.items())
    kind, _ = be.ask(image, q, kinds)
    trace["kind"] = kind
    if kind is None:
        return None, trace
    if kind in KIND_TO_DOMAIN:
        broad = KIND_TO_DOMAIN[kind]
    else:
        q2 = "What is the main subject of this photograph?\n" + "\n".join(f"{k}: {v}" for k, (_, v) in
                                                                          PHOTO_SUBJECTS.items())
        subj, _ = be.ask(image, q2, list(PHOTO_SUBJECTS))
        trace["subject"] = subj
        if subj is None:
            return None, trace
        broad = PHOTO_SUBJECTS[subj][0]
    lab = _stage2(be, image, broad)
    if lab and kind == "silhouette_template" and broad == "art":
        lab["specific_category"], lab["destination"] = "templates", "art/templates"
    return lab, trace


def reconcile(be, image: bytes, *, evidence: dict | None = None, first: dict | None = None, **_) -> tuple[dict | None, dict]:
    if first is None:
        first, _ = single(be, image)
    if first is None:
        return None, {"error": "first pass failed"}
    ev = evidence or {}
    lines = []
    if ev.get("people_count") is not None:
        lines.append(f"- An object detector found {ev.get('people_count') or 0} person box(es) at confidence >= 0.6"
                     f" (best person score {ev.get('person_score') or 0:.2f}); uncertain person boxes: "
                     f"{ev.get('uncertain_person_boxes') or 0}. Detectors also fire on mannequins, drawings and "
                     f"photos of people inside screenshots.")
    if ev.get("faces") is not None:
        lines.append(f"- A face detector found {ev.get('faces') or 0} face(s).")
    if ev.get("ocr"):
        lines.append(f"- OCR read this text: \"{ev['ocr'][:200]}\"")
    if not lines:
        return first, {"changed": False, "note": "no detector or OCR evidence"}
    raw = _chat(be, image, "Your earlier independent answer was: " + json.dumps(
        {"broad_domain": first["broad_domain"], "specific_category": first["specific_category"],
         "person_presence": first["attributes"].get("person_presence")}) +
        "\nAutomatic detector evidence (can be wrong):\n" + "\n".join(lines) +
        "\nLook at the image again. Keep your answer unless the image itself supports a change. " + T.USER_PROMPT,
        T.json_schema(), 700, T.system_prompt())
    obj, _ = T.parse_json(raw)
    lab, err = T.validate(obj)
    return (lab or first), {"changed": bool(lab) and lab["destination"] != first["destination"], "error": err,
                            "first": first["destination"]}


METHODS = {"single": single, "staged": staged, "evidence_first": evidence_first, "focused": focused,
           "reconcile": reconcile}
