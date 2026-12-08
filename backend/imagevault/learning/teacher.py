"""Local vision teacher: an instruction-following VLM that classifies an image *before* it sees any existing
prediction, returning validated structured JSON.

Design rules (docs/AUTONOMOUS-LEARNING-v0.5.0.md):
* Images are app-owned thumbnails (never originals, never cloud placeholders) and never leave the machine.
* The first pass sees only the image and the taxonomy definitions. Existing classifier output, detector boxes
  and OCR are compared *afterwards* (``compare``); a focused verification pass may follow on conflicts.
* The organizational destination is derived deterministically from (broad domain, specific category); the
  model never invents folder names.
* Brand ownership, manufacturing method and other visually unverifiable facts are not requested. Dye fields
  describe the *visible pattern appearance* only.
* Model self-reported confidence is an ordinal hint, never a probability of correctness.
"""
from __future__ import annotations

import base64
import io
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

PROMPT_VERSION = "teacher-v1"
VERIFY_PROMPT_VERSION = "verify-v1"

# ----------------------------------------------------------------------------- vocabulary
# Broad domains map 1:1 onto hierarchy roots (ai/hierarchy.py ROOTS). Definitions are deliberately visual.
DOMAINS: dict[str, str] = {
    "personal": "personal or family photography of real people in everyday life: selfies, family, friends, events, "
                "casual snapshots, group photos (clothing is NOT the focus)",
    "people_apparel": "fashion photography where a real person models clothing and the clothing is the focus: "
                      "catalog/studio model shots, fashion lifestyle shots, close crops of a garment on a body",
    "garment_products": "a clothing item shown WITHOUT a person wearing it: flat lay, hanger, mannequin, ghost "
                        "mannequin, isolated garment product photo or cutout of a real garment",
    "products": "general physical products or objects that are not clothing and not electronics",
    "technology": "electronics, computers, components, circuit boards, devices",
    "vehicles": "cars, motorcycles, boats, aircraft or other vehicles",
    "animals": "pets or other animals as the subject",
    "nature": "landscapes, plants, flowers, sky, natural scenery",
    "travel": "towns, streets, landmarks, buildings, tourist locations",
    "food": "meals, ingredients, drinks",
    "home": "home interiors, renovation, DIY projects, tools in use",
    "art": "illustrations, drawings, paintings, clipart, cartoon or emoji graphics, flat 2D garment silhouette "
           "templates or masks",
    "graphics_marketing": "logos, wordmarks, marketing banners, advertisements, promotional compositions with text",
    "screens": "screenshots of software, websites, apps or phones; digital reference images captured from a screen",
    "documents": "scanned or photographed documents, printed book pages, forms, technical diagrams",
    "textures": "a full-frame surface texture, fabric swatch or repeating pattern with no distinct subject",
    "renders": "3D renders, CAD software viewports, computer-generated product mockups",
    "other": "none of the above fits",
}
CHILDREN: dict[str, dict[str, str]] = {
    "personal": {"family": "family members or friends together", "portrait": "selfie or personal portrait of one person",
                 "events": "event or celebration", "group": "group photograph", "casual": "candid everyday snapshot"},
    "people_apparel": {"catalog": "studio or catalog model shot", "lifestyle": "fashion shot in a real-world setting",
                       "detail": "close crop of garment detail on a body",
                       "hand_dyed": "model wearing a garment with a tie-dye or ice-dye style pattern",
                       "other_clothing": "model wearing other clothing",
                       "body_detail": "body or detail crop without a full person"},
    "garment_products": {"hand_dyed": "garment with a tie-dye or ice-dye style pattern",
                         "other": "garment with any other appearance"},
    "graphics_marketing": {"logos": "logo or wordmark", "marketing": "marketing or promotional composition"},
    "art": {"illustrations": "illustration, cartoon, emoji or clipart", "artwork": "painting, drawing or fine-art piece",
            "templates": "flat garment silhouette, template or mask"},
    "documents": {"book": "printed book page", "scan": "scan or photo of a document", "diagram": "technical diagram"},
    "screens": {"screenshot": "screenshot of software, a website or a phone",
                "reference": "digital reference image (specifications, instructions, saved screen image)"},
    "renders": {"cad": "CAD or 3D modeling software viewport", "render": "rendered 3D mockup or design asset"},
}
ENUMS: dict[str, list[str]] = {
    "person_presence": ["none", "single", "multiple", "body_part", "uncertain"],
    "human_representation": ["real_person", "body_part", "mannequin", "garment_silhouette_or_mask",
                             "illustrated_person", "none", "uncertain"],
    "composition": ["isolated_product", "studio_catalog", "lifestyle", "graphic", "collage", "other_photo"],
    "environment": ["indoors", "outdoors", "studio", "digital_canvas", "unknown"],
    "image_origin": ["camera_photo", "screen_capture", "digital_graphic", "scan", "3d_render", "unknown"],
    "text_presence": ["prominent", "minor", "none"],
    "garment_visible": ["yes", "no", "uncertain"],
    "dye_pattern": ["ice_dye", "tie_dye", "solid", "graphic_print", "pattern", "unclear", "not_applicable"],
    "confidence": ["high", "medium", "low"],
}
ATTRIBUTE_FIELDS = ("person_presence", "human_representation", "composition", "environment", "image_origin",
                    "text_presence", "garment_visible", "dye_pattern")
# teacher value -> human-label vocabulary (calibration label_json), for comparison only
HUMAN_ENV = {"indoors": "Indoors", "outdoors": "Outdoors", "studio": "Studio", "digital_canvas": "Digital canvas"}
HUMAN_REPR = {"real_person": "Real person", "body_part": "Visible body part", "mannequin": "Mannequin",
              "garment_silhouette_or_mask": "Template or mask", "illustrated_person": "Illustrated person",
              "none": "None"}


def destination(broad: str | None, specific: str | None) -> str | None:
    """Deterministic organizational destination (a hierarchy node key) from the teacher's choice."""
    if not broad or broad not in DOMAINS:
        return None
    if specific and specific in CHILDREN.get(broad, {}):
        return f"{broad}/{specific}"
    return broad


def json_schema() -> dict:
    s = lambda vals: {"type": "string", "enum": vals}  # noqa: E731
    children = sorted({c for d in CHILDREN.values() for c in d} | {"none"})
    return {
        "type": "object",
        "properties": {
            "visible_content": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
            "broad_domain": s(list(DOMAINS)),
            "specific_category": s(children),
            "confidence": s(ENUMS["confidence"]),
            **{f: s(ENUMS[f]) for f in ATTRIBUTE_FIELDS},
            "garment_type": {"type": "string"},
            "uncertain_fields": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
            "not_applicable_fields": {"type": "array", "items": {"type": "string"}, "maxItems": 8},
            "alternatives": {"type": "array", "maxItems": 2, "items": {
                "type": "object", "properties": {"broad_domain": s(list(DOMAINS)), "specific_category": s(children),
                                                 "reason": {"type": "string"}},
                "required": ["broad_domain", "specific_category", "reason"]}},
        },
        "required": ["visible_content", "evidence", "broad_domain", "specific_category", "confidence",
                     *ATTRIBUTE_FIELDS, "garment_type", "uncertain_fields", "not_applicable_fields", "alternatives"],
    }


def system_prompt() -> str:
    dom = "\n".join(f"- {k}: {v}" for k, v in DOMAINS.items())
    ch = "\n".join(f"- {k}: " + "; ".join(f"{c} = {d}" for c, d in kids.items()) for k, kids in CHILDREN.items())
    enums = "\n".join(f"- {k}: {' | '.join(v)}" for k, v in ENUMS.items() if k != "confidence")
    return f"""You are a careful image cataloguer. Look only at what is visible in the image.

Choose ONE broad_domain:
{dom}

specific_category must be one of the children of the chosen broad_domain, or "none":
{ch}

Attribute values:
{enums}
- garment_type: a short garment name (t-shirt, hoodie, dress, tank top, ...) or "none".

Rules:
- Describe only visible evidence. Do not guess brands, owners, manufacturing methods, locations or identities.
- dye_pattern describes how the fabric LOOKS, not how it was made.
- A flat white or black garment-shaped silhouette is a template or mask (art), not a real garment.
- If a field cannot be determined from the image, choose "uncertain"/"unknown"/"unclear" and list it in
  uncertain_fields. List fields that do not apply to this kind of image in not_applicable_fields.
- confidence: "high" only when the image clearly matches one domain definition.
- alternatives: up to two other plausible classifications, each with a reason of at most 10 words.
- Be brief: visible_content is one short sentence; evidence is up to 3 short phrases.
Return JSON only."""


USER_PROMPT = ("Classify this image. Return a JSON object with keys: visible_content, evidence, broad_domain, "
               "specific_category, confidence, " + ", ".join(ATTRIBUTE_FIELDS) +
               ", garment_type, uncertain_fields, not_applicable_fields, alternatives.")


# ----------------------------------------------------------------------------- validation
@dataclass
class TeacherResult:
    ok: bool
    label: dict | None
    raw: str
    error: str | None = None
    seconds: float = 0.0
    repaired: bool = False


_JSON_RE = re.compile(r"\{.*\}", re.S)


def parse_json(text: str) -> tuple[dict | None, bool]:
    """Returns (object, repaired). Accepts fenced or surrounded JSON; never evaluates code."""
    t = text.strip()
    try:
        return json.loads(t), False
    except Exception:
        pass
    m = _JSON_RE.search(t)
    if m:
        try:
            return json.loads(m.group(0)), True
        except Exception:
            # common small-model defect: trailing commas
            try:
                return json.loads(re.sub(r",\s*([}\]])", r"\1", m.group(0))), True
            except Exception:
                return None, True
    return None, False


def validate(obj: Any) -> tuple[dict | None, str | None]:
    """Normalize a teacher object onto the closed vocabulary. Unknown enum values become uncertain; an invalid
    broad domain makes the whole result invalid (never guessed)."""
    if not isinstance(obj, dict):
        return None, "not an object"
    broad = str(obj.get("broad_domain", "")).strip().lower()
    if broad not in DOMAINS:
        return None, f"invalid broad_domain {broad!r}"
    spec = str(obj.get("specific_category", "none")).strip().lower()
    if spec not in CHILDREN.get(broad, {}):
        spec = None
    conf = str(obj.get("confidence", "low")).lower()
    conf = conf if conf in ENUMS["confidence"] else "low"
    attrs, uncertain = {}, set()
    for f in ATTRIBUTE_FIELDS:
        v = str(obj.get(f, "")).strip().lower()
        if v not in ENUMS[f]:
            uncertain.add(f)
            v = None
        elif v in ("uncertain", "unknown", "unclear"):
            uncertain.add(f)
        attrs[f] = v
    na = {str(x) for x in (obj.get("not_applicable_fields") or []) if isinstance(x, str)}
    uncertain |= {str(x) for x in (obj.get("uncertain_fields") or []) if isinstance(x, str)}
    if attrs.get("dye_pattern") == "not_applicable":
        na.add("dye_pattern")
    gt = str(obj.get("garment_type") or "none").strip().lower()[:40]
    alts = []
    for a in (obj.get("alternatives") or [])[:2]:
        if isinstance(a, dict) and str(a.get("broad_domain", "")).lower() in DOMAINS:
            ab = str(a["broad_domain"]).lower()
            asp = str(a.get("specific_category", "none")).lower()
            alts.append({"broad_domain": ab, "specific_category": asp if asp in CHILDREN.get(ab, {}) else None,
                         "destination": destination(ab, asp), "reason": str(a.get("reason", ""))[:200]})
    ev = obj.get("evidence") or []
    if isinstance(ev, str):   # small models sometimes return one sentence instead of a list
        ev = [x.strip() for x in re.split(r"(?<=[.;])\s+", ev) if x.strip()]
    ev = [str(e)[:200] for e in ev if isinstance(e, (str, int, float))][:5]
    return {
        "broad_domain": broad, "specific_category": spec, "destination": destination(broad, spec),
        "confidence": conf, "attributes": attrs, "garment_type": None if gt in ("", "none", "n/a") else gt,
        "visible_content": str(obj.get("visible_content", ""))[:400], "evidence": ev,
        "uncertain_fields": sorted(uncertain & set(ATTRIBUTE_FIELDS) | (uncertain - set(ATTRIBUTE_FIELDS)))[:12],
        "not_applicable_fields": sorted(na)[:12], "alternatives": alts,
    }, None


def to_human_vocab(label: dict) -> dict:
    """Teacher fields expressed in the calibration-label vocabulary (comparison and provisional training)."""
    a = label["attributes"]
    out = {"broad_domain": "fashion" if label["broad_domain"] in ("garment_products", "people_apparel")
           else label["broad_domain"], "node": label["destination"]}
    pp = a.get("person_presence")
    if pp and pp != "uncertain":
        out["person_presence"] = pp
        out["person"] = {"none": "none", "body_part": "body_part"}.get(pp, "person")
    if a.get("environment") in HUMAN_ENV:
        out["environment"] = HUMAN_ENV[a["environment"]]
    if a.get("human_representation") in HUMAN_REPR:
        out["human_representation"] = HUMAN_REPR[a["human_representation"]]
    if a.get("composition"):
        out["composition"] = a["composition"]
    if a.get("garment_visible") in ("yes", "no"):
        out["garment"] = a["garment_visible"]
    if a.get("dye_pattern") in ("ice_dye", "tie_dye", "solid", "graphic_print", "pattern"):
        out["dye"] = a["dye_pattern"]
    if a.get("text_presence"):
        out["text_presence"] = "No visible text" if a["text_presence"] == "none" else "Text present"
    return out


# ----------------------------------------------------------------------------- images
def thumb_jpeg(path: Path, max_side: int = 448) -> bytes:
    """App-owned thumbnail -> RGB JPEG bytes (WebP is not accepted by every runtime)."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
        return buf.getvalue()


# ----------------------------------------------------------------------------- backends
class TeacherBackend:
    name: str = "base"
    model_id: str = ""

    def classify(self, image: bytes) -> TeacherResult:  # pragma: no cover - interface
        raise NotImplementedError

    def classify_many(self, images: list[bytes]) -> list[TeacherResult]:
        return [self.classify(b) for b in images]

    def ask(self, image: bytes, question: str, choices: list[str]) -> tuple[str | None, str]:  # pragma: no cover
        raise NotImplementedError

    def close(self) -> None:
        pass

    def info(self) -> dict:
        return {"backend": self.name, "model": self.model_id, "prompt_version": PROMPT_VERSION}


def _finish(raw: str, t0: float) -> TeacherResult:
    obj, repaired = parse_json(raw)
    if obj is None:
        return TeacherResult(False, None, raw, "unparseable JSON", time.perf_counter() - t0, repaired)
    lab, err = validate(obj)
    return TeacherResult(lab is not None, lab, raw, err, time.perf_counter() - t0, repaired)


def quantize_int8_(module) -> int:
    """In-place per-output-channel symmetric int8 weight-only quantization of every nn.Linear under ``module``
    (W8A16: weights are dequantized to the activation dtype per call). Pure PyTorch, no extra packages; lets a
    4B VLM fit an 8 GB GPU. Returns the number of replaced layers."""
    import torch
    from torch import nn

    class Int8Linear(nn.Module):
        def __init__(self, lin: nn.Linear):
            super().__init__()
            w = lin.weight.data.float()
            scale = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp_min(1e-8)
            self.register_buffer("q", torch.round(w / scale).clamp(-127, 127).to(torch.int8))
            self.register_buffer("scale", scale.to(torch.float16))
            self.bias = None if lin.bias is None else nn.Parameter(lin.bias.data.clone(), requires_grad=False)
            self.in_features, self.out_features = lin.in_features, lin.out_features

        def forward(self, x):
            if x.is_cuda and self.in_features % 8 == 0 and self.out_features % 8 == 0:
                # W8A8: per-token dynamic activation quantization + int8 GEMM (torch._int_mm). Measured on the
                # RTX 4060 Ti at FP16 speed (0.19 ms vs 1.44 ms for dequantize-then-matmul), ~1 % relative error.
                shape = x.shape
                x2 = x.reshape(-1, shape[-1])
                xs = (x2.abs().amax(dim=1, keepdim=True).float() / 127.0).clamp_min(1e-8)
                xq = torch.round(x2.float() / xs).clamp(-127, 127).to(torch.int8)
                m = xq.shape[0]
                pad = (32 - m) if m < 32 else (-m) % 8
                if pad:
                    xq = nn.functional.pad(xq, (0, 0, 0, pad))
                y = torch._int_mm(xq, self.q.t())[:m].float() * xs * self.scale.float().view(1, -1)
                y = y.to(x.dtype).reshape(*shape[:-1], self.out_features)
                return y if self.bias is None else y + self.bias
            return nn.functional.linear(x, self.q.to(x.dtype) * self.scale.to(x.dtype), self.bias)

    n = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8Linear(child))
            n += 1
        else:
            n += quantize_int8_(child)
    return n


class TransformersQwenBackend(TeacherBackend):
    """Qwen3-VL through the installed transformers (FP16 on CUDA). No grammar constraint: JSON reliability is
    measured, one strict retry on a parse failure."""
    name = "transformers"

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-2B-Instruct", models_dir: Path | None = None,
                 max_new_tokens: int = 700, int8: bool | None = None, cache_dir: str | None = None):
        import os
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        if models_dir:
            os.environ.setdefault("HF_HOME", str(models_dir / "hf"))
        self.model_id, self.max_new_tokens = model_id, max_new_tokens
        self.torch = torch
        self.int8 = ("4B" in model_id or "8B" in model_id) if int8 is None else int8
        self.proc = AutoProcessor.from_pretrained(model_id, cache_dir=cache_dir)
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float16, cache_dir=cache_dir)
        if self.int8:
            quantize_int8_(model.model.language_model)   # vision tower and embeddings stay FP16
        self.model = model.cuda().eval()

    def _gen(self, image: bytes, system: str | None, user: str, max_new: int) -> str:
        img = Image.open(io.BytesIO(image)).convert("RGB")
        msgs = ([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) + \
               [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": user}]}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt").to("cuda")
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    def _gen_batch(self, images: list[bytes], system: str, user: str, max_new: int) -> list[str]:
        """Left-padded batched generation: per-token overhead dominates small VLMs, so a batch of N costs far
        less than N single calls. Greedy decoding keeps results deterministic per image."""
        msgs = [([{"role": "system", "content": [{"type": "text", "text": system}]}] if system else []) +
                [{"role": "user", "content": [{"type": "image", "image": Image.open(io.BytesIO(b)).convert("RGB")},
                                              {"type": "text", "text": user}]}] for b in images]
        self.proc.tokenizer.padding_side = "left"
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                               return_tensors="pt", padding=True).to("cuda")
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def classify_many(self, images: list[bytes]) -> list[TeacherResult]:
        t0 = time.perf_counter()
        try:
            raws = self._gen_batch(images, system_prompt(), USER_PROMPT, self.max_new_tokens)
        except self.torch.cuda.OutOfMemoryError:
            self.torch.cuda.empty_cache()
            if len(images) == 1:
                raise
            h = len(images) // 2
            return self.classify_many(images[:h]) + self.classify_many(images[h:])
        per = (time.perf_counter() - t0) / max(1, len(images))
        out = []
        for img, raw in zip(images, raws):
            r = _finish(raw, time.perf_counter())
            r.seconds = per
            if not r.ok:   # one strict single retry
                r2 = self.classify(img)
                r2.repaired, r2.seconds = True, per + r2.seconds
                r = r2 if r2.ok else r
            out.append(r)
        return out

    def classify(self, image: bytes) -> TeacherResult:
        t0 = time.perf_counter()
        raw = self._gen(image, system_prompt(), USER_PROMPT, self.max_new_tokens)
        res = _finish(raw, t0)
        if not res.ok:
            raw2 = self._gen(image, system_prompt(), USER_PROMPT + " Output a single valid JSON object and nothing "
                             "else.", self.max_new_tokens)
            res2 = _finish(raw2, t0)
            res2.repaired = True
            if res2.ok:
                return res2
        return res

    def ask(self, image: bytes, question: str, choices: list[str]) -> tuple[str | None, str]:
        q = f"{question}\nAnswer with exactly one of: {', '.join(choices)}."
        raw = self._gen(image, None, q, 12).strip().lower()
        for c in sorted(choices, key=len, reverse=True):
            if raw.startswith(c.lower()) or re.search(rf"\b{re.escape(c.lower())}\b", raw):
                return c, raw
        return None, raw

    def close(self) -> None:
        del self.model
        import gc
        gc.collect()
        self.torch.cuda.empty_cache()


def _teacher_key() -> str | None:
    """API key of the local teacher server: IMAGEVAULT_TEACHER_KEY_FILE, else the dev runtime default."""
    import os
    p = os.environ.get("IMAGEVAULT_TEACHER_KEY_FILE")
    path = Path(p) if p else Path(__file__).resolve().parents[3] / "data-dev" / "runtime" / "teacher-api-key.txt"
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


class LlamaCppBackend(TeacherBackend):
    """A llama.cpp ``llama-server`` already listening on loopback (started by the user / launcher). Output is
    grammar-constrained to ``json_schema()``. The process is separate, so it cannot affect PyTorch."""
    name = "llama.cpp"

    def __init__(self, url: str = "http://127.0.0.1:8791", model_id: str = "Qwen3-VL-4B-Instruct-Q4_K_M",
                 max_tokens: int = 700, timeout: float = 120.0, api_key: str | None = None):
        import httpx
        if not url.startswith(("http://127.0.0.1", "http://localhost")):
            raise ValueError("teacher server must be local (loopback)")
        self.url, self.model_id, self.max_tokens = url.rstrip("/"), model_id, max_tokens
        key = api_key or _teacher_key()
        self.client = httpx.Client(timeout=timeout, headers={"Authorization": f"Bearer {key}"} if key else None)

    def _chat(self, messages: list, *, schema: dict | None, max_tokens: int) -> str:
        body: dict = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "cache_prompt": True}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"name": "label", "schema": schema}}
        r = self.client.post(f"{self.url}/v1/chat/completions", json=body)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]

    @staticmethod
    def _img(image: bytes) -> dict:
        return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(image).decode()}}

    def classify(self, image: bytes) -> TeacherResult:
        t0 = time.perf_counter()
        try:
            raw = self._chat([{"role": "system", "content": system_prompt()},
                              {"role": "user", "content": [self._img(image), {"type": "text", "text": USER_PROMPT}]}],
                             schema=json_schema(), max_tokens=self.max_tokens)
        except Exception as e:  # noqa: BLE001
            return TeacherResult(False, None, "", f"server error: {e}", time.perf_counter() - t0)
        return _finish(raw, t0)

    def ask(self, image: bytes, question: str, choices: list[str]) -> tuple[str | None, str]:
        raw = self._chat([{"role": "user", "content": [self._img(image), {"type": "text", "text": question}]}],
                         schema={"type": "object", "properties": {"answer": {"type": "string", "enum": choices}},
                                 "required": ["answer"]}, max_tokens=24)
        try:
            ans = json.loads(raw)["answer"]
            return (ans if ans in choices else None), raw
        except Exception:  # noqa: BLE001
            return None, raw

    def close(self) -> None:
        self.client.close()


# ----------------------------------------------------------------------------- verification
def verify_pair(backend: TeacherBackend, image: bytes, a: str, b: str) -> dict:
    """Forced choice between two destinations, asked in both orders (position-bias check). Returns
    {winner: a|b|None, consistent: bool, answers: [...]}. The classifier's prediction is presented as an
    anonymous option, never as "the existing answer"."""
    def describe(node: str) -> str:
        root, _, child = node.partition("/")
        text = DOMAINS.get(root, root)
        if child:
            text += f" — specifically: {CHILDREN.get(root, {}).get(child, child)}"
        return text
    answers = []
    for first, second in ((a, b), (b, a)):
        q = (f"Which description fits this image better?\nA: {describe(first)}\nB: {describe(second)}\n"
             "C: neither fits")
        ans, raw = backend.ask(image, q, ["A", "B", "C"])
        pick = {"A": first, "B": second}.get(ans or "", None)
        answers.append({"order": [first, second], "answer": ans, "picked": pick, "raw": raw[:80]})
    picks = [x["picked"] for x in answers]
    winner = picks[0] if picks[0] is not None and picks[0] == picks[1] else None
    return {"winner": winner, "consistent": winner is not None, "answers": answers,
            "prompt_version": VERIFY_PROMPT_VERSION}


def verify_person(backend: TeacherBackend, image: bytes) -> dict:
    ans, raw = backend.ask(image, "Is a real human being, or part of a real human body (face, arm, leg, torso), "
                                  "visible in this image? Mannequins, drawings and silhouettes do not count.",
                           ["yes", "no", "unclear"])
    return {"answer": ans, "raw": raw[:80], "prompt_version": VERIFY_PROMPT_VERSION}
