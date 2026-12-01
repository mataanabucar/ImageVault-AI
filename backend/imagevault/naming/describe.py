"""Image descriptions for filenames.

Fast mode: no new model inference on images. It reuses the stored SigLIP 2 image embeddings
(scored against a fixed concept vocabulary whose text embeddings are cached once), the assigned
categories and the person count.
Detailed mode: a local Florence-2 base caption (native transformers port, MIT licence) from the
SSD thumbnail, plus OCR for text-like images. Captions pass through ``clean_caption`` so that dates,
identities, brands and places the image text does not support are removed.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np

CAPTION_MODEL = "florence-community/Florence-2-base"
CAPTION_REVISION = "00921df66db728a9ceb750f5eca43e5c203a2051"   # validated with transformers 5.24 / torch 2.8
DETAILED_GENERATOR = "florence2-base:v1"     # beam-3 captions (also the key used before v0.2.0)


def detailed_generator(conn=None) -> str:
    """Cache key for detailed captions: model + version + decoding configuration."""
    from ..ai.model_store import REVISIONS, selected
    from ..config import get_settings
    beams = max(1, min(5, int(get_settings().prefs.caption_beams)))
    model = selected("captions", conn)
    generator = DETAILED_GENERATOR if model == CAPTION_MODEL else f"{model}:{REVISIONS[model]}"
    return generator if beams == 3 else f"{generator}:b{beams}"

FAST_GENERATOR = "fast"

# Concept vocabulary for fast mode: content nouns that make useful filenames.
CONCEPTS = [
    "person", "portrait", "selfie", "group of people", "child", "baby", "couple", "wedding", "birthday party",
    "family", "crowd", "concert", "sports", "soccer", "basketball", "swimming", "dancing",
    "beach", "ocean", "lake", "river", "waterfall", "mountain", "forest", "desert", "snow", "field",
    "garden", "park", "sunset", "sunrise", "night sky", "clouds", "fireworks", "rainbow",
    "city", "skyline", "street", "building", "house", "church", "castle", "bridge", "monument", "statue",
    "museum", "restaurant", "kitchen", "living room", "bedroom", "bathroom", "office", "classroom",
    "dog", "cat", "bird", "horse", "fish", "insect", "butterfly", "flower", "tree", "plant",
    "car", "motorcycle", "bicycle", "boat", "airplane", "train", "bus", "truck",
    "food", "cake", "drink", "coffee", "fruit", "pizza", "meal",
    "document", "receipt", "screenshot", "website", "logo", "poster", "flyer", "banner", "chart", "diagram",
    "map", "book", "handwriting", "sign", "menu", "invoice", "business card", "presentation slide",
    "computer", "phone", "camera", "furniture", "clothing", "t-shirt", "tank top", "shirt", "dress", "swimsuit",
    "shoes", "jewelry", "sunglasses", "hat",
    "bag", "watch", "toy", "product", "packaging", "bottle",
    "painting", "drawing", "sketch", "cartoon", "illustration", "anime", "comic", "pattern", "texture",
    "abstract art", "3d render", "icon", "wallpaper", "meme", "tattoo", "car interior", "aerial view",
]
_CONCEPT_PROMPT = "a photo of {}"
_PEOPLE = {"person", "portrait", "selfie", "group of people", "child", "baby", "couple", "family", "crowd"}
# Concept share thresholds on the softmax over the vocabulary (relative, like category scoring).
TOP_SHARE_MIN = 0.12
NEXT_SHARE_RATIO = 0.5
MAX_CONCEPTS = 2
# Broad concepts are dropped when a more specific one was also picked ("t-shirt", not "t-shirt clothing").
_GENERIC = {"product", "clothing", "pattern", "texture", "packaging"}

TEXT_LIKE_CATEGORIES = {"documents", "screenshots", "logos", "graphic designs", "memes", "business assets"}
_TEXT_WORDS = re.compile(r"\b(text|words?|sign|logo|poster|document|screenshot|menu|book|label|letters?|"
                         r"receipt|banner|flyer|title|page|card)\b", re.I)


@dataclass
class Description:
    status: str                    # ok | empty | error
    description: str = ""
    raw_caption: str | None = None
    ocr_text: str | None = None
    concepts: list | None = None
    error: str | None = None


# --------------------------------------------------------------------------- fast mode
def vocabulary_key(conn=None) -> str:
    from ..ai.service import embedding_key
    digest = hashlib.sha1(json.dumps([_CONCEPT_PROMPT, CONCEPTS]).encode()).hexdigest()
    return f"conceptemb:{embedding_key(conn)}:{digest}"


def concept_matrix(conn, *, allow_model: bool):
    """(concept text matrix, logit scale, logit bias) or None. Text embeddings are cached in the
    settings table; the SigLIP text tower is loaded only once per vocabulary (allow_model)."""
    from ..ai import service
    key = vocabulary_key(conn)
    model = service.embedding_key(conn)
    cached = service._cache_get(conn, key)
    params = service._cache_get(conn, f"logit:{model}")
    if (cached is None or params is None) and allow_model:
        vectors = service.embed_texts([_CONCEPT_PROMPT.format(c) for c in CONCEPTS])
        params = list(service._logit_params())
        cached = [service._vec_to_b64(v) for v in vectors]
        service._cache_put(conn, key, cached)
        service._cache_put(conn, f"logit:{model}", params)
    if cached is None or params is None:
        return None
    return np.stack([service._b64_to_vec(v) for v in cached]), float(params[0]), float(params[1])


def top_concepts(embedding: np.ndarray, matrix) -> list[tuple[str, float]]:
    vectors, scale, bias = matrix
    logits = vectors @ embedding.astype(np.float32) * scale + bias
    logits -= logits.max()
    shares = np.exp(logits)
    shares /= shares.sum()
    order = np.argsort(-shares)
    top = float(shares[order[0]])
    if top < TOP_SHARE_MIN:
        return []
    picked = []
    for index in order[:MAX_CONCEPTS + 1]:
        share = float(shares[index])
        if share < top * NEXT_SHARE_RATIO:
            break
        picked.append((CONCEPTS[index], round(share, 4)))
    specific = [p for p in picked if p[0] not in _GENERIC]
    return (specific or picked)[:MAX_CONCEPTS]


def _people_word(count: int | None) -> str:
    if not count:
        return ""
    return "person" if count == 1 else "two people" if count == 2 else "group of people"


def fast_description(concepts: list[tuple[str, float]], categories: list[str], people_count: int | None,
                     max_words: int) -> str:
    words: list[str] = []
    seen_people = any(c in _PEOPLE for c, _ in concepts)
    people = "" if seen_people else _people_word(people_count)
    phrases = [c for c, _ in concepts]
    if people:
        phrases.insert(0, people)
    if not phrases and categories:
        phrases = [categories[0].lower()]
    for phrase in phrases:
        for word in phrase.split():
            if word not in words:
                words.append(word)
    return " ".join(words[:max_words])


# --------------------------------------------------------------------------- caption cleaning
_PREFIX = re.compile(
    r"^(?:in this (?:image|picture|photo)[, ]*(?:we can see|there is|there are|i can see)?|"
    r"(?:the|this) (?:image|picture|photo(?:graph)?) (?:shows|depicts|features|is of|contains)|"
    r"(?:an? )?(?:close[- ]up|image|picture|photo(?:graph)?|screenshot of an? image) of)\s*", re.I)
_ARTICLES = {"a", "an", "the"}
_STOP_TAIL = {"a", "an", "the", "and", "or", "with", "of", "in", "on", "at", "to", "for", "from", "by", "near",
              "is", "are", "its", "their", "his", "her", "some", "while", "as", "that", "which", "who",
              "under", "over", "above", "below", "behind", "between", "through", "into", "onto", "across", "along",
              "around", "against", "during", "beside", "inside", "outside", "next", "front", "top", "middle",
              "filled", "covered", "surrounded", "made", "full", "standing", "sitting"}
# Phrase heads: a cut right after one of these leaves a dangling phrase ("forest under", "box filled").
_PHRASE_HEADS = _STOP_TAIL - {"standing", "sitting"}
_PLACE_PREPS = {"in", "at", "from", "near", "of", "by", "on"}
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
           "november", "december"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", text or "", re.UNICODE)


def clean_caption(caption: str, ocr_text: str | None, max_words: int) -> str:
    """Keep only details the image supports. Removed unless the recognised text contains them:
    capitalised words after the first (names, brands, places), numbers and dates, month names and
    quoted phrases. Articles and filler are dropped."""
    text = (caption or "").strip()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"(?<=\w) - (?=\w)", "-", text)          # Florence spells "t - shirt"
    first_sentence = re.split(r"(?<=[.!?])\s", text, maxsplit=1)[0]
    text = _PREFIX.sub("", first_sentence.strip()).strip(" .,:;")
    text = re.sub(r"\b(?:is|are) (?:shown|visible|displayed|pictured|seen)\b|\bposing for (?:a |the )?(?:picture|photo|camera)\b",
                  " ", text, flags=re.I)
    support = {t.casefold() for t in _tokens(ocr_text or "")}
    text = re.sub(r"[\"“”]([^\"“”]*)[\"“”]",
                  lambda m: m.group(1) if all(t.casefold() in support for t in _tokens(m.group(1))) else " ", text)
    kept: list[str] = []
    tokens = _tokens(text)
    for index, token in enumerate(tokens):
        folded = token.casefold()
        supported = folded in support
        # Names, brands and places: capitalised mid-caption, or a capitalised pair at the start
        # ("Taylor Swift on stage"). A capitalised first word alone is just sentence case.
        proper = token[:1].isupper() and (index > 0 or (
            folded not in _ARTICLES and len(tokens) > 1 and tokens[1][:1].isupper()))
        unsupported = not supported and (any(ch.isdigit() for ch in token) or folded in _MONTHS or proper)
        if unsupported:
            while kept and kept[-1].casefold() in _PLACE_PREPS:
                kept.pop()
            continue
        if folded in _ARTICLES:
            continue
        kept.append(folded)
    if len(kept) > max_words:
        cut = kept[:max_words]
        # Truncated mid-sentence: end at the last complete phrase rather than on its first word.
        clean_cut = kept[max_words] in _PHRASE_HEADS       # the dropped part starts a new phrase
        heads = [i for i, w in enumerate(cut) if w in _PHRASE_HEADS and i >= 2]
        kept = cut if clean_cut or not heads else cut[:heads[-1]]
    while kept and kept[-1].casefold() in _STOP_TAIL:
        kept.pop()
    while kept and kept[0].casefold() in _STOP_TAIL - {"a", "an", "the"}:
        kept.pop(0)
    return " ".join(kept)


def clean_ocr(ocr: str | None, max_words: int = 5) -> str:
    words = [t for t in _tokens(ocr or "") if len(t) >= 2]
    return " ".join(words[:max_words])


def is_text_like(categories: list[str], caption: str) -> bool:
    return any(c.casefold() in TEXT_LIKE_CATEGORIES for c in categories) or bool(_TEXT_WORDS.search(caption or ""))


def detailed_description(caption: str, ocr: str | None, max_words: int, text_like: bool) -> str:
    base = clean_caption(caption, ocr, max_words)
    text = clean_ocr(ocr) if text_like else ""
    if text and not all(t.casefold() in base.casefold().split() for t in text.split()):
        core = base.split()[:max(2, max_words - len(text.split()))]
        while core and core[-1].casefold() in _STOP_TAIL:
            core.pop()
        return " ".join(dict.fromkeys([*core, *text.split()]))
    return base


# --------------------------------------------------------------------------- Florence-2
def _load_florence(device: str, fp16: bool, model_id: str):
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    from ..ai.model_store import REVISIONS, hub_dir
    dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
    assets = {"revision": REVISIONS[model_id], "cache_dir": hub_dir()}
    processor = AutoProcessor.from_pretrained(model_id, **assets)
    model = Florence2ForConditionalGeneration.from_pretrained(
        model_id, dtype=dtype, **assets).to(device).eval()
    return {"model": model, "proc": processor, "device": device, "dtype": dtype}


def florence():
    from ..ai.model_store import selected
    from ..ai.models import manager
    model_id = selected("captions")
    return manager().get(model_id, lambda device, fp16: _load_florence(device, fp16, model_id), large=True)


def run_florence(images: list, task: str, max_new_tokens: int) -> list[str]:
    """Generate text for each image with one Florence-2 task (adaptive batches, OOM halving)."""
    import torch
    from ..ai.models import manager
    model = florence()

    def run(batch):
        inputs = model["proc"](text=[task] * len(batch), images=[im.convert("RGB") for im in batch],
                               return_tensors="pt")
        inputs = {k: (v.to(model["device"], model["dtype"]) if v.is_floating_point() else v.to(model["device"]))
                  for k, v in inputs.items()}
        with torch.inference_mode():
            from ..config import get_settings
            beams = max(1, min(5, int(get_settings().prefs.caption_beams)))
            out = model["model"].generate(**inputs, max_new_tokens=max_new_tokens, num_beams=beams, do_sample=False)
        return [t.strip() for t in model["proc"].batch_decode(out, skip_special_tokens=True)]

    return manager().run_batched(images, run)


def caption_images(images: list) -> list[str]:
    from .. import perf
    with perf.stage("naming.caption", len(images)):
        return run_florence(images, "<CAPTION>", 32)


def ocr_images(images: list) -> list[str]:
    from .. import perf
    with perf.stage("naming.ocr", len(images)):
        return run_florence(images, "<OCR>", 48)
