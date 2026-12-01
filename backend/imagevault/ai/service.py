"""Local AI analysis (lead-owned): SigLIP 2 embeddings + zero-shot categories, semantic and
reference-image search, torchvision person counting, YuNet/SFace faces.

Inputs are the SSD thumbnails (contents.thumb_path), so AI never re-reads source drives.
Scores: category scores are SigLIP sigmoid outputs (uncalibrated); search scores are raw
cosine similarity. Neither is presented as a probability (R-E4, R-F4).
"""
from __future__ import annotations

import base64
import hashlib
import heapq
import json
import re
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from ..config import get_settings
from .. import events, perf, safety
from ..db.database import transaction, utcnow
from .model_store import DEFAULTS, DETECTOR, REVISIONS, hub_dir, selected
from .models import manager, model_session

SIGLIP_ID = DEFAULTS["classifier"]


def embedding_key(conn=None):
    model = selected("classifier", conn)
    # Existing 224 embeddings and caches use the unqualified ID for this pinned revision.
    return SIGLIP_ID if model == SIGLIP_ID else f"{model}:{REVISIONS[model]}"


@events.on_library_switch
@model_session
def _reset_models():
    manager().unload_all()


# ------------------------------------------------------------------ SigLIP
def _load_siglip(device: str, fp16: bool, model_id: str):
    import torch
    from transformers import AutoModel, AutoProcessor
    dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
    assets = {"revision": REVISIONS[model_id], "cache_dir": hub_dir()}
    model = AutoModel.from_pretrained(model_id, torch_dtype=dtype, **assets).to(device).eval()
    proc = AutoProcessor.from_pretrained(model_id, **assets)
    return {"model": model, "proc": proc, "device": device, "dtype": dtype}


def siglip():
    model_id = selected("classifier")
    return manager().get(model_id, lambda device, fp16: _load_siglip(device, fp16, model_id), large=True)


def _norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _as_np(t) -> np.ndarray:
    # transformers >=4.5x may return a ModelOutput; take pooled embeddings
    if hasattr(t, "pooler_output") and t.pooler_output is not None:
        t = t.pooler_output
    return t.float().cpu().numpy()


def embed_images(images: list[Image.Image]) -> np.ndarray:
    import torch
    s = siglip()

    def run(batch: list[Image.Image]) -> list[np.ndarray]:
        inp = s["proc"](images=[im.convert("RGB") for im in batch], return_tensors="pt")
        inp = {k: v.to(s["device"]) for k, v in inp.items()}
        if "pixel_values" in inp:
            inp["pixel_values"] = inp["pixel_values"].to(s["dtype"])
        with torch.inference_mode():
            f = s["model"].get_image_features(**inp)
        return list(_norm(_as_np(f)))

    return np.stack(manager().run_batched(images, run)) if images else np.zeros((0, 768), np.float32)


def embed_texts(texts: list[str]) -> np.ndarray:
    import torch
    s = siglip()
    inp = s["proc"](text=[t.lower() for t in texts], padding="max_length", max_length=64,
                    truncation=True, return_tensors="pt")
    inp = {k: v.to(s["device"]) for k, v in inp.items()}
    with torch.inference_mode():
        f = s["model"].get_text_features(**inp)
    return _norm(_as_np(f))


def _logit_params() -> tuple[float, float]:
    m = siglip()["model"]
    return float(m.logit_scale.exp().item()), float(m.logit_bias.item())


# --------------------------------------------------------------- caches
def _cache_get(conn: sqlite3.Connection, key: str):
    r = conn.execute("SELECT value_json FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(r[0]) if r else None


def _cache_put(conn: sqlite3.Connection, key: str, val) -> None:
    conn.execute("INSERT INTO settings(key, value_json) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                 (key, json.dumps(val)))


def _vec_to_b64(v: np.ndarray) -> str:
    return base64.b64encode(v.astype(np.float16).tobytes()).decode()


def _b64_to_vec(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(np.float32)


def category_text_matrix(conn: sqlite3.Connection, *, need_model: bool = True) -> tuple[list[dict], np.ndarray | None]:
    """Per enabled prompted category: mean-normalized prompt embedding (cached by prompt hash)."""
    model = embedding_key(conn)
    cats = [dict(r) for r in conn.execute(
        "SELECT id, name, prompts_json, negative_prompts_json, threshold FROM categories WHERE enabled=1 AND kind!='system'")]
    rows, vecs = [], []
    for c in cats:
        prompts = json.loads(c["prompts_json"] or "[]")
        if not prompts:
            continue
        key = f"textemb:{model}:{hashlib.sha1(json.dumps(prompts).encode()).hexdigest()}"
        cached = _cache_get(conn, key)
        if cached is None:
            if not need_model:
                continue
            e = embed_texts(prompts)  # (P, D)
            cached = [_vec_to_b64(x) for x in e]
            _cache_put(conn, key, cached)
        c["prompt_vecs"] = np.stack([_b64_to_vec(x) for x in cached])
        negatives = json.loads(c["negative_prompts_json"] or "[]")
        if negatives:
            key = f"textemb:{model}:{hashlib.sha1(json.dumps(negatives).encode()).hexdigest()}"
            vectors = _cache_get(conn, key)
            if vectors is None and need_model:
                vectors = [_vec_to_b64(v) for v in embed_texts(negatives)]
                _cache_put(conn, key, vectors)
            if vectors:
                c["negative_vecs"] = np.stack([_b64_to_vec(v) for v in vectors])
        rows.append(c)
        vecs.append(c["prompt_vecs"])
    return rows, (vecs if vecs else None)


def _category_logits(emb: np.ndarray, cats: list[dict], scale: float, bias: float) -> np.ndarray:
    out = np.zeros((emb.shape[0], len(cats)), np.float32)
    for j, c in enumerate(cats):
        out[:, j] = (emb @ c["prompt_vecs"].T * scale + bias).max(axis=1)
    return out


def _score_categories(emb: np.ndarray, cats: list[dict], scale: float, bias: float,
                      all_cats: list[dict] | None = None) -> np.ndarray:
    """(N, C) relative category share: softmax of best-prompt logits across ALL enabled prompted
    categories. SigLIP absolute sigmoids for generic prompts are tiny and scale-fragile; the
    relative share is robust and still multi-label (several categories can exceed threshold).
    Uncalibrated model score — never a probability (R-E4)."""
    if not (all_cats if all_cats is not None else cats):
        return np.zeros((emb.shape[0], len(cats)), np.float32)
    ref = all_cats if all_cats is not None else cats
    L = _category_logits(emb, ref, scale, bias)
    L = L - L.max(axis=1, keepdims=True)
    P = np.exp(L)
    P /= P.sum(axis=1, keepdims=True)
    if all_cats is None:
        return P
    idx = [next(i for i, r in enumerate(ref) if r["id"] == c["id"]) for c in cats]
    return P[:, idx]


def _people_info(conn, content_ids) -> list[tuple[int | None, list]]:
    """Stored person-detector results per content: (people_count, [(score, normalized bbox)])."""
    marks = ",".join("?" * len(content_ids))
    counts = {r[0]: r[1] for r in conn.execute(f"SELECT id, people_count FROM contents WHERE id IN ({marks})", content_ids)}
    boxes: dict[int, list] = {}
    for cid, score, bbox in conn.execute(
            f"SELECT content_id, score, bbox_json FROM detections WHERE label='person' AND content_id IN ({marks})", content_ids):
        boxes.setdefault(cid, []).append((score, json.loads(bbox)))
    return [(counts.get(c), boxes.get(c, [])) for c in content_ids]


def _reference_adjust(conn, emb: np.ndarray, scores: np.ndarray, cats: list[dict]) -> np.ndarray:
    """Learn from manual decisions: categories with enough confirmed images are nudged towards images
    that resemble them and away from ones the user rejected (see categories.reference_adjust)."""
    from .categories import MIN_REFERENCES, reference_adjust
    out = scores
    model = embedding_key(conn)
    for j, c in enumerate(cats):
        def vectors(where):
            rows = conn.execute(f"""SELECT e.vector FROM content_categories cc JOIN embeddings e
                                   ON e.content_id=cc.content_id AND e.model=? WHERE cc.category_id=? AND {where}
                                   ORDER BY cc.updated_at DESC LIMIT 200""", (model, c["id"])).fetchall()
            return np.stack([np.frombuffer(r[0], np.float16).astype(np.float32) for r in rows]) if rows else None
        positives = vectors("cc.state<>'rejected' AND (cc.source='user' OR cc.state='confirmed')")
        if positives is None or len(positives) < MIN_REFERENCES:
            continue
        if out is scores:
            out = scores.copy()
        out[:, j] = reference_adjust(scores[:, j], emb, positives, vectors("cc.state='rejected'"))
    return out


_STOP_WORDS = set("photo image picture several with from people person group plain background close large small or in of a an the".split())


def _words(value):
    # Path separators, underscores, and punctuation delimit whole words.
    words = re.findall(r"[^\W\d_]{3,}", value.casefold())
    return {word.removesuffix("s") if len(word) > 4 else word for word in words if word not in _STOP_WORDS}


def evidence(conn, ids, embeddings, cats, params, captions=None):
    """Return score contributions in order of application, in category score units."""
    use_path_context = get_settings().prefs.use_path_context
    base = _score_categories(embeddings, cats, *params)
    negative = base.copy()
    for j, cat in enumerate(cats):
        vectors = cat.get("negative_vecs")
        if vectors is not None:
            positives = (embeddings @ cat["prompt_vecs"].T).max(axis=1)
            negatives = (embeddings @ vectors.T).max(axis=1)
            penalty = np.clip((negatives - positives) * 4 + 0.10, 0, 0.75)
            negative[:, j] *= 1 - penalty
    contextual = negative.copy()
    vocab = [_words(c["name"] + " " + " ".join(json.loads(c["prompts_json"]))) for c in cats]
    for i, cid in enumerate(ids):
        if use_path_context and cats:
            paths = conn.execute(
                "SELECT rel_path FROM files WHERE content_id=? AND excluded=0 AND status<>'missing' ORDER BY id LIMIT 8", (cid,)
            )
            words = _words(" ".join(row[0] for row in paths))
            contextual[i] += [min(0.04, 0.015 * len(words & terms)) for terms in vocab]
    np.clip(contextual, 0, 1, out=contextual)
    learned = _reference_adjust(conn, embeddings, contextual, cats)
    advanced = learned.copy()
    for i, cid in enumerate(ids):
        if captions and captions.get(cid) and cats:
            words = _words(captions[cid])
            advanced[i] += [min(0.10, 0.035 * len(words & terms)) for terms in vocab]
    np.clip(advanced, 0, 1, out=advanced)
    signals = (
        ("prompt", "Positive SigLIP prompts", base),
        ("negative", "Negative SigLIP prompts", negative - base),
        ("path", "Folder and filename keywords", contextual - negative),
        ("examples", "Confirmed and rejected examples", learned - contextual),
        ("advanced", "Florence-2 caption keywords", advanced - learned),
    )
    return advanced, signals


def ambiguous(scores, margin):
    if scores.shape[1] < 2:
        return np.zeros(len(scores), dtype=bool)
    highest = np.sort(scores, axis=1)[:, -2:]
    return highest[:, 1] - highest[:, 0] <= margin


def _detector_signal(cat, score, people):
    from .categories import PEOPLE_CATEGORIES, people_adjust
    count, boxes = people
    if cat["name"] not in PEOPLE_CATEGORIES or count is None:
        return None
    above = score >= cat["threshold"]
    accepted = people_adjust(cat["name"], above, count, boxes)
    decision = "accepted assignment" if accepted and not above else "blocked assignment" if above and not accepted else "kept decision"
    return {"kind": "detector", "label": f"Person detector found {count} and {decision}", "delta": 0.0}


def _evidence_rows(i, cats, scores, signals, people):
    result = {}
    for j, cat in enumerate(cats):
        score = float(scores[i, j])
        contributions = [{"kind": kind, "label": label, "delta": float(values[i, j])}
                         for kind, label, values in signals if kind == "prompt" or values[i, j] != 0]
        detector = _detector_signal(cat, score, people)
        if detector:
            contributions.append(detector)
        result[cat["id"]] = {"score": score, "signals": contributions}
    return result


def _save_evidence(conn, ids, model, cats, scores, signals, people):
    conn.execute("""CREATE TABLE IF NOT EXISTS ai_category_evidence (
                    content_id INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
                    model TEXT NOT NULL, evidence_json TEXT NOT NULL, PRIMARY KEY(content_id,model))""")
    conn.executemany(
        """INSERT INTO ai_category_evidence VALUES (?,?,?)
           ON CONFLICT(content_id,model) DO UPDATE SET evidence_json=excluded.evidence_json""",
        ((cid, model, json.dumps(_evidence_rows(i, cats, scores, signals, people[i]), separators=(",", ":")))
         for i, cid in enumerate(ids)),
    )


@model_session
def explain(conn, cid):
    from .text import cached_text, person_names
    row = conn.execute("SELECT ai_model FROM contents WHERE id=?", (cid,)).fetchone()
    if row is None:
        return None
    model = row["ai_model"] or embedding_key(conn)
    recorded = {}
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='ai_category_evidence'").fetchone():
        snapshot = conn.execute("SELECT evidence_json FROM ai_category_evidence WHERE content_id=? AND model=?",
                                (cid, model)).fetchone()
        if snapshot:
            recorded = {int(k): v for k, v in json.loads(snapshot[0]).items()}
    if not recorded and model == embedding_key(conn):
        vector = conn.execute("SELECT vector FROM embeddings WHERE content_id=? AND model=?", (cid, model)).fetchone()
        params = _cache_get(conn, f"logit:{model}")
        if vector and params:
            cats, _ = category_text_matrix(conn, need_model=False)
            mat = np.frombuffer(vector[0], np.float16).astype(np.float32)[None, :]
            scores, signals = _stored_evidence(conn, [cid], mat, cats, params)
            recorded = _evidence_rows(0, cats, scores, signals, _people_info(conn, [cid])[0])
    categories = []
    for r in conn.execute(
        """SELECT c.id,c.name,c.threshold,a.state,a.source,a.score FROM categories c
           LEFT JOIN content_categories a ON a.category_id=c.id AND a.content_id=?
           WHERE c.enabled=1 OR a.content_id IS NOT NULL ORDER BY c.id""", (cid,)
    ):
        info = recorded.get(r["id"])
        if r["state"] is None and info is None:
            continue
        score = r["score"] if r["score"] is not None else (info["score"] if info else 0.0)
        signals = info["signals"] if info else []
        if r["source"] == "rule":
            signals = [{"kind": "path", "label": "Matched an automatic path rule", "delta": 0.0}]
        categories.append({"category_id": r["id"], "name": r["name"], "score": score, "threshold": r["threshold"],
                           "state": r["state"] or "unassigned", "source": r["source"] or "ai", "signals": signals})
    return {"categories": categories, "caption": cached_text(conn, cid, "caption", any_model=True),
            "ocr_text": cached_text(conn, cid, "ocr", any_model=True), "people": person_names(conn, cid)}


def _write_categories(conn, content_ids: list[int], scores: np.ndarray, cats: list[dict], now: str,
                      people: list | None = None) -> None:
    from .categories import PEOPLE_CATEGORIES, people_adjust
    review_id = conn.execute("SELECT id FROM categories WHERE name='Needs review'").fetchone()
    uncat_id = conn.execute("SELECT id FROM categories WHERE name='Uncategorized'").fetchone()
    for i, cid in enumerate(content_ids):
        # keep user decisions; replace previous automatic AI rows
        conn.execute("DELETE FROM content_categories WHERE content_id=? AND source IN ('ai','rule') AND state='auto'", (cid,))
        assigned, near = 0, False
        count, boxes = people[i] if people else (None, None)
        # Rows left after deleting automatic ones are the user's decisions: never modified here.
        manual = dict(conn.execute("SELECT category_id, state FROM content_categories WHERE content_id=?", (cid,)))
        assigned += sum(state != "rejected" for state in manual.values())
        for j, c in enumerate(cats):
            sc = float(scores[i, j])
            passed = sc >= c["threshold"]
            if c["name"] in PEOPLE_CATEGORIES:
                passed = people_adjust(c["name"], passed, count, boxes)
            if passed and c["id"] not in manual:
                assigned += 1
                conn.execute(
                    "INSERT INTO content_categories(content_id, category_id, score, source, state, updated_at) "
                    "VALUES (?,?,?,'ai','auto',?) ON CONFLICT(content_id, category_id) DO NOTHING",
                    (cid, c["id"], sc, now))
            elif sc >= c["threshold"] * 0.7:
                near = True
        # rule-based categories from file paths/names (not pixels)
        for rule_name, like in (("Downloaded images", r"%\downloads\%"), ("Screenshots", "%screenshot%")):
            if conn.execute("SELECT 1 FROM files WHERE content_id=? AND path_lc LIKE ? LIMIT 1", (cid, like)).fetchone():
                rid = conn.execute("SELECT id FROM categories WHERE name=? AND enabled=1", (rule_name,)).fetchone()
                if rid and rid[0] not in manual:
                    assigned += 1
                    conn.execute("INSERT OR IGNORE INTO content_categories(content_id, category_id, score, source, state, updated_at) "
                                 "VALUES (?,?,NULL,'rule','auto',?)", (cid, rid[0], now))
        extra = (review_id if (near and assigned == 0) else uncat_id if assigned == 0 else None)
        if extra:
            conn.execute("INSERT OR IGNORE INTO content_categories(content_id, category_id, score, source, state, updated_at) "
                         "VALUES (?,?,NULL,'ai','auto',?)", (cid, extra[0], now))


def _stored_evidence(conn, ids, mat, cats, params):
    from .text import cached_text
    prefs = get_settings().prefs
    scores, signals = evidence(conn, ids, mat, cats, params)
    if prefs.ai_mode != "advanced":
        return scores, signals
    captions = {cid: cached_text(conn, cid, "caption") for cid, close in zip(ids, ambiguous(scores, prefs.ambiguity_margin))
                if close}
    return evidence(conn, ids, mat, cats, params, captions) if captions else (scores, signals)


@model_session
def rescore_all(conn: sqlite3.Connection, ctx=None) -> int:
    """Re-apply category scoring to every embedded image from stored embeddings and detector results
    (no image inference). Manual decisions are kept: only automatic AI rows are replaced."""
    cats, _ = category_text_matrix(conn)
    model = embedding_key(conn)
    params = _cache_get(conn, f"logit:{model}")
    if params is None:
        params = list(_logit_params())
        _cache_put(conn, f"logit:{model}", params)
    total = conn.execute("SELECT count(*) FROM embeddings WHERE model=?", (model,)).fetchone()[0]
    done = 0
    for ids, mat in iter_embeddings(conn, chunk=2048):
        if ctx is not None:
            ctx.check()
        ids = [int(i) for i in ids]
        scores, signals = _stored_evidence(conn, ids, mat, cats, params)
        with transaction(conn):
            people = _people_info(conn, ids)
            _write_categories(conn, ids, scores, cats, utcnow(), people=people)
            _save_evidence(conn, ids, model, cats, scores, signals, people)
            conn.executemany("UPDATE contents SET ai_model=? WHERE id=?", ((model, cid) for cid in ids))
        done += len(ids)
        if ctx is not None:
            ctx.progress(done, total, stage="rescore")
    _cache_put(conn, "category_scoring_version", 2)
    return done


def rethreshold_category(conn: sqlite3.Connection, category_id: int) -> int:
    """Re-apply one category's threshold from stored embeddings (no model needed if cached)."""
    all_cats, _ = category_text_matrix(conn, need_model=False)
    index = next((j for j, cat in enumerate(all_cats) if cat["id"] == category_id), None)
    model = embedding_key(conn)
    params = _cache_get(conn, f"logit:{model}")
    if index is None or not params:
        return 0
    c = all_cats[index]
    has_recorded = conn.execute("SELECT 1 FROM sqlite_master WHERE name='ai_category_evidence'").fetchone()
    n = 0
    now = utcnow()
    with transaction(conn):
        conn.execute("""DELETE FROM content_categories WHERE category_id=? AND source='ai' AND state='auto'
                        AND content_id IN (SELECT content_id FROM embeddings WHERE model=?)""", (category_id, model))
        for ids, mat in iter_embeddings(conn, chunk=4096):
            from .categories import PEOPLE_CATEGORIES, people_adjust
            scores, _ = _stored_evidence(conn, [int(i) for i in ids], mat, all_cats, params)
            sc = scores[:, index]
            if has_recorded:
                recorded = dict(conn.execute(
                    """SELECT content_id,json_extract(evidence_json,?) FROM ai_category_evidence
                       WHERE model=? AND content_id IN (SELECT value FROM json_each(?))""",
                    (f'$."{category_id}".score', model, json.dumps([int(i) for i in ids])),
                ))
                for i, cid in enumerate(ids):
                    if recorded.get(int(cid)) is not None:
                        sc[i] = recorded[int(cid)]
            people = _people_info(conn, [int(i) for i in ids]) if c["name"] in PEOPLE_CATEGORIES else None
            for k, (cid, s) in enumerate(zip(ids, sc)):
                passed = s >= c["threshold"]
                if people is not None:
                    passed = people_adjust(c["name"], passed, *people[k])
                if passed:
                    n += 1
                    conn.execute("INSERT INTO content_categories(content_id, category_id, score, source, state, updated_at) "
                                 "VALUES (?,?,?,'ai','auto',?) ON CONFLICT(content_id, category_id) DO NOTHING",
                                 (int(cid), category_id, float(s), now))
    return n


def iter_embeddings(conn: sqlite3.Connection, chunk: int = 4096) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    last = -1
    model = embedding_key(conn)
    while True:
        rows = conn.execute("SELECT content_id, vector FROM embeddings WHERE model=? AND content_id>? "
                            "ORDER BY content_id LIMIT ?", (model, last, chunk)).fetchall()
        if not rows:
            return
        ids = np.array([r[0] for r in rows], np.int64)
        mat = np.stack([np.frombuffer(r[1], np.float16) for r in rows]).astype(np.float32)
        last = int(ids[-1])
        yield ids, mat


# --------------------------------------------------------------- search
def vector_matches(conn, q):
    for ids, mat in iter_embeddings(conn):
        if mat.shape[1] != len(q):
            continue
        yield from ((int(cid), float(score)) for cid, score in zip(ids, mat @ q))


def search_vector(conn: sqlite3.Connection, q: np.ndarray, limit: int = 200,
                  allowed: set[int] | None = None) -> list[tuple[int, float]]:
    return heapq.nlargest(limit, (hit for hit in vector_matches(conn, q) if allowed is None or hit[0] in allowed),
                          key=lambda hit: (hit[1], -hit[0]))


@model_session
def search_text(conn, query: str, limit: int = 200, allowed: set[int] | None = None):
    return search_vector(conn, embed_texts([query])[0], limit, allowed)


@model_session
def search_image(conn, img: Image.Image, limit: int = 200, allowed: set[int] | None = None):
    return search_vector(conn, embed_images([img])[0], limit, allowed)


@model_session
def search_similar_content(conn, content_id: int, limit: int = 200, allowed: set[int] | None = None):
    r = conn.execute("SELECT vector FROM embeddings WHERE content_id=? AND model=?", (content_id, embedding_key(conn))).fetchone()
    if not r:
        return []
    return search_vector(conn, np.frombuffer(r[0], np.float16).astype(np.float32), limit, allowed)


# --------------------------------------------------------------- people / faces
_PERSON_WEIGHTS = "FasterRCNN_MobileNet_V3_Large_FPN_Weights"
DETECTOR_MIN_SIZE, DETECTOR_MAX_SIZE = 512, 853


def _load_detector(device: str, fp16: bool):
    import torch
    from torchvision.models import detection
    os_home = get_settings().models_dir / "torch"
    torch.hub.set_dir(str(os_home))
    w = getattr(detection, _PERSON_WEIGHTS).DEFAULT
    # Inputs are <=384 px thumbnails. The torchvision default (min_size=800) upscaled them ~2x before
    # detection; 512 px is 7.9x faster on an RTX 4060 Ti with equal person-presence F1 (0.958) and a lower
    # person-count error (MAE 0.742 -> 0.489) on COCO val2017 people images (tools/eval_ai.py people).
    m = detection.fasterrcnn_mobilenet_v3_large_fpn(weights=w, box_score_thresh=0.5, min_size=DETECTOR_MIN_SIZE,
                                                    max_size=DETECTOR_MAX_SIZE).to(device).eval()
    return {"model": m, "device": device}


def count_people(images: list[Image.Image], min_score: float = 0.6) -> list[tuple[int, list[tuple[float, list[float]]]]]:
    import torch
    import torchvision.transforms.functional as TF
    d = manager().get(DETECTOR, _load_detector)

    def run(batch):
        ts = [TF.to_tensor(im.convert("RGB")).to(d["device"]) for im in batch]
        with torch.inference_mode():
            outs = d["model"](ts)
        res = []
        for im, o in zip(batch, outs):
            keep = [(float(s), [float(v) for v in b]) for b, l, s in zip(o["boxes"], o["labels"], o["scores"])
                    if int(l) == 1 and float(s) >= min_score]
            W, H = im.size
            res.append((len(keep), [(s, [b[0] / W, b[1] / H, b[2] / W, b[3] / H]) for s, b in keep]))
        return res

    return manager().run_batched(images, run)


def _thumb(conn_settings_dir: Path, thumb_path: str | None) -> Image.Image | None:
    if not thumb_path:
        return None
    p = conn_settings_dir / thumb_path
    try:
        safety.assert_app_owned(p.resolve(), conn_settings_dir / "thumbs")
        with Image.open(p) as im:
            im.load()
            return im.convert("RGB")
    except Exception:
        return None


@model_session
def analyze_batch(conn: sqlite3.Connection, rows: list[sqlite3.Row], *, do_people: bool = True,
                  mode: str | None = None, detailed: bool = False, recheck_all: bool = True, ctx=None) -> int:
    """Embed + categorize + count people for a batch of content rows (id, thumb_path)."""
    from ..naming.describe import is_text_like
    from .text import extract

    st = get_settings()
    mode = mode or st.prefs.ai_mode
    model = embedding_key(conn)
    ids, imgs, failed = [], [], []
    with perf.stage("ai.load_thumbnails", len(rows)):
        for r in rows:
            im = _thumb(st.data_dir, r["thumb_path"])
            (imgs.append(im), ids.append(r["id"])) if im is not None else failed.append(r["id"])
    now = utcnow()
    if imgs:
        with perf.stage("ai.siglip_embed", len(imgs)):
            emb = embed_images(imgs)
        with perf.stage("ai.categories", len(imgs)):
            cats, _ = category_text_matrix(conn)
            scale, bias = _logit_params()
            _cache_put(conn, f"logit:{model}", [scale, bias])
            params = (scale, bias)
            scores, signals = evidence(conn, ids, emb, cats, params)
        captions = {}
        close = ambiguous(scores, st.prefs.ambiguity_margin)
        caption_rows = [(cid, im) for cid, im, near in zip(ids, imgs, close) if detailed or (mode == "advanced" and near)]
        if caption_rows:
            caption_ids, caption_images = zip(*caption_rows)
            captions = extract(conn, caption_ids, caption_images, "caption", ctx=ctx)
            evidence_captions = captions if detailed and recheck_all else {
                cid: captions[cid] for cid, near in zip(ids, close) if near and cid in captions
            }
            scores, signals = evidence(conn, ids, emb, cats, params, evidence_captions)
        with perf.stage("ai.people_detect", len(imgs)):
            people = count_people(imgs) if do_people else [(None, [])] * len(imgs)
        with perf.stage("ai.db_write", len(imgs)), transaction(conn):
            for cid, v, (pc, boxes) in zip(ids, emb, people):
                conn.execute("INSERT INTO embeddings(content_id, model, dim, vector, created_at) VALUES (?,?,?,?,?) "
                             "ON CONFLICT(content_id, model) DO UPDATE SET dim=excluded.dim, vector=excluded.vector, created_at=excluded.created_at",
                             (cid, model, int(v.shape[0]), v.astype(np.float16).tobytes(), now))
                if do_people:   # skipping the detector keeps the stored boxes that match people_count
                    conn.execute("DELETE FROM detections WHERE content_id=? AND label='person'", (cid,))
                    for s, b in boxes:
                        conn.execute("INSERT INTO detections(content_id, label, score, bbox_json) VALUES (?,?,?,?)",
                                     (cid, "person", s, json.dumps(b)))
                conn.execute("UPDATE contents SET ai_status='done', ai_model=?, people_count=COALESCE(?, people_count) WHERE id=?",
                             (model, pc, cid))
            people_info = people if do_people else _people_info(conn, ids)
            _write_categories(conn, ids, scores, cats, now, people=people_info)
            _save_evidence(conn, ids, model, cats, scores, signals, people_info)
        if detailed or (mode in ("balanced", "advanced") and st.prefs.ocr_enabled):
            from ..naming.service import primary_categories
            categories = primary_categories(conn, ids, include_rules=True)
            targets = [(cid, im) for cid, im in zip(ids, imgs)
                       if detailed or (mode == "advanced" and st.prefs.ocr_all_images)
                       or is_text_like(categories.get(cid, []), captions.get(cid) or "")]
            if targets:
                ocr_ids, ocr_images = zip(*targets)
                extract(conn, ocr_ids, ocr_images, "ocr", ctx=ctx)
    if failed:
        with transaction(conn):
            conn.executemany("UPDATE contents SET ai_status='skipped' WHERE id=?", ((i,) for i in failed))
        if ctx:
            for cid in failed:
                ctx.error(None, "thumbnail", f"Thumbnail unavailable for content {cid}")
    return len(ids)
