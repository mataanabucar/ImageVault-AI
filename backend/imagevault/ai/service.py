"""Local AI analysis (lead-owned): SigLIP 2 embeddings + zero-shot categories, semantic and
reference-image search, torchvision person counting, YuNet/SFace faces.

Inputs are the SSD thumbnails (contents.thumb_path), so AI never re-reads source drives.
Scores: category scores are SigLIP sigmoid outputs (uncalibrated); search scores are raw
cosine similarity. Neither is presented as a probability (R-E4, R-F4).
"""
from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from ..config import get_settings
from .. import perf
from ..db.database import transaction, utcnow
from .models import manager

SIGLIP_ID = "google/siglip2-base-patch16-224"
_index_lock = threading.Lock()
_index_cache: dict[str, Any] = {"model": None, "count": -1, "ids": None, "mat": None, "faiss": None}


# ------------------------------------------------------------------ SigLIP
def _load_siglip(device: str, fp16: bool):
    import torch
    from transformers import AutoModel, AutoProcessor
    dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
    model = AutoModel.from_pretrained(SIGLIP_ID, torch_dtype=dtype).to(device).eval()
    proc = AutoProcessor.from_pretrained(SIGLIP_ID)
    return {"model": model, "proc": proc, "device": device, "dtype": dtype}


def siglip():
    return manager().get("siglip2", _load_siglip, large=True)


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
    cats = [dict(r) for r in conn.execute(
        "SELECT id, name, prompts_json, threshold FROM categories WHERE enabled=1 AND kind!='system'")]
    rows, vecs = [], []
    for c in cats:
        prompts = json.loads(c["prompts_json"] or "[]")
        if not prompts:
            continue
        key = f"textemb:{SIGLIP_ID}:{hashlib.sha1(json.dumps(prompts).encode()).hexdigest()}"
        cached = _cache_get(conn, key)
        if cached is None:
            if not need_model:
                continue
            e = embed_texts(prompts)  # (P, D)
            cached = [_vec_to_b64(x) for x in e]
            _cache_put(conn, key, cached)
        c["prompt_vecs"] = np.stack([_b64_to_vec(x) for x in cached])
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
    for j, c in enumerate(cats):
        def vectors(where):
            rows = conn.execute(f"""SELECT e.vector FROM content_categories cc JOIN embeddings e
                                   ON e.content_id=cc.content_id AND e.model=? WHERE cc.category_id=? AND {where}
                                   ORDER BY cc.updated_at DESC LIMIT 200""", (SIGLIP_ID, c["id"])).fetchall()
            return np.stack([np.frombuffer(r[0], np.float16).astype(np.float32) for r in rows]) if rows else None
        positives = vectors("cc.state<>'rejected' AND (cc.source='user' OR cc.state='confirmed')")
        if positives is None or len(positives) < MIN_REFERENCES:
            continue
        if out is scores:
            out = scores.copy()
        out[:, j] = reference_adjust(scores[:, j], emb, positives, vectors("cc.state='rejected'"))
    return out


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
                if rid:
                    assigned += 1
                    conn.execute("INSERT OR IGNORE INTO content_categories(content_id, category_id, score, source, state, updated_at) "
                                 "VALUES (?,?,NULL,'rule','auto',?)", (cid, rid[0], now))
        extra = (review_id if (near and assigned == 0) else uncat_id if assigned == 0 else None)
        if extra:
            conn.execute("INSERT OR IGNORE INTO content_categories(content_id, category_id, score, source, state, updated_at) "
                         "VALUES (?,?,NULL,'ai','auto',?)", (cid, extra[0], now))


def rescore_all(conn: sqlite3.Connection, ctx=None) -> int:
    """Re-apply category scoring to every embedded image from stored embeddings and detector results
    (no image inference). Manual decisions are kept: only automatic AI rows are replaced."""
    cats, _ = category_text_matrix(conn)
    params = _cache_get(conn, f"logit:{SIGLIP_ID}")
    if params is None:
        params = list(_logit_params())
        _cache_put(conn, f"logit:{SIGLIP_ID}", params)
    total = conn.execute("SELECT count(*) FROM embeddings WHERE model=?", (SIGLIP_ID,)).fetchone()[0]
    done = 0
    for ids, mat in iter_embeddings(conn, chunk=2048):
        if ctx is not None:
            ctx.check()
        ids = [int(i) for i in ids]
        scores = _reference_adjust(conn, mat, _score_categories(mat, cats, *params), cats)
        with transaction(conn):
            _write_categories(conn, ids, scores, cats, utcnow(), people=_people_info(conn, ids))
        done += len(ids)
        if ctx is not None:
            ctx.progress(done, total, stage="rescore")
    _cache_put(conn, "category_scoring_version", 2)
    return done


def rethreshold_category(conn: sqlite3.Connection, category_id: int) -> int:
    """Re-apply one category's threshold from stored embeddings (no model needed if cached)."""
    all_cats, _ = category_text_matrix(conn, need_model=False)
    cats = [c for c in all_cats if c["id"] == category_id]
    params = _cache_get(conn, f"logit:{SIGLIP_ID}")
    if not cats or not params:
        return 0
    c = cats[0]
    n = 0
    now = utcnow()
    with transaction(conn):
        conn.execute("DELETE FROM content_categories WHERE category_id=? AND source='ai' AND state='auto'", (category_id,))
        for ids, mat in iter_embeddings(conn, chunk=4096):
            from .categories import PEOPLE_CATEGORIES, people_adjust
            sc = _score_categories(mat, [c], *params, all_cats=all_cats)[:, 0]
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
    while True:
        rows = conn.execute("SELECT content_id, vector FROM embeddings WHERE model=? AND content_id>? "
                            "ORDER BY content_id LIMIT ?", (SIGLIP_ID, last, chunk)).fetchall()
        if not rows:
            return
        ids = np.array([r[0] for r in rows], np.int64)
        mat = np.stack([np.frombuffer(r[1], np.float16) for r in rows]).astype(np.float32)
        last = int(ids[-1])
        yield ids, mat


# --------------------------------------------------------------- search
def _index(conn: sqlite3.Connection):
    count = conn.execute("SELECT COUNT(*) FROM embeddings WHERE model=?", (SIGLIP_ID,)).fetchone()[0]
    with _index_lock:
        if _index_cache["count"] != count:
            ids, mats = [], []
            for i, m in iter_embeddings(conn):
                ids.append(i); mats.append(m.astype(np.float16))
            _index_cache.update(count=count,
                                ids=np.concatenate(ids) if ids else np.zeros(0, np.int64),
                                mat=np.concatenate(mats) if mats else np.zeros((0, 768), np.float16))
        return _index_cache["ids"], _index_cache["mat"]


def search_vector(conn: sqlite3.Connection, q: np.ndarray, limit: int = 200,
                  allowed: set[int] | None = None) -> list[tuple[int, float]]:
    ids, mat = _index(conn)
    if len(ids) == 0:
        return []
    sims = np.zeros(len(ids), np.float32)
    step = 65536  # bounded memory
    for s in range(0, len(ids), step):
        sims[s:s + step] = mat[s:s + step].astype(np.float32) @ q.astype(np.float32)
    order = np.argsort(-sims)
    out = []
    for k in order:
        cid = int(ids[k])
        if allowed is not None and cid not in allowed:
            continue
        out.append((cid, float(sims[k])))
        if len(out) >= limit:
            break
    return out


def search_text(conn, query: str, limit: int = 200, allowed: set[int] | None = None):
    return search_vector(conn, embed_texts([query])[0], limit, allowed)


def search_image(conn, img: Image.Image, limit: int = 200, allowed: set[int] | None = None):
    return search_vector(conn, embed_images([img])[0], limit, allowed)


def search_similar_content(conn, content_id: int, limit: int = 200, allowed: set[int] | None = None):
    r = conn.execute("SELECT vector FROM embeddings WHERE content_id=? AND model=?", (content_id, SIGLIP_ID)).fetchone()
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
    d = manager().get("person_detector", _load_detector)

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
        with Image.open(p) as im:
            im.load()
            return im.convert("RGB")
    except Exception:
        return None


def analyze_batch(conn: sqlite3.Connection, rows: list[sqlite3.Row], *, do_people: bool = True) -> int:
    """Embed + categorize + count people for a batch of content rows (id, thumb_path)."""
    st = get_settings()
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
            _cache_put(conn, f"logit:{SIGLIP_ID}", [scale, bias])
            scores = _reference_adjust(conn, emb, _score_categories(emb, cats, scale, bias), cats)
        with perf.stage("ai.people_detect", len(imgs)):
            people = count_people(imgs) if do_people else [(None, [])] * len(imgs)
        with perf.stage("ai.db_write", len(imgs)), transaction(conn):
            for cid, v, (pc, boxes) in zip(ids, emb, people):
                conn.execute("INSERT INTO embeddings(content_id, model, dim, vector, created_at) VALUES (?,?,?,?,?) "
                             "ON CONFLICT(content_id, model) DO UPDATE SET vector=excluded.vector, created_at=excluded.created_at",
                             (cid, SIGLIP_ID, int(v.shape[0]), v.astype(np.float16).tobytes(), now))
                if do_people:   # skipping the detector keeps the stored boxes that match people_count
                    conn.execute("DELETE FROM detections WHERE content_id=? AND label='person'", (cid,))
                    for s, b in boxes:
                        conn.execute("INSERT INTO detections(content_id, label, score, bbox_json) VALUES (?,?,?,?)",
                                     (cid, "person", s, json.dumps(b)))
                conn.execute("UPDATE contents SET ai_status='done', ai_model=?, people_count=COALESCE(?, people_count) WHERE id=?",
                             (SIGLIP_ID, pc, cid))
            _write_categories(conn, ids, scores, cats, now,
                              people=[(pc, boxes) for pc, boxes in people] if do_people else _people_info(conn, ids))
    if failed:
        conn.executemany("UPDATE contents SET ai_status='skipped' WHERE id=?", [(i,) for i in failed])
    return len(ids)
