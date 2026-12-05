"""Local AI analysis (lead-owned): SigLIP 2 embeddings + zero-shot categories, semantic and
reference-image search, torchvision person counting, YuNet/SFace faces.

Inputs are the SSD thumbnails (contents.thumb_path), so AI never re-reads source drives.
Categories (v0.3.1): built-ins without rules keep the measured legacy relative share (D-21); custom and
rule-based categories are evaluated by ai/rules.py (C1). Every path (analysis, re-apply, threshold change,
detailed, advanced verification, preview) goes through Classifier and writes category_evidence with the
category's rules_digest + model. Scores are uncalibrated model scores; search scores are raw cosine
similarity. Neither is presented as a probability (R-E4, R-F4).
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


def _text_vectors(conn: sqlite3.Connection, texts, *, need_model: bool) -> dict[str, np.ndarray] | None:
    """Text embeddings for a prompt list, cached in settings (key = model + list hash). None if not cached
    and need_model is False."""
    texts = list(dict.fromkeys(texts))
    if not texts:
        return {}
    key = f"textemb:{embedding_key(conn)}:{hashlib.sha1(json.dumps(texts).encode()).hexdigest()}"
    cached = _cache_get(conn, key)
    if cached is None:
        if not need_model:
            return None
        cached = [_vec_to_b64(v) for v in embed_texts(texts)]
        _cache_put(conn, key, cached)
    return {t: _b64_to_vec(v) for t, v in zip(texts, cached)}


def category_text_matrix(conn: sqlite3.Connection, *, need_model: bool = True) -> tuple[list[dict], np.ndarray | None]:
    """Per enabled prompted category: prompt embeddings (cached by prompt hash). Kept for compatibility;
    classification uses Classifier."""
    rows = [dict(r) for r in conn.execute(
        "SELECT id, name, kind, prompts_json, negative_prompts_json, threshold FROM categories WHERE enabled=1 AND kind NOT IN ('system','taxonomy')")]
    out = [r for r in _with_prompt_vectors(conn, rows, need_model=need_model)]
    return out, ([c["prompt_vecs"] for c in out] or None)


def _with_prompt_vectors(conn, rows, *, need_model):
    for c in rows:
        prompts = json.loads(c["prompts_json"] or "[]")
        if not prompts:
            continue
        vectors = _text_vectors(conn, prompts, need_model=need_model)
        if vectors is None:
            continue
        c["prompt_vecs"] = np.stack([vectors[p] for p in prompts])
        negatives = json.loads(c.get("negative_prompts_json") or "[]")
        if negatives:
            vectors = _text_vectors(conn, negatives, need_model=need_model)
            if vectors:
                c["negative_vecs"] = np.stack([vectors[p] for p in negatives])
        yield c


def _category_logits(emb: np.ndarray, cats: list[dict], scale: float, bias: float) -> np.ndarray:
    out = np.zeros((emb.shape[0], len(cats)), np.float32)
    for j, c in enumerate(cats):
        out[:, j] = (emb @ c["prompt_vecs"].T * scale + bias).max(axis=1)
    return out


def _score_categories(emb: np.ndarray, cats: list[dict], scale: float, bias: float,
                      all_cats: list[dict] | None = None) -> np.ndarray:
    """(N, C) relative category share: softmax of best-prompt logits across the given categories (since
    v0.3.1 only built-ins on legacy scoring; custom/rule categories use ai/rules.py on an absolute scale).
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
    """Stored person-detector results per content: (people_count, [(score, normalized bbox)]) with only the
    boxes that count as people (score >= 0.6). Lower-score boxes (detector_version 2) are rules evidence only."""
    from .rules import PERSON_COUNT_MIN
    marks = ",".join("?" * len(content_ids))
    counts = {r[0]: r[1] for r in conn.execute(f"SELECT id, people_count FROM contents WHERE id IN ({marks})", content_ids)}
    boxes: dict[int, list] = {}
    for cid, score, bbox in conn.execute(
            f"SELECT content_id, score, bbox_json FROM detections WHERE label='person' AND score>=? AND content_id IN ({marks})",
            (PERSON_COUNT_MIN, *content_ids)):
        boxes.setdefault(cid, []).append((score, json.loads(bbox)))
    return [(counts.get(c), boxes.get(c, [])) for c in content_ids]


def _detector_info(conn, content_ids) -> dict:
    """{content_id: rules.Detections} from stored detector output (bounded by the chunk)."""
    from .rules import Detections
    ids = json.dumps([int(c) for c in content_ids])
    out = {r[0]: Detections(r[1], r[2], []) for r in conn.execute(
        "SELECT id, people_count, detector_version FROM contents WHERE id IN (SELECT value FROM json_each(?))", (ids,))}
    for cid, label, score, bbox in conn.execute(
            "SELECT content_id, label, score, bbox_json FROM detections WHERE content_id IN (SELECT value FROM json_each(?))",
            (ids,)):
        if cid in out:
            out[cid].objects.append((label, float(score), json.loads(bbox)))
    return out


def _path_words(conn, content_ids) -> dict[int, set]:
    out: dict[int, list] = {}
    for cid, rel in conn.execute(
            """SELECT content_id, rel_path FROM files WHERE content_id IN (SELECT value FROM json_each(?))
               AND excluded=0 AND status<>'missing' ORDER BY content_id, id""", (json.dumps([int(c) for c in content_ids]),)):
        paths = out.setdefault(cid, [])
        if len(paths) < 8:
            paths.append(rel)
    return {cid: _words(" ".join(paths)) for cid, paths in out.items()}


def _reference_adjust(conn, emb: np.ndarray, scores: np.ndarray, cats: list[dict]) -> np.ndarray:
    """Learn from manual decisions: categories with enough confirmed images are nudged towards images
    that resemble them and away from ones the user rejected (see categories.reference_adjust)."""
    from .categories import MIN_REFERENCES, reference_adjust
    out = scores
    for j, c in enumerate(cats):
        positives = _manual_vectors(conn, c["id"], "cc.state<>'rejected' AND (cc.source='user' OR cc.state='confirmed')")
        if positives is None or len(positives) < MIN_REFERENCES:
            continue
        if out is scores:
            out = scores.copy()
        out[:, j] = reference_adjust(scores[:, j], emb, positives, _manual_vectors(conn, c["id"], "cc.state='rejected'"))
    return out


def _manual_vectors(conn, category_id, where, limit=200):
    rows = conn.execute(f"""SELECT e.vector FROM content_categories cc JOIN embeddings e
                           ON e.content_id=cc.content_id AND e.model=? WHERE cc.category_id=? AND {where}
                           ORDER BY cc.updated_at DESC LIMIT ?""", (embedding_key(conn), category_id, limit)).fetchall()
    return np.stack([np.frombuffer(r[0], np.float16).astype(np.float32) for r in rows]) if rows else None


def _content_vectors(conn, content_ids):
    if not content_ids:
        return None
    rows = conn.execute("SELECT vector FROM embeddings WHERE model=? AND content_id IN (SELECT value FROM json_each(?))",
                        (embedding_key(conn), json.dumps([int(c) for c in content_ids]))).fetchall()
    return np.stack([np.frombuffer(r[0], np.float16).astype(np.float32) for r in rows]) if rows else None


_STOP_WORDS = set("photo image picture several with from people person group plain background close large small or in of a an the".split())


def _words(value):
    # Path separators, underscores, and punctuation delimit whole words.
    words = re.findall(r"[^\W\d_]{3,}", value.casefold())
    return {word.removesuffix("s") if len(word) > 4 else word for word in words if word not in _STOP_WORDS}


def evidence(conn, ids, embeddings, cats, params, captions=None):
    """Legacy (built-in) scoring: score contributions in order of application, in category score units."""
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
    if use_path_context and cats:
        words = _path_words(conn, ids)
        for i, cid in enumerate(ids):
            contextual[i] += [min(0.04, 0.015 * len(words.get(int(cid), set()) & terms)) for terms in vocab]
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


# --------------------------------------------------------------- v0.3.1 classification (C1)
_CATEGORY_COLUMNS = "id, name, kind, prompts_json, negative_prompts_json, rules_json, threshold, enabled"


def _logit_cache(conn, *, need_model: bool):
    model = embedding_key(conn)
    params = _cache_get(conn, f"logit:{model}")
    if params is None and need_model:
        params = list(_logit_params())
        _cache_put(conn, f"logit:{model}", params)
    return tuple(params) if params else None


def rule_space(conn, *, need_model: bool):
    """Fixed background vocabulary (the naming fast-mode concepts, cached once) + body probes."""
    from ..naming.describe import concept_matrix
    from .rules import BODY_PROMPTS, Space
    matrix = concept_matrix(conn, allow_model=need_model)
    if matrix is None:
        return None
    body = _text_vectors(conn, BODY_PROMPTS, need_model=need_model)
    if body is None:
        return None
    return Space(_norm(matrix[0]), _norm(np.stack([body[p] for p in BODY_PROMPTS])), matrix[1], matrix[2])


class Classifier:
    """Everything needed to classify embeddings into categories without image inference.

    Built-ins with rules_json NULL keep the measured legacy scoring (D-21: relative share across built-ins,
    negatives, path words, learned examples, people rules); every other prompted or rule category is
    evaluated by ai/rules.py. ``targets`` limits which categories are evaluated and written."""

    def __init__(self, conn, *, need_model: bool = True, category_ids=None, override: dict | None = None):
        from .categories import MIN_REFERENCES, category_digest, ensure_digests
        from . import rules as R
        ensure_digests(conn)
        self.model = embedding_key(conn)
        self.params = _logit_cache(conn, need_model=need_model)
        rows = [dict(r) for r in conn.execute(
            f"SELECT {_CATEGORY_COLUMNS} FROM categories WHERE kind NOT IN ('system','taxonomy') AND enabled=1 ORDER BY id")]
        if override is not None:
            target = override.get("id")
            row = next((r for r in rows if r["id"] == target), None)
            if row is None:
                stored = conn.execute(f"SELECT {_CATEGORY_COLUMNS} FROM categories WHERE id=?", (target,)).fetchone() \
                    if target is not None else None
                row = dict(stored) if stored else {"id": -1, "name": override.get("name") or "draft", "kind": "custom",
                                                   "prompts_json": "[]", "negative_prompts_json": "[]",
                                                   "rules_json": None, "threshold": 0.5, "enabled": 1}
                rows.append(row)
            for key, column in (("prompts", "prompts_json"), ("negative_prompts", "negative_prompts_json")):
                if override.get(key) is not None:
                    row[column] = json.dumps(override[key])
            if "rules" in override:
                row["rules_json"] = json.dumps(override["rules"]) if override["rules"] is not None else None
            if override.get("threshold") is not None:
                row["threshold"] = float(override["threshold"])
            category_ids = [row["id"]]
        self.targets = set(category_ids) if category_ids is not None else None
        self.digests = {r["id"]: category_digest(r) for r in rows}
        legacy_rows, rule_rows = [], []
        for r in rows:
            rules = R.effective_rules(r["kind"], json.loads(r["prompts_json"] or "[]"),
                                      json.loads(r["negative_prompts_json"] or "[]"), r["rules_json"])
            if rules is None:
                legacy_rows.append(r)
            elif self.targets is None or r["id"] in self.targets:
                rule_rows.append((r, rules))
        self.legacy = list(_with_prompt_vectors(conn, legacy_rows, need_model=need_model)) if self.params else []
        self.legacy_targets = [j for j, c in enumerate(self.legacy) if self.targets is None or c["id"] in self.targets]
        self.space = rule_space(conn, need_model=need_model) if rule_rows and self.params else None
        self.compiled: list = []
        for r, rules in rule_rows:
            if self.space is None:
                break
            vectors = _text_vectors(conn, R.rule_texts(rules), need_model=need_model)
            if vectors is None:
                continue
            cat = R.compile_category(r["id"], r["name"], r["threshold"], rules, vectors, self.digests[r["id"]])
            refs = rules["references"]
            # D-21: manual decisions teach once >= MIN_REFERENCES images are confirmed; explicit
            # rules.references always count.
            manual_pos = _manual_vectors(conn, r["id"], "cc.state<>'rejected' AND (cc.source='user' OR cc.state='confirmed')")
            manual_neg = None
            if manual_pos is not None and len(manual_pos) >= MIN_REFERENCES:
                manual_neg = _manual_vectors(conn, r["id"], "cc.state='rejected'")
            else:
                manual_pos = None
            pos = [m for m in (_content_vectors(conn, refs["positive"]), manual_pos) if m is not None]
            neg = [m for m in (_content_vectors(conn, refs["negative"]), manual_neg) if m is not None]
            if pos or neg:
                R.set_references(cat, np.concatenate(pos) if pos else None, np.concatenate(neg) if neg else None)
            self.compiled.append(cat)
        self.path_context = get_settings().prefs.use_path_context and any(
            c.rules["context"]["mode"] != "off" for c in self.compiled)

    @property
    def category_ids(self) -> list[int]:
        return [self.legacy[j]["id"] for j in self.legacy_targets] + [c.id for c in self.compiled]

    def evaluate(self, conn, ids, emb, captions: dict | None = None) -> dict[int, list]:
        """{category_id: [rules.Evaluation per content]} for the target categories."""
        from .categories import PEOPLE_CATEGORIES, people_adjust
        from . import rules as R
        ids = [int(i) for i in ids]
        out: dict[int, list] = {}
        if self.legacy_targets:
            scores, signals = evidence(conn, ids, emb, self.legacy, self.params, captions)
            people = _people_info(conn, ids)
            for j in self.legacy_targets:
                cat, evals = self.legacy[j], []
                for i in range(len(ids)):
                    score = float(scores[i, j])
                    passed = score >= cat["threshold"]
                    if cat["name"] in PEOPLE_CATEGORIES:
                        passed = people_adjust(cat["name"], passed, *people[i])
                    contributions = [{"kind": kind, "label": label, "delta": round(float(values[i, j]), 6)}
                                     for kind, label, values in signals if kind == "prompt" or values[i, j] != 0]
                    detector = _detector_signal(cat, score, people[i])
                    if detector:
                        contributions.append(detector)
                    evals.append(R.Evaluation(R.legacy_decision(score, cat["threshold"], passed), score, [], contributions))
                out[cat["id"]] = evals
        if self.compiled:
            detections = _detector_info(conn, ids)
            paths = _path_words(conn, ids) if self.path_context else None
            items = [R.Item(detections.get(cid), (paths.get(cid, set()) if paths is not None else None),
                            (captions or {}).get(cid)) for cid in ids]
            bg = R.background_logits(emb, self.space)
            for cat in self.compiled:
                out[cat.id] = R.evaluate(cat, emb, self.space, items, bg)
        return out

    def verification_targets(self, results: dict, n: int, mode: str, margin: float) -> np.ndarray:
        """Items whose decision Florence-2 may check: top category scores within ``margin`` (advanced mode,
        as in v0.3) or ``review`` in a category with advanced verification."""
        from .rules import needs_verification
        flags = np.zeros(n, bool)
        if not results:
            return flags
        if mode == "advanced":
            matrix = np.array([[e.score or 0.0 for e in evals] for evals in results.values()]).T
            flags |= ambiguous(matrix, margin)
        for cat in self.compiled:
            if needs_verification(cat, mode):
                flags |= np.array([e.decision == "review" for e in results[cat.id]], bool)
        return flags


def _ensure_legacy_evidence_table(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS ai_category_evidence (
                    content_id INTEGER NOT NULL REFERENCES contents(id) ON DELETE CASCADE,
                    model TEXT NOT NULL, evidence_json TEXT NOT NULL, PRIMARY KEY(content_id,model))""")


def _persist(conn, clf: Classifier, ids, results: dict, now: str, *, full: bool) -> int:
    """Write category_evidence and automatic assignments. Manual rows (source 'user' or state confirmed/
    rejected) are never changed. Returns the number of automatic assignments written. Caller holds a
    transaction."""
    ids = [int(i) for i in ids]
    targets = list(results)
    conn.executemany(
        """INSERT INTO category_evidence(content_id, category_id, model, rules_digest, decision, score,
                                         hard_reasons_json, signals_json, updated_at) VALUES (?,?,?,?,?,?,?,?,?)
           ON CONFLICT(content_id, category_id) DO UPDATE SET model=excluded.model, rules_digest=excluded.rules_digest,
             decision=excluded.decision, score=excluded.score, hard_reasons_json=excluded.hard_reasons_json,
             signals_json=excluded.signals_json, updated_at=excluded.updated_at""",
        ((cid, cat_id, clf.model, clf.digests[cat_id], e.decision, e.score,
          json.dumps(e.hard_reasons, separators=(",", ":")), json.dumps(e.signals, separators=(",", ":")), now)
         for cat_id, evals in results.items() for cid, e in zip(ids, evals)))
    system = dict(conn.execute("SELECT name, id FROM categories WHERE kind='system'"))
    review_id, uncat_id = system.get("Needs review"), system.get("Uncategorized")
    target_json = json.dumps(targets)
    written = 0
    for i, cid in enumerate(ids):
        if full:
            conn.execute("DELETE FROM content_categories WHERE content_id=? AND source IN ('ai','rule') AND state='auto'", (cid,))
        else:
            conn.execute("""DELETE FROM content_categories WHERE content_id=? AND source='ai' AND state='auto'
                            AND category_id IN (SELECT value FROM json_each(?))""", (cid, target_json))
        manual = {r[0] for r in conn.execute("SELECT category_id FROM content_categories WHERE content_id=?", (cid,))}
        for cat_id, evals in results.items():
            e = evals[i]
            if e.decision in ("strong", "possible") and cat_id not in manual:
                written += 1
                conn.execute("INSERT INTO content_categories(content_id, category_id, score, source, state, updated_at) "
                             "VALUES (?,?,?,'ai','auto',?) ON CONFLICT(content_id, category_id) DO NOTHING",
                             (cid, cat_id, e.score, now))
        if full:   # rule-based categories from file paths/names (not pixels)
            for rule_name, like in (("Downloaded images", r"%\downloads\%"), ("Screenshots", "%screenshot%")):
                if conn.execute("SELECT 1 FROM files WHERE content_id=? AND path_lc LIKE ? LIMIT 1", (cid, like)).fetchone():
                    rid = conn.execute("SELECT id FROM categories WHERE name=? AND enabled=1", (rule_name,)).fetchone()
                    if rid and rid[0] not in manual:
                        conn.execute("INSERT OR IGNORE INTO content_categories(content_id, category_id, score, source, state, updated_at) "
                                     "VALUES (?,?,NULL,'rule','auto',?)", (cid, rid[0], now))
        _refresh_system_rows(conn, cid, clf.model, review_id, uncat_id, now)
    return written


def _refresh_system_rows(conn, cid, model, review_id, uncat_id, now):
    """Uncategorized / Needs review follow the content's other assignments and current review evidence."""
    system = [x for x in (review_id, uncat_id) if x is not None]
    if not system:
        return
    conn.execute(f"DELETE FROM content_categories WHERE content_id=? AND state='auto' AND category_id IN ({','.join('?' * len(system))})",
                 (cid, *system))
    assigned = conn.execute(
        """SELECT count(*) FROM content_categories cc JOIN categories c ON c.id=cc.category_id
           WHERE cc.content_id=? AND cc.state<>'rejected' AND c.kind NOT IN ('system','taxonomy')""", (cid,)).fetchone()[0]
    if assigned:
        return
    review = conn.execute(
        """SELECT 1 FROM category_evidence ce JOIN categories c ON c.id=ce.category_id
           WHERE ce.content_id=? AND ce.decision='review' AND ce.model=? AND ce.rules_digest=c.rules_digest
             AND c.enabled=1 LIMIT 1""", (cid, model)).fetchone()
    extra = review_id if review else uncat_id
    if extra is not None:
        conn.execute("INSERT OR IGNORE INTO content_categories(content_id, category_id, score, source, state, updated_at) "
                     "VALUES (?,?,NULL,'ai','auto',?)", (cid, extra, now))


def _cached_captions(conn, ids, flags) -> dict:
    from .text import cached_text
    out = {}
    for cid, flag in zip(ids, flags):
        if flag:
            caption = cached_text(conn, int(cid), "caption")
            if caption:
                out[int(cid)] = caption
    return out


def _classify_cached(conn, clf: Classifier, ids, mat):
    """Evaluate from stored data only; cached Florence-2 captions are used for items that need verification."""
    prefs = get_settings().prefs
    results = clf.evaluate(conn, ids, mat)
    flags = clf.verification_targets(results, len(ids), prefs.ai_mode, prefs.ambiguity_margin)
    captions = _cached_captions(conn, ids, flags) if flags.any() else {}
    return clf.evaluate(conn, ids, mat, captions) if captions else results


def apply_categories(conn: sqlite3.Connection, category_ids=None, ctx=None, *, need_model: bool = True,
                     content_ids=None) -> dict:
    """Re-evaluate categories from stored embeddings + detections (no image inference) and write evidence and
    automatic assignments. category_ids None = every enabled category (full re-apply, also path rules and
    system rows); otherwise only those categories are touched. Returns {"images", "assigned", "categories"}."""
    clf = Classifier(conn, need_model=need_model, category_ids=category_ids)
    full = category_ids is None
    targets = clf.category_ids
    if not targets and not full:
        return {"images": 0, "assigned": 0, "categories": []}
    total = conn.execute("SELECT count(*) FROM embeddings WHERE model=?", (clf.model,)).fetchone()[0]
    done = assigned = 0
    for ids, mat in iter_embeddings(conn, chunk=2048, content_ids=content_ids):
        if ctx is not None:
            ctx.check()
        ids = [int(i) for i in ids]
        results = _classify_cached(conn, clf, ids, mat)
        with transaction(conn):
            assigned += _persist(conn, clf, ids, results, utcnow(), full=full)
            if full:
                conn.executemany("UPDATE contents SET ai_model=? WHERE id=?", ((clf.model, cid) for cid in ids))
        done += len(ids)
        if ctx is not None:
            ctx.progress(done, total, stage="rescore" if full else "category_apply")
    return {"images": done, "assigned": assigned, "categories": targets}


@model_session
def rescore_all(conn: sqlite3.Connection, ctx=None) -> int:
    """Re-apply category scoring to every embedded image from stored embeddings and detector results
    (no image inference). Manual decisions are kept: only automatic AI rows are replaced."""
    done = apply_categories(conn, None, ctx)["images"]
    _cache_put(conn, "category_scoring_version", 3)
    return done


def rethreshold_category(conn: sqlite3.Connection, category_id: int) -> int:
    """Re-apply one category from stored embeddings and cached text embeddings (no model load). Returns the
    number of automatic assignments, or 0 when the category's prompts are not cached yet (evidence stays
    stale until the category is applied)."""
    if not conn.execute("SELECT 1 FROM categories WHERE id=?", (category_id,)).fetchone():
        return 0
    return apply_categories(conn, [category_id], need_model=False)["assigned"]


def preview_category(conn: sqlite3.Connection, category_id: int | None, draft: dict, sample_per_tier: int = 24,
                     content_ids=None) -> dict:
    """Counts and samples a draft would produce, from cached embeddings only (text prompts may be embedded).
    Nothing is written except text-embedding caches. ``content_ids`` limits the evaluation to a selection
    (v0.4.0 M3). For an existing organizational category the result adds ``destination_impact``
    ``[{rel_dir, before, after}]``: how the library-default destinations of the images whose automatic
    assignment would change move."""
    override = {"id": category_id, **draft}
    clf = Classifier(conn, need_model=True, override=override)
    target = clf.category_ids[0] if clf.category_ids else None
    if target is None:
        raise ValueError("category has no prompts or rules to evaluate")
    manual = dict(conn.execute("""SELECT content_id, state FROM content_categories
                                  WHERE category_id=? AND (source='user' OR state IN ('confirmed','rejected'))""",
                               (category_id if category_id is not None else -1,)))
    before = conn.execute("SELECT count(*) FROM content_categories WHERE category_id=? AND state<>'rejected'",
                          (category_id if category_id is not None else -1,)).fetchone()[0]
    counts = {"strong": 0, "possible": 0, "review": 0, "rejected": 0}
    heaps: dict[str, list] = {k: [] for k in counts}
    auto_after = 0
    organizational = category_id is not None and bool(conn.execute(
        "SELECT 1 FROM categories WHERE id=? AND organizational=1 AND kind!='system'", (category_id,)).fetchone())
    current_auto: dict[int, str] = {}
    if organizational:
        current_auto = {r[0]: (r[1] if r[1] in ("strong", "possible") else "possible") for r in conn.execute(
            """SELECT cc.content_id,ev.decision FROM content_categories cc LEFT JOIN category_evidence ev
               ON ev.content_id=cc.content_id AND ev.category_id=cc.category_id
               WHERE cc.category_id=? AND cc.state='auto' AND cc.source<>'user'""", (category_id,))}
    changes: dict[int, str | None] = {}
    if content_ids is not None:
        before = conn.execute(
            """SELECT count(*) FROM content_categories WHERE category_id=? AND state<>'rejected'
               AND content_id IN (SELECT value FROM json_each(?))""",
            (category_id if category_id is not None else -1, json.dumps([int(c) for c in content_ids]))).fetchone()[0]
        selected = {int(c) for c in content_ids}
        manual = {k: v for k, v in manual.items() if k in selected}
    for ids, mat in iter_embeddings(conn, chunk=2048, content_ids=content_ids):
        ids = [int(i) for i in ids]
        evals = _classify_cached(conn, clf, ids, mat)[target]
        for cid, e in zip(ids, evals):
            counts[e.decision] += 1
            if cid not in manual and e.decision in ("strong", "possible"):
                auto_after += 1
            if organizational and cid not in manual:
                new = e.decision if e.decision in ("strong", "possible") else None
                if current_auto.get(cid) != new:
                    changes[cid] = new
            heap = heaps[e.decision]
            entry = (e.score or 0.0, -cid, {"content_id": cid, "score": e.score, "decision": e.decision,
                                 "hard_reasons": e.hard_reasons, "signals": e.signals})
            if len(heap) < sample_per_tier:
                heapq.heappush(heap, entry)
            elif sample_per_tier:
                heapq.heappushpop(heap, entry)
    samples = {k: [entry[2] for entry in sorted(h, key=lambda x: (x[0], x[1]), reverse=True)] for k, h in heaps.items()}
    manual_positive = sum(state != "rejected" for state in manual.values())
    out = {"category_id": category_id, "counts": counts, "before": {"assigned": before},
           "after": {"assigned": auto_after + manual_positive}, "samples": samples}
    if content_ids is not None:
        out["content_ids"] = len(set(int(c) for c in content_ids))
    if organizational:
        from ..organization import destination_impact
        out["destination_impact"] = destination_impact(conn, category_id, changes)
    return out


@model_session
def explain(conn, cid):
    """Per-category explanation: score, threshold, tier (decision), hard reasons and signals. Stale evidence
    (rules digest or model changed) is re-evaluated in memory from cached data when possible."""
    from .categories import ensure_digests
    from .text import cached_text, person_names
    row = conn.execute("SELECT ai_model FROM contents WHERE id=?", (cid,)).fetchone()
    if row is None:
        return None
    model = embedding_key(conn)
    digests = ensure_digests(conn)
    current = {}
    stale_ids = set()
    for r in conn.execute("SELECT * FROM category_evidence WHERE content_id=?", (cid,)):
        info = {"score": r["score"], "decision": r["decision"], "hard_reasons": json.loads(r["hard_reasons_json"]),
                "signals": json.loads(r["signals_json"]), "stale": False}
        if r["model"] != model or r["rules_digest"] != digests.get(r["category_id"]):
            info["stale"] = True
            stale_ids.add(r["category_id"])
        current[r["category_id"]] = info
    enabled = {r[0] for r in conn.execute("SELECT id FROM categories WHERE enabled=1 AND kind NOT IN ('system','taxonomy')")}
    missing = (enabled - set(current)) | stale_ids
    vector = conn.execute("SELECT vector FROM embeddings WHERE content_id=? AND model=?", (cid, model)).fetchone()
    if missing and vector:
        clf = Classifier(conn, need_model=False, category_ids=sorted(missing))
        if clf.category_ids:
            mat = np.frombuffer(vector[0], np.float16).astype(np.float32)[None, :]
            for cat_id, evals in _classify_cached(conn, clf, [cid], mat).items():
                e = evals[0]
                current[cat_id] = {"score": e.score, "decision": e.decision, "hard_reasons": e.hard_reasons,
                                   "signals": e.signals, "stale": False, "recomputed": True}
    if conn.execute("SELECT 1 FROM sqlite_master WHERE name='ai_category_evidence'").fetchone():
        snapshot = conn.execute("SELECT evidence_json FROM ai_category_evidence WHERE content_id=? AND model=?",
                                (cid, row["ai_model"] or model)).fetchone()
        if snapshot:   # v0.3.0 snapshot: only for categories without any v0.3.1 evidence
            for k, v in json.loads(snapshot[0]).items():
                current.setdefault(int(k), {**v, "decision": None, "hard_reasons": [], "stale": True, "legacy": True})
    categories = []
    for r in conn.execute(
        """SELECT c.id,c.name,c.threshold,a.state,a.source,a.score FROM categories c
           LEFT JOIN content_categories a ON a.category_id=c.id AND a.content_id=?
           WHERE c.enabled=1 OR a.content_id IS NOT NULL ORDER BY c.id""", (cid,)
    ):
        info = current.get(r["id"])
        if r["state"] is None and info is None:
            continue
        score = r["score"] if r["score"] is not None else (info["score"] if info else 0.0)
        signals = info["signals"] if info else []
        if r["source"] == "rule":
            signals = [{"kind": "path", "label": "Matched an automatic path rule", "delta": 0.0}]
        hard = info["hard_reasons"] if info else []
        manual_positive = r["state"] is not None and r["state"] != "rejected" and (r["source"] == "user" or r["state"] == "confirmed")
        categories.append({"category_id": r["id"], "name": r["name"], "score": score, "threshold": r["threshold"],
                           "state": r["state"] or "unassigned", "source": r["source"] or "ai", "signals": signals,
                           "decision": info["decision"] if info else None, "tier": info["decision"] if info else None,
                           "hard_reasons": hard, "stale": bool(info and info.get("stale")),
                           "conflict": bool(manual_positive and hard)})
    return {"categories": categories, "caption": cached_text(conn, cid, "caption", any_model=True),
            "ocr_text": cached_text(conn, cid, "ocr", any_model=True), "people": person_names(conn, cid)}


def iter_embeddings(conn: sqlite3.Connection, chunk: int = 4096, content_ids=None) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    last = -1
    model = embedding_key(conn)
    selection = json.dumps([int(c) for c in content_ids]) if content_ids is not None else None
    while True:
        if selection is None:
            rows = conn.execute("SELECT content_id, vector FROM embeddings WHERE model=? AND content_id>? "
                                "ORDER BY content_id LIMIT ?", (model, last, chunk)).fetchall()
        else:
            rows = conn.execute("SELECT content_id, vector FROM embeddings WHERE model=? AND content_id>? "
                                "AND content_id IN (SELECT value FROM json_each(?)) ORDER BY content_id LIMIT ?",
                                (model, last, selection, chunk)).fetchall()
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
DETECTOR_VERSION = 2          # all COCO labels with score >= 0.3 stored (v0.3.1)


def _load_detector(device: str, fp16: bool):
    import torch
    from torchvision.models import detection
    os_home = get_settings().models_dir / "torch"
    torch.hub.set_dir(str(os_home))
    w = getattr(detection, _PERSON_WEIGHTS).DEFAULT
    # Inputs are <=384 px thumbnails. The torchvision default (min_size=800) upscaled them ~2x before
    # detection; 512 px is 7.9x faster on an RTX 4060 Ti with equal person-presence F1 (0.958) and a lower
    # person-count error (MAE 0.742 -> 0.489) on COCO val2017 people images (tools/eval_ai.py people).
    # box_score_thresh 0.3: low-score boxes are stored as rules evidence; people_count still uses >= 0.6.
    m = detection.fasterrcnn_mobilenet_v3_large_fpn(weights=w, box_score_thresh=0.3, min_size=DETECTOR_MIN_SIZE,
                                                    max_size=DETECTOR_MAX_SIZE).to(device).eval()
    return {"model": m, "device": device, "labels": list(w.meta["categories"])}


class Detected(tuple):
    """(people_count, person boxes >= min_score) as before, plus ``objects``: every COCO detection with score
    >= 0.3 as (label, score, normalized bbox). Plain 2-tuples (older callers, test stubs) are still accepted."""
    objects: list

    def __new__(cls, count, boxes, objects):
        self = super().__new__(cls, (count, boxes))
        self.objects = objects
        return self


def count_people(images: list[Image.Image], min_score: float = 0.6) -> list[Detected]:
    import torch
    import torchvision.transforms.functional as TF
    from .rules import DETECTION_MIN
    d = manager().get(DETECTOR, _load_detector)
    names = d.get("labels") or []

    def run(batch):
        ts = [TF.to_tensor(im.convert("RGB")).to(d["device"]) for im in batch]
        with torch.inference_mode():
            outs = d["model"](ts)
        res = []
        for im, o in zip(batch, outs):
            W, H = im.size
            objects = []
            for b, l, s in zip(o["boxes"], o["labels"], o["scores"]):
                s = float(s)
                if s < DETECTION_MIN:
                    continue
                label = names[int(l)] if int(l) < len(names) else str(int(l))
                box = [float(b[0]) / W, float(b[1]) / H, float(b[2]) / W, float(b[3]) / H]
                objects.append((label, s, box))
            objects = sorted(objects, key=lambda o: -o[1])[:100]       # bounded per image
            keep = [(s, box) for label, s, box in objects if label == "person" and s >= min_score]
            res.append(Detected(len(keep), keep, objects))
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
    """Embed + detect + categorize a batch of content rows (id, thumb_path). Detection runs before
    classification because detector constraints are the first rules step (C1)."""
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
        with perf.stage("ai.people_detect", len(imgs)):
            people = count_people(imgs) if do_people else [(None, [])] * len(imgs)
        with perf.stage("ai.db_write", len(imgs)), transaction(conn):
            for cid, v, found in zip(ids, emb, people):
                pc, boxes = found[0], found[1]
                conn.execute("INSERT INTO embeddings(content_id, model, dim, vector, created_at) VALUES (?,?,?,?,?) "
                             "ON CONFLICT(content_id, model) DO UPDATE SET dim=excluded.dim, vector=excluded.vector, created_at=excluded.created_at",
                             (cid, model, int(v.shape[0]), v.astype(np.float16).tobytes(), now))
                if do_people:   # skipping the detector keeps the stored boxes that match people_count
                    objects = getattr(found, "objects", None)
                    conn.execute("DELETE FROM detections WHERE content_id=?" + ("" if objects is not None else " AND label='person'"),
                                 (cid,))
                    stored = objects if objects is not None else [("person", s, b) for s, b in boxes]
                    conn.executemany("INSERT INTO detections(content_id, label, score, bbox_json) VALUES (?,?,?,?)",
                                     ((cid, label, s, json.dumps(b)) for label, s, b in stored))
                    conn.execute("UPDATE contents SET people_count=COALESCE(?, people_count), detector_version=? WHERE id=?",
                                 (pc, DETECTOR_VERSION if objects is not None else None, cid))
        with perf.stage("ai.categories", len(imgs)):
            clf = Classifier(conn, need_model=True)
            results = clf.evaluate(conn, ids, emb)
            captions = {}
            close = clf.verification_targets(results, len(ids), mode, st.prefs.ambiguity_margin) \
                if mode != "fast" else np.zeros(len(ids), bool)
            caption_rows = [(cid, im) for cid, im, near in zip(ids, imgs, close) if detailed or near]
            if caption_rows:
                caption_ids, caption_images = zip(*caption_rows)
                captions = extract(conn, caption_ids, caption_images, "caption", ctx=ctx)
                evidence_captions = captions if detailed and recheck_all else {
                    cid: captions[cid] for cid, near in zip(ids, close) if near and captions.get(cid)}
                if evidence_captions:
                    results = clf.evaluate(conn, ids, emb, evidence_captions)
        with perf.stage("ai.db_write", len(imgs)), transaction(conn):
            _persist(conn, clf, ids, results, now, full=True)
            conn.executemany("UPDATE contents SET ai_status='done', ai_model=? WHERE id=?", ((model, cid) for cid in ids))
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


@model_session
def verify_uncertain(conn: sqlite3.Connection, ctx=None, *, content_ids=None, category_ids=None) -> dict:
    """Advanced verification: Florence-2 captions for contents with current ``review`` evidence (in categories
    whose verification is 'advanced', or the given categories), then re-classification with the caption as
    evidence. Captions may confirm or deny; they never override hard rules. Returns counts."""
    from .categories import ensure_digests
    from .text import extract
    st = get_settings()
    ensure_digests(conn)
    model = embedding_key(conn)
    clf = Classifier(conn, need_model=True, category_ids=category_ids)
    cats = [c.id for c in clf.compiled if category_ids is not None or c.verification != "fast"]
    if not cats:
        return {"verified": 0, "changed": 0}
    args = [model, json.dumps(cats)]
    sql = """SELECT DISTINCT ce.content_id, c2.thumb_path FROM category_evidence ce
             JOIN categories c ON c.id=ce.category_id JOIN contents c2 ON c2.id=ce.content_id
             WHERE ce.decision='review' AND ce.model=? AND ce.rules_digest=c.rules_digest
               AND ce.category_id IN (SELECT value FROM json_each(?))"""
    if content_ids is not None:
        sql += " AND ce.content_id IN (SELECT value FROM json_each(?))"
        args.append(json.dumps([int(c) for c in content_ids]))
    rows = conn.execute(sql + " ORDER BY ce.content_id", args).fetchall()
    total, done, changed = len(rows), 0, 0
    for start in range(0, total, 16):
        if ctx is not None:
            ctx.check()
        batch = rows[start:start + 16]
        pairs = [(r[0], _thumb(st.data_dir, r[1])) for r in batch]
        pairs = [(cid, im) for cid, im in pairs if im is not None]
        if pairs:
            captions = extract(conn, [p[0] for p in pairs], [p[1] for p in pairs], "caption", ctx=ctx)
            vids = [cid for cid, _ in pairs]
            mats = {cid: m for chunk_ids, mat in iter_embeddings(conn, content_ids=vids) for cid, m in zip(chunk_ids, mat)}
            vids = [cid for cid in vids if cid in mats]
            if vids:
                mat = np.stack([mats[cid] for cid in vids])
                before = dict(((r[0], r[1]), r[2]) for r in conn.execute(
                    "SELECT content_id, category_id, decision FROM category_evidence WHERE content_id IN (SELECT value FROM json_each(?))",
                    (json.dumps(vids),)))
                results = clf.evaluate(conn, vids, mat, {cid: captions.get(cid) for cid in vids if captions.get(cid)})
                with transaction(conn):
                    _persist(conn, clf, vids, results, utcnow(), full=False)
                changed += sum(before.get((cid, cat_id)) != e.decision
                               for cat_id, evals in results.items() for cid, e in zip(vids, evals))
        done += len(batch)
        if ctx is not None:
            ctx.progress(done, total, stage="verify")
    return {"verified": done, "changed": changed}
