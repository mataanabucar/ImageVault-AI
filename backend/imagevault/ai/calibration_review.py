"""Calibration error review (v0.4.0). Lead-owned.

For every human-confirmed calibration item: is the current evaluation wrong (organizational destination or a
labelled attribute), what did it see (zero-shot vs reference-adjusted distributions, detector evidence,
routing scores), which confirmed learning examples look most like it, and a *suggested* cause:

* ``insufficient_references`` - fewer than ``MIN_REFS`` learning examples carry the true value;
* ``reference_conflict``      - the prompts alone were right; similar learning examples pulled it away;
* ``semantic_scoring``        - similar learning examples agree with the label, the prompts outweigh them;
* ``ambiguous_definition``    - very similar learning examples are labelled differently;
* ``model_limitation``        - neither the prompts nor similar examples separate the values;
* ``detector_evidence``       - person / face values decided by the detector or face finder;
* ``attribute_propagation``   - a destination error caused by a wrong deciding attribute;
* ``hierarchical_routing``    - the deciding attributes are right; the routing rule picks another branch;
* ``classification_precedence`` - the wrong broad parent wins (e.g. graphic / collage outranks people);
* ``below_threshold``         - the right branch, but under the confidence needed to commit;
* ``label_granularity``       - a broad-only label with a more specific (compatible) prediction.

Causes are heuristics to direct review, not ground truth. Held-out items are shown but never used as learning
examples and never seed suggestions unless asked (``include_holdout``), which is recorded so the held-out
estimate can be replaced by a fresh independent sample (``seed_fresh_holdout``).
"""
from __future__ import annotations

import json
import random

import numpy as np

from ..db.database import transaction, utcnow
from . import hierarchy as H

MIN_REFS = 3          # learning examples of a value below which references are "insufficient"
SIMILAR = 0.80        # image-image cosine above which a differently-labelled example counts as "very similar"
NEIGHBOURS = 5
CONTAMINATION_KEY = "calibration_holdout_used_for_selection"

ROOT_ATTRS = {"people_apparel": ("person_presence", "person"), "garment_products": ("person_presence", "person", "garment"),
              "graphics_marketing": ("composition",), "other": ("garment",)}
SUB_ATTRS = {"people_apparel/hand_dyed": ("dye",), "people_apparel/other_clothing": ("dye",),
             "people_apparel/body_detail": ("person", "person_presence", "framing", "focus"),
             "garment_products/hand_dyed": ("dye",), "garment_products/other": ("dye",),
             "graphics_marketing/logos": ("graphic_type",), "graphics_marketing/marketing": ("graphic_type",)}
DETECTOR_ATTRS = ("person", "person_presence", "face")


def _root_of(node: str | None) -> str | None:
    if not node or node == "review":
        return node
    return H.NODES[node].parent or node


def _settings_get(conn, key):
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (key,)).fetchone()
    return json.loads(row[0]) if row and row[0] else None


def _context(conn):
    attrs, gtp = H.attributes_for(conn)
    model, vectors, scale, bias = H._space(conn, False, attrs)
    refs, _ = H.load_references(conn, model, attrs)
    return {"attrs": attrs, "gtp": gtp, "model": model, "vectors": vectors, "scale": scale, "bias": bias, "refs": refs}


def _emb(conn, ids) -> tuple[list[int], np.ndarray]:
    from .service import iter_embeddings
    got, mats = [], []
    for i, m in iter_embeddings(conn, chunk=1024, content_ids=ids):
        got += [int(x) for x in i]
        mats.append(np.asarray(m, np.float32))
    return got, (np.concatenate(mats) if mats else np.zeros((0, 1), np.float32))


def _unit(m: np.ndarray) -> np.ndarray:
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)


def _learning(conn, model):
    """Calibration-split confirmed items (the learning examples): ids, unit embeddings, labels."""
    rows = H._label_rows(conn, "calibration")
    labels = {r[0]: json.loads(r[1]) for r in rows}
    ids, mat = _emb(conn, list(labels))
    return ids, _unit(mat) if len(ids) else mat, labels


def _attr_errors(lab: dict, dec: dict, unsure: set, gpm: dict) -> list[tuple[str, str, str | None]]:
    from .garments import ancestors
    out = []
    for a in [*H.LABEL_VALUES, *(k for k in dec if k not in H.LABEL_VALUES)]:
        if a not in lab or (a, lab[a]) in unsure:
            continue
        pv, tv = dec.get(a), lab[a]
        ok = pv == tv or (a == "garment_type" and pv is not None and tv in ancestors(pv, gpm))
        if not ok:
            out.append((a, tv, pv))
    return out


def _dist_top(d: dict | None):
    if not d:
        return None, 0.0
    k = max(d, key=d.get)
    return k, float(d[k])


def _attr_cause(a, truth, pred, adj: dict, zs: dict, zs_dec: dict, nbrs: list[dict], ref_counts: dict,
                detected: dict) -> tuple[str, str]:
    d = adj.get(a) or {}
    zv = zs_dec.get(a)
    n_truth = ref_counts.get(a, {}).get(truth, 0)
    lab_nb = [n for n in nbrs if n["labels"].get(a) is not None]
    agree = [n for n in lab_nb if n["labels"][a] == truth]
    disagree_close = [n for n in lab_nb if n["labels"][a] != truth and n["similarity"] >= SIMILAR]
    top, p = _dist_top(d)
    abstain = f" (abstained: best {top} {p:.2f} < {H.ATTR_DECIDED:.2f})" if pred in (None, "uncertain") and top else ""
    if a in DETECTOR_ATTRS:
        return "detector_evidence", (f"Decided by person detector / face finder: {detected.get('people_count')} "
                                     f"person(s), {detected.get('faces')} face(s){abstain}")
    if truth not in d and a != "garment_type":
        return "ambiguous_definition", f"'{truth}' is not a scored value of {a}"
    if n_truth < MIN_REFS:
        return "insufficient_references", f"Only {n_truth} learning example(s) labelled '{truth}'{abstain}"
    if zv == truth:
        who = ", ".join(f"#{n['content_id']}={n['labels'].get(a)}" for n in lab_nb[:3])
        return "reference_conflict", f"Prompts alone chose '{truth}'; similar learning examples ({who}) pulled it away"
    if disagree_close:
        n = disagree_close[0]
        return "ambiguous_definition", (f"Very similar learning example #{n['content_id']} (similarity "
                                        f"{n['similarity']:.2f}) is labelled '{n['labels'][a]}'")
    if lab_nb and len(agree) * 2 > len(lab_nb):
        return "semantic_scoring", (f"{len(agree)}/{len(lab_nb)} nearest learning examples are '{truth}' but the "
                                    f"prompts favour '{_dist_top(zs.get(a))[0]}'{abstain}")
    return "model_limitation", f"Neither prompts nor similar examples separate '{truth}' from '{top}'{abstain}"


def _node_cause(truth: str, res: dict, attr_errs: list, zs_res: dict) -> tuple[str, str]:
    pred = res.get("sub") or res.get("root")
    t_root, p_root = _root_of(truth), res.get("root")
    wrong = {a for a, _, _ in attr_errs}
    if res["status"] == "ambiguous":
        return "hierarchical_routing", res.get("reason") or "No broad category is confident"
    if truth == t_root and pred and _root_of(pred) == truth:
        return "label_granularity", f"Labelled broad '{H.NODES[truth].name}'; predicted the more specific " \
                                    f"'{H.NODES[pred].name}'"
    if p_root != t_root:
        bad = [a for a in ROOT_ATTRS.get(t_root, ()) + ROOT_ATTRS.get(p_root, ()) if a in wrong]
        if bad:
            return "attribute_propagation", f"Broad parent decided by wrong attribute(s): {', '.join(dict.fromkeys(bad))}"
        rs = res.get("root_scores") or {}
        return "classification_precedence", (f"{H.NODES[p_root].name} {rs.get(p_root, 0):.2f} outranks "
                                             f"{H.NODES[t_root].name} {rs.get(t_root, 0):.2f}")
    if res.get("sub") is None:
        return "below_threshold", res.get("reason") or "Specific subcategory below threshold"
    bad = [a for a in SUB_ATTRS.get(truth, ()) + SUB_ATTRS.get(pred, ()) if a in wrong]
    if bad:
        return "attribute_propagation", f"Subcategory decided by wrong attribute(s): {', '.join(dict.fromkeys(bad))}"
    cs = res.get("child_scores") or {}
    ex = (res.get("exclusions") or {}).get(truth) or []
    return "hierarchical_routing", (f"{H.NODES[pred].name} {cs.get(pred, 0):.2f} vs {H.NODES[truth].name} "
                                    f"{cs.get(truth, 0):.2f}" + (f"; {ex[0]}" if ex else ""))


def review(conn, *, split: str | None = None, sample: str | None = None, attribute: str | None = None,
           node: str | None = None, only_errors: bool = True) -> dict:
    """Per confirmed item: errors with suggested causes, zero-shot vs adjusted values, neighbours, routing."""
    from .garments import parents as gparents
    from .photo_attributes import label_only
    where, args = ["ci.status='confirmed'", "ci.label_json IS NOT NULL"], []
    for col, val in (("split", split), ("sample", sample)):
        if val:
            where.append(f"ci.{col}=?")
            args.append(val)
    rows = conn.execute(f"""SELECT ci.content_id, ci.sample, ci.split, ci.label_json, h.result_json, h.digest
                            FROM calibration_items ci LEFT JOIN hierarchy_results h ON h.content_id=ci.content_id
                            WHERE {' AND '.join(where)} ORDER BY ci.position""", args).fetchall()
    if not rows:
        return {"items": [], "summary": {}, "stale": False}
    ctx = _context(conn)
    attrs, gtp, refs = ctx["attrs"], ctx["gtp"], ctx["refs"]
    ids, emb = _emb(conn, [r[0] for r in rows])
    pos = {c: i for i, c in enumerate(ids)}
    zl = H.attribute_logits(emb, ctx["vectors"], ctx["scale"], ctx["bias"], attrs)
    al = H.knn_adjust(zl, emb, ids, refs)
    zp = {a: H._softmax(v) for a, v in zl.items()}
    ap = {a: H._softmax(v) for a, v in al.items()}
    det = H._detected(conn, ids)
    l_ids, l_emb, l_labels = _learning(conn, ctx["model"])
    uemb = _unit(emb)
    sims = uemb @ l_emb.T if len(l_ids) else np.zeros((len(ids), 0))
    ref_counts: dict = {}
    for cid, lab in l_labels.items():
        for a, v in lab.items():
            ref_counts.setdefault(a, {}).setdefault(v, 0)
            ref_counts[a][v] += 1
    unsure, gpm = label_only(conn), gparents(conn)
    digest = H.current_digest(conn)
    items, summary = [], {"items": 0, "with_errors": 0, "by_attribute": {}, "by_node": {}, "by_cause": {}}
    for r in rows:
        cid = r[0]
        if cid not in pos:
            continue
        i = pos[cid]
        lab = json.loads(r[3])
        dt = det.get(cid, H.Detected())
        res = H.classify_one(dt, {a: p[i] for a, p in ap.items()}, attrs, gtp)
        zres = H.classify_one(dt, {a: p[i] for a, p in zp.items()}, attrs, gtp)
        dec = H.decided_attributes(res["attributes"], res.get("garment_type"))
        zdec = H.decided_attributes(zres["attributes"], zres.get("garment_type"))
        order = np.argsort(-sims[i]) if sims.shape[1] else []
        nbrs = []
        for j in order:
            if l_ids[j] == cid:
                continue
            nbrs.append({"content_id": l_ids[j], "similarity": round(float(sims[i, j]), 3),
                         "labels": l_labels[l_ids[j]], "thumb_url": f"/api/thumbs/{l_ids[j]}"})
            if len(nbrs) >= NEIGHBOURS:
                break
        errors = []
        a_errs = _attr_errors(lab, dec, unsure, gpm)
        for a, tv, pv in a_errs:
            cause, why = _attr_cause(a, tv, pv, res["attributes"], zres["attributes"], zdec, nbrs, ref_counts,
                                     res["detected"])
            errors.append({"kind": "attribute", "key": a, "truth": tv, "predicted": pv, "zero_shot": zdec.get(a),
                           "distribution": res["attributes"].get(a), "zero_shot_distribution": zres["attributes"].get(a),
                           "cause": cause, "explanation": why})
        truth = lab.get("node")
        pred_node = res["sub"] or res["root"]
        if truth and truth != "review" and pred_node != truth:
            cause, why = _node_cause(truth, res, a_errs, zres)
            errors.append({"kind": "node", "key": "node", "truth": truth, "predicted": pred_node,
                           "zero_shot": zres["sub"] or zres["root"], "cause": cause, "explanation": why})
        summary["items"] += 1
        if errors:
            summary["with_errors"] += 1
        for e in errors:
            if e["kind"] == "node":
                k = e["truth"]
                summary["by_node"][k] = summary["by_node"].get(k, 0) + 1
            else:
                summary["by_attribute"][e["key"]] = summary["by_attribute"].get(e["key"], 0) + 1
            summary["by_cause"][e["cause"]] = summary["by_cause"].get(e["cause"], 0) + 1
        shown = errors
        if attribute:
            shown = [e for e in shown if e["key"] == attribute]
        if node:
            shown = [e for e in shown if e["kind"] == "node" and node in (e["truth"], e["predicted"],
                                                                           _root_of(e["truth"]), _root_of(e["predicted"]))]
        if only_errors and not shown:
            continue
        items.append({"content_id": cid, "sample": r[1], "split": r[2], "label": lab, "errors": shown,
                      "all_errors": len(errors), "prediction": {"root": res["root"], "sub": res["sub"],
                      "status": res["status"], "confidence": res["confidence"], "reason": res["reason"],
                      "root_scores": res["root_scores"], "child_scores": res["child_scores"],
                      "exclusions": res["exclusions"], "decided": dec, "garment_type": res["garment_type"]},
                      "zero_shot_destination": zres["sub"] or zres["root"], "detected": res["detected"],
                      "neighbours": nbrs, "stale": r[5] != digest,
                      "thumb_url": f"/api/thumbs/{cid}", "preview_url": f"/api/contents/{cid}/preview"})
    return {"items": items, "summary": summary, "reference_counts": ref_counts,
            "holdout_used_for_selection": bool(_settings_get(conn, CONTAMINATION_KEY))}


def suggestions(conn, *, attribute: str | None = None, node: str | None = None, include_holdout: bool = False,
                limit: int = 40) -> dict:
    """Unlabelled library images visually closest to current errors (calibration split; held-out only when asked),
    ranked so the ones that share the error's wrong prediction come first."""
    rep = review(conn, split=None if include_holdout else "calibration", attribute=attribute, node=node)
    seeds = rep["items"]
    if not seeds:
        return {"items": [], "seeds": 0, "used_holdout": include_holdout}
    labelled = {r[0] for r in conn.execute("SELECT content_id FROM calibration_items")}
    s_ids, s_emb = _emb(conn, [s["content_id"] for s in seeds])
    s_emb = _unit(s_emb)
    seed_by = {s["content_id"]: s for s in seeds}
    from .service import iter_embeddings
    best: dict[int, tuple[float, int]] = {}
    for ids, mat in iter_embeddings(conn, chunk=1024):
        sim = _unit(np.asarray(mat, np.float32)) @ s_emb.T
        for k, cid in enumerate(int(x) for x in ids):
            if cid in labelled:
                continue
            j = int(np.argmax(sim[k]))
            best[cid] = (float(sim[k, j]), s_ids[j])
    top = sorted(best.items(), key=lambda kv: -kv[1][0])[: limit * 3]
    res = {r[0]: json.loads(r[1]) for r in conn.execute(
        "SELECT content_id, result_json FROM hierarchy_results WHERE content_id IN (SELECT value FROM json_each(?))",
        (json.dumps([c for c, _ in top]),))}
    out = []
    for cid, (sim, seed) in top:
        s = seed_by[seed]
        e = s["errors"][0]
        r = res.get(cid) or {}
        if e["kind"] == "node":
            cur = r.get("sub") or r.get("root")
        else:
            cur = H.decided_attributes(r["attributes"], r.get("garment_type")).get(e["key"]) if r else None
        shares = cur == e["predicted"]
        out.append({"content_id": cid, "similarity": round(sim, 3), "seed": seed, "seed_split": s["split"],
                    "key": e["key"], "seed_truth": e["truth"], "seed_predicted": e["predicted"], "current": cur,
                    "shares_error": shares, "thumb_url": f"/api/thumbs/{cid}",
                    "preview_url": f"/api/contents/{cid}/preview"})
    out.sort(key=lambda x: (not x["shares_error"], -x["similarity"]))
    if include_holdout and any(s["split"] == "holdout" for s in seeds):
        with transaction(conn):
            conn.execute("INSERT INTO settings(key,value_json) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
                         (CONTAMINATION_KEY, json.dumps(utcnow())))
    return {"items": out[:limit], "seeds": len(seeds), "used_holdout": include_holdout}


def add_learning(conn, content_ids: list[int]) -> dict:
    """Add images as pending learning examples (sample 'targeted', calibration split). Items already in the
    calibration set - held-out ones included - are left exactly as they are."""
    existing = {r[0] for r in conn.execute("SELECT content_id FROM calibration_items")}
    valid = {r[0] for r in conn.execute("SELECT id FROM contents WHERE id IN (SELECT value FROM json_each(?))",
                                        (json.dumps([int(c) for c in content_ids]),))}
    new = [c for c in dict.fromkeys(int(c) for c in content_ids) if c in valid and c not in existing]
    pos = conn.execute("SELECT coalesce(max(position),0) FROM calibration_items").fetchone()[0]
    now = utcnow()
    with transaction(conn):
        conn.executemany("""INSERT INTO calibration_items(content_id,sample,split,position,status,updated_at)
                            VALUES (?,'targeted','calibration',?,'pending',?)""",
                         [(c, pos + i + 1, now) for i, c in enumerate(new)])
    return {"added": len(new), "skipped": len(content_ids) - len(new)}


def seed_fresh_holdout(conn, size: int = 30, seed: int | None = None) -> dict:
    """A new independent held-out sample (sample 'fresh', split 'holdout') drawn at random from images that were
    never in the calibration set (labelled, pending or held-out). Existing items are untouched."""
    existing = {r[0] for r in conn.execute("SELECT content_id FROM calibration_items")}
    pool = sorted({r[0] for r in conn.execute("SELECT content_id FROM embeddings")} - existing)
    have = conn.execute("SELECT count(*) FROM calibration_items WHERE sample='fresh'").fetchone()[0]
    rng = random.Random(seed if seed is not None else 5051)
    pick = rng.sample(pool, min(max(0, size - have), len(pool)))
    pos = conn.execute("SELECT coalesce(max(position),0) FROM calibration_items").fetchone()[0]
    now = utcnow()
    with transaction(conn):
        conn.executemany("""INSERT INTO calibration_items(content_id,sample,split,position,status,updated_at)
                            VALUES (?,'fresh','holdout',?,'pending',?)""",
                         [(c, pos + i + 1, now) for i, c in enumerate(pick)])
    return {"added": len(pick), "fresh_total": have + len(pick)}
