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
from . import domains as D, hierarchy as H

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
    profile = D.load_profile(conn)
    attrs, gtp = H.evaluation_attributes(conn, profile)
    model, vectors, scale, bias = H._space(conn, False, attrs)
    refs, _ = H.load_references(conn, model, attrs)
    return {"attrs": attrs, "gtp": gtp, "model": model, "vectors": vectors, "scale": scale, "bias": bias, "refs": refs, "profile": profile}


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
    labels = {cid: label for cid, label in labels.items() if label.get("_provenance") != "ai_assisted"}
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
    adjusted, zero = H.classify_chunk(conn, ids, emb, ctx["vectors"], ctx["scale"], ctx["bias"],
                                      refs, attrs, gtp, ctx["profile"], compare=True) if ids else ([], [])
    l_ids, l_emb, l_labels = _learning(conn, ctx["model"])
    uemb = _unit(emb)
    sims = uemb @ l_emb.T if len(l_ids) else np.zeros((len(ids), 0))
    ref_counts: dict = {}
    for cid, lab in l_labels.items():
        for a, v in lab.items():
            ref_counts.setdefault(a, {}).setdefault(v, 0)
            ref_counts[a][v] += 1
    from .manual_decisions import UNKNOWN_VALUES
    unsure, gpm = label_only(conn) | UNKNOWN_VALUES, gparents(conn)
    digest = H.current_digest(conn)
    items, summary = [], {"items": 0, "with_errors": 0, "by_attribute": {}, "by_node": {}, "by_cause": {}}
    for r in rows:
        cid = r[0]
        if cid not in pos:
            continue
        i = pos[cid]
        lab = json.loads(r[3])
        if lab.get("_provenance") == "ai_assisted":
            continue
        res, zres = adjusted[i], zero[i]
        dec, zdec = H.decision_for(res, scoped=False), H.decision_for(zres, scoped=False)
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


# ----------------------------------------------------------------------------- learning diagnostics (v0.4.0)
SUGGEST_MIN_SIM = 0.90      # experimental positive-only cutoff (Dec 7 mask audit); a review aid, never automatic
DISMISSED_KEY = "correction_suggestions_dismissed"
FROZEN_KEY = "hierarchy_learning_frozen"


def _destination_key(res: dict | None) -> str:
    if not res:
        return "review"
    return res.get("sub") or res.get("root") or "review"


def learning_diagnostics(conn) -> dict:
    """What the human-verified examples do: which are eligible, which contributed to the current evaluation and
    which are excluded (and why); what the broad stage learned; where saved manual decisions differ from the
    automatic prediction; agreement history. Reads stored results (no re-evaluation)."""
    from .manual_decisions import UNKNOWN_VALUES
    from .service import _cache_get
    st = H.state(conn) or {}
    profile = D.load_profile(conn)
    current = H.current_digest(conn)
    rows = conn.execute("SELECT content_id, split, status, label_json FROM calibration_items").fetchall()
    have_emb = {r[0] for r in conn.execute("SELECT content_id FROM embeddings")}
    contributing = set(st.get("reference_contributing") or [])
    learning_on = "reference_learning" in profile["rules"] or profile["legacy_fashion"]
    excluded, eligible, human = [], [], 0
    split_counts = {"holdout_pending": 0, "holdout_confirmed": 0, "learning_pending": 0, "learning_skipped": 0}
    states = {}
    for cid, split, status, raw in rows:
        label = json.loads(raw) if raw else {}
        if split == "holdout":
            split_counts["holdout_confirmed" if status == "confirmed" else "holdout_pending"] += 1
            continue
        if status != "confirmed" or not raw:
            split_counts["learning_skipped" if status == "skipped" else "learning_pending"] += 1
            continue
        for field, state in (label.get("_field_states") or {}).items():
            states.setdefault(field, {}).setdefault(state, 0)
            states[field][state] += 1
        for field, value in label.items():
            if isinstance(value, str) and (field, value) in UNKNOWN_VALUES:
                states.setdefault(field, {}).setdefault("unknown", 0)
                states[field]["unknown"] += 1
        if label.get("_provenance") == "ai_assisted":
            excluded.append({"content_id": cid, "reason": "AI-assisted label (never a learning example)"})
            continue
        human += 1
        if cid not in have_emb:
            excluded.append({"content_id": cid, "reason": "no cached image embedding"})
            continue
        eligible.append(cid)
        if learning_on and cid not in contributing:
            excluded.append({"content_id": cid, "reason": "eligible; no contrasting example in its domain and "
                                                          "not close enough to change a broad domain"})
    if not learning_on:
        excluded.append({"content_id": None, "reason": "reference learning is off in the classification profile"})
    res = {r[0]: json.loads(r[1]) for r in conn.execute("SELECT content_id, result_json FROM hierarchy_results")}
    broad = [{"content_id": cid, "domain": r["learning"]["broad"]["domain"],
              "similarity": r["learning"]["broad"]["similarity"], "margin": r["learning"]["broad"]["margin"],
              "examples": r["learning"]["broad"]["examples"], "destination": _destination_key(r),
              "zero_shot_domain": r["learning"]["broad"].get("zero_shot_domain")}
             for cid, r in res.items() if (r.get("learning") or {}).get("broad", {}).get("changed")]
    reinforced = sum(1 for r in res.values() if (r.get("learning") or {}).get("broad")
                     and not r["learning"]["broad"].get("changed"))
    broad.sort(key=lambda b: -b["similarity"])
    by_domain: dict[str, int] = {}
    for b in broad:
        by_domain[b["domain"]] = by_domain.get(b["domain"], 0) + 1
    # saved manual decisions vs the automatic prediction
    from .. import organization as org
    decided = [r[0] for r in conn.execute("""SELECT content_id FROM calibration_items WHERE status='confirmed'
                                              AND json_extract(label_json,'$.node') IS NOT NULL""")]
    eff = org.resolve(conn, decided, basis="hierarchy") if decided else {}
    auto = org.resolve(conn, decided, basis="hierarchy", automatic=True) if decided else {}
    from . import manual_decisions as MD
    prov = {cid: d["provenance"] for cid, d in MD.load(conn, decided).items()}
    overrides = [{"content_id": cid, "decision": eff[cid].get("manual_decision"), "provenance": prov.get(cid, "human"),
                  "automatic": auto[cid]["rel_dir"], "effective": eff[cid]["rel_dir"], "reason": eff[cid]["reason"]}
                 for cid in decided if cid in eff and eff[cid]["rel_dir"] != auto[cid]["rel_dir"]]
    frozen = _cache_get(conn, FROZEN_KEY)
    return {
        "evaluation": {"digest": st.get("digest"), "current_digest": current, "stale": st.get("digest") != current,
                       "evaluated_at": st.get("evaluated_at"), "counts": st.get("counts")},
        "profile": {"selected": profile["selected"], "legacy_fashion": profile["legacy_fashion"],
                    "reference_learning": learning_on},
        "config": {**H.learning_config(), "knn_scale": H.KNN_SCALE, "knn_top": H.KNN_TOP,
                   "full_weight_at": H.KNN_FULL_WEIGHT_AT},
        "references": {"human_verified": human, "eligible": len(eligible), "contributing": len(contributing & set(eligible)),
                       "contributing_ids": sorted(contributing & set(eligible)), "excluded": excluded,
                       "ai_assisted": sum(1 for e in excluded if e["reason"].startswith("AI-assisted")),
                       **split_counts},
        "field_states": states,
        "broad_stage": {"enabled": H.BROAD_LEARNING and not profile["legacy_fashion"], "adjusted": len(broad), "reinforced": reinforced,
                        "by_domain": by_domain, "items": broad[:200]},
        "manual_overrides": overrides,
        "learning_set": st.get("learning_set") or H.learning_agreement(conn),
        "history": _cache_get(conn, H.HISTORY_KEY) or [],
        "frozen": frozen,
        "frozen_matches": bool(frozen) and frozen.get("config") == H.learning_config()
                          and frozen.get("labels_digest") == H._labels_digest(H._label_rows(conn, "calibration")),
        "independent_evaluation": {"holdout": split_counts["holdout_pending"] + split_counts["holdout_confirmed"],
                                   "labelled": split_counts["holdout_confirmed"],
                                   "url": "/calibration?sample=random&split=holdout"},
        "note": "Learning-set agreement is measured on the examples themselves (leave-one-out): a development "
                "figure, not library accuracy. Saved manual decisions change the effective destination only; "
                "they are listed separately from automatic improvements.",
    }


def correction_suggestions(conn, *, min_sim: float = SUGGEST_MIN_SIM, limit: int = 100) -> dict:
    """Positive-only matching for review (never applied automatically): unlabelled images whose closest
    human-verified example (cosine >= ``min_sim``) is organized differently from the image's current automatic
    destination. ``person_mask`` = an automatic person-versus-mask conflict next to a confirmed mask; the
    person detection is never overridden - a human decides. Held-out and other calibration items are excluded."""
    from .service import _cache_get, iter_embeddings
    model = H.state(conn)["model"] if H.state(conn) else None
    if model is None:
        raise RuntimeError("Evaluate the hierarchy first")
    ids, ref, labels = _learning(conn, model)
    labels = {cid: lab for cid, lab in labels.items() if lab.get("node")}
    keep = [i for i, cid in enumerate(ids) if cid in labels]
    ids, ref = [ids[i] for i in keep], ref[keep] if keep else ref
    if not ids:
        return {"items": [], "min_sim": min_sim, "experimental": True}
    skip = {r[0] for r in conn.execute("SELECT content_id FROM calibration_items")}
    skip |= set(_cache_get(conn, DISMISSED_KEY) or [])
    best: dict[int, tuple[float, int]] = {}
    for cids, mat in iter_embeddings(conn, chunk=1024):
        sim = _unit(np.asarray(mat, np.float32)) @ ref.T
        j = sim.argmax(axis=1)
        for k, cid in enumerate(int(x) for x in cids):
            if cid not in skip and sim[k, j[k]] >= min_sim:
                best[cid] = (float(sim[k, j[k]]), ids[j[k]])
    res = {r[0]: json.loads(r[1]) for r in conn.execute(
        "SELECT content_id, result_json FROM hierarchy_results WHERE content_id IN (SELECT value FROM json_each(?))",
        (json.dumps(list(best)),))}
    out = []
    for cid, (sim, rid) in best.items():
        r = res.get(cid)
        node = labels[rid]["node"]
        current = _destination_key(r)
        if current == node:
            continue
        reason = (r or {}).get("reason", "")
        kind = ("person_mask" if node == "art/templates" and current == "review" and "Conflicting person" in reason
                else "review" if current == "review" else "different_destination")
        out.append({"content_id": cid, "kind": kind, "similarity": round(sim, 4), "current": current,
                    "current_reason": reason, "suggested": node,
                    "suggested_broad": labels[rid].get("broad_domain") or _root_of(node),
                    "reference": rid, "reference_note": labels[rid].get("note"),
                    "thumb_url": f"/api/thumbs/{cid}", "reference_thumb_url": f"/api/thumbs/{rid}"})
    order = {"person_mask": 0, "review": 1, "different_destination": 2}
    out.sort(key=lambda x: (order[x["kind"]], -x["similarity"]))
    counts = {k: sum(1 for o in out if o["kind"] == k) for k in order}
    return {"items": out[:limit], "total": len(out), "counts": counts, "min_sim": min_sim, "experimental": True,
            "note": "Suggestions need approval. Approving saves an AI-assisted destination (it never teaches); "
                    "a person detection is never overridden automatically."}


def decide_suggestion(conn, content_id: int, action: str, node: str | None = None) -> dict:
    """approve -> an AI-assisted confirmed destination for this image (manual 'calibration' item; excluded from
    learning and accuracy); dismiss -> hidden from future suggestions."""
    from .service import _cache_get, _cache_put
    if action == "dismiss":
        with transaction(conn):
            dismissed = set(_cache_get(conn, DISMISSED_KEY) or []) | {int(content_id)}
            _cache_put(conn, DISMISSED_KEY, sorted(dismissed))
        return {"dismissed": int(content_id)}
    if action != "approve" or not node:
        raise ValueError("approve needs a destination node; or dismiss")
    row = conn.execute("SELECT split, status FROM calibration_items WHERE content_id=?", (content_id,)).fetchone()
    if row is not None:
        raise ValueError("This image is already in the calibration set; label it there")
    label = {"node": node}
    if node in H.NODES:
        root = H.NODES[node].parent or node
        label["broad_domain"] = "fashion" if root in D.FASHION_ROOTS else root
    H.save_label(conn, [int(content_id)], label, provenance="ai_assisted")
    return {"approved": int(content_id), "node": node, "provenance": "ai_assisted"}


def freeze_learning(conn) -> dict:
    """Record the learning configuration and the learning-label digest used for the independent evaluation."""
    from .service import _cache_put
    st = H.state(conn) or {}
    if st.get("digest") != H.current_digest(conn):
        raise RuntimeError("Re-evaluate before freezing: the stored evaluation is out of date")
    value = {"frozen_at": utcnow(), "config": H.learning_config(), "digest": st["digest"],
             "labels_digest": H._labels_digest(H._label_rows(conn, "calibration")),
             "references": st.get("reference_examples"), "learning_set": st.get("learning_set")}
    with transaction(conn):
        _cache_put(conn, FROZEN_KEY, value)
    return value
