"""Group-based calibration suggestions (Phase 6).

Semantically related images (cached SigLIP embeddings, cosine >= GROUP_SIM to a group leader) are proposed
together with the attributes their members actually share. Similarity is *not* treated as duplication; duplicate
groups and decisions are not read or written. Protected (held-out) images and human-labelled images never join
a group. Approving a group records ``human_group`` labels (a person's group decision; not individually verified)
used as training anchors only. It never changes a destination directly.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np

from ..db.database import transaction, utcnow
from . import acceptance as A
from . import data as LD

GROUP_SIM = 0.86
MIN_GROUP = 3
MAX_GROUP = 40
SHARED = 0.8          # an attribute value is "shared" when at least 80 % of labelled members have it


def _latest_teacher(conn) -> dict[int, dict]:
    out = {}
    for cid, lab in conn.execute("SELECT content_id, label_json FROM teacher_labels WHERE ok=1 ORDER BY id"):
        out[int(cid)] = json.loads(lab)
    return out


def _clusters(emb: np.ndarray, sim: float) -> list[list[int]]:
    """Leader clustering on a cosine kNN graph (faiss, bounded memory); densest points lead."""
    import faiss
    n = emb.shape[0]
    if n == 0:
        return []
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb.astype(np.float32))
    k = min(MAX_GROUP, n)
    S, I = index.search(emb.astype(np.float32), k)
    density = (S >= sim).sum(axis=1)
    assigned = np.full(n, -1)
    groups = []
    for i in np.argsort(-density):
        if assigned[i] >= 0:
            continue
        members = [int(j) for j, s in zip(I[i], S[i]) if s >= sim and assigned[j] < 0]
        if len(members) < MIN_GROUP:
            continue
        for j in members:
            assigned[j] = len(groups)
        groups.append(members)
    return groups


def suggestions(conn, *, sim: float = GROUP_SIM, limit: int = 50, only_open: bool = True) -> dict:
    ids, emb = LD.embeddings(conn)
    prot = LD.protected_ids(conn, ids, emb)
    humans = {h.content_id for h in LD.human_labels(conn)}
    approved = {r[0] for r in conn.execute("SELECT content_id FROM learning_labels WHERE provenance='human_group' "
                                           "AND status='accepted'")}
    keep = [i for i, c in enumerate(ids) if c not in prot and c not in humans and not (only_open and c in approved)]
    sub_ids = [ids[i] for i in keep]
    sub = emb[keep]
    preds = LD.existing_predictions(conn)
    teacher = _latest_teacher(conn)
    out = []
    for members in _clusters(sub, sim):
        cids = [sub_ids[j] for j in members]
        vecs = sub[members]
        centroid = vecs.mean(axis=0)
        centroid /= max(np.linalg.norm(centroid), 1e-8)
        cs = vecs @ centroid
        order = np.argsort(-cs)
        reps = [cids[i] for i in order[:4]]
        t_roots = Counter(teacher[c]["destination"] for c in cids if c in teacher)
        tr_nodes = Counter(preds.get(c, {}).get("node", "review") for c in cids)
        labelled = sum(t_roots.values())
        proposal, basis = None, None
        if labelled >= MIN_GROUP:
            node, n = t_roots.most_common(1)[0]
            if n / labelled >= SHARED:
                proposal, basis = node, "teacher labels shared by the group"
        if proposal is None:
            node, n = tr_nodes.most_common(1)[0]
            if node != "review" and n / len(cids) >= SHARED:
                proposal, basis = node, "trusted classifier majority"
        shared_attrs = {}
        tl = [teacher[c] for c in cids if c in teacher]
        if len(tl) >= MIN_GROUP:
            for f in ("person_presence", "human_representation", "composition", "environment", "image_origin",
                      "text_presence", "garment_visible", "dye_pattern"):
                vals = Counter(t["attributes"].get(f) for t in tl if f not in (t.get("uncertain_fields") or [])
                               and f not in (t.get("not_applicable_fields") or []) and t["attributes"].get(f)
                               not in (None, "uncertain", "unknown", "unclear", "not_applicable"))
                if vals:
                    v, n = vals.most_common(1)[0]
                    if n / len(tl) >= SHARED:
                        shared_attrs[f] = v
        root = (proposal or "").split("/")[0] or None
        outliers, person_review = [], []
        for c, s in zip(cids, cs):
            p = preds.get(c, {})
            t_node = teacher.get(c, {}).get("destination")
            if s < sim or (t_node and proposal and t_node.split("/")[0] != root):
                outliers.append(c)
            if root and (p.get("person_conflict") or (A.person_evidence(p) == "confident"
                                                      and root in A.NO_PERSON_ROOTS | {"art"})):
                person_review.append(c)
        affected = [c for c in cids if proposal and preds.get(c, {}).get("node") != proposal
                    and c not in outliers and c not in person_review]
        key = hashlib.sha1(",".join(map(str, sorted(cids))).encode()).hexdigest()[:12]
        out.append({"key": key, "size": len(cids), "members": cids, "representatives": reps,
                    "proposed_destination": proposal, "basis": basis, "shared_attributes": shared_attrs,
                    "teacher_destinations": dict(t_roots), "trusted_destinations": dict(tr_nodes),
                    "outliers": outliers, "needs_individual_review": person_review,
                    "affected": affected, "cohesion": round(float(cs.mean()), 4),
                    "disagreement": len(set(t_roots) | {n for n in tr_nodes if n != "review"}) > 1})
    out.sort(key=lambda g: (-len(g["affected"]), -g["size"]))
    return {"groups": out[:limit], "total": len(out), "similarity": sim, "protected_excluded": len(prot),
            "note": "Groups are semantically similar images, not duplicates. Approval records a group label for "
                    "learning; it does not change destinations or duplicate decisions."}


def approve(conn, members: list[int], node: str, attributes: dict | None = None,
            exceptions: list[int] | None = None) -> dict:
    """Record a person's group decision for ``members`` minus ``exceptions``. Protected, human-labelled and
    person-evidence members (for no-person destinations) are skipped and reported."""
    from ..ai.hierarchy import NODES
    if node not in NODES:
        raise ValueError(f"unknown destination {node}")
    root = node.split("/")[0]
    ids, emb = LD.embeddings(conn)
    prot = LD.protected_ids(conn, ids, emb)
    humans = {h.content_id for h in LD.human_labels(conn)}
    preds = LD.existing_predictions(conn, list(members))
    skipped: dict[str, list[int]] = {"protected": [], "human_label": [], "person_evidence": [], "exception": []}
    rows = []
    exc = set(exceptions or [])
    allowed_attr = {k: v for k, v in (attributes or {}).items() if isinstance(v, str)}
    for c in dict.fromkeys(int(m) for m in members):
        p = preds.get(c, {})
        if c in exc:
            skipped["exception"].append(c)
        elif c in prot:
            skipped["protected"].append(c)
        elif c in humans:
            skipped["human_label"].append(c)
        elif p.get("person_conflict") or (A.person_evidence(p) == "confident" and root in A.NO_PERSON_ROOTS | {"art"}):
            skipped["person_evidence"].append(c)
        else:
            rows.append(c)
    now = utcnow()
    with transaction(conn):
        conn.executemany("UPDATE learning_labels SET status='superseded' WHERE content_id=? AND provenance='human_group' "
                         "AND status='accepted'", [(c,) for c in rows])
        conn.executemany(
            """INSERT INTO learning_labels(run_id,content_id,round,provenance,status,root,node,attributes_json,
               excluded_fields_json,weight,agreement_json,reason,created_at)
               VALUES (NULL,?,0,'human_group','accepted',?,?,?,'[]',?,?,?,?)""",
            [(c, root, node, json.dumps(allowed_attr), A.WEIGHTS["human_group"],
              json.dumps({"group_size": len(members)}), "approved as a group by a person", now) for c in rows])
    return {"recorded": len(rows), "skipped": skipped, "provenance": "human_group"}
