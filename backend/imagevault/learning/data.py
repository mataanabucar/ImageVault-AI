"""Evidence access for autonomous learning: protected evaluation set, human anchors, embeddings, existing
predictions and diverse / informative selection. Read-only with respect to every v0.4.0 table."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

NEAR_DUP_SIM = 0.95     # image-image cosine treated as "the same picture" when protecting held-out data


def model_name(conn) -> str | None:
    r = conn.execute("SELECT model, count(*) n FROM embeddings GROUP BY model ORDER BY n DESC LIMIT 1").fetchone()
    return r[0] if r else None


def embeddings(conn, ids: list[int] | None = None, model: str | None = None) -> tuple[list[int], np.ndarray]:
    """Unit float32 SigLIP embeddings (cached; no inference)."""
    model = model or model_name(conn)
    if model is None:
        return [], np.zeros((0, 1), np.float32)
    q = "SELECT content_id, dim, vector FROM embeddings WHERE model=?"
    rows = conn.execute(q + " ORDER BY content_id", (model,)).fetchall()
    if ids is not None:
        want = set(ids)
        rows = [r for r in rows if r[0] in want]
    if not rows:
        return [], np.zeros((0, 1), np.float32)
    m = np.stack([np.frombuffer(r[2], "<f2").astype(np.float32) for r in rows])
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-8)
    return [int(r[0]) for r in rows], m


def dup_groups(conn) -> dict[int, int]:
    """content -> representative group id (union over every duplicate group, any status). Used only to keep
    related copies on the same side of a split; duplicate decisions are never read for anything else."""
    parent: dict[int, int] = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for gid, cid in conn.execute("SELECT group_id, content_id FROM dup_members ORDER BY group_id"):
        a, b = find(-gid), find(cid)
        if a != b:
            parent[b] = a
    return {c: find(c) for c in list(parent) if c > 0}


def protected_ids(conn, ids: list[int] | None = None, emb: np.ndarray | None = None) -> dict[int, str]:
    """Held-out evaluation images plus their duplicate-group members and near-duplicates (cosine >= 0.95).
    These never enter autonomous labelling, clustering propagation, training or configuration tuning."""
    hold = {r[0] for r in conn.execute("SELECT content_id FROM calibration_items WHERE split='holdout'")}
    out = {c: "held-out evaluation" for c in hold}
    groups = dup_groups(conn)
    held_groups = {groups[c] for c in hold if c in groups}
    for c, g in groups.items():
        if g in held_groups and c not in out:
            out[c] = "duplicate group of a held-out image"
    if ids is None or emb is None:
        ids, emb = embeddings(conn)
    if len(ids) and hold:
        idx = {c: i for i, c in enumerate(ids)}
        hv = [idx[c] for c in hold if c in idx]
        if hv:
            sims = emb @ emb[hv].T
            for i in np.where(sims.max(axis=1) >= NEAR_DUP_SIM)[0]:
                out.setdefault(ids[i], "near-duplicate of a held-out image")
    return out


def root_of(node: str | None) -> str | None:
    if not node or node == "review":
        return node
    return node.split("/", 1)[0]


@dataclass
class HumanLabel:
    content_id: int
    label: dict
    sample: str

    @property
    def node(self) -> str | None:
        return self.label.get("node")

    @property
    def root(self) -> str | None:
        return root_of(self.node)


def human_labels(conn) -> list[HumanLabel]:
    """Human-verified learning labels (calibration split, confirmed, not AI-assisted). Held-out labels are
    never returned."""
    out = []
    for cid, sample, lab in conn.execute(
            "SELECT content_id, sample, label_json FROM calibration_items WHERE split='calibration' AND "
            "status='confirmed' AND label_json IS NOT NULL ORDER BY content_id"):
        d = json.loads(lab)
        if d.get("_provenance") == "ai_assisted":
            continue
        out.append(HumanLabel(int(cid), d, sample))
    return out


def existing_predictions(conn, ids: list[int] | None = None) -> dict[int, dict]:
    """Stored automatic hierarchy results (trusted classifier). Never modified here."""
    rows = conn.execute("SELECT content_id, root_key, sub_key, status, reason, result_json FROM hierarchy_results")
    want = set(ids) if ids is not None else None
    out = {}
    for cid, root, sub, status, reason, rj in rows:
        if want is not None and cid not in want:
            continue
        r = json.loads(rj)
        det = r.get("detected") or {}
        out[int(cid)] = {"root": root, "sub": sub, "node": sub or root or "review", "status": status,
                         "reason": reason or "", "root_scores": r.get("root_scores") or {},
                         "root_candidate": r.get("root_candidate"),
                         "people_count": det.get("people_count"), "person_score": det.get("person_score"),
                         "uncertain_person_boxes": det.get("uncertain_person_boxes"), "faces": det.get("faces"),
                         "ocr": (det.get("ocr_excerpt") or "")[:200], "mask_geometry": det.get("mask_geometry"),
                         "person_conflict": (reason or "").startswith("Conflicting person")}
    return out


def thumb_paths(conn, data_dir, ids: list[int]) -> dict[int, str]:
    from pathlib import Path
    out = {}
    for cid, p in conn.execute(f"SELECT id, thumb_path FROM contents WHERE id IN ({','.join('?' * len(ids))})", ids):
        if p:
            out[int(cid)] = str(Path(data_dir) / p)
    return out


def kcenter(emb: np.ndarray, k: int, seed_idx: list[int] | None = None, rng_seed: int = 0) -> list[int]:
    """Greedy k-center (farthest-point) selection over unit embeddings: diverse coverage, deterministic."""
    n = emb.shape[0]
    if n == 0 or k <= 0:
        return []
    chosen = list(seed_idx or [])
    if not chosen:
        chosen = [int(np.random.default_rng(rng_seed).integers(n))]
    d = 1 - (emb @ emb[chosen].T).max(axis=1)
    out = []
    while len(out) < min(k, n - len(set(chosen))):
        i = int(np.argmax(d))
        if d[i] <= 0:
            break
        out.append(i)
        d = np.minimum(d, 1 - emb @ emb[i])
    return out
