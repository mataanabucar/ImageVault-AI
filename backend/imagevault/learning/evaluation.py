"""Grouped development validation against human-verified learning labels only.

For every human anchor the candidate is retrained without the anchor, its duplicate-group members and any
training item whose embedding is within NEAR_DUP_SIM of it (human or provisional), then predicts the anchor.
Abstaining ("review") counts as a miss unless the human label is itself "review" (same rule as
``ai.hierarchy.metrics``). Teacher labels are never used as ground truth here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import classifiers as C
from .data import NEAR_DUP_SIM


@dataclass
class TrainItem:
    content_id: int
    label: str
    weight: float
    provenance: str            # human_verified | human_group | multi_model | teacher_verified | teacher


@dataclass
class EvalResult:
    correct: int
    total: int
    abstained: int
    per_item: dict[int, dict] = field(default_factory=dict)
    per_class: dict[str, dict] = field(default_factory=dict)

    @property
    def accuracy(self) -> float:
        return self.correct / self.total if self.total else 0.0

    def summary(self) -> dict:
        return {"correct": self.correct, "total": self.total, "abstained": self.abstained,
                "accuracy": round(self.accuracy, 4), "per_class": self.per_class}


def _per_class(pairs: list[tuple[str, str]]) -> dict[str, dict]:
    out = {}
    for c in sorted({t for _, t in pairs} | {p for p, _ in pairs}):
        tp = sum(p == c and t == c for p, t in pairs)
        out[c] = {"correct": tp, "actual": sum(t == c for _, t in pairs), "predicted": sum(p == c for p, _ in pairs)}
    return out


def score(pred: dict[int, str], truth: dict[int, str]) -> EvalResult:
    pairs, per = [], {}
    for cid, t in truth.items():
        p = pred.get(cid, "review")
        pairs.append((p, t))
        per[cid] = {"pred": p, "truth": t, "correct": p == t}
    return EvalResult(sum(x["correct"] for x in per.values()), len(per),
                      sum(x["pred"] == "review" for x in per.values()), per, _per_class(pairs))


class Space:
    """Embeddings + trusted priors + grouping for a fixed set of content ids."""

    def __init__(self, ids: list[int], emb: np.ndarray, groups: dict[int, int], root_scores: dict[int, dict]):
        self.idx = {c: i for i, c in enumerate(ids)}
        self.emb = emb
        self.groups = groups
        self.root_scores = root_scores

    def X(self, cids: list[int]) -> np.ndarray:
        return self.emb[[self.idx[c] for c in cids]]

    def prior(self, cids: list[int], classes: list[str]) -> np.ndarray:
        return C.prior_matrix([self.root_scores.get(c, {}) for c in cids], classes)

    def related(self, anchor: int, cids: list[int]) -> set[int]:
        """Items that must leave training when ``anchor`` is evaluated."""
        g = self.groups.get(anchor)
        sims = self.X(cids) @ self.emb[self.idx[anchor]]
        return {c for c, s in zip(cids, sims) if c == anchor or s >= NEAR_DUP_SIM
                or (g is not None and self.groups.get(c) == g)}


@dataclass
class ModelSpec:
    algo: str = "logreg_prior"
    kwargs: dict = field(default_factory=dict)
    min_p: float = 0.5
    min_margin: float = 0.15
    balance: float = 0.5


def train(space: Space, items: list[TrainItem], classes: list[str], spec: ModelSpec):
    cids = [t.content_id for t in items]
    X = space.X(cids)
    y = np.array([t.label for t in items])
    w = C.balance_weights(y, np.array([t.weight for t in items], float), spec.balance)
    m = C.make(spec.algo, classes, **spec.kwargs)
    return m.fit(X, y, w, space.prior(cids, classes) if spec.algo == "logreg_prior" else None)


def predict(space: Space, model, cids: list[int], classes: list[str], spec: ModelSpec) -> list[C.Decision]:
    P = model.proba(space.X(cids), space.prior(cids, classes) if spec.algo == "logreg_prior" else None)
    return C.decide(P, classes, spec.min_p, spec.min_margin)


def grouped_loo(space: Space, anchors: dict[int, str], items: list[TrainItem], classes: list[str],
                spec: ModelSpec) -> tuple[EvalResult, dict[int, C.Decision]]:
    """anchors: human content id -> truth root. ``items`` may include the anchors themselves (as human
    items); they are removed per fold together with related images."""
    preds, decisions = {}, {}
    all_cids = [t.content_id for t in items]
    for a, _truth in anchors.items():
        drop = space.related(a, all_cids) if all_cids else set()
        fold = [t for t in items if t.content_id not in drop]
        if not fold or len({t.label for t in fold}) < 2:
            preds[a] = "review"
            continue
        m = train(space, fold, classes, spec)
        d = predict(space, m, [a], classes, spec)[0]
        preds[a], decisions[a] = d.label, d
    return score(preds, anchors), decisions


def compare(base: EvalResult, cand: EvalResult) -> dict:
    """Per-item improvements and regressions of a candidate relative to a baseline (same anchors)."""
    imp = [c for c, r in cand.per_item.items() if r["correct"] and not base.per_item[c]["correct"]]
    reg = [c for c, r in cand.per_item.items() if not r["correct"] and base.per_item[c]["correct"]]
    cls_reg = {}
    for c, s in base.per_class.items():
        lost = s["correct"] - cand.per_class.get(c, {"correct": 0})["correct"]
        if lost > 0:
            cls_reg[c] = lost
    return {"improved": imp, "regressed": reg, "net": len(imp) - len(reg), "class_losses": cls_reg}
