"""Acceptance-rule and learning-benefit study on the protected development benchmark (v0.5.0).

  python tools/acceptance_study.py --lib <library dir> --out <bench dir> --methods m-single m-focused m-staged

For each candidate acceptance rule:
  * precision / coverage of accepted teacher labels on the human-labelled benchmark images (truth = human);
  * learning benefit: grouped leave-one-out on the human anchors for (a) human-only, (b) human + accepted
    provisional labels from the NON-human benchmark images, same model and spec; plus the trusted classifier and
    teacher-only predictions under the same anchors.
Self-reported teacher confidence is ignored by every rule except R0 (the original rule, kept for reference).
The rules were chosen on these development labels; that selection is reported, held-out labels are never read.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from imagevault.ai.hierarchy import ROOTS  # noqa: E402
from imagevault.learning import acceptance as A  # noqa: E402
from imagevault.learning import data as LD  # noqa: E402
from imagevault.learning import evaluation as E  # noqa: E402


def load(out: Path, name: str) -> dict[int, dict]:
    p = out / f"{name}.jsonl"
    rows = {}
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["content_id"]] = r
    return rows


def person_block(lab, pred) -> str | None:
    """Hard person rules from acceptance.decide (independent of confidence)."""
    if pred.get("person_conflict"):
        return "trusted person conflict"
    pe, tp = A.person_evidence(pred), A.teacher_says_person(lab)
    if pe == "confident" and lab["broad_domain"] in A.NO_PERSON_ROOTS | {"art"} and tp != "yes":
        return "confident person detection"
    return None


def rules(primary: dict, others: list[dict], pred: dict, cid: int) -> dict[str, tuple[str, float] | None]:
    """rule -> (root, weight) if accepted else None."""
    out = {}
    p = primary.get(cid)
    lab = p["label"] if p and p.get("ok") else None
    if lab is None:
        return {k: None for k in ("R0", "R1", "R2", "R3")}
    ver = {k: p[v] for k, v in (("pair", "verify_pair"), ("person", "verify_person")) if p.get(v)}
    v0 = A.decide(lab, pred, ver)
    out["R0"] = (lab["broad_domain"], v0.weight) if v0.status == "accepted" else None
    blocked = person_block(lab, pred)
    troot, decided = A.trusted_root(pred)
    agree_trusted = troot == lab["broad_domain"]
    pair_win = (ver.get("pair") or {}).get("winner")
    pair_ok = bool(pair_win) and pair_win.split("/")[0] == lab["broad_domain"]
    out["R1"] = None if blocked else ((lab["broad_domain"], 0.5) if agree_trusted else
                                      (lab["broad_domain"], 0.35) if pair_ok else None)
    roots = [lab["broad_domain"]] + [o[cid]["label"]["broad_domain"] for o in others
                                     if cid in o and o[cid].get("ok") and o[cid].get("label")]
    methods_agree = len(roots) >= 2 and len(set(roots[:2])) == 1
    out["R2"] = None if blocked else ((lab["broad_domain"], 0.5) if methods_agree and agree_trusted else None)
    top, n = Counter(roots).most_common(1)[0]
    consensus = n >= 2 and top == lab["broad_domain"]
    out["R3"] = None if blocked else ((lab["broad_domain"], 0.5) if consensus and agree_trusted else
                                      (lab["broad_domain"], 0.35) if consensus and pair_ok else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", required=True, help="first = primary teacher output")
    ap.add_argument("--algo", default="logreg_prior")
    ap.add_argument("--l2", type=float, default=10.0)
    a = ap.parse_args()
    conn = sqlite3.connect((a.lib / "imagevault.db").resolve().as_uri() + "?mode=ro", uri=True)
    sel = json.loads((a.out / "selection.json").read_text())["ids"]
    ids, emb = LD.embeddings(conn)
    preds = LD.existing_predictions(conn)
    prot = LD.protected_ids(conn, ids, emb)
    assert not set(sel) & set(prot), "benchmark must not contain protected images"
    humans = {h.content_id: h for h in LD.human_labels(conn)}
    anchors = {c: humans[c].root for c in sel if c in humans}
    space = E.Space(ids, emb, LD.dup_groups(conn), {c: p["root_scores"] for c, p in preds.items()})
    classes = list(ROOTS)
    primary = load(a.out, a.methods[0])
    others = [load(a.out, m) for m in a.methods[1:]]
    spec = E.ModelSpec(a.algo, {"l2": a.l2})
    human_items = [E.TrainItem(c, r, 1.0, "human_verified") for c, r in anchors.items() if r != "review"]
    base_h, _ = E.grouped_loo(space, anchors, human_items, classes, spec)
    trusted = E.score({c: preds[c]["root"] or "review" for c in anchors}, anchors)
    teacher_only = E.score({c: primary[c]["label"]["broad_domain"] for c in anchors
                            if c in primary and primary[c].get("ok")}, anchors)
    report = {"methods": a.methods, "spec": spec.__dict__, "anchors": len(anchors),
              "trusted": trusted.summary() | {"per_class": None},
              "teacher_only": teacher_only.summary() | {"per_class": None},
              "human_only": base_h.summary() | {"per_class": None}, "rules": {}}
    for rule in ("R0", "R1", "R2", "R3"):
        # precision on human-labelled images (truth = human)
        acc_h = Counter()
        for c in anchors:
            got = rules(primary, others, preds[c], c)[rule]
            if got:
                acc_h["correct" if got[0] == anchors[c] else "wrong"] += 1
            else:
                acc_h["not_accepted"] += 1
        # provisional labels from NON-human benchmark images -> learning benefit
        items = list(human_items)
        accepted = Counter()
        for c in sel:
            if c in anchors:
                continue
            got = rules(primary, others, preds[c], c)[rule]
            if got and got[0] != "other":
                items.append(E.TrainItem(c, got[0], got[1], rule))
                accepted[got[0]] += 1
        res, _ = E.grouped_loo(space, anchors, items, classes, spec)
        cmp_h = E.compare(base_h, res)
        cmp_t = E.compare(trusted, res)
        prec = acc_h["correct"] / max(1, acc_h["correct"] + acc_h["wrong"])
        report["rules"][rule] = {
            "human_precision": f"{acc_h['correct']}/{acc_h['correct'] + acc_h['wrong']}",
            "human_precision_value": round(prec, 3), "human_not_accepted": acc_h["not_accepted"],
            "accepted_unlabelled": sum(accepted.values()), "accepted_by_class": dict(accepted),
            "candidate": {"correct": res.correct, "abstained": res.abstained},
            "vs_human_only": {"net": cmp_h["net"], "improved": cmp_h["improved"], "regressed": cmp_h["regressed"]},
            "vs_trusted": {"net": cmp_t["net"], "improved": cmp_t["improved"], "regressed": cmp_t["regressed"],
                           "class_losses": cmp_t["class_losses"]}}
    name = "acceptance-" + "+".join(a.methods) + f"-{a.algo}-{a.l2:g}.json"
    (a.out / name).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
