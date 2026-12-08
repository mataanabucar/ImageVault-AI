"""Score teacher benchmark output (tools/bench_teacher.py) against human-verified learning labels only.

  python tools/analyze_teacher.py --lib <library dir> --out <bench dir> [--backends qwen2b florence ...]

Accuracy figures use only human labels (calibration split). Agreement with the trusted classifier is reported
separately and is never called accuracy.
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

from imagevault.learning import acceptance as A  # noqa: E402
from imagevault.learning import data as LD  # noqa: E402


def load(out: Path, name: str) -> dict[int, dict]:
    p = out / f"{name}.jsonl"
    if not p.exists():
        return {}
    return {json.loads(line)["content_id"]: json.loads(line) for line in p.read_text().splitlines() if line.strip()}


def analyze(lib: Path, out: Path, backends: list[str]) -> dict:
    conn = sqlite3.connect((lib / "imagevault.db").resolve().as_uri() + "?mode=ro", uri=True)
    humans = {h.content_id: h for h in LD.human_labels(conn)}
    sel = json.loads((out / "selection.json").read_text())["ids"]
    preds = LD.existing_predictions(conn, sel)
    trusted_root = {c: (preds[c]["root"] or "review") for c in sel}
    report = {"images": len(sel), "human_labelled": len([c for c in sel if c in humans]), "backends": {}}
    # trusted baseline on the same human labels
    hs = [c for c in sel if c in humans]
    report["trusted"] = {
        "root_correct": sum(trusted_root[c] == humans[c].root for c in hs),
        "node_correct": sum(preds[c]["node"] == humans[c].node for c in hs),
        "zero_shot_candidate_root_correct": sum(preds[c]["root_candidate"] == humans[c].root for c in hs),
        "abstained": sum(trusted_root[c] == "review" for c in hs)}
    for name in backends:
        rows = load(out, name)
        if not rows:
            continue
        meta = json.loads((out / f"{name}.meta.json").read_text()) if (out / f"{name}.meta.json").exists() else {}
        ok = [r for r in rows.values() if r["ok"]]
        lab = {c: r["label"] for c, r in rows.items() if r["ok"]}
        root_hits, node_hits, pp_hits, pp_n, conf_hits = [], [], 0, 0, Counter()
        per_item = []
        for c in hs:
            h = humans[c]
            t = lab.get(c)
            troot = t["broad_domain"] if t else None
            root_hits.append(troot == h.root)
            node_hits.append(bool(t) and t["destination"] == h.node)
            if t and t.get("confidence"):
                conf_hits[(t["confidence"], troot == h.root)] += 1
            hp = h.label.get("person_presence")
            tp = (t or {}).get("attributes", {}).get("person_presence")
            if hp and hp not in ("uncertain",) and tp:
                pp_n += 1
                pp_hits += hp == tp
            per_item.append({"content_id": c, "human": h.node, "teacher": t["destination"] if t else None,
                             "trusted": preds[c]["node"], "teacher_root_ok": troot == h.root,
                             "trusted_root_ok": trusted_root[c] == h.root,
                             "teacher_confidence": (t or {}).get("confidence")})
        agree = [lab[c]["broad_domain"] == trusted_root[c] for c in sel if c in lab and trusted_root[c] != "review"]
        vp = [r.get("verify_pair") for r in rows.values() if r.get("verify_pair")]
        vperson = [r.get("verify_person") for r in rows.values() if r.get("verify_person")]
        # acceptance simulation on non-human images (what the agent would train on)
        sim = Counter()
        sim_ok = Counter()
        for c in sel:
            if c in humans or c not in lab or name == "florence":
                continue
            ver = {}
            if rows[c].get("verify_pair"):
                ver["pair"] = rows[c]["verify_pair"]
            if rows[c].get("verify_person"):
                ver["person"] = rows[c]["verify_person"]
            v = A.decide(lab[c], preds[c], ver)
            sim[f"{v.provenance}:{v.status}"] += 1
        # acceptance simulation on HUMAN images: how often would accepted teacher labels have been wrong?
        for c in hs:
            if c not in lab or name == "florence":
                continue
            ver = {}
            if rows[c].get("verify_pair"):
                ver["pair"] = rows[c]["verify_pair"]
            if rows[c].get("verify_person"):
                ver["person"] = rows[c]["verify_person"]
            v = A.decide(lab[c], preds[c], ver)
            if v.status == "accepted":
                sim_ok[f"{v.provenance}:{'correct' if lab[c]['broad_domain'] == humans[c].root else 'wrong'}"] += 1
            else:
                sim_ok[f"{v.provenance}:{v.status}"] += 1
        teach_wins = [x["content_id"] for x in per_item if x["teacher_root_ok"] and not x["trusted_root_ok"]]
        teach_loss = [x["content_id"] for x in per_item if not x["teacher_root_ok"] and x["trusted_root_ok"]]
        report["backends"][name] = {
            "meta": meta,
            "json_valid": len(ok), "json_invalid": len(rows) - len(ok),
            "repaired": sum(bool(r.get("repaired")) for r in rows.values()),
            "seconds_per_image": round(sum(r["seconds"] for r in rows.values()) / max(1, len(rows)), 2),
            "human_root_correct": sum(root_hits), "human_node_correct": sum(node_hits), "human_total": len(hs),
            "person_presence_correct": pp_hits, "person_presence_labelled": pp_n,
            "confidence_vs_correct": {f"{k[0]}:{'correct' if k[1] else 'wrong'}": v for k, v in sorted(conf_hits.items())},
            "teacher_right_trusted_wrong": teach_wins, "teacher_wrong_trusted_right": teach_loss,
            "agreement_with_trusted_decided": f"{sum(agree)}/{len(agree)}",
            "teacher_domains": dict(Counter(lab[c]["broad_domain"] for c in lab).most_common()),
            "verify_pair": {"n": len(vp), "consistent": sum(1 for x in vp if x.get("winner")),
                            "seconds": round(sum(x.get("seconds", 0) for x in vp) / max(1, len(vp)), 2)},
            "verify_person": dict(Counter(x.get("answer") for x in vperson)),
            "acceptance_unlabelled": dict(sim),
            "acceptance_on_human_labelled": dict(sim_ok),
            "per_item": per_item,
        }
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--backends", nargs="*", default=["qwen2b", "florence", "llamacpp", "qwen4b"])
    a = ap.parse_args()
    rep = analyze(a.lib, a.out, a.backends)
    (a.out / "analysis.json").write_text(json.dumps(rep, indent=1))
    brief = {k: v for k, v in rep.items() if k != "backends"}
    brief["backends"] = {n: {k: v for k, v in b.items() if k != "per_item"} for n, b in rep["backends"].items()}
    print(json.dumps(brief, indent=1))
