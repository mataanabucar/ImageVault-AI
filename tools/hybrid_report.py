"""Review package for a hybrid-analysed library (v0.5.0): contact sheets, side-by-side comparisons, unresolved
queue, independent-sample sheet, proposed folder tree, descriptive filename previews and statistics.

  python tools/hybrid_report.py --lib <library dir> --out <dir> --runs fast=1 balanced=2 deep=3 [--extra extra.json]

Reads the library database read-only and app-owned thumbnails only. Writes only into --out. Filename previews are
previews: nothing is renamed.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from imagevault.ai.hierarchy import NODES  # noqa: E402
from imagevault.learning import data as LD  # noqa: E402
from imagevault.learning import hybrid as HY  # noqa: E402

TILE, COLS = 180, 6
STOP = set("a an the of in on at with and or to is are its it this that there showing shows image photo picture "
           "visible view close up close-up some two one three small large white black background featuring "
           "appears person people".split())


def name(key):
    if not key or key == "review":
        return "Needs Review"
    n = NODES.get(key)
    return n.name if n else key


def folder(key):
    if not key or key == "review":
        return "Needs Review"
    n = NODES.get(key)
    if not n:
        return key
    return f"{NODES[n.parent].folder}/{n.folder}" if n.parent else n.folder


def font(size=13):
    for f in ("segoeui.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def sheet(lib: Path, thumbs: dict[int, str], items: list[tuple[int, list[str]]], title: str, dst: Path) -> None:
    """items: (content_id, caption lines)."""
    lines = max([len(c) for _, c in items] + [1])
    th = TILE + 16 * lines + 8
    rows = (len(items) + COLS - 1) // COLS
    im = Image.new("RGB", (COLS * TILE + (COLS + 1) * 6, 34 + rows * (th + 6)), (246, 246, 246))
    d = ImageDraw.Draw(im)
    d.text((8, 8), title, fill=(20, 20, 20), font=font(16))
    f = font(12)
    for k, (cid, cap) in enumerate(items):
        x, y = 6 + (k % COLS) * (TILE + 6), 34 + (k // COLS) * (th + 6)
        d.rectangle([x, y, x + TILE, y + th], fill=(255, 255, 255), outline=(220, 220, 220))
        p = thumbs.get(cid)
        if p:
            try:
                with Image.open(lib / p) as t:
                    t = t.convert("RGB")
                    t.thumbnail((TILE - 8, TILE - 8))
                    im.paste(t, (x + (TILE - t.width) // 2, y + 4 + (TILE - 8 - t.height) // 2))
            except OSError:
                pass
        for i, c in enumerate(cap):
            d.text((x + 4, y + TILE + 2 + 16 * i), c[:30], fill=(40, 40, 40) if i else (0, 70, 160), font=f)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, "JPEG", quality=85)


def slug(s: str, n=4) -> str:
    words = [w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if w not in STOP and len(w) > 2]
    return "-".join(list(dict.fromkeys(words))[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="label=run_id, e.g. fast=1 balanced=2 deep=3")
    ap.add_argument("--extra", type=Path, help="JSON with extra facts to include (scan timeline, overlap...)")
    a = ap.parse_args()
    runs = dict(r.split("=") for r in a.runs)
    runs = {k: int(v) for k, v in runs.items()}
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect((a.lib / "imagevault.db").resolve().as_uri() + "?mode=ro", uri=True)
    thumbs = {int(c): p for c, p in conn.execute("SELECT id, thumb_path FROM contents WHERE thumb_path IS NOT NULL")}
    deep = runs.get("deep") or max(runs.values())
    props = {}
    for label, rid in runs.items():
        props[label] = {int(c): {"trusted": tn, "teacher": te, "proposed": pn, "decision": dec, "review": rs,
                                 "review_node": rn, "ev": json.loads(ej), "passes": ps}
                        for c, tn, te, pn, dec, rs, rn, ej, ps in conn.execute(
                            "SELECT content_id, trusted_node, teacher_node, proposed_node, decision, review_state, "
                            "review_node, evidence_json, passes FROM hybrid_proposals WHERE run_id=?", (rid,))}
    D = props["deep"] if "deep" in props else props[max(props, key=lambda k: runs[k])]

    def eff(p):
        return HY.effective_node(p["trusted"], p["proposed"], p["decision"], p["review"], p["review_node"],
                                 p["ev"].get("human_node")) or "review"
    trusted = {r[0]: (r[2] or r[1] or "review") if r[3] != "ambiguous" else "review" for r in conn.execute(
        "SELECT content_id, root_key, sub_key, status FROM hierarchy_results")}
    approaches = {"A existing classifier": trusted,
                  "B vision model only": {c: p["teacher"] or "review" for c, p in D.items()}}
    if "balanced" in props:
        approaches["C balanced hybrid"] = {c: eff(p) for c, p in props["balanced"].items()}
    approaches["D deep hybrid"] = {c: eff(p) for c, p in D.items()}
    ids = sorted(trusted)
    # ---------- distributions
    dist = {k: Counter(LD.root_of(v.get(c, "review")) or "review" for c in ids) for k, v in approaches.items()}
    dist_node = {k: Counter(v.get(c, "review") for c in ids) for k, v in approaches.items()}
    # ---------- independent evaluation (held-out, human labels only)
    hold = {int(c): json.loads(lj) for c, lj in conn.execute(
        "SELECT content_id, label_json FROM calibration_items WHERE split='holdout' AND status='confirmed' "
        "AND label_json IS NOT NULL")}
    hold_ids = [int(r[0]) for r in conn.execute("SELECT content_id FROM calibration_items WHERE split='holdout' "
                                                "ORDER BY position")]
    evaluation = {"sample": len(hold_ids), "labelled": len(hold)}
    if hold:
        for k, v in approaches.items():
            ans = {c: v.get(c, "review") for c in hold}
            answered = [c for c in hold if ans[c] != "review"]
            br = sum(LD.root_of(ans[c]) == LD.root_of(hold[c].get("node")) for c in answered)
            ex = sum(ans[c] == hold[c].get("node") for c in answered)
            evaluation[k] = {"answered": len(answered), "abstained": len(hold) - len(answered), "broad_correct": br,
                             "exact_correct": ex, "broad_accuracy_all": round(br / len(hold), 3)}
    # ---------- run facts
    facts = {}
    for label, rid in runs.items():
        r = HY.get_run(conn, rid) or {}
        pr, sm = r.get("progress") or {}, r.get("summary") or {}
        facts[label] = {"run": rid, "mode": r.get("mode"), "status": r.get("status"), "selected": pr.get("selected"),
                        "cached": pr.get("cached"), "analyzed": pr.get("analyzed"), "failures": pr.get("failures"),
                        "calls": pr.get("calls"), "images_per_minute": pr.get("images_per_minute"),
                        "runtime_s": sm.get("runtime_s"), "timings": sm.get("timings"),
                        "decisions": sm.get("decisions"), "proposed_changes": sm.get("proposed_changes"),
                        "peak": (sm.get("resources") or {}).get("peak"), "escalation": sm.get("escalation"),
                        "stop_reason": sm.get("stop_reason")}
    # ---------- sheets
    sheets = []
    by_node: dict[str, list[int]] = {}
    for c in ids:
        by_node.setdefault(approaches["D deep hybrid"].get(c, "review"), []).append(c)
    for node, members in sorted(by_node.items(), key=lambda kv: -len(kv[1])):
        items = [(c, [f"#{c} {D[c]['decision'] if c in D else ''}",
                      ((D.get(c) or {}).get("ev", {}).get("observations", {}).get("staged@th", {})
                       .get("visible_content") or "")[:30]]) for c in members[:48]]
        fn = f"contact/{re.sub(r'[^a-z0-9]+', '_', node)}.jpg"
        sheet(a.lib, thumbs, items, f"{folder(node)}  ({len(members)} images; first {len(items)})", out / fn)
        sheets.append((f"{name(node)} ({len(members)})", fn))
    changed = [c for c in ids if approaches["D deep hybrid"].get(c) != trusted.get(c)]
    for i in range(0, len(changed), 48):
        part = changed[i:i + 48]
        items = [(c, [f"#{c} {D[c]['decision']}", f"A: {name(trusted.get(c))}",
                      f"D: {name(approaches['D deep hybrid'].get(c))}"]) for c in part]
        fn = f"compare/changes_{i // 48 + 1}.jpg"
        sheet(a.lib, thumbs, items, f"Existing (A) vs deep hybrid (D): changes {i + 1}-{i + len(part)} of "
                                    f"{len(changed)}", out / fn)
        sheets.append((f"A vs D changes {i + 1}-{i + len(part)}", fn))
    unresolved = [c for c, p in D.items() if p["decision"] in ("unresolved", "blocked")]
    for i in range(0, len(unresolved), 48):
        part = unresolved[i:i + 48]
        items = [(c, [f"#{c} {D[c]['decision']}", f"now: {name(trusted.get(c))}",
                      f"VLM: {name(D[c]['ev'].get('candidate_node') or D[c]['teacher'])}"]) for c in part]
        fn = f"queue/unresolved_{i // 48 + 1}.jpg"
        sheet(a.lib, thumbs, items, f"Unresolved / blocked queue {i + 1}-{i + len(part)} of {len(unresolved)}",
              out / fn)
        sheets.append((f"Unresolved queue {i + 1}-{i + len(part)}", fn))
    if hold_ids:
        items = [(c, [f"#{c} (held out)", f"D: {name(approaches['D deep hybrid'].get(c))}"]) for c in hold_ids]
        sheet(a.lib, thumbs, items, f"Independent evaluation sample ({len(hold_ids)} images; label in Calibration)",
              out / "evaluation_sample.jpg")
        sheets.append(("Independent evaluation sample", "evaluation_sample.jpg"))
    # ---------- folder tree + filename previews
    tree = Counter(folder(approaches["D deep hybrid"].get(c, "review")) for c in ids)
    tree_before = Counter(folder(trusted.get(c, "review")) for c in ids)
    files = conn.execute("SELECT f.content_id, f.path, c.capture_time FROM files f JOIN contents c ON c.id=f.content_id "
                         "WHERE f.status NOT IN ('missing','error') ORDER BY f.path").fetchall()
    with (out / "filename_preview.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["content_id", "current_name", "proposed_folder", "proposed_name (preview only)"])
        for cid, path, ct in files:
            p = Path(path)
            node = approaches["D deep hybrid"].get(cid, "review")
            vis = ((D.get(cid) or {}).get("ev", {}).get("observations", {}).get("staged@th", {})
                   .get("visible_content") or "")
            date = (ct or "")[:10] or "undated"
            desc = slug(vis) or slug(name(node))
            w.writerow([cid, p.name, folder(node), f"{date}_{desc}_{p.stem}{p.suffix.lower()}"])
    extra = json.loads(a.extra.read_text()) if a.extra else {}
    stats = {"images": len(ids), "files": conn.execute("SELECT count(*) FROM files").fetchone()[0],
             "unique_contents": conn.execute("SELECT count(*) FROM contents").fetchone()[0],
             "duplicate_groups": dict(Counter(f"{k}/{s}" for k, s in conn.execute(
                 "SELECT kind, status FROM dup_groups"))),
             "capture_time": conn.execute("SELECT count(*) FROM contents WHERE capture_time IS NOT NULL").fetchone()[0],
             "camera": dict(Counter(m or "none" for (m,) in conn.execute("SELECT camera_model FROM contents"))
                            .most_common(6)),
             "distribution_broad": {k: dict(v.most_common()) for k, v in dist.items()},
             "distribution_node": {k: dict(v.most_common()) for k, v in dist_node.items()},
             "deep_vs_existing_changes": len(changed), "unresolved_or_blocked": len(unresolved),
             "transitions": dict(Counter(f"{trusted.get(c)} -> {approaches['D deep hybrid'].get(c)}"
                                         for c in changed).most_common(25)),
             "runs": facts, "independent_evaluation": evaluation, "folder_tree_after": dict(tree.most_common()),
             "folder_tree_before": dict(tree_before.most_common()), **extra}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    rows = "".join(f"<li><a href='{html.escape(fn)}'>{html.escape(t)}</a></li>" for t, fn in sheets)
    tree_rows = "".join(f"<tr><td>{html.escape(k)}</td><td>{tree_before.get(k, 0)}</td><td>{v}</td></tr>"
                        for k, v in sorted(tree.items()))
    (out / "index.html").write_text(
        "<!DOCTYPE html><meta charset='utf-8'><title>Hybrid analysis review</title>"
        "<body style='font-family:Segoe UI,Arial;max-width:1100px;margin:20px auto'>"
        f"<h1>{html.escape(a.lib.name)}: hybrid analysis review package</h1>"
        "<p>Preview only: no file is moved, renamed or modified; nothing is activated.</p>"
        f"<h2>Proposed folder tree (deep hybrid)</h2><table border=1 cellpadding=4><tr><th>Folder</th>"
        f"<th>Existing</th><th>Hybrid</th></tr>{tree_rows}</table>"
        f"<h2>Sheets</h2><ul>{rows}</ul><p><a href='filename_preview.csv'>Descriptive filename preview (CSV)</a> · "
        "<a href='stats.json'>Statistics (JSON)</a></p></body>", encoding="utf-8")
    print(json.dumps({k: stats[k] for k in ("images", "deep_vs_existing_changes", "unresolved_or_blocked",
                                             "independent_evaluation")}))


if __name__ == "__main__":
    main()
