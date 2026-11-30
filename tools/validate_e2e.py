"""End-to-end validation against a running backend and a synthetic library (never real folders).

Usage: python tools/validate_e2e.py BASE_URL WORK_DIR
  WORK_DIR must be empty/new; the script generates WORK_DIR/lib (sources) and WORK_DIR/dest.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import http.cookiejar

# keep cookies like a browser (export execution requires the export-session cookie)
urllib.request.install_opener(urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())))

BASE, WORK = sys.argv[1].rstrip("/") + "/api", os.path.abspath(sys.argv[2])
os.makedirs(WORK, exist_ok=True)
WORK = os.path.realpath(WORK)  # long path form (backend normalizes 8.3 short names)
LIB, DEST = os.path.join(WORK, "lib"), os.path.join(WORK, "dest")
results: list[tuple[str, bool, str]] = []


def call(method, path, body=None):
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"null")


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail else ""))


def snapshot(root):
    snap = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            st = os.stat(p)
            snap[os.path.relpath(p, root)] = (hashlib.blake2b(open(p, "rb").read()).hexdigest(), st.st_mtime_ns, st.st_size)
    return snap


def wait_jobs(timeout=900):
    t = time.time()
    while time.time() - t < timeout:
        _, jobs = call("GET", "/jobs?limit=50")
        if not any(j["state"] in ("queued", "running", "cancelling") for j in jobs):
            return jobs
        time.sleep(1.5)
    raise TimeoutError("jobs did not finish")


def rel(p):
    return os.path.relpath(p, LIB).replace("\\", "/")


def main():
    subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "make_fixtures.py"), LIB], check=True)
    exp = json.load(open(os.path.join(LIB, "expected.json")))
    os.makedirs(DEST)
    shutil.copy2(os.path.join(LIB, "dest_conflicts", "original.jpg"), os.path.join(DEST, "original.jpg"))  # collides with exported name
    before = snapshot(LIB)
    dest_before = snapshot(DEST)

    # --- folder sources + overlap protection (R-A10..R-A13)
    pics, sub = os.path.join(LIB, "Pictures"), os.path.join(LIB, "Pictures", "nested-not-real")
    _, r1 = call("POST", "/sources/batch", {"paths": [pics]})
    check("add source folder", len(r1["added"]) == 1, pics)
    os.makedirs(sub, exist_ok=True)  # created only to test overlap; removed before snapshot compare
    _, r2 = call("POST", "/sources/batch", {"paths": [sub]})
    check("reject folder inside existing source", not r2["added"] and r2["rejected"], json.dumps(r2["rejected"])[:120])
    os.rmdir(sub)
    _, r3 = call("POST", "/sources/batch", {"paths": ["C:\\"]})
    check("drive root requires confirmation", not r3["added"] and r3["rejected"], json.dumps(r3["rejected"])[:120])
    _, r4 = call("POST", "/sources/batch", {"paths": [LIB]})
    check("parent folder absorbs child source", len(r4["added"]) == 1 and len(r4["absorbed"]) == 1, json.dumps(r4["absorbed"]))
    _, srcs = call("GET", "/sources")
    check("exactly one source after absorb", len(srcs) == 1 and srcs[0]["path"].lower() == LIB.lower(),
          f"{srcs[0].get('drive_letter')} {srcs[0].get('volume_label')} {srcs[0].get('drive_type')}")
    s, ov = call("POST", "/overrides", {"path": os.path.join(LIB, "Artwork"), "action": "exclude", "note": "e2e"})
    check("exclude nested folder override", s == 200, ov.get("path", "") if isinstance(ov, dict) else str(ov))

    # --- scan + dedup
    _, job = call("POST", "/scan", {"mode": "full", "run_dedup": True})
    t0 = time.time()
    jobs = wait_jobs()
    scan = next(j for j in jobs if j["id"] == job["id"])
    check("scan job completed", scan["state"] == "completed", f"{scan['progress_done']} items, {time.time() - t0:.1f}s, errors={scan['error_count']}")
    _, st = call("GET", "/stats")
    print("stats:", json.dumps(st))

    _, page = call("POST", "/images/query", {"include_excluded": True, "limit": 1000, "origin": ["user", "uncertain", "unknown", "system"]})
    files = {}
    for it in page["items"]:
        _, d = call("GET", f"/contents/{it['content_id']}")
        for f in d["files"]:
            files[rel(f["path"])] = (it["content_id"], f, d)
    seen = set(files)
    for p in exp["excluded_paths"]:
        if p.startswith("dest_conflicts"):
            continue
        hit = files.get(p)
        check(f"system asset excluded: {p}", hit is None or hit[1]["excluded"], "pruned" if hit is None else hit[1]["exclusion_rule"] or "")
    art = [p for p in seen if p.startswith("Artwork/")]
    check("nested folder exclusion applied", art == [] or all(files[p][1]["excluded"] for p in art), f"{len(art)} files under Artwork indexed")
    tg = [p for p in seen if "Telegram" in p]
    check("AppData user image kept (not excluded)", tg and not files[tg[0]][1]["excluded"], tg[0] if tg else "missing")
    for p in exp["corrupt_paths"]:
        h = files.get(p)
        check(f"corrupt handled: {p}", h and h[2]["decode_status"] in ("corrupt", "error"), h[2]["decode_status"] if h else "missing")
    mm = files.get(exp["extension_mismatch"])
    check("wrong extension detected", mm and mm[1]["ext_mismatch"], (mm[1]["detected_format"] if mm else "missing"))

    # exact group
    eg = {files[p][0] for p in exp["exact_groups"][0] if p in files}
    check("byte-identical copies share one content", len(eg) == 1, f"{len(exp['exact_groups'][0])} files")
    orig_cid = files[exp["recommended_original"]][0]

    _, groups = call("GET", "/duplicates/groups?limit=200")
    visual = []
    for g in groups["items"]:
        _, gd = call("GET", f"/duplicates/groups/{g['id']}")
        if gd["kind"] == "visual":
            visual.append(gd)
    grp = next((g for g in visual if any(m["content_id"] == orig_cid for m in g["members"])), None)
    check("original's visual group exists", grp is not None)
    if grp:
        roles = {m["content_id"]: m for m in grp["members"]}
        for p, relation in exp["duplicates"].items():
            cid = files[p][0]
            m = roles.get(cid)
            check(f"duplicate grouped: {p} ({relation})", m is not None and m["role"] in ("duplicate", "keep"),
                  f"{m['relation']}/{m['role']}" if m else "not in group")
        for p, relation in exp["variants"].items():
            cid = files[p][0]
            m = roles.get(cid)
            check(f"variant preserved: {p}", m is None or m["role"] in ("variant", "keep", "candidate"),
                  f"{m['relation']}/{m['role']}" if m else "separate")
        check("recommended = true original (not upscaled/largest)", grp["recommended_content_id"] == orig_cid and grp["status"] == "confirmed",
              "; ".join(grp["recommendation"].get("reasons", [])[:2]))
    b1, b2 = (files[p][0] for p in exp["burst"])
    same = any({b1, b2} <= {m["content_id"] for m in g["members"] if m["role"] == "duplicate" or m["role"] == "keep"} and g["status"] == "confirmed" for g in visual)
    check("burst shots not merged as duplicates", not same)
    rj = [files[p][0] for p in exp["raw_jpeg"] if p in files]
    rj_dup = any(set(rj) <= {m["content_id"] for m in g["members"] if m["role"] == "duplicate"} for g in visual)
    check("RAW/JPEG pair not marked duplicate", not rj_dup, f"{len(rj)} indexed")

    # --- GPU AI
    _, aj = call("POST", "/ai/run", {"recompute": True, "faces": True})
    t0 = time.time()
    jobs = wait_jobs()
    a = next(j for j in jobs if j["id"] == aj["id"])
    _, ais = call("GET", "/ai/status")
    check("AI job completed on CUDA", a["state"] == "completed" and ais["device"] == "cuda" and ais["embedded"] > 0,
          f"embedded={ais['embedded']} fp16={ais['fp16']} {time.time() - t0:.1f}s")
    _, cats = call("GET", "/categories")
    check("categories assigned", any(c["image_count"] and c["kind"] == "builtin" for c in cats),
          ", ".join(f"{c['name']}={c['image_count']}" for c in cats if c["image_count"]))
    _, sem = call("POST", "/search/semantic", {"query": "a logo on a plain background", "limit": 5})
    top = [rel(i["path"]) for i in sem["items"][:3]]
    check("semantic search returns ranked results", sem["items"] and sem["items"][0].get("semantic_score") is not None, str(top))

    # --- export: dry-run then copy (copy-only, checksum verified, no overwrite)
    _, plan = call("POST", "/exports/plan", {"dest_root": DEST, "layout": "custom", "template": "{name}", "dry_run": True})
    check("dry-run plan created", plan.get("state") == "planned" and plan["files_planned"] > 0,
          f"{plan.get('files_planned')} files, conflicts={plan.get('conflicts')}")
    check("dry-run wrote nothing to destination", snapshot(DEST) == dest_before)
    s, bad = call("POST", "/exports/plan", {"dest_root": os.path.join(LIB, "Exports"), "layout": "date", "dry_run": True})
    check("destination inside source rejected", s >= 400, str(bad)[:100])
    # Review-first policy (R-C5): before review, visual duplicates are all kept in the plan.
    dup_names = {os.path.basename(p).lower() for p in exp["duplicates"]}
    _, pre_items = call("GET", f"/exports/{plan['id']}/items?limit=1000")
    planned_pre = {os.path.basename(i["src_path"]).lower() for i in pre_items["items"] if i["status"] == "planned"}
    check("unreviewed visual duplicates kept in plan", dup_names <= planned_pre, f"{len(dup_names & planned_pre)}/{len(dup_names)}")
    if grp:
        s_acc, _ = call("POST", f"/duplicates/groups/{grp['id']}/decision", {"action": "accept"})
        check("accept recommendation (user review)", s_acc == 200)
    _, plan2 = call("POST", "/exports/plan", {"dest_root": DEST, "layout": "custom", "template": "{name}", "dry_run": False})
    s_ex, ej = call("POST", f"/exports/{plan2['id']}/execute")
    check("export execute accepted (session cookie)", s_ex == 200, str(ej)[:100])
    wait_jobs()
    _, ex = call("GET", f"/exports/{plan2['id']}")
    check("export copied + verified", ex["state"] == "completed" and ex["files_verified"] == ex["files_planned"] and ex["errors"] == 0,
          f"planned={ex['files_planned']} copied={ex['files_copied']} verified={ex['files_verified']} conflicts={ex['conflicts']}")
    check("pre-existing colliding destination file untouched", snapshot(DEST)["original.jpg"] == dest_before["original.jpg"])
    _, items = call("GET", f"/exports/{plan2['id']}/items?limit=1000")
    bad_hash = 0
    import blake3
    for it in items["items"]:
        if it["status"] == "verified":
            if blake3.blake3(open(it["dest_path"], "rb").read()).digest() != blake3.blake3(open(it["src_path"], "rb").read()).digest():
                bad_hash += 1
    check("independent BLAKE3 re-check of copies", bad_hash == 0, f"{len(items['items'])} items")
    check("export manifest written", ex.get("manifest_path") and os.path.exists(ex["manifest_path"]), ex.get("manifest_path") or "")
    orig_item = next((i for i in items["items"] if rel(i["src_path"]) in exp["exact_groups"][0]), None)
    check("collision-safe name chosen for original", orig_item and os.path.basename(orig_item["dest_path"]).lower() != "original.jpg",
          os.path.basename(orig_item["dest_path"]) if orig_item else "original not exported")
    exported_names = {os.path.basename(i["dest_path"]).lower() for i in items["items"]}
    check("after review: one copy per duplicate group", not (dup_names & exported_names), f"exported {len(exported_names)} files")

    # --- sources untouched (S-1, S-4, S-5)
    after = snapshot(LIB)
    check("ALL source files byte- and mtime-identical", after == before, f"{len(before)} files")

    fails = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(fails)}/{len(results)} checks passed")
    json.dump([{"check": n, "ok": o, "detail": d} for n, o, d in results], open(os.path.join(WORK, "e2e_results.json"), "w"), indent=1)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
