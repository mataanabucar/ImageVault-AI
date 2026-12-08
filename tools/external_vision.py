"""Phase 1 external vision workflow CLI (see backend/imagevault/ai/external.py).

  python tools/external_vision.py --lib <library dir> prepare [--first 40] [--size 40] [--exclude 12,40]
  python tools/external_vision.py --lib <dir> status
  python tools/external_vision.py --lib <dir> batch N --provider anthropic --model claude-opus-5-5
  python tools/external_vision.py --lib <dir> import
  python tools/external_vision.py --lib <dir> usage N --tokens T --seconds S --images K [--note ...]
  python tools/external_vision.py --lib <dir> screen        # local-only HTML sheet of what would be sent
  python tools/external_vision.py --lib <dir> categories    # proposed category/subcategory counts
  python tools/external_vision.py --lib <dir> assign        # apply taxonomy.json
  python tools/external_vision.py --lib <dir> preview       # local HTML preview of the proposed organization
  python tools/external_vision.py --lib <dir> regenerate [--dest D:/Organized]   # assign + fresh dry-run plan

Writes only inside the library data dir. Sources are opened read-only. Nothing is sent anywhere by this tool.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from imagevault.ai import external as X  # noqa: E402
from imagevault.db.database import connect, init_db  # noqa: E402


def _conn(lib: Path):
    db = lib / "imagevault.db"
    init_db(db)
    return connect(db)


def _thumb(lib: Path, out_dir: Path, rel: str | None) -> str:
    if not rel:
        return ""
    import os
    return Path(os.path.relpath(lib / rel, out_dir)).as_posix()


def screen(lib: Path, conn) -> Path:
    """Local review sheet of the images that would be transmitted, with locally detected privacy signals."""
    man = X.load_manifest(lib)
    out_dir = X.work_dir(lib) / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {r["id"]: r for r in conn.execute(
        """SELECT c.id, c.thumb_path, c.people_count, c.face_count, h.root_key, h.sub_key,
                  (SELECT substr(text,1,120) FROM content_text t WHERE t.content_id=c.id AND t.kind='ocr' LIMIT 1) ocr
           FROM contents c LEFT JOIN hierarchy_results h ON h.content_id=c.id""")}
    by_batch = defaultdict(list)
    for it in man["items"].values():
        by_batch[it["batch"] or 0].append(it)
    parts = ["<html><head><meta charset=utf-8><title>External analysis scope</title><style>"
             "body{font:13px system-ui;margin:16px}figure{display:inline-block;width:150px;margin:4px;"
             "vertical-align:top}img{width:150px;height:150px;object-fit:cover}figcaption{font-size:11px}"
             ".flag{color:#b00}</style></head><body><h1>Images that would be sent (reduced, EXIF-stripped)</h1>"]
    for b in sorted(by_batch):
        its = sorted(by_batch[b], key=lambda v: v["content_id"])
        title = "Excluded (not sent)" if b == 0 else f"Batch {b}"
        parts.append(f"<h2>{title} — {len(its)}</h2>")
        for it in its:
            r = rows.get(it["content_id"])
            flags = []
            if r and (r["people_count"] or 0) > 0:
                flags.append(f"people:{r['people_count']}")
            if r and r["ocr"]:
                flags.append("text")
            if r and r["root_key"] in ("documents", "screens"):
                flags.append(r["root_key"])
            src = _thumb(lib, out_dir, r["thumb_path"] if r else None)
            parts.append(f"<figure><img loading=lazy src='{html.escape(src)}'><figcaption>#{it['content_id']} "
                         f"<span class=flag>{html.escape(' '.join(flags))}</span>"
                         f"{'<br>' + html.escape(it.get('reason', '')) if it['status'] == 'excluded' else ''}"
                         f"</figcaption></figure>")
    path = out_dir / "scope.html"
    path.write_text("".join(parts) + "</body></html>", encoding="utf-8")
    return path


def categories(conn) -> dict:
    c = Counter()
    for cat, sub in conn.execute("SELECT category, subcategory FROM external_analyses"):
        c[f"{cat}|{sub or ''}"] += 1
    return dict(sorted(c.items()))


def preview(lib: Path, conn) -> Path:
    """Local HTML: folder tree with counts, thumbnails + proposed filenames, grouped exceptions, duplicates."""
    tax = json.loads((X.work_dir(lib) / "taxonomy.json").read_text(encoding="utf-8"))
    tax["version"] = X.active_version(conn) or tax["version"]
    out_dir = X.work_dir(lib) / "preview"
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = X.latest(conn)
    rows = conn.execute("""SELECT a.content_id, a.folder, a.status, a.reason, a.file_stem, c.thumb_path, c.format
                           FROM external_assignments a JOIN contents c ON c.id=a.content_id
                           WHERE a.taxonomy_version=? ORDER BY a.folder, a.file_stem""", (tax["version"],)).fetchall()
    dups = defaultdict(list)
    for gid, cid, role, kind, st in conn.execute("""SELECT m.group_id, m.content_id, m.role, g.kind, g.status
                                                    FROM dup_members m JOIN dup_groups g ON g.id=m.group_id"""):
        dups[cid].append(f"dup group {gid} ({kind}, {st}): {role}")
    folders = defaultdict(list)
    exceptions = defaultdict(list)
    for r in rows:
        if r["status"] == "assigned":
            folders[r["folder"]].append(r)
        else:
            key = r["reason"].split(":")[0].split("|")[0].strip()
            exceptions[key].append(r)
    tree = Counter()
    for f, items in folders.items():
        p = f.split("/")
        for i in range(1, len(p) + 1):
            tree["/".join(p[:i])] += len(items)
    css = ("body{font:13px system-ui;margin:16px;max-width:1500px}figure{display:inline-block;width:170px;"
           "margin:4px;vertical-align:top}img{width:170px;height:170px;object-fit:cover;border-radius:4px}"
           "figcaption{font-size:11px;word-break:break-all}details{margin:6px 0}summary{cursor:pointer;"
           "font-weight:600}.tree{font-family:monospace;white-space:pre}.muted{color:#777}.dup{color:#a50}")

    def fig(r):
        rec = recs.get(r["content_id"], {})
        ext = ".jpg" if r["format"] == "jpeg" else f".{r['format']}"
        name = (r["file_stem"] + ext) if r["file_stem"] else "(original name kept)"
        tip = html.escape(rec.get("description", ""))
        d = "".join(f"<br><span class=dup>{html.escape(x)}</span>" for x in dups.get(r["content_id"], []))
        alt = "; ".join(f"{a['category']}/{a.get('subcategory') or '-'}" for a in rec.get("alternatives", []))
        extra = f"<br><span class=muted>{html.escape(r['reason'])}</span>" if r["status"] != "assigned" else ""
        extra += f"<br><span class=muted>alt: {html.escape(alt)}</span>" if alt and r["status"] != "assigned" else ""
        src = html.escape(_thumb(lib, out_dir, r["thumb_path"]))
        return (f"<figure title='{tip}'><img loading=lazy src='{src}'><figcaption>#{r['content_id']} "
                f"{html.escape(name)}{d}{extra}</figcaption></figure>")

    parts = [f"<html><head><meta charset=utf-8><title>Proposed organization {tax['version']}</title>"
             f"<style>{css}</style></head><body><h1>Proposed organization — {tax['version']}</h1>"
             f"<p>{sum(len(v) for v in folders.values())} assigned, "
             f"{sum(len(v) for v in exceptions.values())} exceptions. Proposal only: nothing has been copied, "
             f"renamed or moved.</p><h2>Folder tree</h2><div class=tree>"]
    for path in sorted(tree):
        depth = path.count("/")
        parts.append(html.escape("    " * depth + path.split("/")[-1]) + f"  ({tree[path]})\n")
    parts.append("</div><h2>Exceptions (grouped)</h2>")
    for key in sorted(exceptions, key=lambda k: -len(exceptions[k])):
        parts.append(f"<details open><summary>{html.escape(key)} — {len(exceptions[key])}</summary>")
        parts += [fig(r) for r in exceptions[key]]
        parts.append("</details>")
    parts.append("<h2>Folders</h2>")
    for f in sorted(folders):
        parts.append(f"<details><summary>{html.escape(f)} — {len(folders[f])}</summary>")
        parts += [fig(r) for r in folders[f]]
        parts.append("</details>")
    path = out_dir / "organization.html"
    path.write_text("".join(parts) + "</body></html>", encoding="utf-8")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, required=True)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--first", type=int, default=40)
    p.add_argument("--size", type=int, default=40)
    p.add_argument("--exclude", default="", help="comma-separated content ids to keep private (never sent)")
    p.add_argument("--include-protected", action="store_true")
    sub.add_parser("status")
    b = sub.add_parser("batch")
    b.add_argument("n", type=int)
    b.add_argument("--provider", required=True)
    b.add_argument("--model", required=True)
    sub.add_parser("import")
    u = sub.add_parser("usage")
    u.add_argument("n", type=int)
    u.add_argument("--tokens", type=int)
    u.add_argument("--seconds", type=float)
    u.add_argument("--images", type=int)
    u.add_argument("--tool-calls", type=int)
    u.add_argument("--note", default="")
    sub.add_parser("screen")
    sub.add_parser("categories")
    sub.add_parser("assign")
    sub.add_parser("preview")
    r = sub.add_parser("regenerate")
    r.add_argument("--dest", help="destination root for the dry-run copy plan (default: the last plan's)")
    a = ap.parse_args()
    conn = _conn(a.lib)
    if a.cmd == "prepare":
        ex = {int(x): "private" for x in a.exclude.split(",") if x.strip()}
        out = X.prepare(conn, a.lib, first_batch=a.first, batch_size=a.size, exclude=ex,
                        include_protected=a.include_protected)
    elif a.cmd == "status":
        out = X.status(a.lib)
    elif a.cmd == "batch":
        out = X.write_batch(a.lib, a.n, provider=a.provider, model=a.model)
        out = {k: v for k, v in out.items() if k != "items"} | {"items": len(out["items"])}
    elif a.cmd == "import":
        out = X.import_results(conn, a.lib)
    elif a.cmd == "usage":
        X.log_usage(a.lib, a.n, tokens=a.tokens, seconds=a.seconds, images=a.images, tool_calls=a.tool_calls,
                    note=a.note)
        out = {"logged": a.n}
    elif a.cmd == "screen":
        out = {"sheet": str(screen(a.lib, conn))}
    elif a.cmd == "categories":
        out = categories(conn)
    elif a.cmd == "assign":
        out = X.assign(conn, a.lib)
    elif a.cmd == "regenerate":
        from imagevault.config import Settings
        app = a.lib.parent.parent if a.lib.parent.name == "libraries" else a.lib
        out = X.regenerate(conn, a.lib, Settings(data_dir=a.lib, app_dir=app), dest_root=a.dest)
    else:
        out = {"preview": str(preview(a.lib, conn))}
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
