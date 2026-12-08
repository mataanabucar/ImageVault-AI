"""Teacher methodology study on the protected development benchmark (same 100 images as bench_teacher.py).

  python tools/teacher_methods.py --lib <library dir> --out <bench dir> --methods single staged ... [--hires]
         [--url http://127.0.0.1:8791] [--workers 4]

Writes <out>/m-<method>.jsonl in the bench_teacher record format (content_id, ok, label, seconds,
verify_pair?, verify_person?, trace) so tools/analyze_teacher.py can score it. --hires re-runs ``single`` at
1024 px from the original file, read-only, for difficult images only (teacher/trusted disagreement or
trusted abstention); cloud-only files are skipped, never hydrated.
"""
from __future__ import annotations

import argparse
import io
import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from imagevault.learning import acceptance as A  # noqa: E402
from imagevault.learning import data as LD  # noqa: E402
from imagevault.learning import methods as M  # noqa: E402
from imagevault.learning import teacher as T  # noqa: E402


def original_jpeg(conn, cid: int, max_side: int = 1024) -> tuple[bytes | None, str]:
    """Largest local original, opened through the safety layer (read-only; cloud-only files refused)."""
    from PIL import Image
    from imagevault import safety
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except Exception:  # noqa: BLE001
        pass
    for (path,) in conn.execute("SELECT path FROM files WHERE content_id=? AND status<>'missing' ORDER BY size DESC",
                                (cid,)):
        try:
            with safety.open_source_readonly(path) as fh:
                data = fh.read()
            with Image.open(io.BytesIO(data)) as im:
                im = im.convert("RGB")
                im.thumbnail((max_side, max_side))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=92)
                return buf.getvalue(), "original"
        except Exception as e:  # noqa: BLE001  (cloud-only, unreadable, unsupported)
            reason = type(e).__name__
            continue
    return None, locals().get("reason", "no file")


def run(lib: Path, out: Path, methods: list[str], url: str, workers: int, hires: bool, limit: int | None):
    sel = json.loads((out / "selection.json").read_text())["ids"][:limit]
    conn = sqlite3.connect((lib / "imagevault.db").resolve().as_uri() + "?mode=ro", uri=True,
                           check_same_thread=False)
    paths = LD.thumb_paths(conn, lib, sel)
    preds = LD.existing_predictions(conn, sel)
    lock = threading.Lock()
    for method in methods:
        name = f"m-{method}" + ("-hires" if hires else "")
        dst = out / f"{name}.jsonl"
        done = set()
        if dst.exists():
            done = {json.loads(x)["content_id"] for x in dst.read_text().splitlines() if x.strip()}
        todo = [c for c in sel if c not in done and c in paths]
        if hires:
            base = {json.loads(x)["content_id"]: json.loads(x) for x in (out / "m-single.jsonl").read_text().splitlines()}
            todo = [c for c in todo if c in base and base[c]["ok"] and (
                not preds[c]["root"] or preds[c]["root"] != base[c]["label"]["broad_domain"])]
        local = threading.local()

        def backend():
            if not hasattr(local, "be"):
                local.be = T.LlamaCppBackend(url, timeout=300)
            return local.be

        def one(cid):
            be = backend()
            img = T.thumb_jpeg(Path(paths[cid]))
            src = "thumbnail"
            if hires:
                with lock:
                    hi, src = original_jpeg(conn, cid)
                if hi is None:
                    return {"content_id": cid, "ok": False, "error": f"no local original ({src})", "seconds": 0}
                img = hi
            t0 = time.perf_counter()
            fn = M.METHODS["single" if hires else method]
            try:
                lab, trace = fn(be, img, evidence=preds.get(cid))
            except Exception as e:  # noqa: BLE001
                return {"content_id": cid, "ok": False, "error": str(e)[:200], "seconds": time.perf_counter() - t0}
            sec = time.perf_counter() - t0
            rec = {"content_id": cid, "ok": lab is not None, "label": lab, "seconds": round(sec, 3),
                   "trace": trace, "image": src, "method": method, "methods_version": M.METHODS_VERSION,
                   "prompt_version": T.PROMPT_VERSION}
            if lab:
                p = preds.get(cid, {})
                other = p.get("node") if p.get("root") else p.get("root_candidate")
                if other and other != "review" and other.split("/")[0] != lab["broad_domain"]:
                    t1 = time.perf_counter()
                    rec["verify_pair"] = T.verify_pair(be, img, lab["destination"], other)
                    rec["verify_pair"]["seconds"] = round(time.perf_counter() - t1, 3)
                if A.checks_needed(lab, p)["person"]:
                    rec["verify_person"] = T.verify_person(be, img)
            return rec

        t0 = time.time()
        n = 0
        with dst.open("a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
            for rec in ex.map(one, todo):
                with lock:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                n += 1
                if n % 10 == 0:
                    print(f"{name}: {n}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
        meta = {"backend": "llama.cpp", "method": method, "hires": hires, "model": "Qwen3-VL-4B-Instruct-Q4_K_M",
                "images": len(todo), "run_seconds": round(time.time() - t0, 1), "workers": workers,
                "methods_version": M.METHODS_VERSION}
        (out / f"{name}.meta.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--methods", nargs="+", default=["single"])
    ap.add_argument("--url", default="http://127.0.0.1:8791")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hires", action="store_true")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    run(a.lib, a.out, a.methods, a.url, a.workers, a.hires, a.limit)
