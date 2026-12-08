"""Phase 1 teacher benchmark (v0.5.0). Read-only against an isolated library checkpoint.

  python tools/bench_teacher.py select  --lib <library dir> --out <bench dir> [--n 100]
  python tools/bench_teacher.py run     --lib <library dir> --out <bench dir> --backend qwen2b|florence|llamacpp
                                        [--verify] [--limit N]

Writes <out>/selection.json and <out>/<backend>.jsonl (+ <backend>.meta.json with timing and memory).
Images are the app-owned thumbnails; nothing leaves the machine and no source file is opened.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from imagevault.learning import data as LD  # noqa: E402
from imagevault.learning import teacher as T  # noqa: E402


def ro(lib: Path) -> sqlite3.Connection:
    return sqlite3.connect((lib / "imagevault.db").resolve().as_uri() + "?mode=ro", uri=True)


def select(lib: Path, out: Path, n: int) -> dict:
    conn = ro(lib)
    ids, emb = LD.embeddings(conn)
    prot = LD.protected_ids(conn, ids, emb)
    humans = [h.content_id for h in LD.human_labels(conn) if h.content_id not in prot]
    preds = LD.existing_predictions(conn)
    idx = {c: i for i, c in enumerate(ids)}
    pool = [c for c in ids if c not in prot and c not in set(humans)]
    chosen = list(humans)
    import numpy as np

    def pick(cands, k):
        if not cands or k <= 0:
            return []
        sub = np.stack([emb[idx[c]] for c in cands])
        seeds_vecs = np.stack([emb[idx[c]] for c in chosen])
        # farthest-from-chosen first
        d = 1 - (sub @ seeds_vecs.T).max(axis=1)
        order = []
        for _ in range(min(k, len(cands))):
            i = int(np.argmax(d))
            if d[i] <= 0:
                break
            order.append(cands[i])
            d = np.minimum(d, 1 - sub @ sub[i])
            d[i] = -1
        return order
    conflicts = [c for c in pool if preds.get(c, {}).get("person_conflict")]
    chosen += pick(conflicts, 12)
    review = [c for c in pool if preds.get(c, {}).get("status") == "ambiguous" and c not in chosen]
    chosen += pick(review, 12)
    rest = [c for c in pool if c not in chosen]
    chosen += pick(rest, n - len(chosen))
    sel = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "library": str(lib), "n": len(chosen),
           "human_learning": humans, "protected_excluded": len(prot),
           "strata": {"human": len(humans), "person_conflict": len([c for c in chosen if c in conflicts]),
                      "needs_review": len([c for c in chosen if preds.get(c, {}).get("status") == "ambiguous"])},
           "ids": chosen}
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(sel, indent=1))
    return sel


# ----------------------------------------------------------------------------- Florence-2 (captions only)
_FLORENCE_RULES = [
    ("screens", r"screenshot|screen shot|web ?page|website|user interface|computer screen|software|app interface|menu"),
    ("documents", r"\bdocument|page of|book page|paragraph|\bform\b|diagram|schematic|printed text"),
    ("graphics_marketing", r"\blogo|banner|advertisement|\bposter|flyer|promotional"),
    ("art", r"cartoon|illustration|drawing|painting|clip ?art|emoji|silhouette|outline|sketch|stencil"),
    ("renders", r"\b3d\b|render|cad\b|wireframe"),
    ("textures", r"texture|close[- ]up of (?:a |the )?(?:fabric|cloth)|pattern of|background of"),
    ("_garment", r"t-shirt|shirt|dress|hoodie|tank top|garment|clothing|jacket|sweater|skirt|pants|leggings"),
    ("personal", r"\bman\b|\bwoman\b|people|person|\bgirl\b|\bboy\b|child|baby|selfie|family|group of"),
    ("vehicles", r"\bcar\b|truck|motorcycle|vehicle|\bbus\b|boat|airplane"),
    ("animals", r"\bdog\b|\bcat\b|bird|animal|horse|puppy|kitten"),
    ("food", r"\bfood|plate of|meal|drink|cake|pizza|sandwich|coffee"),
    ("technology", r"circuit|computer|laptop|electronic|phone|keyboard|monitor|cable"),
    ("nature", r"\btree|flower|mountain|\bsky\b|forest|beach|landscape|garden|grass"),
    ("travel", r"street|building|city|town|bridge|church|landmark"),
]
_PERSON = re.compile(r"\bman\b|\bwoman\b|person|\bgirl\b|\bboy\b|model|people|wearing", re.I)


def florence_label(caption: str) -> dict:
    c = caption.lower()
    broad = "products"
    for dom, pat in _FLORENCE_RULES:
        if re.search(pat, c):
            broad = ("people_apparel" if _PERSON.search(c) else "garment_products") if dom == "_garment" else dom
            break
    return {"broad_domain": broad, "specific_category": None, "destination": broad, "confidence": "low",
            "attributes": {"person_presence": "single" if _PERSON.search(c) else "none"},
            "visible_content": caption[:400], "evidence": [], "uncertain_fields": [], "not_applicable_fields": [],
            "alternatives": [], "garment_type": None, "_mapping": "keyword rules over the caption"}


class FlorenceBackend(T.TeacherBackend):
    name = "florence"

    def __init__(self, model_id="florence-community/Florence-2-base"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        from imagevault.naming.describe import CAPTION_REVISION
        self.model_id, self.torch = model_id, torch
        rev = CAPTION_REVISION if model_id.endswith("base") else None
        self.proc = AutoProcessor.from_pretrained(model_id, revision=rev)
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, revision=rev, dtype=torch.float16).cuda().eval()

    def classify(self, image: bytes) -> T.TeacherResult:
        import io
        from PIL import Image
        t0 = time.perf_counter()
        img = Image.open(io.BytesIO(image)).convert("RGB")
        task = "<MORE_DETAILED_CAPTION>"
        inputs = self.proc(text=task, images=img, return_tensors="pt").to("cuda", self.torch.float16)
        with self.torch.inference_mode():
            ids = self.model.generate(**inputs, max_new_tokens=128, num_beams=3, do_sample=False)
        cap = self.proc.batch_decode(ids, skip_special_tokens=True)[0].strip()
        return T.TeacherResult(True, florence_label(cap), cap, None, time.perf_counter() - t0)


def make_backend(name: str, models_dir: Path):
    import os
    os.environ.setdefault("HF_HOME", str(models_dir / "hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if name == "qwen2b":
        return T.TransformersQwenBackend("Qwen/Qwen3-VL-2B-Instruct")
    if name == "qwen4b":   # official weights, int8 weight-only in-process (isolated cache under data-dev/teacher)
        return T.TransformersQwenBackend("Qwen/Qwen3-VL-4B-Instruct", int8=True,
                                         cache_dir=str(ROOT / "data-dev" / "teacher" / "hf" / "hub"))
    if name == "florence":
        return FlorenceBackend()
    if name == "llamacpp":
        return T.LlamaCppBackend()
    raise SystemExit(f"unknown backend {name}")


def gpu_used_mb() -> float | None:
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        return pynvml.nvmlDeviceGetMemoryInfo(h).used / 2**20
    except Exception:  # noqa: BLE001
        return None


def run(lib: Path, out: Path, backend_name: str, models_dir: Path, verify: bool, limit: int | None,
        batch: int = 8) -> None:
    import psutil
    sel = json.loads((out / "selection.json").read_text())
    ids = sel["ids"][:limit] if limit else sel["ids"]
    conn = ro(lib)
    paths = LD.thumb_paths(conn, lib, ids)
    preds = LD.existing_predictions(conn, ids)
    base_gpu = gpu_used_mb()
    t_load = time.perf_counter()
    be = make_backend(backend_name, models_dir)
    load_s = time.perf_counter() - t_load
    try:
        import torch
        torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        torch = None
    proc = psutil.Process()
    rss_peak, gpu_peak = proc.memory_info().rss, gpu_used_mb() or 0
    done = set()
    dst = out / f"{backend_name}.jsonl"
    if dst.exists():
        done = {json.loads(line)["content_id"] for line in dst.read_text().splitlines() if line.strip()}
    t0 = time.perf_counter()
    todo = [c for c in ids if c not in done and c in paths]
    with dst.open("a", encoding="utf-8") as f:
      for b0 in range(0, len(todo), batch):
        chunk = todo[b0:b0 + batch]
        imgs = [T.thumb_jpeg(Path(paths[c])) for c in chunk]
        results = be.classify_many(imgs)
        for k, (cid, img, res) in enumerate(zip(chunk, imgs, results)):
            n = b0 + k
            rec = {"content_id": cid, "ok": res.ok, "error": res.error, "seconds": round(res.seconds, 3),
                   "repaired": res.repaired, "label": res.label, "raw": res.raw[:1500]}
            if verify and res.ok and backend_name != "florence":
                p = preds.get(cid, {})
                if p.get("node") and p["node"] != "review" and LD.root_of(p["node"]) != res.label["broad_domain"]:
                    t1 = time.perf_counter()
                    rec["verify_pair"] = T.verify_pair(be, img, res.label["destination"], p["node"])
                    rec["verify_pair"]["seconds"] = round(time.perf_counter() - t1, 3)
                if (p.get("people_count") or 0) > 0 or p.get("person_conflict"):
                    t1 = time.perf_counter()
                    rec["verify_person"] = T.verify_person(be, img)
                    rec["verify_person"]["seconds"] = round(time.perf_counter() - t1, 3)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            rss_peak = max(rss_peak, proc.memory_info().rss)
            gpu_peak = max(gpu_peak, gpu_used_mb() or 0)
            print(f"[{n + 1}/{len(ids)}] #{cid} ok={res.ok} {res.seconds:.2f}s "
                  f"{(res.label or {}).get('destination')}", flush=True)
    meta = {"backend": backend_name, "model": be.model_id, "prompt_version": T.PROMPT_VERSION,
            "load_seconds": round(load_s, 1), "run_seconds": round(time.perf_counter() - t0, 1),
            "images": len(ids), "rss_peak_mb": round(rss_peak / 2**20), "gpu_baseline_mb": base_gpu,
            "gpu_peak_used_mb": gpu_peak,
            "torch_peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20) if torch else None}
    (out / f"{backend_name}.meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
    be.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["select", "run"])
    ap.add_argument("--lib", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--backend", default="qwen2b")
    ap.add_argument("--models", type=Path, default=ROOT.parent / "ImageVault-AI" / "data" / "models")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--batch", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "select":
        s = select(a.lib, a.out, a.n)
        print(json.dumps({k: v for k, v in s.items() if k != "ids"}, indent=1))
    else:
        run(a.lib, a.out, a.backend, a.models, a.verify, a.limit, a.batch)
