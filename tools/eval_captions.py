"""Caption model comparison on COCO val2017 images with human reference captions (local only).

  python tools/eval_captions.py EVALSET_DIR COCO_DIR [--n 200] [--models base,base-greedy,large,qwen]

Metrics per model: object recall (COCO objects present in the image that the caption names), hallucinated
objects (COCO object names in the caption that are not in the image, per caption), SigLIP text similarity to
the closest human reference caption, images/s, peak VRAM, load time.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
SYNONYMS = {"person": ["person", "people", "man", "men", "woman", "women", "boy", "girl", "child", "children", "player", "kid"],
            "dining table": ["table"], "cell phone": ["phone"], "tv": ["tv", "television"], "couch": ["couch", "sofa"],
            "motorcycle": ["motorcycle", "motorbike"], "airplane": ["airplane", "plane", "jet"], "bicycle": ["bicycle", "bike"],
            "potted plant": ["plant"], "sports ball": ["ball"], "hot dog": ["hot dog"], "teddy bear": ["teddy"]}


def load(evalset, coco, n):
    labels = [it for it in json.loads((Path(evalset) / "labels.json").read_text()) if not it.get("synthetic")][:n]
    caps = json.loads((Path(coco) / "annotations/captions_val2017.json").read_text())
    inst = json.loads((Path(coco) / "annotations/instances_val2017.json").read_text())
    by_file = {img["file_name"]: img["id"] for img in caps["images"]}
    refs, objects = {}, {}
    for a in caps["annotations"]:
        refs.setdefault(a["image_id"], []).append(a["caption"].strip())
    names = {c["id"]: c["name"] for c in inst["categories"]}
    for a in inst["annotations"]:
        objects.setdefault(a["image_id"], set()).add(names[a["category_id"]])
    items = []
    for it in labels:
        iid = by_file[it["file"]]
        items.append({"file": it["file"], "refs": refs[iid], "objects": objects.get(iid, set())})
    return items, sorted(set(names.values()))


def mentions(caption, vocab):
    text = " " + re.sub(r"[^a-z ]", " ", caption.lower()) + " "
    found = set()
    for name in vocab:
        for word in SYNONYMS.get(name, [name]):
            if re.search(rf" {re.escape(word)}s? ", text):
                found.add(name)
    return found


def florence_runner(model_id, beams):
    import torch
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    proc = AutoProcessor.from_pretrained(model_id)
    model = Florence2ForConditionalGeneration.from_pretrained(model_id, dtype=torch.float16).cuda().eval()

    def run(images):
        out = []
        for i in range(0, len(images), 16):
            batch = images[i:i + 16]
            inp = proc(text=["<CAPTION>"] * len(batch), images=batch, return_tensors="pt")
            inp = {k: (v.cuda().half() if v.is_floating_point() else v.cuda()) for k, v in inp.items()}
            with torch.inference_mode():
                ids = model.generate(**inp, max_new_tokens=32, num_beams=beams, do_sample=False)
            out += [t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True)]
        return out
    return run


def qwen_runner(model_id):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id)
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float16).cuda().eval()
    prompt = "Describe this image in one short sentence. Mention only what is clearly visible."

    def run(images):
        out = []
        for i in range(0, len(images), 8):
            batch = images[i:i + 8]
            msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}] for _ in batch]
            texts = [proc.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in msgs]
            inp = proc(text=texts, images=batch, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                ids = model.generate(**inp, max_new_tokens=40, do_sample=False)
            ids = ids[:, inp["input_ids"].shape[1]:]
            out += [t.strip() for t in proc.batch_decode(ids, skip_special_tokens=True)]
        return out
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("evalset"); ap.add_argument("coco"); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--models", default="base,base-greedy,large,qwen")
    a = ap.parse_args()
    import torch
    from imagevault.ai import service
    items, vocab = load(a.evalset, a.coco, a.n)
    images = []
    for it in items:
        with Image.open(Path(a.evalset) / "images" / it["file"]) as im:
            im = im.convert("RGB")
            im.thumbnail((384, 384), Image.Resampling.LANCZOS)
            images.append(im)
    specs = {"base": ("florence-community/Florence-2-base", 3), "base-greedy": ("florence-community/Florence-2-base", 1),
             "large": ("florence-community/Florence-2-large", 3), "qwen": ("Qwen/Qwen3-VL-2B-Instruct", None)}
    results, captions = {}, {}
    for key in a.models.split(","):
        model_id, beams = specs[key]
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        run = qwen_runner(model_id) if key == "qwen" else florence_runner(model_id, beams)
        load_s = time.perf_counter() - t
        run(images[:4])
        t = time.perf_counter()
        caps = run(images)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - t
        peak = torch.cuda.max_memory_allocated() / 2**30
        captions[key] = caps
        del run
        torch.cuda.empty_cache()
        results[key] = {"model": model_id, "beams": beams, "img_per_s": round(len(images) / seconds, 2),
                        "load_s": round(load_s, 1), "peak_vram_gb": round(peak, 2)}
    # Score with SigLIP text embeddings (loaded after the caption models are released).
    for key, caps in captions.items():
        recall_hits = recall_total = halluc = 0
        sims = []
        for it, cap in zip(items, caps):
            found = mentions(cap, vocab)
            recall_hits += len(found & it["objects"])
            recall_total += len(it["objects"])
            halluc += len(found - it["objects"])
            e = service.embed_texts([cap] + it["refs"])
            sims.append(float(np.max(e[1:] @ e[0])))
        results[key].update(object_recall=round(recall_hits / max(1, recall_total), 3),
                            hallucinated_objects_per_caption=round(halluc / len(caps), 3),
                            reference_similarity=round(float(np.mean(sims)), 3),
                            examples=caps[:5])
    out = Path(a.evalset) / "results-captions.json"
    out.write_text(json.dumps(results, indent=1))
    for key, r in results.items():
        print(f"{key:12} {r['img_per_s']:6} img/s  load {r['load_s']}s  VRAM {r['peak_vram_gb']} GB  "
              f"object recall {r['object_recall']}  hallucinated/caption {r['hallucinated_objects_per_caption']}  "
              f"ref-sim {r['reference_similarity']}")
        print("   e.g.", r["examples"][:3])


if __name__ == "__main__":
    main()
