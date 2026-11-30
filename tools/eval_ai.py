"""AI accuracy benchmark on a public labelled set (COCO val2017 subset) + synthetic documents/screenshots/logos.

  python tools/eval_ai.py build COCO_DIR OUT_DIR [--per-class 120]   # select + download images, render synthetics
  python tools/eval_ai.py categories OUT_DIR [--model ID] [--variant baseline|tuned] [--people-assist]
  python tools/eval_ai.py people OUT_DIR [--min-size 800]
  python tools/eval_ai.py faces OUT_DIR [--max-side 384]

Labels come from COCO instance and keypoint annotations (no personal images). Results are printed and
written to OUT_DIR/results-*.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
VEHICLES = {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat"}
HOME = {"couch", "bed", "dining table", "refrigerator", "oven", "toilet", "sink", "tv"}
EVALUATED = ["People", "Individual portraits", "Group photographs", "Animals", "Vehicles", "Home",
             "Documents", "Screenshots", "Logos"]
FACE_KPTS = (0, 1, 2)   # nose, left eye, right eye
# Evaluated and rejected for production (+0.003 macro F1 once thresholds are tuned): hidden reference classes
# that take part in the softmax share but are never assigned.
HIDDEN_CLASSES = [
    ("_food", ["a photo of food or a meal", "a plate of food on a table"]),
    ("_sports", ["a photo of people playing a sport", "a sports game in a stadium or field"]),
    ("_street", ["a street scene with buildings and traffic", "a city street"]),
    ("_object", ["a close-up photo of an everyday object", "a photo of a household item"]),
    ("_scene_text", ["a photo of a street sign or a sign with text", "a shop sign or billboard in a scene"]),
    ("_indoor", ["a photo of people indoors", "a photo taken inside a building"]),
]


# ------------------------------------------------------------------------------------------- build
def _labels(img, anns, cats):
    area = img["width"] * img["height"]
    names = [(cats[a["category_id"]], a["area"] / area, a) for a in anns if not a.get("iscrowd")]
    persons = [f for n, f, _ in names if n == "person"]
    big = [f for f in persons if f >= 0.01]
    labels = set()
    if any(f >= 0.02 for f in persons):
        labels.add("People")
    if len([f for f in persons if f >= 0.15]) == 1 and len(big) == 1:
        labels.add("Individual portraits")
    if len(big) >= 3:
        labels.add("Group photographs")
    if any(n in ANIMALS and f >= 0.03 for n, f, _ in names):
        labels.add("Animals")
    if any(n in VEHICLES and f >= 0.03 for n, f, _ in names):
        labels.add("Vehicles")
    if any(n in HOME and f >= 0.05 for n, f, _ in names):
        labels.add("Home")
    return labels, len([f for f in persons if f >= 0.002])


def _faces(img, kp_anns):
    faces = []
    for a in kp_anns:
        k = a["keypoints"]
        pts = [(k[3 * i], k[3 * i + 1], k[3 * i + 2]) for i in FACE_KPTS]
        if all(v == 2 for _, _, v in pts):
            eye = abs(pts[1][0] - pts[2][0]) + abs(pts[1][1] - pts[2][1])
            faces.append({"nose": pts[0][:2], "eye_dist": eye})
    return faces


def _font(size):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


WORDS = ("invoice total amount date customer account payment balance report summary quarterly revenue "
         "meeting agenda project status update contract terms signature address phone order").split()


def _document(rng, path):
    w, h = 900, 1200
    im = Image.new("RGB", (w, h), (250, 250, 247))
    d = ImageDraw.Draw(im)
    d.text((70, 60), " ".join(rng.choice(WORDS).title() for _ in range(3)), fill=(20, 20, 20), font=_font(38))
    y = 140
    while y < h - 80:
        line = " ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 11)))
        d.text((70, y), line, fill=(40, 40, 40), font=_font(22))
        y += rng.randint(30, 44)
    im = im.rotate(rng.uniform(-2, 2), fillcolor=(200, 200, 200), expand=True)
    im.save(path, quality=90)


def _screenshot(rng, path):
    w, h = 1600, 900
    im = Image.new("RGB", (w, h), tuple(rng.randint(225, 250) for _ in range(3)))
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, w, 40), fill=(45, 45, 52))
    for i in range(5):
        d.text((20 + i * 130, 10), rng.choice(WORDS).title(), fill=(220, 220, 220), font=_font(18))
    d.rectangle((0, 40, 260, h), fill=(235, 236, 240))
    for i in range(14):
        d.text((24, 70 + i * 52), rng.choice(WORDS).title(), fill=(60, 60, 70), font=_font(20))
    for r in range(rng.randint(3, 6)):
        x0, y0 = 300 + (r % 2) * 640, 80 + (r // 2) * 260
        d.rounded_rectangle((x0, y0, x0 + 600, y0 + 220), 12, fill=(255, 255, 255), outline=(210, 210, 215))
        d.text((x0 + 20, y0 + 20), rng.choice(WORDS).title(), fill=(30, 30, 30), font=_font(26))
        for j in range(4):
            d.text((x0 + 20, y0 + 70 + j * 32), " ".join(rng.choice(WORDS) for _ in range(6)), fill=(90, 90, 90), font=_font(18))
    im.save(path, "PNG")


def _logo(rng, path):
    w = h = 800
    bg = (255, 255, 255) if rng.random() < 0.7 else tuple(rng.randint(0, 60) for _ in range(3))
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    color = tuple(rng.randint(0, 255) for _ in range(3))
    shape = rng.choice(["circle", "square", "triangle"])
    box = (250, 150, 550, 450)
    if shape == "circle":
        d.ellipse(box, fill=color)
    elif shape == "square":
        d.rounded_rectangle(box, 40, fill=color)
    else:
        d.polygon([(400, 150), (550, 450), (250, 450)], fill=color)
    name = "".join(rng.choice("ABCDEFGHKLMNOPRSTUVWXZ") for _ in range(rng.randint(4, 7)))
    d.text((400, 560), name, fill=color, font=_font(80), anchor="mm")
    im.save(path, "PNG")


def build(coco_dir, out_dir, per_class):
    import httpx
    coco_dir, out_dir = Path(coco_dir), Path(out_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    inst = json.loads((coco_dir / "annotations/instances_val2017.json").read_text())
    kps = json.loads((coco_dir / "annotations/person_keypoints_val2017.json").read_text())
    cats = {c["id"]: c["name"] for c in inst["categories"]}
    by_img, kp_by_img = {}, {}
    for a in inst["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for a in kps["annotations"]:
        kp_by_img.setdefault(a["image_id"], []).append(a)
    rng = random.Random(3)
    imgs = inst["images"][:]
    rng.shuffle(imgs)
    chosen, counts = [], {c: 0 for c in EVALUATED[:6]}
    negatives = 0
    for img in imgs:
        labels, people = _labels(img, by_img.get(img["id"], []), cats)
        need = [c for c in labels if counts.get(c, per_class) < per_class]
        if need or (not labels and negatives < per_class):
            chosen.append({"file": img["file_name"], "url": img["coco_url"], "labels": sorted(labels), "people": people,
                           "faces": _faces(img, kp_by_img.get(img["id"], [])), "width": img["width"], "height": img["height"]})
            negatives += not labels
            for c in labels:
                counts[c] = counts.get(c, 0) + 1
        if all(v >= per_class for v in counts.values()) and negatives >= per_class:
            break

    def fetch(item):
        target = images_dir / item["file"]
        if not target.exists():
            target.write_bytes(httpx.get(item["url"], timeout=60).raise_for_status().content)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, chosen))
    for kind, maker, n in (("Documents", _document, 60), ("Screenshots", _screenshot, 60), ("Logos", _logo, 60)):
        for i in range(n):
            name = f"synthetic_{kind.lower()}_{i:03d}.{'jpg' if kind == 'Documents' else 'png'}"
            maker(random.Random(hash((kind, i)) & 0xFFFF), images_dir / name)
            chosen.append({"file": name, "labels": [kind], "people": 0, "faces": [], "synthetic": True})
    (out_dir / "labels.json").write_text(json.dumps(chosen), encoding="utf-8")
    print(f"{len(chosen)} images; per-class counts {counts}, negatives {negatives}")


# ------------------------------------------------------------------------------------------- helpers
def _items(out_dir):
    return json.loads((Path(out_dir) / "labels.json").read_text())


def _thumb(path, side=384):
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((side, side), Image.Resampling.LANCZOS)
        return im


def _prf(pred, truth):
    tp = sum(p and t for p, t in zip(pred, truth))
    fp = sum(p and not t for p, t in zip(pred, truth))
    fn = sum(t and not p for p, t in zip(pred, truth))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return round(precision, 3), round(recall, 3), round(f1, 3)


# ------------------------------------------------------------------------------------------- categories
def categories(out_dir, model, variant, people_assist, side):
    from imagevault.ai import categories as builtin
    from imagevault.ai import service
    service.SIGLIP_ID = model
    items = _items(out_dir)
    imgs = [_thumb(Path(out_dir) / "images" / it["file"], side) for it in items]
    t = time.perf_counter()
    emb = service.embed_images(imgs)
    embed_s = time.perf_counter() - t
    defs = builtin.BUILTIN if variant == "baseline" else builtin.tuned_definitions()
    cats = []
    for name, prompts, threshold, _color in defs:
        if prompts:
            cats.append({"id": len(cats), "name": name, "threshold": threshold,
                         "prompt_vecs": service.embed_texts(prompts)})
    negatives = builtin.NEGATIVE_PROMPTS if variant != "baseline" else {}
    neg_vecs = {name: service.embed_texts(p) for name, p in negatives.items()}
    scale, bias = service._logit_params()
    scores = service._score_categories(emb, cats, scale, bias)
    if neg_vecs:
        scores = builtin.apply_negatives(scores, emb, cats, neg_vecs, scale, bias)
    people_counts = None
    if people_assist:
        people_counts = [c for c, _ in service.count_people(imgs)]
    results, best = {}, {}
    for name in EVALUATED:
        j = next((i for i, c in enumerate(cats) if c["name"] == name), None)
        if j is None:
            continue
        truth = [name in it["labels"] for it in items]
        col = scores[:, j]
        pred = [s >= cats[j]["threshold"] for s in col]
        if people_counts is not None:
            pred = builtin.people_rules(name, pred, people_counts)
        results[name] = dict(zip(("precision", "recall", "f1"), _prf(pred, truth)))
        best_f1 = max((_prf([s >= th for s in col], truth)[2], th) for th in np.linspace(0.02, 0.9, 89))
        best[name] = {"f1": best_f1[0], "threshold": round(float(best_f1[1]), 2)}
    macro = round(float(np.mean([r["f1"] for r in results.values()])), 3)
    out = {"model": model, "variant": variant, "people_assist": people_assist, "side": side,
           "images": len(items), "embed_img_per_s": round(len(items) / embed_s, 1), "macro_f1": macro,
           "per_category": results, "best_threshold_f1": best}
    tag = f"categories-{model.split('/')[-1]}-{variant}{'-assist' if people_assist else ''}"
    (Path(out_dir) / f"results-{tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "best_threshold_f1"}, indent=1))


# ------------------------------------------------------------------------------------------- people
def people(out_dir, min_size, side):
    import torch
    from torchvision.models import detection
    import torchvision.transforms.functional as TF
    items = [it for it in _items(out_dir) if not it.get("synthetic")]
    w = detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    torch.hub.set_dir(str(ROOT / "data" / "models" / "torch"))
    kwargs = {"box_score_thresh": 0.5}
    if min_size:
        kwargs.update(min_size=min_size, max_size=max(min_size * 5 // 3, min_size))
    model = detection.fasterrcnn_mobilenet_v3_large_fpn(weights=w, **kwargs).cuda().eval()
    imgs = [_thumb(Path(out_dir) / "images" / it["file"], side) for it in items]
    preds = []
    t = time.perf_counter()
    with torch.inference_mode():
        for i in range(0, len(imgs), 16):
            batch = [TF.to_tensor(im).cuda() for im in imgs[i:i + 16]]
            for o in model(batch):
                preds.append(int(((o["labels"] == 1) & (o["scores"] >= 0.6)).sum()))
    torch.cuda.synchronize()
    seconds = time.perf_counter() - t
    truth = [it["people"] for it in items]
    presence = _prf([p > 0 for p in preds], [t > 0 for t in truth])
    out = {"min_size": min_size or 800, "side": side, "images": len(items), "img_per_s": round(len(items) / seconds, 1),
           "count_exact": round(float(np.mean([p == t for p, t in zip(preds, truth)])), 3),
           "count_within_1": round(float(np.mean([abs(p - t) <= 1 for p, t in zip(preds, truth)])), 3),
           "count_mae": round(float(np.mean([abs(p - t) for p, t in zip(preds, truth)])), 3),
           "presence_precision_recall_f1": presence}
    (Path(out_dir) / f"results-people-{out['min_size']}-{side}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


# ------------------------------------------------------------------------------------------- faces
def faces(out_dir, max_side, adaptive):
    from imagevault.ai import faces as face_mod
    items = [it for it in _items(out_dir) if not it.get("synthetic")]
    found = matched = truth_n = fp = 0
    small_truth = small_hit = 0
    t = time.perf_counter()
    for it in items:
        path = Path(out_dir) / "images" / it["file"]
        with Image.open(path) as src:
            src = src.convert("RGB")
        side = max_side
        if adaptive and max(src.size) > 384:
            side = 384
        im = src.copy()
        im.thumbnail((side, side), Image.Resampling.LANCZOS)
        dets = face_mod.detect_faces(im)
        if adaptive and (it["people"] >= 2 or len(dets) < min(it["people"], 1)) and max_side > 384:
            im = src.copy()
            im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            dets = face_mod.detect_faces(im)
        boxes = [b for b, _s, _e in dets]
        found += len(boxes)
        used = set()
        for face in it["faces"]:
            truth_n += 1
            nx, ny = face["nose"][0] / it["width"], face["nose"][1] / it["height"]
            small = face["eye_dist"] / it["width"] < 0.03
            small_truth += small
            for k, (x0, y0, x1, y1) in enumerate(boxes):
                if k not in used and x0 <= nx <= x1 and y0 <= ny <= y1:
                    used.add(k)
                    matched += 1
                    small_hit += small
                    break
        fp += len(boxes) - len(used)
    seconds = time.perf_counter() - t
    out = {"max_side": max_side, "adaptive": adaptive, "images": len(items), "img_per_s": round(len(items) / seconds, 1),
           "visible_faces": truth_n, "recall": round(matched / max(1, truth_n), 3),
           "small_face_recall": round(small_hit / max(1, small_truth), 3), "small_faces": small_truth,
           "unmatched_detections": fp, "detections": found}
    (Path(out_dir) / f"results-faces-{max_side}{'-adaptive' if adaptive else ''}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("coco"); b.add_argument("out"); b.add_argument("--per-class", type=int, default=120)
    c = sub.add_parser("categories"); c.add_argument("out"); c.add_argument("--model", default="google/siglip2-base-patch16-224")
    c.add_argument("--variant", default="baseline"); c.add_argument("--people-assist", action="store_true"); c.add_argument("--side", type=int, default=384)
    p = sub.add_parser("people"); p.add_argument("out"); p.add_argument("--min-size", type=int, default=0); p.add_argument("--side", type=int, default=384)
    f = sub.add_parser("faces"); f.add_argument("out"); f.add_argument("--max-side", type=int, default=384); f.add_argument("--adaptive", action="store_true")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.coco, a.out, a.per_class)
    elif a.cmd == "categories":
        categories(a.out, a.model, a.variant, a.people_assist, a.side)
    elif a.cmd == "people":
        people(a.out, a.min_size, a.side)
    else:
        faces(a.out, a.max_side, a.adaptive)


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] not in ("catvariants", "twostage")):
    main()


# ------------------------------------------------------------------------------------------- variants
def _cached_inputs(out_dir, model, side):
    from imagevault.ai import service
    service.SIGLIP_ID = model
    cache = Path(out_dir) / f"cache-{model.split('/')[-1]}-{side}.npz"
    items = _items(out_dir)
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return items, z["emb"], list(z["counts"]), list(z["boxes"]), float(z["embed_s"])
    imgs = [_thumb(Path(out_dir) / "images" / it["file"], side) for it in items]
    t = time.perf_counter()
    emb = service.embed_images(imgs)
    embed_s = time.perf_counter() - t
    people = service.count_people(imgs)
    counts = [c for c, _ in people]
    boxes = [b for _, b in people]
    np.savez(cache, emb=emb, counts=np.array(counts), boxes=np.array(boxes, dtype=object), embed_s=embed_s)
    return items, emb, counts, boxes, embed_s


def catvariants(out_dir, model, side, k_shot):
    from imagevault.ai import categories as cat_mod
    from imagevault.ai import service
    items, emb, counts, boxes, embed_s = _cached_inputs(out_dir, model, side)
    scale, bias = service._logit_params()
    visible = [{"id": i, "name": n, "threshold": th, "prompt_vecs": service.embed_texts(p)}
               for i, (n, p, th, _c) in enumerate(cat_mod.BUILTIN) if p]
    hidden = [{"id": 1000 + i, "name": n, "threshold": 2.0, "prompt_vecs": service.embed_texts(p)}
              for i, (n, p) in enumerate(HIDDEN_CLASSES)]
    split_a = [i for i in range(len(items)) if i % 2 == 0]
    split_b = [i for i in range(len(items)) if i % 2 == 1]
    truth = {name: np.array([name in it["labels"] for it in items]) for name in EVALUATED}

    def shares(cats):
        return service._score_categories(emb, visible, scale, bias, all_cats=cats)

    def evaluate(scores, thresholds, assist, idx):
        out = {}
        for j, c in enumerate(visible):
            if c["name"] not in EVALUATED:
                continue
            pred = []
            for i in idx:
                auto = scores[i, j] >= thresholds.get(c["name"], c["threshold"])
                pred.append(cat_mod.people_adjust(c["name"], auto, counts[i], boxes[i]) if assist else auto)
            out[c["name"]] = _prf(pred, truth[c["name"]][idx])[2]
        return out

    def tuned(scores, assist):
        th = {}
        for j, c in enumerate(visible):
            if c["name"] in EVALUATED:
                grid = np.linspace(0.02, 0.9, 89)
                th[c["name"]] = float(max(grid, key=lambda t: evaluate(scores, {c["name"]: t}, assist, split_a)[c["name"]]))
        return th

    base = shares(visible)
    with_hidden = shares(visible + hidden)
    variants = {
        "v0.1 baseline": (base, {}, False),
        "+ hidden classes": (with_hidden, {}, False),
        "+ hidden + people rules": (with_hidden, {}, True),
    }
    thr_nh = tuned(base, True)
    variants["people rules + tuned thresholds (no hidden)"] = (base, thr_nh, True)
    floor = {k: max(v, 0.10) for k, v in thr_nh.items()}
    variants["people rules + tuned thresholds floored at 0.10"] = (base, floor, True)
    print("no-hidden tuned thresholds:", {k: round(v, 2) for k, v in thr_nh.items()})
    thr = tuned(with_hidden, True)
    variants["+ hidden + people + tuned thresholds"] = (with_hidden, thr, True)
    # Few-shot learning from manual decisions: k confirmed and k rejected examples per category from split A
    # shift the share by the similarity difference to their centroids.
    rng = random.Random(5)
    adjusted = with_hidden.copy()
    for j, c in enumerate(visible):
        if c["name"] not in EVALUATED:
            continue
        pos = [i for i in split_a if truth[c["name"]][i]]
        neg = [i for i in split_a if not truth[c["name"]][i] and with_hidden[i, j] >= 0.5 * thr[c["name"]]]
        if len(pos) < 2:
            continue
        pos, neg = rng.sample(pos, min(k_shot, len(pos))), rng.sample(neg, min(k_shot, len(neg)))
        adjusted[:, j] = cat_mod.reference_adjust(with_hidden[:, j], emb, emb[pos], emb[neg] if neg else None)
    thr_fs = tuned(adjusted, True)
    variants[f"+ hidden + people + tuned + {k_shot}-shot references"] = (adjusted, thr_fs, True)
    report = {"model": model, "side": side, "embed_img_per_s": round(len(items) / embed_s, 1),
              "test_split_images": len(split_b), "variants": {}, "tuned_thresholds": {k: round(v, 2) for k, v in thr.items()}}
    for name, (scores, th, assist) in variants.items():
        res = evaluate(scores, th, assist, split_b)
        report["variants"][name] = {"macro_f1": round(float(np.mean(list(res.values()))), 3), "per_category": res}
        print(f"{name:52} macro F1 {report['variants'][name]['macro_f1']:.3f}  " +
              " ".join(f"{k[:10]}={v:.2f}" for k, v in res.items()))
    (Path(out_dir) / f"results-catvariants-{model.split('/')[-1]}-{side}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "catvariants":
    ap2 = argparse.ArgumentParser()
    ap2.add_argument("cmd"); ap2.add_argument("out"); ap2.add_argument("--model", default="google/siglip2-base-patch16-224")
    ap2.add_argument("--side", type=int, default=384); ap2.add_argument("--k", type=int, default=10)
    a2 = ap2.parse_args()
    catvariants(a2.out, a2.model, a2.side, a2.k)
    sys.exit(0)


# ------------------------------------------------------------------------------------------- two-stage
QUESTIONS = {"People": "Does this image show at least one person?",
             "Individual portraits": "Is this a portrait of a single person, where that person is the main subject?",
             "Group photographs": "Does this image show a group of three or more people?",
             "Animals": "Does this image show an animal as a main subject?",
             "Vehicles": "Does this image show a vehicle (car, bus, truck, train, boat, airplane, motorcycle or bicycle) as a main subject?",
             "Home": "Is this a photo of a home interior or household furniture?",
             "Documents": "Is this a scanned or photographed document or page of text?",
             "Screenshots": "Is this a screenshot of a computer or phone screen?",
             "Logos": "Is this a logo or brand mark?"}


def twostage(out_dir, band):
    """Stage 1 = production scoring (SigLIP 224 + people rules + tuned thresholds). Stage 2 = Qwen3-VL-2B
    answers a yes/no question only for ambiguous decisions (score within `band` x threshold)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    from imagevault.ai import categories as cat_mod
    from imagevault.ai import service
    items, emb, counts, boxes, _ = _cached_inputs(out_dir, "google/siglip2-base-patch16-224", 384)
    scale, bias = service._logit_params()
    visible = [{"id": i, "name": n, "threshold": cat_mod.TUNED_THRESHOLDS.get(n, th), "prompt_vecs": service.embed_texts(p)}
               for i, (n, p, th, _c) in enumerate(cat_mod.BUILTIN) if p]
    scores = service._score_categories(emb, visible, scale, bias)
    service.manager().unload_all()
    test = [i for i in range(len(items)) if i % 2 == 1]
    proc = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-2B-Instruct")
    proc.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3-VL-2B-Instruct", dtype=torch.float16).cuda().eval()

    def ask(pairs):
        answers = []
        for k in range(0, len(pairs), 8):
            chunk = pairs[k:k + 8]
            msgs = [[{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q + " Answer yes or no."}]}] for _, q in chunk]
            texts = [proc.apply_chat_template(m, add_generation_prompt=True, tokenize=False) for m in msgs]
            imgs = [_thumb(Path(out_dir) / "images" / items[i]["file"], 384) for i, _ in chunk]
            inp = proc(text=texts, images=imgs, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                ids = model.generate(**inp, max_new_tokens=3, do_sample=False)
            answers += [t.strip().lower().startswith("yes") for t in proc.batch_decode(ids[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)]
        return answers

    report, asked, seconds = {}, 0, 0.0
    for j, c in enumerate(visible):
        if c["name"] not in EVALUATED:
            continue
        truth = [c["name"] in items[i]["labels"] for i in test]
        stage1 = []
        ambiguous = []
        for n, i in enumerate(test):
            s, th = scores[i, j], c["threshold"]
            d = cat_mod.people_adjust(c["name"], s >= th, counts[i], boxes[i])
            stage1.append(d)
            people_decided = c["name"] in cat_mod.PEOPLE_CATEGORIES and counts[i] is not None and (counts[i] >= 3 or counts[i] <= 1) and c["name"] != "People"
            if th / band <= s <= th * band and not people_decided:
                ambiguous.append(n)
        t = time.perf_counter()
        answers = ask([(test[n], QUESTIONS[c["name"]]) for n in ambiguous])
        seconds += time.perf_counter() - t
        asked += len(ambiguous)
        stage2 = list(stage1)
        for n, a in zip(ambiguous, answers):
            stage2[n] = a
        amb_truth = [truth[n] for n in ambiguous]
        report[c["name"]] = {"stage1_f1": _prf(stage1, truth)[2], "two_stage_f1": _prf(stage2, truth)[2], "ambiguous": len(ambiguous),
                             "ambiguous_acc_stage1": round(float(np.mean([stage1[n] == truth[n] for n in ambiguous])), 3) if ambiguous else None,
                             "ambiguous_acc_qwen": round(float(np.mean([a == t for a, t in zip(answers, amb_truth)])), 3) if ambiguous else None}
    macro1 = round(float(np.mean([r["stage1_f1"] for r in report.values()])), 3)
    macro2 = round(float(np.mean([r["two_stage_f1"] for r in report.values()])), 3)
    out = {"band": band, "test_images": len(test), "qwen_questions": asked, "qwen_q_per_s": round(asked / max(seconds, 1e-6), 2),
           "stage1_macro_f1": macro1, "two_stage_macro_f1": macro2, "per_category": report}
    (Path(out_dir) / "results-twostage.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "twostage":
    twostage(sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 2.0)
