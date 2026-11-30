"""Model registry (lead-owned): every local model the app uses or has evaluated, with its role, revision,
licence, measured cost and adoption status.

Two-stage design: stage 1 (fast, whole library) = SigLIP 2 Base 224 embeddings + categories and the
person detector; stage 2 (on demand, selected images) = Florence-2 captions for descriptive file names.
Only one large GPU model is loaded at a time (ai.models.ModelManager). Cached results are keyed by
content hash + model id (+ revision / generator version), so embedding spaces of different models stay
separate and switching models never mixes or discards existing results or manual classifications.

Measurements: RTX 4060 Ti 8 GB, PyTorch 2.8 CUDA FP16, tools/eval_ai.py on COCO val2017 + synthetic set.
"""
from __future__ import annotations

MODELS = [
    {"id": "google/siglip2-base-patch16-224", "role": "classifier", "stage": 1, "status": "default",
     "license": "Apache-2.0", "download_gb": 0.8, "vram_gb": 0.5,
     "measured": "categories macro F1 0.861 (held-out, with people rules); ~200 img/s batched embedding"},
    {"id": "google/siglip2-base-patch16-384", "role": "classifier", "stage": 1, "status": "evaluated",
     "license": "Apache-2.0", "download_gb": 1.5, "vram_gb": 0.7,
     "measured": "macro F1 0.852 vs 0.861 for 224 (no gain); 31 % slower embedding. Not adopted."},
    {"id": "torchvision/fasterrcnn_mobilenet_v3_large_fpn", "role": "people detector", "stage": 1,
     "status": "default", "license": "BSD-3 (code), COCO weights", "download_gb": 0.08, "vram_gb": 0.3,
     "measured": "512 px input: 7.9x faster than 800 px, person-count MAE 0.742 -> 0.489, presence F1 0.958"},
    {"id": "opencv/yunet+sface", "role": "faces", "stage": 1, "status": "default (optional feature)",
     "license": "MIT / Apache-2.0", "download_gb": 0.04, "vram_gb": 0.0,
     "measured": "source input <=1024 px: face recall 0.515 -> 0.688 vs 384 px thumbnails (COCO, 640 px max)"},
    {"id": "florence-community/Florence-2-base", "role": "captions", "stage": 2, "status": "default",
     "license": "MIT", "download_gb": 0.45, "vram_gb": 2.0, "revision": "00921df66db728a9ceb750f5eca43e5c203a2051",
     "measured": "~15 img/s captions (beam 3) for descriptive file names"},
    {"id": "florence-community/Florence-2-large", "role": "captions", "stage": 2, "status": "evaluated",
     "license": "MIT", "download_gb": 1.5, "vram_gb": 3.5, "measured": "pending"},
    {"id": "Qwen/Qwen3-VL-2B-Instruct", "role": "advanced analysis", "stage": 2, "status": "evaluated",
     "license": "Apache-2.0", "download_gb": 4.3, "vram_gb": 5.0, "measured": "pending"},
]


def models_overview() -> list[dict]:
    return [dict(m) for m in MODELS]


def get(model_id: str) -> dict | None:
    return next((dict(m) for m in MODELS if m["id"] == model_id), None)
