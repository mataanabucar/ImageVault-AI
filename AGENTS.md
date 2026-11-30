# ImageVault AI — Agent Guide

Requirements: `docs/REQUIREMENTS.md` (authoritative; Safety S-* overrides everything).
Decisions: `docs/DECISIONS.md`. Tasks/progress: `docs/TASKS.md`.

## Environment (verified — do not reinstall torch/CUDA/Python)
Windows 11, RTX 4060 Ti 8 GB, Python 3.12 in `.venv` (`.venv\Scripts\python.exe`), torch 2.8.0+cu128,
torchvision 0.23. Installed: fastapi, uvicorn, blake3, opencv-python-headless 5.x, pillow 13, pillow-heif,
rawpy, pdqhash, faiss-cpu, psutil, nvidia-ml-py, pytest, httpx. No ExifTool → Pillow EXIF.
Run backend: `.venv\Scripts\python.exe -m uvicorn imagevault.api.app:app --app-dir backend --port 8765`
Tests: `.venv\Scripts\python.exe -m pytest backend/tests -q`

## Shared contracts (lead-owned — do not change without telling the lead)
- `backend/imagevault/db/schema.sql`, `db/database.py` (connect/transaction/init_db/utcnow)
- `backend/imagevault/api/schemas.py` (HTTP contract), `api/deps.py`, `config.py`, `safety.py`
- `backend/imagevault/media/types.py` (DecodedImage, ContentAnalysis, QualityMetrics)
- `backend/imagevault/jobs/context.py` (JobContext), `jobs/registry.py` (@register(kind))

## File ownership
| Owner | Paths |
|---|---|
| WS-A Codex core | `api/app.py`, `api/routes/{system,sources,jobs,images,exclusions}.py`, `scanner/**`, `jobs/runner.py`, `jobs/handlers.py`, `media/decode.py`, `media/thumbs.py`, `backend/tests/test_core_*.py` |
| WS-B Codex dedup | `media/analysis.py`, `dedup/**`, `quality/**`, `export/**`, `api/routes/{duplicates,exports}.py`, `tools/make_fixtures.py`, `backend/tests/test_dedup_*.py`, `backend/tests/test_export_*.py` |
| WS-C Sonnet UI | `frontend/**` |
| Lead (Opus) | shared contracts, `api/routes/{categories,ai,people}.py`, `ai/**`, `scripts/**`, docs |

## Rules
- Safety first: read sources only via `safety.open_source_readonly`; write outside data dir only through
  `export` using `safety.create_new_file`; no delete/rename/move of non-app files anywhere.
- Never scan real drives; tests use `tmp_path` + `tools/make_fixtures.py`.
- Only edit files you own. Need a contract change? Note it in your final report.
- Use parameterized SQL; batch writes in `transaction()`; keep memory bounded (stream, no full-library loads).
