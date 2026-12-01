# v0.3.0 contract (lead-owned)

One consolidated release. Reuse existing code; extend, do not rebuild. Requirements/safety: `docs/REQUIREMENTS.md`, `AGENTS.md`.

## Dev isolation (mandatory)
- Worktree: `C:\My AI Photo Organizer App\ImageVault-AI-v030`, branch `v0.3.0-dev`. `.venv` is a junction to the live venv:
  **never pip install / upgrade anything** — report needs instead.
- Dev server: `$env:IMAGEVAULT_DATA_DIR="<worktree>\data-dev"; $env:IMAGEVAULT_MODELS_DIR="C:\My AI Photo Organizer App\ImageVault-AI\data\models"; $env:IMAGEVAULT_PORT="8775"; .venv\Scripts\python.exe -m uvicorn imagevault.api.app:app --app-dir backend --host 127.0.0.1 --port 8775`
- The live app (port 8765, `ImageVault-AI\data`) must never be written to, scanned, reset or migrated. Do not send mutating requests to 8765.
- Shared models (`IMAGEVAULT_MODELS_DIR`) → `settings.models_shared_readonly` is True: downloads allowed, removal refused.
- GPU-heavy tests: first check `GET http://127.0.0.1:8765/api/jobs` — if a job is `running`, wait/skip. Keep GPU tests small.
- Fixtures: `tools/make_fixtures.py` / `tools/make_perf_library.py` (~200 images) in `tmp_path` or `data-dev`.
- Tests: `.venv\Scripts\python.exe -m pytest backend/tests -q -k <yours>`; run only targeted tests; the lead runs the full suite once.

## Shared contracts already in place (lead)
- `config.py`: `Settings.app_dir` (app home), `Settings.data_dir` (= ACTIVE library folder), `models_dir` (= `models_root` or `app_dir/models`, shared by all libraries), `backups_dir`, `models_shared_readonly`; new prefs blocks `--- v0.3.0 AI ---` and `--- v0.3.0 workflow ---`. If you need another pref, add it at the end of *your* block and report it.
- `db/schema.sql` schema 3: `content_text`, `search_fts` (FTS5, rowid = content_id), `saved_searches`, `archive_verifications(+_items)`; added columns `categories.negative_prompts_json`, `faces.ignored`, `faces.det_scale`.
- `db/database.py`: `init_db` makes `<library>/backups/pre-migration-v<old>-<ts>.db` (SQLite backup API) before upgrading an older DB.
- `events.py`: `on_library_switch(fn)` / `library_switched()`; any per-library in-memory cache must register a reset.
- Route modules define their own pydantic request/response models locally (do not edit `api/schemas.py`; report if you must).

## Ownership
| Owner | Paths |
|---|---|
| Codex A (AI) | `ai/**`, `naming/**`, `api/routes/{ai,categories,people,naming}.py`, `backend/tests/test_v030_ai_*.py` |
| Codex B (libraries/data) | new `libraries.py`, `backup.py`, `storage.py`, `archive/**`, `workflow.py`; `api/routes/{libraries,backups,storage,archive,saved_searches,workflow,jobs,system}.py` (new ones registered in `api/app.py`), `jobs/**`, `scanner/pipeline.py` (post-scan chain only), `safety.py` (forbidden roots only), `maintenance.py`, `backend/tests/test_v030_lib_*.py` |
| Sonnet (UI) | `frontend/**` |
| Lead | `config.py`, `db/**`, `events.py`, `api/schemas.py`, `api/deps.py`, docs |

## HTTP endpoints (prefix `/api`; JSON). UI builds against these.

### Codex A — AI
- `GET /ai/models` → `[{id, role, stage, status, installed: bool, size_bytes, loaded: bool, active: bool, removable: bool, license, vram_gb, measured}]`
- `POST /ai/models/{id:path}/install` → Job (kind `model_install`); `POST /ai/models/unload` → `{unloaded: [ids]}`; `DELETE /ai/models/{id:path}` → `{removed, freed_bytes}` (409 if active or shared-readonly)
- `POST /ai/models/select` `{role: "classifier"|"captions", id}` → settings (existing embeddings of other models are kept, never mixed)
- `POST /ai/analyze` `{content_ids: [int], detailed: bool}` → Job (kind `ai_detailed`: captions + OCR + re-check for the selected images)
- `GET /ai/explain/{content_id}` → `{categories: [{category_id, name, score, threshold, state, source, signals: [{kind: "prompt"|"negative"|"detector"|"path"|"examples"|"advanced", label, delta}]}], caption, ocr_text, people: [names]}`
- `POST /search` `{q: str, modes: ["visual","text","metadata","people"] (default all), filters: {…same as /images/query filters}, limit, offset}` → `{items: [{content_id, score, matched: ["text"|"visual"|...], snippet}], total}`
- Categories: `prompts_json` = positive prompts; new `negative_prompts: [str]` on GET/POST/PATCH `/categories`.
- Faces: `POST /people/clusters/{cid}/split {face_ids}` → new FaceCluster; `POST /people/faces/{fid}/unassign`; `POST /people/faces/{fid}/ignore {ignored: bool}`; `POST /people/recluster` → Job (keeps names and user-assigned faces); `GET /people/clusters/{cid}/suggestions` → faces likely belonging to this person.
- Job kinds registered: `ai` (existing), `ai_ocr`, `ai_captions`, `ai_detailed`, `search_index` (params `{content_ids?: [int], only_missing: true}`), `model_install`.
- AI modes (`prefs.ai_mode`): fast = SigLIP + detector; balanced = + OCR on text-like images + faces if enabled; advanced = + Florence-2 re-check/caption of ambiguous images (`ambiguity_margin`) + OCR on all (if `ocr_all_images`).

### Codex B — libraries, data integrity, workflow, storage
- `GET /libraries` → `{active: id, libraries: [{id, name, path, legacy: bool, created_at, images: int|null, db_bytes}]}`
- `POST /libraries {name}` → library; `PATCH /libraries/{id} {name}`; `POST /libraries/{id}/activate` → `{active}` (409 if a job runs); `DELETE /libraries/{id}` → only unregisters (never deletes the folder; 409 for active/legacy).
- `POST /libraries/cross-duplicates {library_ids: [id], mode: "exact"|"visual"}` → Job (kind `cross_library_dedup`); `GET /libraries/cross-duplicates/{job_id}` → `{items: [{content_id, other_library_id, other_content_id, other_path, kind, distance}]}` (read-only on other libraries).
- `GET /backups` → `[{name, kind: "manual"|"pre-migration"|"pre-restore"|"auto", size_bytes, created_at, schema_version}]`; `POST /backups {label?}` → backup; `POST /backups/{name}/restore {confirm: name}` → `{restored, pre_restore_backup}` (409 if a job runs).
- `GET /workflow` → `{stages: {scan, dedup, classify, faces, ocr, captions, index: bool}}`; `PUT /workflow` same body; `POST /workflow/run {source_ids?: [int]}` → Job; `GET /workflow/review-queue` → `{uncertain_duplicates, low_confidence_categories, unnamed_people, failed_files, unverified_exports, items: [{kind, count, link}]}`. Never approves duplicates or runs exports.
- `POST /archive/verify {export_id? , dest_root?, manifest_path?}` → Job (kind `archive_verify`); `GET /archive/verifications` → list; `GET /archive/verifications/{id}` → `{…, totals}`; `GET /archive/verifications/{id}/items?status=&limit=&offset=`; `GET /archive/verifications/{id}/report.csv`.
- `GET /storage/summary` → `{library: {db, thumbs, manifests, logs, backups, wal}, models_bytes, sources: [{id, path, bytes, files}], duplicates: {redundant_files, recoverable_bytes}, protected_assets: int}`
- `GET /storage/recommendations?limit&offset` → `{items: [{file_id, path, size, reason, keep_path, protected: false}], total, recoverable_bytes}` (report only; protected assets never listed); `GET /storage/recommendations.csv`.
- `POST /storage/clear {target: "thumbs"|"logs"|"auto_backups"|"orphan_thumbs"|"search_index"|"captions"}` → `{freed_bytes}` (app-owned files only, through `safety.assert_app_owned`).
- `GET/POST /saved-searches`, `PATCH/DELETE /saved-searches/{id}` — `{id, name, kind, query: {...}, pinned}`.
- Existing `GET /system` keeps resource metrics; add `gpu_util`, `vram_used/total`, `ram_used/total`, `active_jobs` if missing.
