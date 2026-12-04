# ImageVault AI

Local Windows workstation for discovering, deduplicating, categorizing and consolidating images
across folders and drives. All processing is local (CUDA when available); nothing is uploaded.
**Sources are read-only. Consolidation creates verified copies. Managed archives can move owned copies after approval.**

[The v0.4.0 release notes](docs/RELEASE-v0.4.0.md) cover the isolated preview, managed archive safety and library migration.

## Start
```
start.bat            (or: powershell -File scripts\start.ps1)
```
Then open **http://127.0.0.1:8765**. The backend serves the built UI.
- Development with hot reload: `scripts\start.ps1 -Dev`, which also starts the UI at http://localhost:5173.
- First-time / dependency refresh: `install.bat`. It reuses `.venv` and never replaces the CUDA PyTorch build.
- Data (database, thumbnails, model cache, manifests): `data\`, overridable with `IMAGEVAULT_DATA_DIR`.

## Workflow
1. **Sources → Add folders…** opens the Windows folder picker (multi-select). All subfolders are scanned.
   - A folder inside an existing source is rejected.
   - A parent folder absorbs existing child sources without re-hashing.
   - Whole drives require confirmation.
   - Use **Exclude subfolder…** for nested folders you don't want indexed.
2. **Scan** (incremental by default; unchanged files are skipped) → exact and visual duplicate detection runs automatically.
3. **Duplicates**: compare side by side and **Accept** or choose keepers. Confirmed and uncertain groups are shown separately.
   - Each version is classified (archival master, compressed / web-optimized / resized / upscaled derivative, exact duplicate, equivalent-quality duplicate, meaningful variant, uncertain match). Comparable quality picks one representative deterministically; "uncertain" means duplicate identity or a possible meaningful change is unresolved. Detection profile: conservative / balanced (default) / aggressive.
   - **Bulk review derivatives…** excludes high-confidence redundant copies from the *archive* after a preview and an explicit confirmation, and can be undone.
   - Source files are never removed. Website/project assets are marked *protected* and never appear in removal plans.
   - **Re-analyze duplicates** recomputes groups and keeps your decisions.
4. **Settings → run AI** (or `POST /api/ai/run`) for categories, people counts, semantic search and optional faces.
5. **Consolidation**: dry-run plan → review → type COPY → verified copies plus a JSONL manifest in `data\manifests`.
   - Byte-identical copies are exported once.
   - Visual duplicates are skipped only in groups you reviewed.
   - Optional **intelligent file naming** renames the destination copies (never the originals).
     - Fast mode builds names from categories, capture date and SigLIP concepts.
     - Detailed mode uses local Florence-2 base captions (GPU, CPU fallback), plus text recognition for documents and screenshots.
     - Preview original vs proposed names side by side, edit any name, regenerate, or restore the originals before copying.
     - The manifest records the original, planned and generated names.

## Tests
```
.venv\Scripts\python.exe -m pytest                 # 175 backend tests (incl. real GPU inference)
.venv\Scripts\python.exe tools\validate_e2e.py http://127.0.0.1:<port> <empty work dir>   # API e2e on a synthetic library
cd frontend && node e2e\ui-smoke.mjs http://127.0.0.1:<port> <shot dir>                 # Playwright UI
```
Run the e2e/UI tools against a server started with `IMAGEVAULT_DATA_DIR` pointing to a scratch folder. Never use real folders for tests.

Performance and accuracy (v0.2.0, local only):
```
.venv\Scripts\python.exe tools\make_perf_library.py <dir> 10000          # synthetic library + truth.json
.venv\Scripts\python.exe toolsenchmark.py <library> <work dir>          # every stage, resources, duplicate accuracy
.venv\Scripts\python.exe tools\eval_ai.py build <coco dir> <eval dir>     # labelled COCO val2017 subset + synthetic docs
.venv\Scripts\python.exe tools\eval_ai.py catvariants|people|faces <eval dir>
```
Results: `docs/BENCHMARK-v0.2.0.md`. Settings → Performance has a one-minute quick benchmark and recommends settings for your PC.

Docs: `docs/REQUIREMENTS.md` (authoritative), `ARCHITECTURE` via `AGENTS.md`, `docs/API.md`, `docs/DECISIONS.md`,
`docs/TEST-RESULTS.md` (audits, results, benchmark), `docs/TASKS.md`.

## Known limitations
- **Safety status:** the final Codex recheck returned NO-GO. The realistic findings were then fixed and covered by tests (see `docs/TEST-RESULTS.md`), but those fixes were not re-verified by Codex. The remaining residual items need a malicious local process racing the app. Recommended: start with a small folder, and keep export destinations on a separate, empty folder.
- Accuracy figures come from synthetic fixtures. Zero-shot category thresholds and dedup thresholds are heuristics; tune them per library (Categories → threshold).
- AI-generated, origin, quality, upscale and watermark scores are uncalibrated heuristics.
- RAW support uses embedded previews/rawpy and was tested only with synthetic headers. HEIC needs pillow-heif (its binary wheel is GPLv2, which matters only for redistribution).
- Faces are detected on sources decoded at up to 1024 px (recall validated only up to 640 px, the COCO maximum). Florence-2 captions are used only for export filenames (not search).
- At about 100,000 images, gallery pages take about 0.4 s and the dashboard statistics about 0.45 s (see the benchmark report).
- Sources registered before identity tracking must be re-added. Destructive operations (delete/move/quarantine execution) are intentionally not implemented (S-12).
