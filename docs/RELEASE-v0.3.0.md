# ImageVault AI v0.3.0 — release notes

One consolidated upgrade: intelligence, automation, named libraries, recognition, OCR, archive verification and usability.
Everything stays local, consolidation remains copy-only, and sources are never modified, moved, renamed or deleted.

## New
- **AI modes.** Fast, Balanced and Advanced.
  - Advanced re-checks only ambiguous images with Florence-2.
  - "Analyze in detail" runs a full analysis of the selected images.
- **Model manager.**
  - List models with size, VRAM, installed, loaded and in-use status.
  - Install, unload, select and remove models.
  - Each model keeps its own embeddings, and switching models never mixes them.
- **Better categories.**
  - Negative prompts.
  - Folder and filename hints as weak evidence.
  - Learning from your confirmed and rejected examples.
  - "Why these categories?" shows how much each signal contributed.
- **Searchable OCR and captions.**
  - Florence-2 OCR on documents, screenshots and logos.
  - Full-text index of recognized text, captions, paths, categories and people.
  - One search box combines text, visual, metadata and people matches, with snippets.
- **Faces.**
  - An extra detection pass for small faces.
  - Split a group, unassign or ignore a face, see suggested faces, and re-cluster.
  - Re-clustering keeps your names and your manual assignments.
- **Filenames.** Generated names now use OCR text, people's names, categories and dates.
- **Named libraries.**
  - Create, rename, switch and unregister libraries. Unregistering never deletes a folder.
  - Your existing library becomes "Default" and stays where it is.
  - Downloaded models are shared by all libraries.
  - Optional duplicate search across libraries, read-only on the other libraries.
- **Backup and restore.**
  - Manual and daily automatic backups.
  - An automatic backup before every database upgrade.
  - Restore requires typing the backup's name and takes a safety backup first.
- **Automated workflow.**
  - Stages: scan → duplicates → classify → faces → OCR → captions → index, each of which can be switched on or off.
  - A review queue on the dashboard.
  - It never approves duplicates and never runs a copy.
- **Archive verification.**
  - Re-hashes every copy in an export with BLAKE3 against its manifest.
  - Reports missing, changed and unreadable copies, and library images that were never consolidated, with a CSV report.
  - Read-only on the destination.
- **Storage page.**
  - Space used by the library and by models.
  - Recoverable space.
  - A cleanup report (CSV) that never deletes anything, never lists protected project assets, and re-verifies both files before listing a pair.
  - Clear app caches.
- **UI.**
  - Library switcher.
  - Settings controls instead of raw JSON.
  - Fast, Balanced, Maximum Performance and Maximum Accuracy presets.
  - Processing panel with CPU, RAM, GPU and VRAM use, plus pause, resume and cancel.
  - Bulk duplicate review with select-all and keyboard shortcuts.
  - Saved searches and filters.
  - A Verify archive button and a Storage page.

## Test results (v0.3.0-dev)
| Suite | Result |
|---|---|
| Backend pytest, full suite, run once (includes real CUDA inference) | **192 passed**, 0 failed |
| Migration of a copy of the live v0.2.0 database | Backup created; every v0.2 table unchanged (row-by-row compare); schema 2 → 3 |
| Rollback: v0.2.0 code on a migrated database | Opens and writes normally |
| End-to-end on 200 synthetic images (dev server) | Workflow 37 s (scan, duplicates, classify, faces, OCR, index); search; explain; backup and restore round trip; cross-library search; library switching; archive verification detects 1 missing and 1 changed copy out of 175 |
| Playwright, new workflows | Library switch 11/11, settings 13/13, models 6/6 (1 skipped by design: shared models cannot be removed in dev), archive and storage 12/12, saved searches 10/10 |
| Playwright, existing | UI smoke 11/11; bulk review: the workflow checks pass, but 3 checks need the derivative fixture library, which this run did not use |
| Codex safety review (High effort) | 4 blockers and 3 should-fix findings, all fixed with regression tests (see below) |

**Safety review fixes:**
- Drive-root boundaries for sources in other libraries.
- Restore is staged, migrated and sanitized before it touches the live database.
- Model installs refuse cache folders that contain junctions.
- Clear Logs removed, because the app writes no log files of its own.
- Cleanup recommendations re-hash both files.
- Archive verification checks historical copies before crediting them.
- Migration backups are published only once complete.

**Integration fixes:**
- Search-index triggers now work with the scanner's write statements; before, the second scan failed with a UNIQUE constraint error.
- Archive verification no longer fails while a job is running (stale WAL snapshot).

No 1,000- or 10,000-image benchmarks were re-run. Throughput figures from `docs/BENCHMARK-v0.2.0.md` still apply to the unchanged scan, duplicate and AI paths.

## Production upgrade (2026-12-01)
- Before stopping v0.2.0: no active jobs.
- Independent backup in `..\ImageVault-AI-backups\pre-v0.3.0-20261201T032840Z\`:
  - The database, via the SQLite backup API: integrity ok, row counts identical.
  - Thumbnails, manifests and logs.
- The app's own pre-migration backup: `data\backups\pre-migration-v2-20261201T032858Z.db`.
- Migration from schema 2 to 3:
  - Integrity ok.
  - All v0.2 tables are identical to the backup, compared row by row.
  - Unchanged: 194 images, 273 files, 13 sources, 24 categories, 132 duplicate groups and 194 thumbnails.
  - AI models unchanged at 9,489,319,967 bytes.
- Production smoke test, 9/9:
  - Library create, switch, switch back and unregister.
  - Text and metadata search.
  - Settings.
  - Archive verification (read-only, empty destination).
  - Stats unchanged.
- All 12 UI pages load with no page or HTTP errors.
- Bulk review, on an isolated derivative fixture library (`ui-bulk.mjs`, group id and expected count adapted to this fixture): 7/8.
  - The single failure is a check written for the old fixture library: a half-size web copy stays in the kept set, which is v0.2 behaviour. The bulk-review backend is unchanged since v0.2.0.

## Known limitations
- OCR and caption quality were checked only on synthetic images. Florence-2 OCR is good on clean screenshots and documents and weaker on photos of text.
- **Search results:**
  - Visual search ranks every image that has an embedding, so the result count equals the library size. The best matches come first.
  - The first search after starting the app or switching libraries loads the model, which takes about 3 s.
- Duplicate search across libraries uses bounded hash candidates for visual matches, so it can miss some visual duplicates. Exact matching is complete.
- Every scan re-runs duplicate detection, as in v0.2. An unchanged rescan of 200 images takes about 18 s.
- Faces were tested on synthetic images without faces. The face changes reuse the v0.2 detector and the measured COCO results.
- The race conditions listed in `docs/TASKS.md` (C1, C2, H1) are unchanged. Each needs a malicious local process.

## Migration (production)
1. Stop v0.2.0.
2. On the main working copy: `git checkout main`, `git merge --ff-only v0.3.0-dev`, then build the UI with `cd frontend; npm ci; npm run build`.
3. Start it as usual with `scripts\start.ps1`.
   - On first start the app writes `data\backups\pre-migration-v2-<time>.db` and upgrades the database in place.
   - Your library appears as "Default", and nothing is moved.
4. **Rollback:** check out tag `v0.2.0` and start it. v0.2.0 runs on the upgraded database because all v0.3.0 schema changes are additions. For an exact return, stop the app and restore the `pre-migration-v2-*.db` backup.
