# ImageVault AI v0.5.0 Phase 1: personal organization with a hosted vision agent

Status: **the iPhone Personal Photos library (port 8786) is analysed and has a proposed organization and a dry-run
copy plan. Nothing has been copied. The plan runs only after the owner approves it.** No model was trained.
v0.4.0, production and checkpoint f9d7ffd are unchanged.

## Workflow

`tools/external_vision.py --lib <library dir> <command>`. The logic is in `backend/imagevault/ai/external.py`.

1. **prepare**
   - Plans bounded batches over the analysable contents. The first batch is a visually diverse sample.
   - The protected evaluation set (holdout plus duplicates and near-duplicates) and any owner exclusions are
     recorded as `excluded` and never sent.
   - Writes 1024 px JPEG copies named `<content_id>.jpg`. They have no EXIF, GPS or ICC data, no source name and
     no path.
   - Sources are opened only through `safety.open_source_readonly`.
2. **screen**
   - Writes a local HTML sheet of exactly what would be sent, with local privacy signals (people, text,
     documents/screens).
   - The owner approves the scope before anything is transmitted.
3. **batch N**
   - Writes `batches/batch-NNN.json` with only the unfinished items, and records the provider, model and attempt.
   - The agent (one Claude subagent per batch, up to 3 in parallel) reads `PROMPT.md` (`ext-v1`), views each copy
     and writes `results/batch-NNN-aK.jsonl`.
4. **import**
   - Validates every record:
     - JSON and schema.
     - content_id belongs to the batch.
     - The `ref` (hash prefix) matches the content's BLAKE3.
     - Conflicting duplicates.
     - Missing or interrupted items, which become `retry`.
     - Content changed since preparation.
   - Stores valid records in `external_analyses`, keyed by (hash, provider, model, prompt version), and adds them
     to search.
   - Never written to calibration labels, `content_categories` or training data.
5. **usage**: logs the tokens, seconds and tool calls of each dispatch.
6. **assign**
   - Applies `taxonomy.json`, a consolidated hierarchy plus a category → folder map, to `external_assignments`.
   - Sensitive records go to `Private`. High-uncertainty records and unmapped categories are `unresolved`.
   - Human decisions win (`human`).
7. **Copy plan**
   - `POST /api/exports` (or `plan_export`) with `layout: "ai_organized"`, `template: <taxonomy version>` and
     `dry_run: true`.
   - The existing export engine handles containment checks, duplicate omission, collisions and verified copying.
   - Executing it needs the existing explicit confirmation.
8. **Preview**
   - `/organize` in the app (`GET /api/external/summary`, `GET /api/external/items`).
   - Also available as a static `external_vision/preview/organization.html`.

## Result on the iPhone library (485 images; 425 authorized, 60 protected)

- **Analysis:**
  - 425 of 425 records are valid, with 0 failed or missing after import.
  - The validator rejected 7 mis-copied refs in agents' interim (partial) writes; all were correct in the final files, so 0
    retries were needed.
- **Provider:** anthropic / claude-opus-5-5, using the Claude Code subscription through subagents. No API credits.
- **Usage:**
  - 1,264,260 subagent tokens in total, about 2,975 per image.
  - 11 dispatches, 2,343 agent-seconds (10.9 images per agent-minute).
  - About 18 minutes wall clock with 3 batches in parallel.
- **Organization (`tax-v1`):**
  - 63 folders in use under 13 top-level groups, consolidated from 89 free-form agent categories (184 category/subcategory pairs).
  - 418 assigned, of which 31 are Private (sensitivity flags).
  - 7 unresolved (high uncertainty).
  - 60 not analysed (protected).
- **Copy plan:** export #1, dry run, 485 files, 1.39 GB, 1 name collision (auto-suffixed). Destination not created.
