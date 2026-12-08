# ImageVault AI v0.5.0 Phase 1: personal organization with a hosted vision agent

Status: **the iPhone Personal Photos library (port 8786) is analysed. Its organization can be edited and its
copy-only plan is verified. Nothing has been copied. The plan runs only after the owner approves it.**

No model was trained. v0.4.0, production and checkpoint f9d7ffd are unchanged.

## Three separate layers (nothing is ever re-analysed to reorganize)

| Layer | Storage | Written by | Changes when |
|---|---|---|---|
| AI intelligence | `external_analyses` (one record per content hash + provider + model + prompt version) | `import` only | a new analysis is imported |
| Proposed organization | `external_assignments` (per taxonomy version; active version in `settings.external_taxonomy_version`) | `assign` / `regenerate` | the taxonomy or owner edits change |
| Owner edits | `external_edits` (folder / filename per image) and `external_folder_renames` | the AI Organization page or API | the owner edits |

- Owner edits are applied last on every regeneration and are never overwritten.
- The AI records are never modified by organizing: the tests assert they stay byte-identical.

## Shortest repeatable workflow for another source folder

The CLI is `tools/external_vision.py --lib <LIB> <command>`, where `<LIB>` is the active library folder (`data_dir`
in `GET /api/settings`).

1. **Index the folder in ImageVault.** Use the normal app flow: Libraries → new library (or the current one) →
   Sources → add the folder → scan. This gives you IDs, hashes, thumbnails, metadata, duplicates and embeddings.
   Sources stay read-only.
2. **Prepare copies:** `prepare`, optionally with `--exclude 12,40` to keep images private.
   - Writes 1024 px, EXIF/GPS-free copies named by content ID.
   - Batches hold 40 images, and the first batch is a diverse sample.
   - Protected evaluation images are excluded.
3. **Approve the scope:** `screen` writes `external_vision/preview/scope.html` with local privacy flags. Decide what
   may be sent and to which provider. Re-run `prepare --exclude …` for anything to keep private.
4. **Analyse each batch.** Run `batch N --provider anthropic --model claude-opus-5-5` (or `--provider openai --model
   <codex model>`), then run the agent:
   - **Claude Code** (used here): ask Claude to run one subagent per batch, up to 3 in parallel, with this prompt:
     > Work directory W = `<LIB>\external_vision`. Read W\PROMPT.md and W\batches\batch-NNN.json. Open EVERY listed
     > image with the Read tool and analyse only its pixels. Write one JSON object per line (batch order) to the
     > `results` path named in the batch file, copying each `ref` exactly, and re-check every ref before writing.
     > Do not open other files or run shell commands.
   - **Codex CLI** (not exercised in this run): from `<LIB>\external_vision`, run
     `codex exec -C . -s workspace-write -i images\<id1>.jpg -i images\<id2>.jpg … "Follow PROMPT.md for the items
     in batches\batch-NNN.json; the attached images are those items in order. Write the JSONL to the results path
     in the batch file."`
     Use about 20 images per call. Images go to OpenAI.
5. **Import and log usage:**
   - Run `import`. It validates schema, IDs, hash refs, duplicates and missing items. Re-run `batch N` for any item
     reported `retry`: it contains only the unfinished items. Re-importing is safe.
   - Record the agent's reported totals with `usage N --tokens T --seconds S --images K`.
6. **Consolidate folders:**
   - Run `categories` to list the agent's free-form category/subcategory counts.
   - Extend `external_vision/make_taxonomy.py`: map `"Category|Subcategory"` or `"Category|*"` to a folder, and use
     `overrides` / `name_overrides` for corrections by content ID.
   - Run it to write `taxonomy.json`. Claude can draft the mapping from the `categories` output alone, with no
     images involved.
7. **Assign and plan:** `regenerate --dest "D:\Organized\<Collection>"` (or the button on the page). It assigns,
   creates a fresh dry-run copy-only plan, and supersedes the old plans, which can no longer be executed.
8. **Review and edit:** in **AI Organization** (`/organize`), browse, search, rename folders, move images (one or a
   group), edit names, then click **Regenerate**.
9. **Execute after approval:** use the existing export execution, which needs an explicit confirmation.
   - Alternative: register a managed archive with organization `{"layout": "ai_organized"}`. Later edits then sync
     as moves and renames inside the archive instead of recopying.
   - The managed-archive folder must exist before it is registered.

Rules that always apply:
- Sources are opened read-only.
- Nothing is written outside the data dir except by an approved export or archive sync.
- No GPS, paths or filenames are sent.
- Sensitive images go to `Private` with neutral names (`<date>-private-<id>`).

## Components

- `backend/imagevault/ai/external.py`:
  - prepare, batches, validation/import, search text.
  - assign: taxonomy → overrides → private neutral names → folder renames → owner edits.
  - Owner edits: `set_destination`, `set_name`, `rename_folder`.
  - `regenerate`.
  - `destination` and `digest_rows`: the `ai_organized` layout for exports and managed archives.
- `api/routes/external.py`:
  - `GET summary`, `GET items`.
  - `POST destination`, `POST name`, `POST rename-folder`, `POST regenerate`. These change only the proposal and
    the dry-run plan.
- Export: layout `ai_organized`. Superseded plans are refused at execution.
- Managed archive: layout `ai_organized`. Its dirty digest covers the active assignment and owner edits. Tested:
  a folder rename, a move and a filename edit produce only move/rename operations, with 0 copies
  (`test_v050_external_org.py`).
- UI: `frontend/src/pages/Organize.tsx`:
  - Browse the tree and exception groups, view a larger preview, search descriptions and tags.
  - Rename folders, multi-select moves, edit filenames, restore AI proposals, regenerate the plan.

## Result on the iPhone library (485 images; 425 authorized, 60 protected)

- **Analysis:**
  - 425 of 425 records are valid, with 0 failed or missing after import and 0 retries needed.
  - The validator rejected 7 mis-copied refs in agents' interim (partial) writes; all were correct in the final
    files.
- **Provider:** anthropic / claude-opus-5-5, using the Claude Code subscription through subagents. No API credits.
- **Usage:**
  - 1,264,260 subagent tokens in total, about 2,975 per image.
  - 11 dispatches, 2,343 agent-seconds.
  - About 18 minutes wall clock with 3 batches in parallel.
- **Organization (`tax-v2`):**
  - 63 folders in use under 13 top-level groups, consolidated from 89 free-form agent categories.
  - 418 assigned, of which 31 are Private.
  - 7 unresolved (high uncertainty, kept as exceptions).
  - 60 not analysed (protected; copied unchanged to `Needs Review/Not Analysed`).
- **tax-v2 corrections** (from the stored records only):
  - Fabric Dyeing:
    - 94 (dye being applied) moved to Ice Dyeing Process.
    - 154–157 and 232 (finished leggings, worn or displayed) moved to Finished Pieces.
  - 460 and 461 moved to Holidays/Christmas.
  - 448 moved to LED Lighting/Channels & Diffusers.
  - 139 moved to Electric Bicycle/Battery Enclosure.
  - 311 moved to Food & Groceries.
  - 325 moved to Music & Radio.
  - Neutral names for all 31 sensitive images and for 2 borderline screenshots.
- **Copy plan:**
  - The newest dry-run export plan is not superseded.
  - It covers 485 files (1.39 GB) with 1 name collision, auto-suffixed.
  - All 485 sources were re-hashed (BLAKE3) and match the index.
  - Destinations are unique and contained.
  - The destination is not created.
