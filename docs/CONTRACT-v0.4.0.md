# v0.3.1 / v0.4.0 plan and contracts (lead-owned)

Spec: user brief of 2026-12-04 (v0.3.1 stabilization, v0.4.0 managed archives & workflow). Safety S-* in
`docs/REQUIREMENTS.md` still overrides everything. Reuse existing code; extend, do not rebuild.

## Dev isolation (mandatory)
- Worktree `C:\My AI Photo Organizer App\ImageVault-AI-v040`, branch `v0.4.0-dev`. `.venv` and
  `frontend\node_modules` are junctions to the live ones: **never pip/npm install or upgrade anything**.
- Dev server: `$env:IMAGEVAULT_DATA_DIR="<worktree>\data-dev"; $env:IMAGEVAULT_MODELS_DIR="C:\My AI Photo Organizer App\ImageVault-AI\data\models"; $env:IMAGEVAULT_PORT="8775"; .venv\Scripts\python.exe -m uvicorn imagevault.api.app:app --app-dir backend --host 127.0.0.1 --port 8775`
- Production (port 8765, `ImageVault-AI\data`) must never be written, scanned, reset or migrated. No mutating requests to 8765.
- Checkpoint: tag `pre-v0.3.1` (main a62a08e). Backup: `..\ImageVault-AI-backups\pre-v0.3.1-20261204T182033Z\` (all 3 library DBs via SQLite backup API, integrity ok, row counts equal; thumbs, manifests, libraries.json).
- Tests: targeted only (`-k`); the lead runs the full suite. Keep GPU tests small; check `GET :8765/api/jobs` for a running job first.

## Milestones
| # | Scope | Gate |
|---|---|---|
| M1 v0.3.1 | rules engine, AI actions, search fixes, exact-plan consolidation + scopes, stabilization | full suite green; garment-only demo rejects people; prod-copy migration; tag v0.3.1 |
| M2 v0.4.0a | managed archives: adopt, desired-vs-actual state, sync preview/execute, quarantine, journal/recovery | Codex safety review; sync regression set |
| M3 v0.4.0b | primary category / subcategory / tags / priorities / destination mappings; Smart Category Builder | preview + single-category apply |
| M4 v0.4.0c | navigation (Workspace/Explore/Review/Archive/Manage), guided workflow, unified review center | Playwright flows |
| M5 | independent safety audit, full regression, manual, release report, prod upgrade on acceptance | user acceptance |

## Schema 4 (lead, done) — see `db/schema.sql` tail
- `categories` + `rules_json`, `description`, `parent_id`, `priority`, `rules_digest`.
- `contents.detector_version` (NULL = legacy person-only boxes >= 0.6 → other objects UNKNOWN).
- `category_evidence(content_id, category_id, model, rules_digest, decision, score, hard_reasons_json, signals_json, updated_at)`.
- `decision_plans(id, kind, scope_json, params_json, plan_json, state_digest, state, created_at, applied_at)`.

## M1 contract

### C1. Category rules (`rules_json`)
```json
{
  "require": [["an ice dyed shirt", "an ice dyed garment with crystal pattern"], ["clothing laid flat or on a hanger"]],
  "prefer":  ["product photo on a plain background"],
  "exclude": ["a person wearing clothes", "a model posing"],
  "avoid":   ["a plain solid color shirt", "a striped shirt"],
  "people":  {"min": null, "max": 0},
  "objects": {"require": [], "exclude": ["dog"]},
  "context": {"mode": "off", "include": [], "exclude": []},
  "sensitivity": "balanced",
  "verification": "balanced",
  "references": {"positive": [], "negative": []}
}
```
- `require`: AND across groups, OR within a group. `exclude` = HARD semantic exclusions. `prefer`/`avoid` = soft.
  `people`/`objects` = HARD detector constraints (COCO labels). `context.mode`: `off` | `boost` | `require`.
  `sensitivity`: `strict` | `balanced` | `loose`. `verification`: `fast` | `balanced` | `advanced` (Florence-2 re-check of `review` items).
- Evaluation order (must hold for every code path: analyze, incremental, re-apply, threshold change, detailed, advanced, model change):
  1. Detector constraints. Unknown result (no detector run, or `detector_version` too old for a non-person label) → `review`, reason `unknown`. Never treated as absence. Ambiguous person evidence under `people.max` (low-score or small/cropped box, or semantic body evidence) → `review` at least.
  2. Hard semantic `exclude` (and `context.exclude` when context is not `off`) → `rejected` with hard reason; near-ties → `review`.
  3. Required groups: each group scored on an absolute scale (share against a fixed background vocabulary, not against the other categories); category score = weakest group. One strong group cannot carry a failed group.
  4. Only then soft evidence: `prefer`, `avoid`, context boost (capped), learned/reference examples. Soft evidence can never undo a hard rejection or a failed required group.
  5. Tier: `strong` / `possible` (≥ `threshold`) / `review` (band below threshold, or uncertainty) / `rejected`.
- Writes: `strong|possible` → `content_categories` row `source='ai', state='auto'` (as today). `review` → no assignment; listed for review. Manual rows (`source='user'` or state `confirmed|rejected`) are never changed; a manual positive whose evidence has hard reasons is a **conflict**.
- `rules_digest` = hash of prompts, negatives, rules_json, threshold, scoring version. Evidence whose digest or model differs is stale and is re-evaluated (from cached embeddings/detections; no image inference) before use.
- Built-in categories keep their measured legacy scoring (D-21) but also write `category_evidence`. Custom categories with `rules_json IS NULL` run through the rules engine as `{require: [prompts], avoid: negative_prompts}`.
- New detections: store all COCO labels with score >= 0.3, set `detector_version=2`; `people_count` still counts person >= 0.6.

### C2. Category API (`api/routes/categories.py`)
- `Category` adds: `description, parent_id, priority, rules (object|null), rules_digest, counts: {assigned, strong, possible, review, conflicts, stale}`.
- `POST/PATCH /categories` accept `description, parent_id, priority, rules`. PATCH recomputes `rules_digest`.
- `POST /categories/preview {category_id?: int, draft: {prompts, negative_prompts, rules, threshold}, sample_per_tier?: 24}` → `{counts: {strong, possible, review, rejected}, before: {assigned}, after: {assigned}, samples: {strong|possible|review|rejected: [{content_id, score, decision, hard_reasons, signals}]}}`. Cached embeddings only; text embedding of new prompts allowed.
- `POST /categories/{id}/apply` → Job kind `category_apply` (this category only, from cache).
- `GET /categories/{id}/conflicts` → `[{content_id, state, source, hard_reasons}]`.
- `POST /categories/{id}/feedback {content_id, verdict: "confirm"|"reject"}` → records a manual decision (reference example).

### C3. AI actions (`api/routes/ai.py`)
- `GET /ai/actions?content_ids=` → `[{id, label, description, uses_cache: bool, affected: int}]` with ids
  `analyze_pending` (new/pending images; inference), `reapply_rules` (cache only; optional `category_ids`),
  `reanalyze_selected` (requires content_ids), `reanalyze_all`, `verify_uncertain` (Florence-2 on `review` evidence).
- `POST /ai/actions/{id}/run {content_ids?, category_ids?}` → Job. Category counts and review data must be current when the job completes.

### C4. Search (`ai/search.py`, `/search`)
- Request adds `min_relevance` (0..1; default from preset `balanced`), `relevance: "strict"|"balanced"|"broad"`, filters `category_ids` (any), `exclude_category_ids`, `people: {min?, max?, unknown: "include"|"exclude"|"only"}`.
- Response items add `tier: "strong"|"possible"|"weak"`; response adds `tier_counts` and `total` counts only items >= min_relevance. Same filters for every mode (text, visual, metadata, OCR, people, reference image). Pagination is stable for the same request.
- Unknown people count (`people_count IS NULL`) is never treated as 0.

### C5. Consolidation
- `POST /duplicates/auto-decide/preview {mode, replace_manual, scope?}` → stores a `decision_plans` row; returns `{plan_id, token, …existing fields}`.
- `POST /duplicates/auto-decide/apply {plan_id, token, confirm: true}` applies **exactly** `plan_json`; 409 `{"detail": {"code": "plan_stale", "changed_groups": [...]}}` if any involved group/member/decision changed since preview. No regeneration on apply.
- `scope` (auto-decide and `ExportRequest.scope`): `{content_ids?, category_ids?, source_ids?, filter?}`; empty = whole library.
- Manual duplicate decisions preserved unless `replace_manual`; meaningful variants never auto-excluded.
- Export plan/naming failures surface as job/plan errors; the UI chain stops on the first failure.

### C6. Stabilization
- Unchanged rescan must not re-run duplicate analysis (skip when no content was added/changed/removed).
- Fix the resized-derivative bulk-review test discrepancy (decide: test vs behaviour, document).
- Review queue (`GET /workflow/review-queue`) adds `ambiguous_categories`, `category_conflicts`; each item `link` is a UI route with query params selecting exactly those items.
- Version 0.3.1 in `api/routes/system.py VERSION`, `imagevault/__init__.py`, `frontend/package.json`.

### M1 ownership
| Owner | Paths |
|---|---|
| Codex R (rules) | `ai/rules.py` (new), `ai/categories.py`, `ai/service.py`, `ai/jobs.py`, `api/routes/{categories,ai}.py`, `backend/tests/test_v031_rules_*.py` |
| Codex S (reliability) | `ai/search.py`, `api/routes/{duplicates,exports,workflow,system,images}.py`, `workflow.py`, `export/{selection,service}.py` (scope only), `dedup/**`, `scanner/pipeline.py` (post-scan chain), `imagevault/__init__.py`, `backend/tests/test_v031_core_*.py`, `backend/tests/test_derivatives.py` |
| Sonnet UI | `frontend/**` |
| Lead | schema/db, `config.py`, `api/schemas.py`, docs, integration |

## M2 contract — managed archives (v0.4.0a)

### Concepts
- **Managed archive** = registered destination root linked to the active library. Not a source; never indexed. Its
  root is added to `safety.reserved_export_roots` (scanner prunes it; a parent source may contain it — existing
  prune mechanism, enforced in scan + export; a source inside an archive is refused as today).
- The app may modify only **owned entries**: files it copied/adopted whose identity (volume serial + file id) and
  full BLAKE3 match the entry immediately before the change, checked through the same open handle.
- Never: overwrite, delete, follow reparse points, touch sources, touch untracked/unknown files, act across archives/libraries.
- "Removal" = same-volume handle-based move into `<root>\.imagevault-quarantine\<plan_id>\<rel_path>`; restorable.

### Schema 5 (lead)
- `managed_archives(id, name, root, root_identity_json, organization_json, naming_json, scope_json, status, dirty, adopted_from_export_id, created_at, last_sync_at, last_verified_at)`;
  status: `up_to_date|out_of_sync|awaiting_review|processing|conflicts|offline`.
- `archive_entries(id, archive_id, content_id, file_id, rel_path, blake3, size, identity_json, state, origin, export_item_id, name_digest, updated_at)`;
  state: `active|quarantined|missing|modified|conflict`; origin: `export|adopted|sync`. Unique active rel_path per archive (case-insensitive key).
- `archive_untracked(archive_id, rel_path, size, mtime, blake3, matched_content_id, status)` status `untracked|claimed|ignored`.
- `archive_sync_plans(id, archive_id, state, state_digest, summary_json, created_at, executed_at)`; state `previewed|running|completed|failed|superseded|interrupted`.
- `archive_sync_ops(id, plan_id, seq, op, content_id, entry_id, from_rel, to_rel, reason, blake3, size, selected, status, error, updated_at)`;
  op: `copy|move|rename|replace|quarantine|restore|conflict|noop`; status `pending|done|skipped|failed|postponed|rolled_back`.
- Journal: `<library>/archives/<archive_uuid>/journal.jsonl` (intent → done per op, fsync), replayed on next open; DB is updated only after the filesystem step is verified.

### Desired state
`archive/desired.py: desired_state(conn, archive) -> iterator[(content_id, file_id, rel_path, blake3, size, reason)]`
- Eligible = archive scope (C5 scope object) ∩ not excluded ∩ duplicate keepers (existing export selection rules, D-8/D-14).
- Directory from `organization.resolve_destinations(conn, archive, content_ids)` (M3 provides; M2 ships a version
  using the existing export layouts). Filename from naming; **sticky**: an entry keeps its name unless its naming
  inputs digest (`name_digest`) or a manual override changed. No churn on unchanged libraries.

### Sync plan (diff desired vs verified actual)
- new eligible → `copy` (existing staged copy + BLAKE3 verify + exclusive publish)
- dir change → `move`; name change → `rename`; layout change → `move`
- representative changed → `replace` (stage+verify new, quarantine old, publish new; on failure restore old)
- no longer eligible → `quarantine`; eligible again with a quarantined entry → `restore` (else `copy`)
- external modification (hash/identity mismatch) → `conflict` (no action); missing → `restore` from source (copy) if source verified
- unchanged → counted only (`noop` not stored per file).
- Destination name collisions with untracked files → `conflict`, never overwrite.

### API (`api/routes/archives.py`)
- `GET /archives` → `[{id, name, root, status, dirty, counts:{entries, active, quarantined, conflicts, untracked}, last_sync_at, online}]`
- `POST /archives {name, root, organization, naming, scope}` → archive (validates root like export dest + identity)
- `PATCH /archives/{id}` (organization/naming/scope/name) → marks dirty; `DELETE /archives/{id}` → unregister only.
- `PUT /archives/{id}/filenames/{content_id} {name: string|null}` saves a library- and archive-scoped manual filename stem. It changes the next plan, and null restores the archive naming rule. The image's organization response includes the saved value.
- `POST /archives/adopt/preview {root, export_ids?, manifest_paths?, name}` → Job `archive_adopt_scan` (read-only; hashes files) ;
  `GET /archives/adopt/{job_id}` → `{verified:[…], missing:[…], changed:[…], untracked:[…], matched_untracked:[…], conflicts:[…], totals}`;
  `POST /archives/adopt/{job_id}/apply {name, claim_rel_paths:[…], confirm:true}` → archive (DB only; no file changes).
- `POST /archives/{id}/plan` → Job `archive_plan` → `GET /archives/{id}/plans/{plan_id}?op=&limit=&offset=` → `{summary:{copy,move,rename,replace,quarantine,restore,conflict,unchanged,bytes_to_copy,bytes_freed_to_quarantine}, ops:[{id, op, from_rel, to_rel, reason, size, selected, status}]}`
- `PATCH /archives/{id}/plans/{plan_id}/ops {op_ids, selected|postponed}`; `POST /archives/{id}/plans/{plan_id}/execute {token, confirm:true}` → Job `archive_sync` (executes exactly the selected ops; re-verifies each op's preconditions; 409 if plan superseded).
- `GET /archives/{id}/history`, `POST /archives/{id}/quarantine/{entry_id}/restore`, `POST /archives/{id}/plans/{plan_id}/undo` (reverse completed reversible ops: moves/renames/quarantines; copies are quarantined, never deleted).
- `POST /archives/{id}/verify` → reuse archive verification job over entries.
- Library changes (category/name/decision/exclusion edits) set `dirty=1` on affected archives; nothing is modified until a plan is executed.

### M2 ownership
| Owner | Paths |
|---|---|
| Codex A (archives) | `archive/managed.py`, `archive/desired.py`, `archive/sync.py`, `archive/adopt.py`, `organization.py` (M2 stub), `api/routes/archives.py`, register in `api/app.py`, `backend/tests/test_v040_archive_*.py` |
| Lead | schema 5, `safety.py` additions (handle-pinned move/rename primitive, reserved roots), docs |

### M2 split (supersedes the M2 ownership table above)
| Owner | Paths |
|---|---|
| Agent P (plan/adopt) | `archive/managed.py` (registry, status, lazy dirty), `archive/desired.py`, `archive/planner.py`, `archive/adopt.py`, `organization.py` (M2 version: existing export layouts), `api/routes/archives.py`, register router in `api/app.py`, `backend/tests/test_v040_archive_plan_*.py` |
| Agent X (executor) | `archive/sync.py` (execute selected ops, journal, recovery, quarantine/restore, replace, undo), `backend/tests/test_v040_archive_sync_*.py` |
| UI | `frontend/**` Archive screens |
- Interface P→X: `archive.sync.execute_plan(conn, plan_id, ctx, settings) -> dict` and `archive.sync.recover(conn, archive_id, settings)`, `archive.sync.undo_plan(conn, plan_id, ctx, settings)`, `archive.sync.restore_entry(conn, entry_id, settings)`. Agent P registers job kinds `archive_adopt_scan`, `archive_plan`; Agent X registers `archive_sync`, `archive_undo` (jobs/registry @register) and the routes call them.
- `dirty` is computed lazily: a library-state digest (category assignments, duplicate decisions, exclusions, names, archive config) is stored with each plan; GET /archives compares it. No hooks in other modules.
- Each operation journals its intent before changing files and records the resulting DB effect after verifying the change. A commit marker follows the SQLite commit. Recovery verifies incomplete changes by file identity and hash, and retains unresolved intents until it can establish their outcome. Startup also rechecks recently committed ownership records.
- File primitives: copy = existing export staging (`safety.create_new_file(staged=True)` → BLAKE3 verify → `safety.publish_export_stage`); move/rename/quarantine/restore = `safety.move_managed_file` (identity-pinned, hash-verified, no replace). Quarantine path `.imagevault-quarantine/<plan_id>/<rel_path>` inside the archive root (excluded from desired/actual scans).

## M3 contract — organization model + Smart Category Builder (v0.4.0b)

### Concepts
- **Descriptive categories** (many per image) stay as today. **Primary organizational category** (one per image) decides the
  physical folder; optional **subcategory** = a child category (`categories.parent_id`) of the primary that is also assigned.
- **Tags**: free descriptive labels (e.g. "Ice dyed", "blue", "product photography"), from assigned non-primary
  categories (source `category`), user (`user`) and optional colour words (`auto`). Tags never decide folders.
- Primary resolution order: manual override → highest `categories.priority` among *organizational* categories assigned to the image
  (strong before possible; manual-confirmed before AI) → ties by score then category id → fallback destination. Never "highest AI score" alone.
- Destination = mapping template for the primary (default `{primary}/{sub}`), else archive fallback (`organization.fallback`, default `Unsorted`).
  Templates support `{primary}`, `{sub}`, `{year}`, `{month}`, `{person}`, `{source_folder}`; Windows rules as export paths.

### Schema 6 (lead)
- `categories` + `organizational INTEGER NOT NULL DEFAULT 1` (0 = descriptive only, never a folder).
- `content_organization(content_id PK, primary_category_id, subcategory_id, source 'user', note, updated_at)` — manual overrides only.
- `content_tags(content_id, tag, tag_key, source 'user'|'auto', PRIMARY KEY(content_id, tag_key))` — user/auto tags (category tags are derived at read time).
- `destination_mappings(id, archive_id NULL = library default, category_id, template, UNIQUE(archive_id, category_id))`.

### Backend
- `organization.py`: `resolve(conn, content_ids, archive=None) -> {cid: {primary_id, sub_id, tags, rel_dir, reason}}`; `resolve_destinations(conn, archive, cids)` keeps the M2 signature (used by archive desired state and, when `layout == "organized"`, export planning).
- API (`api/routes/organization.py`): `GET /organization/{content_id}`; `PUT /organization/{content_id} {primary_category_id|null, subcategory_id|null}`;
  `POST /organization/bulk {content_ids, primary_category_id, subcategory_id}`; `GET/POST/DELETE /tags/{content_id}`, `POST /tags/bulk {content_ids, add, remove}`;
  `GET/PUT /organization/mappings?archive_id=` `[{category_id, template}]`; `GET /organization/preview?archive_id=&limit=` → `{destinations: [{rel_dir, count}], unsorted, conflicts}`.
- Categories: `priority`, `parent_id`, `organizational` editable via PATCH; preview (C2) adds `destination_impact: [{rel_dir, before, after}]` when the category is organizational.
- Any change here makes affected managed archives `dirty` (lazy digest already covers categories; extend digest to these tables).
- Smart builder additions: `POST /categories/{id}/references {content_id, polarity: "positive"|"negative"}` / `DELETE` (stored in rules.references); preview accepts `content_ids` (test on a selection before applying globally).

### UI
- Category editor: parent (subcategory), priority, "Use as folder" (organizational), destination template, reference examples (add from gallery/preview: "Use as positive/negative example").
- Image details: primary category + subcategory pickers, tags chips, current/planned archive destination(s).
- Organization page section: mappings table with live destination preview counts.

## M4 contract — workflow & UX (v0.4.0c)

### Navigation (UI)
Workspace (Overview, Organization projects, Processing activity) · Explore (Library, Search, Categories & people) ·
Review (Review center; deep links to Duplicates / Category corrections / Exclusions / Failed) · Archive (Create, Managed archives,
Synchronization, Verification, Storage) · Manage (Sources & libraries, AI models, Settings). Every existing page stays reachable;
old routes keep working (redirects where moved).

### Schema 7 (lead, done): `organization_projects`, `review_dismissals`.

### Projects (`api/routes/projects.py`, `workflow_projects.py`)
- `GET /projects`, `POST /projects {name, preset?}`, `GET /projects/{id}`, `PATCH /projects/{id} {name?, step?, state?, status?}`, `DELETE /projects/{id}` (DB only).
- Steps: `sources` (source_ids) → `criteria` (inclusion/exclusion rules: formats, min size, folders; reuse scanner rules/exclusions) → `processing`
  (preset: fast|balanced|advanced + toggles: dedup, classify, faces, ocr, captions) → `run` (`POST /projects/{id}/run` → chained jobs via existing
  workflow runner for the project's sources; job ids stored in state) → `review` (review-center summary scoped to project sources) → `organize`
  (layout/naming/mappings) → `preview` (create/attach managed archive + plan) → `archive` (execute approved plan) → `verify` (archive verify) → `done`.
- `GET /projects/{id}/status` → `{step, steps:[{id, state: todo|active|done|blocked, summary}], jobs:[…], review_counts, archive:{id,status}}`. Resumable after restart.
- Presets: `GET /projects/presets` → `[{id, name, description, criteria, processing}]` (Quick tidy, Full organize, Product catalog).

### Review center (`api/routes/review.py`, `review.py`)
- `GET /review/summary?source_ids=` → `{kinds: [{kind, label, count, link}]}` for: `uncertain_duplicates`, `bulk_duplicates` (high-confidence eligible),
  `category_conflicts`, `ambiguous_categories`, `uncertain_origin` (dup groups with uncertain best original), `unnamed_people`, `failed_files`,
  `archive_changes` (previewed plans' pending ops), `archive_conflicts`.
- `GET /review/items?kind=&sort=&source_ids=&limit=&offset=` → `{items: [{kind, key, content_id?, content_ids?, group_id?, category_id?, archive_id?,
  title, detail, score?, created_at?}], total}`; stable sort options per kind (confidence, size, date, name).
- `POST /review/dismiss {kind, key, state: dismissed|snoozed, until?}`; `DELETE /review/dismiss/{kind}/{key}`.
- Actions reuse existing endpoints (category feedback/bulk, organization, tags, duplicates decide/bulk, exclusions, archives plan ops).

### Ownership
| Owner | Paths |
|---|---|
| Backend agent | `workflow_projects.py`, `review.py`, `api/routes/{projects,review}.py` (+ router registration in `api/app.py`), `backend/tests/test_v040_m4_*.py` |
| UI agent A | navigation shell (`App.tsx`, nav/layout components), Overview, Organization projects wizard |
| UI agent B | Review center page + in-place image actions panel (no `App.tsx` edits; A registers the route `/review`) |
