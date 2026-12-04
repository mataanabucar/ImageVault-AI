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
