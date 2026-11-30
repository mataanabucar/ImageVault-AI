# HTTP API (contract) — models in `backend/imagevault/api/schemas.py`

Base `http://127.0.0.1:8765/api`. Vite dev server (5173) proxies `/api` here.

| Method | Path | Body → Response | Owner |
|---|---|---|---|
| GET | /health | → Health | A |
| GET | /system | → SystemMetrics (live CPU/RAM/GPU/VRAM/disk/img/s) | A |
| GET/PUT | /settings | partial dict → Settings.to_public_dict() | A |
| GET | /stats | → Stats (dashboard) | A |
| GET | /activity?level=&limit= | → ActivityEntry[] | A |
| GET/POST | /sources | SourceIn → Source | A |
| PATCH/DELETE | /sources/{id} | SourcePatch → Source (DELETE removes from index only, never touches files) | A |
| GET | /fs/browse?path= | → FsBrowse (no path ⇒ drives) — fallback picker | A |
| POST | /fs/pick-folders | {multiple?: bool, initial?: str} → {paths: str[], cancelled: bool} — opens the native Windows folder dialog on this PC | Lead |
| POST | /sources/batch | {paths: str[], confirm_drive?: bool} → {added: Source[], rejected: [{path, reason}], absorbed: [{child_id, into_id}]} | A |
| POST | /scan | ScanRequest → Job | A |
| GET | /jobs?limit= , /jobs/{id} | → Job[] / Job | A |
| GET | /jobs/{id}/errors | → JobError[] | A |
| POST | /jobs/{id}/pause , /resume , /cancel | → Job | A |
| POST | /images/query | ImageQuery → ImagePage | A |
| GET | /contents/{id} | → ImageDetail | A |
| GET | /thumbs/{content_id} | → image/webp | A |
| GET | /contents/{id}/preview?max=2048 | → image/jpeg (rendered from source, read-only) | A |
| POST | /files/override | OverrideRequest → {updated} | A |
| GET/POST | /rules | RuleIn → Rule | A |
| PATCH/DELETE | /rules/{id} | RulePatch → Rule (built-ins: disable only) | A |
| GET/POST | /overrides | FolderOverrideIn → FolderOverride | A |
| DELETE | /overrides/{id} | | A |
| GET | /exclusions/dirs?offset=&limit= | → {items: ExcludedDir[], total} | A |
| GET | /exclusions/files?offset=&limit= | → ImagePage (excluded) | A |
| POST | /rules/test | {path} → RuleTestResult | A |
| GET | /duplicates/summary | → DupSummary | B |
| GET | /duplicates/groups?kind=&status=&offset=&limit=&expand= | → DupGroupPage | B |
| GET | /duplicates/groups/{id} | → DupGroup (members filled) | B |
| POST | /duplicates/groups/{id}/decision | DupDecision → DupGroup | B |
| POST | /dedup/run | → Job | B |
| POST | /exports/plan | ExportRequest → Export (planned, items stored) | B |
| GET | /exports , /exports/{id} | → Export[] / Export | B |
| GET | /exports/{id}/items?status=&offset=&limit= | → {items: ExportItem[], total} | B |
| POST | /exports/{id}/execute | → Job (refused if dry_run plan unless `?confirm=1` converts) | B |
| POST | /exports/quarantine-plan | → QuarantinePlan (dry-run manifest only) | B |
| GET/POST | /categories | CategoryIn → Category | Lead |
| PATCH/DELETE | /categories/{id} | CategoryPatch → Category | Lead |
| POST | /categories/bulk | BulkCategoryRequest → {updated} | Lead |
| GET | /ai/status ; POST /ai/run | → AiStatus / Job | Lead |
| POST | /search/semantic | {query, filter?: ImageQuery, limit} → {items: ImageItem[] with semantic_score} | Lead |
| POST | /search/image | multipart file or {content_id} → same | Lead |
| GET | /people/clusters ; PATCH /people/clusters/{id} {name} | FaceCluster | Lead |
| GET | /people/clusters/{id}/faces ; POST /people/faces/{id}/assign {cluster_id} | Face | Lead |
| GET | /faces/{id}/crop | image/jpeg | Lead |

Errors: `{"detail": str}` with 4xx/5xx. Safety refusals → 409 with `detail` starting `"SAFETY:"`.
Non-`/api` paths serve `frontend/dist` (SPA fallback) when built.
