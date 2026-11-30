# Test results

## Safety audit #1 (Codex gpt-6.2-sol xhigh, read-only, commit ca88c9d)

Verdict: no source deletion path; real-folder rollout HELD pending fixes below.

## CRITICAL — Hold the real-folder rollout

**Yes, an existing source photo can be modified.** I found a write path through export recovery. I found no source-file deletion operation. Source removal deletes index records.

- **Manifest recovery can append to an original.** If a resume manifest is replaced with a hard link to a source JPEG between `lstat()` and `open("ab")`, the next journal write appends JSON to the JPEG. Open without following reparse points, then verify file identity and link count on the opened handle before writing. [export/service.py:89](backend/imagevault/export/service.py:89)
- **A junction swap redirects export writes into a source.** Export checks the parent, fsyncs an intent, then creates the file by path. If the parent becomes a junction to a source in that interval, `xb` can create a new file there. Pin and validate directory handles, then create the file relative to the verified parent. [export/service.py:139](backend/imagevault/export/service.py:139) · [safety.py:77](backend/imagevault/safety.py:77)
- **Stale exact matches can hide an edited original.** After indexing two identical JPEGs, edit the non-preferred copy. Export still selects one file by cached content ID, and the quarantine preview can list the edited copy as redundant. Revalidate every path slated for omission or quarantine and retain changed or unreadable files for review. [export/selection.py:87](backend/imagevault/export/selection.py:87) · [export/service.py:370](backend/imagevault/export/service.py:370)
- **Thumbnail similarity can become a confirmed removal recommendation.** A localized retouch or small burst-frame change can pass the blurred thumbnail thresholds before edit detection runs. A quality-score gap then confirms the group and lets export omit the other image. Require stronger original-resolution evidence or explicit review before suppressing non-byte-identical files. [dedup/relations.py:156](backend/imagevault/dedup/relations.py:156) · [dedup/engine.py:207](backend/imagevault/dedup/engine.py:207)

## HIGH

- **Filesystem aliases bypass overlap checks and pruning.** Two UNC shares exposing the same directory can retain distinct resolved path strings. The app can accept an export inside a source through the second share and later scan that export through the first. Compare directory identities along both ancestor chains and reject destinations whose identity cannot be established. [export/paths.py:14](backend/imagevault/export/paths.py:14) · [scanner/discovery.py:41](backend/imagevault/scanner/discovery.py:41)
- **A scan can leave the selected tree.** If a registered folder becomes a junction after the initial check, `canonical_path()` follows it and the scanner treats the target as the selected root. Pin the registered directory identity and walk relative to verified handles. [scanner/pipeline.py:315](backend/imagevault/scanner/pipeline.py:315)
- **A queued scan can silently change targets.** Delete the highest-ID source while its scan is queued, then add a different folder. SQLite can reuse the ID, and the queued job scans the replacement. Use non-reusable source IDs or validate the submitted source identity at execution. [db/schema.sql:11](backend/imagevault/db/schema.sql:11) · [scanner/pipeline.py:445](backend/imagevault/scanner/pipeline.py:445)
- **A reconnect can mark unvisited photos missing.** A scan can break when the drive goes offline, see it online during the final check, and reconcile an incomplete walk as complete. Record incomplete coverage and skip missing-file reconciliation for that run. [scanner/pipeline.py:402](backend/imagevault/scanner/pipeline.py:402)
- **Default export can suppress uncertain members.** In an uncertain group with two close contenders and a lower-ranked third image, the default policy omits the third and can propose it for quarantine. Retain every member of an unreviewed uncertain group. [export/selection.py:99](backend/imagevault/export/selection.py:99) · [export/service.py:368](backend/imagevault/export/service.py:368)
- **Interrupted exports leave partial files and can finish incomplete.** A crash can leave a partial file at the final name and resume under a numbered name. Graceful shutdown marks the active item `error`, which resume skips before reporting `completed`. Stage under an exclusive temporary name, publish only after verification, and retry interrupted items. [export/service.py:232](backend/imagevault/export/service.py:232) · [export/service.py:261](backend/imagevault/export/service.py:261) · [export/service.py:319](backend/imagevault/export/service.py:319)

## MEDIUM

- **Some review decisions have no effect on export.** Dismissing an exact group persists, but export still chooses one path per content ID before applying visual-group decisions. Honor exact-group decisions during file selection. [export/selection.py:87](backend/imagevault/export/selection.py:87) · [export/selection.py:127](backend/imagevault/export/selection.py:127)
- **RAW/JPEG pairing can link different burst frames.** Matching camera model and capture second bypasses pixel verification. Require image evidence before presenting the files as a pair. [dedup/relations.py:91](backend/imagevault/dedup/relations.py:91) · [dedup/relations.py:144](backend/imagevault/dedup/relations.py:144)
- **Dry-run changes persistent state.** An unused export preview can block later source registration, and quarantine preview writes a manifest. Keep previews transient and reserve export roots on execution. [export/service.py:46](backend/imagevault/export/service.py:46) · [api/routes/sources.py:101](backend/imagevault/api/routes/sources.py:101) · [export/service.py:390](backend/imagevault/export/service.py:390)
- **Read retries lack a hard ceiling.** Preferences can set a very large retry count, so an unreadable file on a mounted drive can stall a scan. Cap attempts and total retry time. [api/routes/system.py:125](backend/imagevault/api/routes/system.py:125) · [scanner/pipeline.py:115](backend/imagevault/scanner/pipeline.py:115)
- **CORS does not authorize export execution.** The launcher binds to loopback, but the execute endpoint accepts a bodyless confirmation request from any client that reaches it. A non-loopback launch exposes the same endpoint. Require a per-session token for mutations and enforce loopback access. [scripts/start.ps1:14](scripts/start.ps1:14) · [api/app.py:40](backend/imagevault/api/app.py:40) · [api/routes/exports.py:100](backend/imagevault/api/routes/exports.py:100)


## Fixes after audit #1
- Codex WS-A/WS-B fixed all 15 findings (commit 0ba2abb).
- Lead integration fixes: canonical long-form data dir and export root (8.3 names broke handle checks); one shared same-origin rule (loopback Host literal only).

## Safety recheck #2 (Codex, high effort, read-only, diff ca88c9d..0ba2abb) — verdict NO-GO
Resolved: H2 scan escape, H3 queued-scan target change, H4 reconnect marks missing, H5 uncertain members suppressed,
H6 interrupted exports, M1 exact-group dismissal, M2 RAW/JPEG pairing.
Then fixed by the lead (Claude), each with a regression test:
- NEW-H: one unreadable folder stopped the whole walk → coverage gap now only skips missing-file reconciliation (`scanner/pipeline.py`); test `test_unreadable_subfolder_does_not_stop_walk`.
- NEW-H: retry deadline aborted successful slow reads → the deadline now limits only waits between failed attempts.
- C3: omitted "byte-identical" copies are fully re-hashed (BLAKE3) at plan, execute and quarantine; test `test_same_size_edit_with_preserved_mtime_is_not_omitted`.
- C4: export omits non-identical images only from groups the user reviewed (R-C5); test `test_unreviewed_confirmed_groups_omit_nothing`.
**Residual (adversarial / out of scope, NOT independently re-verified by Codex):**
- C1: a single-link manifest replacement inside the app data dir.
- C2: a junction swap during staging creation (Windows pins use attribute-only access).
- H-recovery: a substituted journal deleting a staging-shaped file.
- H1: a narrower UNC share rooted inside an export root.
- POSIX publication race (not applicable on Windows).
- M4: an OS-blocking read.
- M5: the job-resume route has only the middleware checks.
- M3: dry-run previews persist as records.

Threat model for all of these: each needs a malicious local process racing the app or write access to the app data folder.

## Results (commit after recheck fixes)
| Suite | Result |
|---|---|
| Backend pytest (scanner, sources, dedup, export, safety regressions, AI incl. real CUDA inference) | **71 passed** |
| E2E API validation on synthetic library (`tools/validate_e2e.py`) | **49/49** (folder overlap reject/absorb, drive-root confirm, nested exclusion, 5 system dirs pruned, AppData user image kept, corrupt + wrong-extension handled, exact + 8 visual dups grouped, 3 variants preserved, burst + RAW/JPEG not merged, true original recommended, CUDA categorization, semantic search, dry run writes nothing, dest-inside-source rejected, review-first export, 9/9 copies BLAKE3-verified, pre-existing dest file untouched → `original-1.jpg`, all 32 source files byte+mtime identical) |
| Playwright UI smoke (`frontend/e2e/ui-smoke.mjs`) | **11/11**, no page errors / 5xx |
| Playwright consolidation flow (`frontend/e2e/ui-export.mjs`) | **PASS** (confirmation gate, 9 copied, 9 verified) |
| Native folder picker | Real dialog opened via API, auto-cancelled → `{"paths":[],"cancelled":true}` |
| Synthetic duplicate accuracy (WS-B) | 100% precision / 100% recall (36 pairs) |

## Benchmark — 1,500 synthetic 1600×1200 JPEGs (364 MB, SSD), RTX 4060 Ti
| Stage | Time | Rate | Peak CPU | Peak app RAM | Peak GPU / VRAM (system) |
|---|---|---|---|---|---|
| Full scan: hash + decode + thumbnail + visual hashes + quality + dedup | 156 s | 9.6 img/s | 40 % | 276 MB | 86 % / 4.6 GB |
| Incremental rescan (unchanged) | 1.0 s | 1,455 files/s | 3 % | 231 MB | — |
| AI: SigLIP 2 FP16 + person detection, 1,345 unique (incl. ~20 s model load) | 78 s | 17.3 img/s | 24 % | 3.0 GB | 100 % / 7.6 GB |

Results: 155 exact duplicates and 134 visual groups (86 confirmed, 48 uncertain).

VRAM is system-wide (other apps use about 1.5 GB). Pure SigLIP embedding measured about 198 img/s, so the person detector dominates AI time. Scan throughput is CPU/decode-bound (quality metrics and visual hashes on full-resolution pixels).

## Archival master / derivative release
- Backend pytest **75 passed**. New `test_derivatives.py` covers:
  - PNG→lossy WebP (same dims, protected in a website project) and PNG→JPEG → PNG archival master; web-optimized / compressed derivatives; smaller WebP web-optimized; edit = meaningful variant.
  - JPEG→PNG conversion trap → camera JPEG stays master (blockiness).
  - Bulk preview, confirm and token required; apply → export omits the derivatives; quarantine never lists protected assets; undo.
  - Blockiness backfill.
- E2E 49/49, UI smoke 11/11, consolidation flow PASS, bulk review UI (`frontend/e2e/ui-bulk.mjs`) 8/8.
- Replica of the reported real case (lossless PNG 1584² vs 100 KB lossy WebP in a Shopify project): PNG = archival master; WebP = web-optimized derivative 0.99 (protected); previously uncertain "comparable quality".
