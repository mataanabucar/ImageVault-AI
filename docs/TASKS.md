# Tasks & progress

## In progress
- WS-A Codex (core backend) — initial build running.
- WS-B Codex (dedup/quality/export/fixtures) — running.
- WS-C Sonnet (frontend) — initial build done (`npm run build` clean); applying R-A10..17 folder-source UX.

## Done (lead)
- Foundation: requirements, schema, API contract, shared interfaces, scripts.
- AI layer: `ai/{models,service,faces,jobs,categories}.py`, routes categories/ai/people. GPU verified (SigLIP 2 FP16 ~198 img/s, 858 MB VRAM).
- Native multi-select folder picker: `native_dialog.py`, `api/routes/native.py` (POST /fs/pick-folders).

## Queued: WS-A follow-up (dispatch when WS-A initial build completes) — R-A10..R-A17
1. `POST /sources/batch {paths, confirm_drive}` → {added, rejected:[{path,reason}], absorbed:[{child_id,into_id}]}; POST /sources uses same logic.
2. Overlap: new path inside an existing source ⇒ reject "already covered by <path>"; new path containing existing sources ⇒ create parent, re-parent child files (update source_id + rel_path, no re-hash), carry over child folder overrides, delete child source rows.
3. Drive roots require confirm_drive=true (else reject with reason "drive root requires confirmation").
4. Source metadata: label default = folder name; store drive letter, volume label + serial (GetVolumeInformationW), drive type (GetDriveTypeW fixed/removable/network; SSD/HDD via best-effort query) → expose in Source (contract: add `drive_letter`, `volume_label`, `volume_serial` optional fields).
5. Scans of selected sources only (ScanRequest.source_ids); never auto-add drives. Volume-serial remap: if source root missing but a volume with the same serial is mounted at another letter, report it (no auto-rescan).
6. Tests for overlap/absorb/no re-hash on adding a parent source.
7. Wire `api/routes/native.py` router into app.py; `items_for_content_ids(conn, hits, flt, limit)` helper in routes/images.py for semantic search; runner `get_job(job_id) -> Job`.

## Next (lead)
- Integrate WS-A/WS-B, full pytest, synthetic library scan, launch app, Playwright smoke.
- Codex adversarial safety review at the Phase 1+2 milestone.
