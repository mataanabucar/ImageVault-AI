# Tasks & progress

## Status (release 0.1.0)
Done: Phases 1-3 MVP (folder sources, scanning, exclusions, exact + visual dedup, best-original, review UI,
verified copy-only export, CUDA categories, semantic/reference search, people counts, optional faces),
audit #1 fixes, recheck #2 realistic fixes. See docs/TEST-RESULTS.md.

## Remaining
- Residual adversarial-race items from recheck #2 (C1, C2, H1, recovery journal, M3-M5): handle-relative creation/pinning.
- Codex re-verification of the post-recheck fixes before broad real-folder use.
- Calibrate category/dedup thresholds on real libraries; face detection at higher resolution.
- Florence-2 captions for semantic search (currently used only for export filenames, D-18).
- Phase 4: large-library profiling (>100k), resource governor UI, real RAW/HEIC fixtures.
