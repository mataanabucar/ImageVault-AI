# Tasks & progress

## Status (v0.4.0 development)

- M1 v0.3.1 is implemented, including category rules, evidence, search and exact-plan consolidation.
- M2 managed archives, adoption, sync and recovery are integrated with the latest safety fixes.
- M3 organizational categories and mappings feed managed archive plans.
- M4 projects, workspace navigation and the Review center are integrated and browser-tested.
- Universal classification, context-sensitive calibration and cloud-only source protection are in the isolated preview. The 18-image supervised trial and [general-purpose acceptance results](GENERAL-ACCEPTANCE-RESULTS-v0.4.0.md) are ready for review.
- Reference learning and organizational correctness (Dec 7, 2026): confirmed destinations are authoritative everywhere, explicit Unknown / Not applicable label states, a verified broad-domain learning stage, positive-only correction suggestions and learning diagnostics. The configuration is frozen for the independent held-out evaluation. See [reference learning](REFERENCE-LEARNING-v0.4.0.md).
- Production promotion is pending explicit acceptance. See docs/RELEASE-v0.4.0.md for validation and limits.

## Status (release 0.3.0)
v0.3.0: AI modes + model manager, OCR/caption full-text search, face tools, named libraries, backup/restore,
configurable workflow + review queue, archive verification, storage page, saved searches, settings UI.
See docs/RELEASE-v0.3.0.md.

## Status (release 0.2.0)
v0.2.0: measured performance work (scan 3.8x, duplicates 2.2x, AI 2.0x at 10k images), detector-assisted categories
(macro F1 0.692 -> 0.861), higher-resolution faces, performance profiles + quick benchmark, automatic workflow.
See docs/BENCHMARK-v0.2.0.md.

## Status (release 0.1.0)
Done: Phases 1-3 MVP (folder sources, scanning, exclusions, exact + visual dedup, best-original, review UI,
verified copy-only export, CUDA categories, semantic/reference search, people counts, optional faces),
audit #1 fixes, recheck #2 realistic fixes. See docs/TEST-RESULTS.md.

## Remaining

- Profile duplicate verification on synthetic sources. The general-purpose baseline took 487 seconds against a 71-second ETA. See [verification performance follow-up](VERIFICATION-PERFORMANCE-v0.4.0.md) for the code review and measurement plan.
- Residual adversarial-race items from recheck #2 (C1, C2, H1, recovery journal, M3-M5): handle-relative creation/pinning.
- Codex re-verification of the post-recheck fixes before broad real-folder use.
- Calibrate category/dedup thresholds on real libraries; face detection at higher resolution.
- Florence-2 captions for semantic search (currently used only for export filenames, D-18).
- Materialized gallery order for libraries over ~100k images (pages ~0.4 s today); hard-disk benchmark on real HDDs.
- Real RAW/HEIC fixtures.
