# ImageVault AI — Requirements (AUTHORITATIVE)

This is the single authoritative requirements source. Other docs and agent files
reference requirement IDs (`R-…`, `S-…`) instead of repeating them.

## 1. Objective
A locally running Windows application that discovers, deduplicates, categorizes and
consolidates images scattered across multiple drives, nested backups and directories.
Retain images intentionally photographed/created/downloaded/received/saved by the user;
exclude OS files, application resources and auto-generated assets.
Priorities: **data safety > accuracy > performance > automation**, full privacy (no uploads,
no paid AI APIs; all analysis local).

## 2. Safety (S-*) — override every other requirement
- S-1 Source drives are read-only. Source files are only ever opened for reading.
- S-2 Never scan real personal drives during development; use synthetic fixtures only.
- S-3 Never upload images or derived data to external services.
- S-4 Never delete source files automatically. No delete code path exists in MVP.
- S-5 Never modify original image metadata.
- S-6 Never overwrite existing destination files (exclusive-create only).
- S-7 Destination folders can never be scanned; sources inside destinations and
      destinations inside sources are rejected.
- S-8 Copied files are checksum-verified (BLAKE3) after copy.
- S-9 Original paths and metadata are preserved; manifests record source→dest mapping.
- S-10 Transaction-safe operation logs and recovery manifests (append-only JSONL, fsync).
- S-11 Confirmed duplicates are explicitly distinguished from uncertain matches.
- S-12 Destructive source-file operations require separate explicit user approval
       before they are even implemented. (Quarantine/restoration = *planning only*.)
- S-13 No blanket admin access / unrestricted filesystem permission requests.
- S-14 Failing drives, read errors and disconnections are handled without destructive
       or aggressive retries (bounded, backed-off, logged, then skipped).
- S-15 Origin classification is probabilistic; nothing is discarded based on it.

## 3. Functional requirements

### R-A Discovery
- R-A1 Select multiple drives, directories, nested backup locations.
- R-A2 Recursive discovery via `os.scandir`.
- R-A3 Formats: JPG/JPEG, PNG, WebP, GIF, BMP, TIFF, HEIC/HEIF, common RAW (CR2, CR3,
       NEF, ARW, DNG, ORF, RW2, RAF, PEF, SRW) where practical.
- R-A4 Detect supported images with incorrect/missing extensions (magic-byte sniffing).
- R-A5 Handle hidden dirs, inaccessible files, corrupted images, disconnected drives.
- R-A6 Prevent symlink/junction recursion (and reparse-point loops).
- R-A7 Incremental, resumable scans (size+mtime change detection, persisted checkpoints).
- R-A8 Progress, speed, errors and ETA tracking; pause/resume/cancel.
- R-A9 Results persist across restarts.
- R-A10 **Folder-based scanning is the primary workflow.** Users add source *folders* via a
        native Windows folder picker (multi-select) or typed path, from internal, external
        and network drives. Whole-drive sources are optional and require explicit
        confirmation; nothing outside explicitly selected sources is ever scanned.
- R-A11 Each source folder is scanned recursively by default and can be individually
        enabled, disabled, removed (from the index only) or rescanned.
- R-A12 Overlapping sources never cause duplicate indexing: adding a folder inside an
        existing source is rejected as "already covered"; adding a parent of existing
        sources absorbs them (their files are re-parented, not re-hashed).
- R-A13 Users can exclude specific nested folders within a source (folder overrides).
- R-A14 Preserve per source: folder name/label, drive letter, volume label/serial, drive
        type (fixed/removable/network; SSD/HDD where detectable) and each file's original
        relative path.
- R-A15 Adding sources later never reprocesses unchanged images: unchanged files are
        skipped by size+mtime; byte-identical content already analyzed is reused by BLAKE3.
- R-A16 Configured sources persist between sessions. Duplicates are detected globally
        across all sources regardless of drive.
- R-A17 System/application asset filtering (R-B) still applies inside selected folders.

### R-B User-origin filtering
- R-B1 Score user-origin from path, directory structure, metadata, naming patterns,
       image characteristics.
- R-B2 Include (examples): personal photos, Downloads, Desktop/Documents images,
       camera/phone backups, old Windows user profiles, cloud backups, personal project
       folders, logos/artwork, screenshots, product photography, business/marketing
       assets, AI-generated images, wallpapers, intentionally downloaded graphics.
- R-B3 Exclude by default: Windows system dirs, Program Files resources, browser caches,
       temp files, System Volume Information, app icons, installed game textures,
       node_modules/package deps, thumbnail caches, other recognized app resources.
- R-B4 Do NOT blanket-exclude AppData or generic dir names; some contain user images.
- R-B5 Configurable rules, folder overrides, exclusion explanations, and an
       uncertain-origin review queue.

### R-C Duplicate detection
- R-C1 Global across all sources regardless of names/locations.
- R-C2 Distinguish: byte-identical, visually identical, recompressed, resized,
       format-converted, cropped, edited, artificially upscaled, similar-but-different.
- R-C3 Staged candidate generation + verification; no exhaustive O(n²) comparison.
- R-C4 No transitive chaining merging unrelated images into one group.
- R-C5 Preserve edited photos, bursts, RAW/JPEG pairs and uncertain matches unless
       explicitly reviewed.

### R-D Best-original selection
- R-D1 Recommend best version per group using: genuine detail, resolution, compression
       artifacts, original EXIF, sharpness, format & bit depth, artificial upscaling,
       watermarks, file integrity, capture info; file size only as a secondary signal.
- R-D2 Largest/highest-resolution is not automatically best.
- R-D3 Explain each recommendation; allow manual override.
- R-D4 Insufficient confidence ⇒ keep multiple candidates for review.

### R-E AI categorization
- R-E1 Overlapping, customizable categories: People, Individual portraits, Group photos,
       Family & events, Travel, Nature, Animals, Vehicles, Home, Logos, Artwork,
       Illustrations, Graphic designs, Textures, Business assets, Product photography,
       Documents, Screenshots, Memes, Wallpapers, Downloaded images, AI-generated
       (when identifiable), Uncategorized, Needs review.
- R-E2 Multiple categories per image; custom categories; adjustable thresholds; manual
       corrections; bulk assignment.
- R-E3 Optional local face grouping, user-named groups, people-count filters.
- R-E4 AI-generated and personal-origin detection are never presented as reliable.

### R-F Search
- R-F1 Natural-language search; reference-image similarity search.
- R-F2 Filters: categories (required/excluded), filename/path, date range, source,
       dimensions, format, people count, quality, duplicate status, origin confidence.
- R-F3 Combined AND/OR/NOT filtering.
- R-F4 Semantic similarity scores are labelled distinctly from calibrated probabilities.

### R-G Consolidation & export
- R-G1 Consolidate unique images into a master library.
- R-G2 Layouts: by category, year/month, person, original folder structure, custom template.
- R-G3 Export preview, collision-safe filenames, metadata preservation (byte copy),
       original path tracking, checksum verification, manifests, duplicate quarantine
       *planning*, restoration *planning*, dry-run mode.
- R-G4 Copy-only consolidation.
- R-G5 Multiple category assignments are virtual (DB), not redundant physical copies.

## 4. Interface (R-UI)
Professional desktop-style workstation (dense, not a landing page). Workspaces:
Dashboard, Sources, Image Library (virtualized gallery, sort/filter, details panel, bulk
select), Duplicate Review (side-by-side, zoom, metrics, confidence, recommendation,
override), Categories, People, Advanced Search, Exclusions, Consolidation, Settings &
Activity. Dark/light mode, keyboard navigation, efficient bulk operations.

## 5. Hardware & performance (R-P)
Target: RTX 4060 Ti 8 GB, 16 GB RAM. Initial, benchmark-adjusted defaults:
GPU budget 5 GB; app RAM 6 GB; FP16 where validated; AI batch 32 (adaptive ≤64, shrink on
OOM); one large GPU model at a time; on-demand loading; CPU fallback; configurable CPU
workers; 1–2 scan workers per HDD; DB/thumbnails on SSD; persistent caches.
Pipeline ordering: cheap path filtering → size grouping → exact hash → dedupe bytes →
visual hashes from normalized pixels → verification → AI on unique representatives.
Bounded queues, streaming, minimal random HDD reads, never load the whole library in RAM.
Live CPU/RAM/GPU/VRAM/disk throughput/images-per-second metrics.

## 6. Testing (R-T)
Synthetic library with: exact dups, renamed dups, recompressed, resized, format-converted,
cropped/edited, upscaled, similar-but-different, logos/artwork, simulated system/app
assets, nested backups, corrupted images, conflicting destination filenames.
Validate discovery, exclusions, global dedup, recommendations, variant preservation,
actual GPU inference, persistence, responsive UI, checksum-verified export, unmodified
sources. Measure CPU/GPU/RAM/VRAM/throughput. Independent Codex adversarial reviews of
grouping, data-loss risk, filesystem ops, concurrency, recovery.

## 7. Phases
1 Foundation (scan, exclusions, index, exact dups, gallery, thumbnails) →
2 Intelligent dedup (visual candidates, verification, best-original, review UI,
  verified copy-only export) →
3 Local AI (CUDA classification, categories, semantic & reference search, people,
  faces, advanced filters) →
4 Optimization & reliability (resumability, resources, large libraries, incremental
  indexing, error handling, dry-run quarantine/recovery plans, audits, Playwright).
