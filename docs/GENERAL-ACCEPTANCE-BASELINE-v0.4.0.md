# ImageVault AI v0.4.0 - General-purpose acceptance baseline (6 December 2026)

Library: "General Photo Organization - Acceptance Test" (`403b4210c98946e0ac17f0e867dc6bcc`), development preview
on port 8784. Source: `D:\Users\mabuc\OneDrive\Pictures` (read-only, recursive). Classification logic unchanged
from checkpoint `20bce6f`. Production, Diamond Dyes data and existing archives untouched (Diamond Dyes snapshot:
`backups/checkpoint-20bce6f-before-general-testing.db`).

## Pre-flight
| Item | Value |
|---|---|
| Files / folders | 2,978 files in 264 folders, 12.84 GiB |
| Supported images | 2,902 (png 2,171, jpg/jpeg 523, webp 206, gif 1, avif 1), 10.39 GiB |
| OneDrive cloud-only placeholders | 0 (no offline / recall-on-access attributes, no reparse points) |
| System | 28 logical CPUs, 15.8 GiB RAM (1.9 GiB free at start: browsers / editors), RTX 4060 Ti 8 GiB (3.35 GiB used by other apps), C: 1,561 GiB free, D: 170 GiB free |

Note: the scanner has no explicit cloud-placeholder handling; it would open (and so hydrate) online-only files.
Not triggered here (none present), but should be guarded before scanning other OneDrive folders.

## Processing (workflow: scan, dedup, classify, faces, index; OCR / captions off as for Diamond Dyes)
Total 12 min 25 s (02:02:23-02:14:48 UTC) + hierarchy evaluation 9 s. Sampled every 2 s.

| Stage | Duration | CPU avg / max | GPU avg / max | App RSS peak | VRAM peak (system) |
|---|---|---|---|---|---|
| scan (read + hash + decode) | 110 s (11.2 GB, ~100 MB/s) | 47 / 58 % | 31 / 73 % | 1.9 GB | 3.6 GB |
| verify | 487 s | 22 / 38 % | 5 / 58 % | 1.3 GB | 2.0 GB |
| publish (+ dedup) | 18 s | 7 / 15 % | 9 / 65 % | 3.0 GB | 5.0 GB |
| classify (SigLIP, detector) | 37 s (~61 img/s) | 6 / 9 % | 68 / 100 % | 3.2 GB | 6.8 GB |
| OCR detection (790 texts) | 62 s | 8 / 24 % | 72 / 100 % | 3.9 GB | 6.9 GB |
| faces | 20 s | 22 / 34 % | 2 / 19 % | 3.9 GB | 1.8 GB |
| hierarchy evaluation | 6-9 s | 8 % | 6 % | 4.6 GB | 2.9 GB |

Peaks: app 4.6 GB RSS; system RAM 14.8 GB used / 1.35 GB available (during scan, no failure); VRAM 6.9 GB system
(~3.5 GB ImageVault). Overall throughput 3.9 files/s (2,903 files). **Bottleneck:** `verify` takes 65 % of the
run at low CPU and GPU (ETA shown as 71 s) - documented, not optimized.

Results: 2,903 files -> 2,256 unique images + 1 corrupt (`trewtret.paint`, unsupported HEIF item type). Exact
duplicates: 252 groups / 898 files (646 redundant copies). Visual duplicates: 691 groups / 1,594 images.
Errors: 1 decode error; nothing skipped otherwise.

## Classification distribution (hierarchy basis)
Specific 1,535 / broad 627 / ambiguous 94 (95.8 % organized). Hand-Dyed Garments 1,252; Other Images 592; Unsorted
(ambiguous) 94; Models in Other Clothing 82; Other Garments 71; Models in Hand-Dyed 59; Logos 45; People broad 33;
Marketing 22; Body / Detail 4; Garment products broad 2.

## Visual verification (random contact sheets of app thumbnails)
- Hand-Dyed Garments: 48 / 48 sampled are hand-dyed garments - correct (the folder contains many product photos).
- Models in Other Clothing + People (broad) + Other Garments + Body / Detail (64 sampled): ~25 / 64 cross-domain
  errors - personal photos (selfies, family, friends, events) filed as fashion "models"; non-garment products
  (switches, shower head, firearm), an infographic and a website screenshot. 25 / 64 are white garment silhouette
  masks (digital assets, filed as garments).
- Garment-only person exclusion broken by the detector: tank / T-shirt silhouette masks are detected as a person
  (0.64-0.99), so 6 sampled masks became "Models in Other Clothing".
- Other Images / ambiguous / graphics (64 sampled): screenshots, book pages, 3D CAD renders, hardware, logos,
  textures, illustrations, landscape - no destination exists for them; 5 hand-dyed garments were missed here.
- Categories basis (v0.3 general categories) handles general content (Screenshots 371, Documents 61) but scatters
  the verified hand-dyed garments: AI-generated images 537, Product photography 433, Artwork 196, Textures 35,
  Nature 20 - "AI-generated" (an origin attribute) acts as a destination.

## Diagnosis
1. The hierarchy has no branches for personal photography, screenshots / documents, technology, 3D / artwork,
   textures: everything non-fashion collapses to Other Images or to People and Apparel (any detected person).
2. Person presence alone routes to fashion: personal photos become "models".
3. Detector false positives on garment silhouettes defeat the garment-only person exclusion.
4. Calibration UI shows only fashion attributes for every image.
5. Neither basis alone is adequate; the general categories carry the right signals for non-fashion content.

## Prepared
Calibration set: 40 boundary cases (personal photos in fashion, non-garment products, masks, screenshots,
documents, 3D renders, logos, textures, missed garments) + 60 random (30 learning, 30 held-out). Unlabelled;
no AI pre-labels. Dry-run archive preview available (`GET /api/hierarchy/preview`); no archives exist in this
library and nothing was planned or copied.
