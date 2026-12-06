# Universal classification acceptance results

The General Photo Organization acceptance library was re-evaluated on December 5, 2026 (Eastern time) using the existing SigLIP model, 2,256 cached image embeddings, detector and faces evidence, 790 cached OCR records and application thumbnails. The preview points to this isolated library on port 8784 and uses Hierarchy as its organizational basis. The [original baseline](GENERAL-ACCEPTANCE-BASELINE-v0.4.0.md) and consistent SQLite snapshots are preserved under the preview data directory in `backups/universal-baseline-20bce6f`.

## Comparison with the baseline

| Output | Baseline | Revised |
| --- | ---: | ---: |
| Images evaluated | 2,256 | 2,256 |
| Specific destination | 1,535 | 1,884 |
| Broad destination only | 627 | 193 |
| Needs review | 94 | 179 |
| Other Images | 592 | 1 |
| Isolated hand-dyed garment destination | 1,252 | 1,211 |

The revised hand-dyed destination retained 1,209 of its previous 1,252 images and gained two. Of the 43 previous assignments that moved, 18 went to review, 12 to textures, 10 to artwork and three to the broad graphics and artwork branch. The thumbnails showed both close-up patterns and real garments in this boundary. Confirmed garments in that boundary are useful learning examples.

| Broad branch | Total | Specific destination counts |
| --- | ---: | --- |
| Garment Product Photography | 1,214 | Hand-Dyed Garments 1,211, Other Garments 2 |
| Screenshots and Digital Reference | 285 | Screenshots 185, Digital Reference Images 61 |
| 3D Renders and Design Assets | 126 | CAD and 3D Design 126 |
| Graphics, Artwork and Illustrations | 122 | Templates and Masks 73, Artwork 13, Illustrations 5 |
| Personal and Family Photography | 112 | Selfies and Personal Portraits 60, Casual Personal Photography 23, Events and Celebrations 3, Family and Friends 1, Group Photographs 1 |
| Documents and Scanned Pages | 78 | Book Pages 53, Scans and Document Photos 23 |
| General Products and Objects | 52 | Broad only |
| Textures and Patterns | 38 | Broad only |
| Graphics and Marketing | 36 | Logos 35, Marketing Compositions 1 |
| People and Apparel Photography | 8 | Models in Hand-Dyed Garments 6, Lifestyle Garment Photography 2 |
| Vehicles | 2 | Broad only |
| Animals and Pets | 1 | Broad only |
| Nature and Landscapes | 1 | Broad only |
| Technology and Electronics | 1 | Broad only |
| Other Images | 1 | Broad only |
| Food and Drinks, Home and DIY Projects, Travel and Locations | 0 | No automatic assignments |
| Needs Review | 179 | 127 weak or competing domains, 32 person and isolated-product conflicts, 20 person and graphic conflicts |

These are model outputs. Independent accuracy is pending human review of the held-out sample.

## Spot-checks and remaining errors

- Personal images previously assigned to the apparel branch, including a family photograph (1353), a casual group scene (1320) and a selfie (1315), now land in Personal and Family Photography. A non-garment product (1789) moved from Other Garments to General Products and Objects.
- Five inspected white silhouettes (254, 299, 326, 374 and 509) now land in Templates and Masks. The conflicting silhouette (452) remains in review. Three patterned cutouts with person detections (285, 1112 and 1148) went to review instead of becoming models or garment-only products. The stored detector boxes and scores remain available.
- Two copies of a pink patterned garment (107 and 220) still land in Other Garments. The remaining Other Images item (2248) is a repeating graphic that fits the textures or graphics boundary. Other spot errors include an icon sheet assigned to Animals (1236), a logo composition assigned to Nature (1598), and a personal image assigned to Vehicles (1346).
- The library preview contains 32 destination folders including the Unsorted fallback for 179 images. It reports zero competing organizational assignments. The final general-purpose database was checkpointed as `general-revised-validated.db`. The full hierarchy and categories previews are stored in `backups/universal-baseline-20bce6f/revised-dry-run-preview.json`.

## Supervised trial

Open [Supervised trial](http://127.0.0.1:8784/calibration?sample=trial) in the active general-purpose library. The 18 pending images cover personal photos, products, garments, conflicting detections, masks, logos, textures, CAD, screenshots and printed pages. Correcting **Broad content type** changes the attribute group immediately. Optional labels can be left blank. The **Use AI prediction** action marks a saved label as AI-assisted. AI-assisted labels are excluded from reference learning and independent accuracy.

The original 100 sample rows match the baseline, including 40 boundary cases and 30 random learning images, plus 30 independent held-out images. The trial is a filter over the learning set and all labels remain pending. The original learning and held-out halves had no overlaps in their stored visual duplicate groups. Pending held-out items omit classifier suggestions and reject AI-assisted saves.

| Candidate learning images for the next pass | What they cover |
| --- | --- |
| 1187, 1182, 1841, 1890 | Electronic device, shelving boundary, technical product reference and tool attachment |
| 1318, 1854, 1346 | Personal dining versus food, bicycle product and person versus vehicle |
| 1236, 1339, 1598 | Animal-icon sheet versus animal photography, people in an outdoor context, logo versus landscape |
| 285, 1112, 1148, 107 | Garment cutouts with person alerts and a fabric-pattern boundary |
| 2248 | Repeated graphic versus texture |

The candidate examples exclude pending held-out items. The general-purpose library has limited positive coverage for pets, landscapes, plated food, travel and home projects. Those domains need independently verified positive examples as well as the boundary examples above.

## Preservation and validation

- The actual Diamond Dyes library retained all 88 confirmed records, 58 learning examples, 30 additional pending held-out records, its garment taxonomy and both managed archives. Re-evaluating a checkpoint copy with its existing fashion profile reproduced all 1,388 assignments, statuses and confidence scores.
- The general-purpose source registration and 2,903 indexed file rows, 943 duplicate groups and 3,953 pair-evidence rows match the checkpoint. Cached image embeddings, detections and OCR match the checkpoint. Validation used cached data and synthetic fixtures, with production and the managed archives kept intact.
- Windows regressions use synthetic offline, recall-on-open, recall-on-data-access, pinned and unpinned states. The real OneDrive source stayed untouched by the acceptance workflow. See the [Windows file attribute definitions](https://learn.microsoft.com/windows/win32/fileio/file-attribute-constants).
- The backend suite passed 459 tests. After final changes, 59 targeted backend tests and all 16 browser checks passed. The frontend production build passed.
- The [verification follow-up](VERIFICATION-PERFORMANCE-v0.4.0.md) records the 487-second bottleneck and the review of 16 cached visual duplicate groups.
