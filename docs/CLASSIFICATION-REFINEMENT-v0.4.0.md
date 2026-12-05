# ImageVault AI v0.4.0 — classification engine refinement

Isolated development preview: http://127.0.0.1:8784 (library "Diamond Dyes - v0.4 Acceptance Testing").
Production (port 8765), original files and the archive destination were not touched. No source rescan; no new models.

## 1. Diagnosis

### Implementation defects (fixed)

| # | Defect | Evidence | Fix |
|---|---|---|---|
| D1 | A rules draft without "Must show" groups dropped the category prompts; with no required group the base score was 1.0 for every image. The rules editor always sends a rules draft, so previewing a built-in (Product photography) produced **1,388 / 1,388 strong**. Saving it would have assigned every image. | `rules.effective_rules`, `rules.evaluate` (`base = ones`) | Prompts become the required group when a rules document has none; a rules document with no positive evidence (no groups, `people.min`, `objects.require` or positive references) matches nothing. |
| D2 | Hard rejection reasons are stored as `{rule, detail}` objects; three UI components joined them as strings → `[object Object]`. | `CategoryRules.tsx`, `ExplainPanel.tsx`; types declared `string[]` | `reasonText()` formatter + corrected types; review items format reasons server-side. |
| D3 | No path from a hard rejection to a review queue. | Review Center kinds | New `hard_rejections` lane with per-category queues and links from the category Rejected tier. |
| D4 | Archive routing had no concept of "broad but reliable": an image either matched a narrow user rule or fell to *Needs Category Review*. 1,223 detected-person images had no rule able to say "people photography" without also demanding ice dye, catalog styling, etc. | `organization.resolve` + narrow custom rules | Hierarchical classification (section 2) with broad parents and specific children. |

### Not defects (verified)

- **Cached evidence matches current rules.** Every custom category's evidence carries the category's current `rules_digest` and model (0 stale rows).
- **Required conditions and exclusions evaluate correctly.** Garments Only rejected all 1,223 detected-person images through `people.max`. A further 81 images were rejected by its exclude prompts or a weak required group, giving 1,304 rejections in total. The 163 `people.min` rejections in Lifestyle and Fashion Photography are images with no detected person (165 images have a person count of 0).
- **Preview vs. final destination counts differ by design.** A category preview counts every image the category matches. The archive gives each image one primary folder, chosen by priority. Fashion Photography (priority 0) matched 83 images, but 51 of them belonged to higher-priority categories, so 32 became destinations. The Review Center "Ambiguous categories" count (268) also includes descriptive built-ins and measures a different condition from archive routing.

### Model limitations (not fixable by thresholds)

- **Rule scores compete against a background vocabulary.** A broad prompt ("a person wearing clothes") loses to more specific background concepts. Broad categories therefore score low even when obviously true, which is why narrowing prompts or lowering thresholds kept moving the count only marginally.
- **The SigLIP2-base 224 model cannot separate brand-specific ice dye from tie-dye-like prints with confidence.** The largest remaining uncertainty is printed swimwear with abstract or tie-dye-like patterns. Brand provenance cannot be inferred visually and is never inferred here.

## 2. Hierarchical image understanding (`backend/imagevault/ai/hierarchy.py`)

| Layer | Content | Source |
|---|---|---|
| Detected content | person boxes, faces, caption | stored detector, YuNet faces, cached Florence-2 captions |
| Visual attributes | person (whole / body part / none), garment, garment type, dye or pattern, composition (isolated product, studio/catalog, lifestyle, graphic, collage), graphic type | detector first for person presence; SigLIP softmax *within* each attribute's closed value set; confirmed calibration examples (kNN, leave-one-out) |
| Semantic classification | broad parents → specific children; a child requires 0.60, a parent 0.55 with a 0.15 lead | taxonomy rules over attributes |
| Organizational destination | taxonomy categories (`kind='taxonomy'`, organizational) with default folders | archive `organization.basis = 'hierarchy'` |

Taxonomy: Garment Product Photography (Hand-Dyed Garments, Other Garments); People and Apparel Photography (Models in Hand-Dyed Garments, Models in Other Clothing, Body and Detail Crops); Graphics and Marketing (Logos, Marketing Compositions); Other Images.

Person exclusions remain strict. A detected person, an uncertain person box or a caption that mentions a person blocks Garment Product Photography, and the reason is recorded. Custom categories still evaluate unchanged. Under the hierarchy basis they become descriptive tags. The `categories` basis keeps the previous routing exactly.

## 3. Calibration workflow (`/calibration`)

- **Sample:** the 28-image challenge set plus a reproducible random sample of 60 (seed 4041). The random sample is split into 30 calibration items and 30 held-out items.
- **Reference examples:** only confirmed calibration-split labels become reference examples. Held-out labels are used only for measurement.
- **Review view:** a large preview with the AI prediction, detected content, attribute distributions, exclusion reasons and custom-rule evidence. It shows the current destination and the destination your label would produce.
- **Corrections:** quick attribute and destination buttons, bulk confirm or set for selected images, and keyboard shortcuts (`?` lists them). Progress is stored per item.
- **Effect of a label:** a confirmed destination becomes a manual taxonomy decision, which overrides the model in organization.
- **Re-evaluation:** the Re-evaluate button recomputes everything from cached evidence in about 10 s for 1,388 images.
- **Measured results:** precision and recall per broad and specific destination and accuracy per attribute, with abstentions counted as misses. These are computed only from human-confirmed labels, and are reported separately for the held-out sample and the challenge set.

## 4. Review workflow changes

- **New Review Center lanes:**
  - Hard rejections: browsable, per-category queues.
  - Ambiguous images (no broad category): counted as decisions.
  - Broad category only (specific subcategory uncertain): browsable.
- **Uncounted lanes:** browsable lanes are excluded from the "needs review" totals.
- **Category filter:** a category filter (`?category=`) is available on every category lane.
- **Archive setting:** archives have a "Folders decided by" setting (category rules or hierarchical classification).
- **Archive impact:** the Calibration page's Archive impact panel compares destination counts under both bases.

## 5. Results (acceptance library, 4 December 2026)

Hierarchy evaluation: job completed, 1,388 images, 0 errors, from cached evidence.

| Destination | Plan #7 (category rules) | Plan #8 (hierarchy) |
|---|---:|---:|
| 00 Needs Category Review | 1,218 | 11 |
| 01 Garment Product Photography | – | 160 (156 hand-dyed, 4 other) |
| 02 People and Apparel Photography | – | 1,203 (921 other clothing, 117 body/detail crops, 62 hand-dyed, 103 broad only) |
| 03 Graphics and Marketing | – | 14 (marketing compositions) |
| Previous custom folders (01–05) | 170 | – (now descriptive tags) |
| Automatically organized | 170 (12.2%) | 1,377 (99.2%); 1,274 specific (91.8%) |

Plan #8 is a preview only: 1,388 copies (717,734,064 bytes), 0 conflicts. The destination folder was empty after planning and the approval token was not used. Switching the archive back to "Category rules" and previewing again restores the plan #7 routing.

**Accuracy is not yet measured.** All 88 calibration items are pending human labels. The coverage figures above describe model output, not correctness. A spot check by the developer (not a label) found:

- Isolated ice-dyed products and multi-panel collages are classified plausibly.
- The main expected error is printed swimwear with tie-dye-like prints routed to "Models in Hand-Dyed Garments".
- Several back views and torso crops correctly stay at the broad level.

Calibration should prioritise that hand-dyed vs. printed boundary.

## 6. Checkpoint status (4 December 2026) — development paused for human calibration

| Item | Status |
|---|---|
| Automated tests | **410 passed** (full backend suite, about 7.5 minutes), including 13 new tests in `test_v040_hierarchy.py`. Frontend `tsc --noEmit` is clean and `npm run build` succeeds. The full suite was run once before this checkpoint and was not repeated. |
| Plan #8 coverage | 1,377 / 1,388 images organized (99.2%); 1,274 specific (91.8%); 103 broad only; 11 need review. Preview only: 1,388 copies, 717,734,064 bytes, 0 conflicts. **Not applied.** The destination is still empty. |
| Calibration workflow | Ready at `/calibration` on the isolated preview (http://127.0.0.1:8784). It holds 88 items: the 28-image challenge set, 30 random calibration items and 30 random held-out items. All 88 are pending. |
| Classification accuracy | **Not measured.** No human-confirmed labels exist yet, so precision and recall are undefined. The coverage figures above are not accuracy. |
| Archive basis | The full acceptance archive (id 2) is set to "Hierarchical classification" so plan #8 could be previewed. Switching back to "Category rules" restores the plan #7 routing. |
| Production | Not deployed. Port 8765 still runs v0.3.0. |

**Next steps (human):**

1. Label the calibration items, starting with the hand-dyed vs. printed swimwear boundary.
2. Click Re-evaluate.
3. Read the measured held-out precision and recall in "Measured results".
4. Re-preview the archive and decide whether to accept plan #8.

## Files

- **Backend:**
  - New: `ai/hierarchy.py`, `api/routes/hierarchy.py`.
  - Changed: `ai/rules.py` (D1), `ai/service.py` (taxonomy excluded from rule scoring), `organization.py` (basis), `review.py` and `api/routes/review.py` (lanes, queues), `api/routes/archives.py` (basis), `ai/jobs.py` (`hierarchy_evaluate`).
  - Schema v8: `hierarchy_results`, `calibration_items`.
- **Frontend:**
  - New: `pages/Calibration.tsx`, `api/calibration.ts`.
  - Changed: Review Center, rules and explain panels, archive form, navigation.
- **Tests:** `backend/tests/test_v040_hierarchy.py`.
- **Acceptance script:** `data-dev/diamond-dyes-acceptance/hierarchy_refinement.py`, which writes `hierarchy-preview.json` and `hierarchy-plan.json`.
- **Backups:**
  - `…/331ba…/backups/pre-classification-refinement-20261204.db` (taken before any change).
  - An automatic pre-migration backup taken by schema v8.
