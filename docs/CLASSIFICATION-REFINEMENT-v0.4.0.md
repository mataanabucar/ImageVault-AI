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

## 7. User-managed garment taxonomy (5 December 2026)

Garment types used to be a hardcoded list of 8. They are now a per-library taxonomy (`ai/garments.py`, schema v9).

- **Defaults:**
  - The 8 original types keep their keys and prompts, so existing labels and cached embeddings stay valid.
  - New types: Kimono, Cardigan, Duster, Shrug, Tunic, Halter Top, Camisole, Romper, Jumpsuit and Swimwear Cover-up.
  - Parent garment categories: Tops, Outerwear and layers, Dresses and one-pieces, and Swim and beachwear.
- **Calibration:**
  - The garment type field is a searchable dropdown (`t` opens it). It matches names, keys and synonyms and shows each type's parent path.
  - "+ Add" creates a type during labelling, optionally under a parent category, and queues a re-evaluation.
  - A banner appears when types or labels changed after the last evaluation.
- **Settings → Garment types:**
  - Add, rename (the stable key keeps labels linked), re-parent (cycles are refused), edit synonyms and AI prompts, and enable or disable.
  - Merge: labels, per-image assignments and subtypes move to the target, and the source name becomes a synonym. Old keys still resolve.
  - Delete applies only to custom types without confirmed labels.
- **Sharing:** "Share with all libraries" writes the type to `garment-types.json` in the app folder. Other libraries import it, and later edits, the next time they load garment types.
- **Scoring:**
  - Every enabled type is a value of the `garment_type` attribute. Its SigLIP prompts are its explicit prompts, or are derived from its name and synonyms.
  - Each added type also contributes one prompt to "garment visible".
  - When no single type reaches 0.60 but a parent category's combined score (its own plus its subtypes') does, the image is decided at the category level. Otherwise it stays uncertain.
- **Learning:**
  - Confirmed garment types in the calibration split become kNN reference examples, including newly added types.
  - Held-out labels never teach.
  - In metrics, a predicted subtype under a labelled parent counts as correct; a prediction that stops at the labelled type's parent category counts as uncertain.
- **Manual assignments:**
  - A confirmed label writes `content_garment_types` with source `user`. Re-evaluation replaces only `auto` rows.
  - Removing the label restores the automatic value.
- **Where it is used:**
  - Library filter "Garment type": a parent category includes its subtypes.
  - Archive folder templates: `{garment_type}`.
  - AI filename templates: `{garment_type}`.
- **Data:** no rescan and no new models. Re-evaluation uses cached embeddings; only new prompts are embedded, by the existing SigLIP text tower. Schema v9 took an automatic pre-migration backup (`pre-migration-v8-20261205T154840Z.db`).

**Acceptance library after re-evaluation** (1,388 images, about 20 s):

| Garment type | Images |
|---|---:|
| Swimwear | 1,035 |
| Swim and beachwear (category level) | 89 |
| T-shirt | 103 |
| Tank top | 35 |
| Halter Top | 30 |
| Tops (category level) | 13 |
| Pants / shorts | 10 |
| Kimono | 9 |
| Swimwear Cover-up | 5 |
| Outerwear and layers (category level) | 4 |
| Dresses and one-pieces (category level) | 2 |
| Hoodie / sweatshirt / long sleeve | 2 |

These are model outputs, not accuracy, and no garment type has been confirmed by a human yet.

Adding the new prompts to "garment visible" changed **0** destinations; this was checked read-only against the original prompts. Destination counts moved from 1,274 / 103 / 11 to 1,306 / 74 / 8 (specific / broad / ambiguous). That change comes from the 12 calibration labels confirmed since the previous evaluation, which became reference examples.

## 8. Photography attributes: person presence, framing and presentation (5 December 2026)

The old Person attribute (Whole person / model, Body part only, No person) mixed two questions: who is in the picture, and how much of them is in the frame. A cropped catalog photo of a recognisable model was therefore labelled and scored like a body-part crop.

**New attributes** (module `ai/photo_attributes.py`, schema v10):

| Attribute | Values | Shown |
|---|---|---|
| Person presence | No person, Single person, Multiple people, Body part only, Uncertain* | main section |
| Person framing | Full body, Three-quarter body, Upper body, Lower body, Cropped model / partial body, Headshot / portrait, Close-up / body detail, Not applicable | optional details |
| Photographic focus | Garment being worn, Model appearance or pose, Garment or fabric detail, Body part or physical feature, Lifestyle or environment, Standalone product | optional details |
| View angle | Front, Back, Side, Three-quarter front, Three-quarter back, Overhead, Other / uncertain* | optional details |
| Garment presentation | Flat lay, Hanging, Worn, Mannequin, Ghost mannequin, Folded, Other* | optional details |
| Face visibility | Fully visible, Partially visible, Not visible | optional details |

\* Label-only values: a reviewer can choose them, but the AI never predicts them and they are never reference examples or accuracy targets.

**User-configurable.** Settings → Photo attributes works like the garment taxonomy:
- add, rename, enable or disable values and attributes;
- edit synonyms and prompts;
- merge values (labels and image rows move to the target);
- delete custom values and attributes that no confirmed label uses;
- share an attribute across libraries (`photo-attributes.json` next to `libraries.json`).

Custom attributes get keys `x_<name>`. Every enabled value with prompts (explicit, or derived from its name and synonyms) is scored automatically.

**How they are scored.**
- Person presence comes from the same detector, face and caption evidence as before. SigLIP only splits single from multiple when the detector cannot.
- "Not applicable" framing and "Not visible" face take the no-person probability, so they never contradict presence.
- Focus values that need a person are scaled by person presence.
- All other values are a SigLIP softmax within the attribute, nudged by confirmed calibration examples. Held-out labels never teach.
- The person probability itself is unchanged, so the strict person exclusions for Garment Product Photography and Other Images apply regardless of framing or face visibility.

**Body and Detail Crops.** A partial body is no longer enough. The crop counts fully only when the photographic focus is a body part or a garment / fabric detail (focus ≥ 0.5). Otherwise its weight drops in proportion, and the exclusion reason says the focus is the garment or the model. A cropped model photographed for the garment therefore stays with the models. The first version multiplied the two scores; that turned the two held-out "Body and Detail Crops" labels into broad-only results, so it was replaced before this report.

**Calibration page.** Person presence replaces Person in the main section. The other attributes sit in a collapsible "Photography details (optional)" section (`d`; hotkeys `f o v r e`), and nothing has to be completed before confirming.

**Filtering and search.** Library filter chips per attribute (OR within an attribute, AND across attributes; `photo_attributes: ["attr:value"]`). Search matches attribute value names and synonyms, and garment type names, as metadata (for example "flat lay" or "back view").

**Label migration (one-time, conservative; report stored in the `photo_attributes_label_migration` setting).** Acceptance library, 46 confirmed labels:

| Legacy label | Count | Migrated to |
|---|---:|---|
| No person | 7 | presence No person; framing Not applicable |
| Body part only | 7 | presence Body part only (framing not invented) |
| Whole person / model | 32 | nothing new: the label does not say single or multiple, nor the framing |

The legacy `person` value is kept in every label and still teaches the whole-person / body-part split. The calibration page shows it as "Earlier label" until a presence is chosen. Statuses and splits are unchanged (46 confirmed, 42 pending, before and after). Schema v10 took the automatic backup `pre-migration-v9-20261205T175132Z.db`.

**Re-evaluation** (cached evidence, no rescan, no new models; 37 reference examples):
- Specific / broad / ambiguous changed from 1,319 / 67 / 2 to 1,324 / 62 / 2.
- 82 images changed destination, all within People and Apparel; 0 changed broad category.
- Body and Detail Crops went from 134 to 85.
- Every confirmed destination label that was correct before is still correct (30 calibration, 8 held-out).
- Accuracy of the new attributes is **unmeasured**: no image has a human label for them yet, apart from the 14 migrated presence labels.
- The zero-shot distributions look skewed in places. For example, view angle "Back" is predicted for 336 images; treat these as starting points to calibrate, not results.

## 9. Post-calibration accuracy review (5 December 2026)

All 88 calibration items confirmed (58 learning examples, 30 held-out). Every error was traced per image with
`ai/calibration_review.py` (zero-shot vs reference-adjusted distributions, nearest learning examples, detector
evidence, routing scores) and given a suggested cause.

| Weakness | Images | Origin |
|---|---|---|
| Models in Hand-Dyed, challenge recall 25 % | 162, 175, 178, 179 | 175 / 178 / 179: prompts alone were right; reference similarity to collages of the *same garments* turned "collage" on, and collage outranks people (precedence). 162: label conflict - labelled collage + marketing like the 9 Marketing Compositions, but destination Models in Hand-Dyed |
| Marketing Compositions, challenge precision 69 % | same four | same |
| Body and Detail Crops, held-out recall 0 % | 1075, 1129 | Insufficient references: 1 learning example of focus "garment detail", none of "body feature"; references move focus to "garment worn". 1129: person / body-part split pulled to "person" by 69 vs 8 examples |
| Dye / pattern 80 % | 6x pattern -> solid | References (27 solid vs 4 pattern) override correct prompts |
| Framing 55 %, view angle 44 % | 23 / 21 errors | Insufficient references (close-up 1, upper body 1, side 1, back 2) and overlapping definitions (three-quarter vs cropped model) |
| Face visibility 67 % | 17 errors | Face detector decides "visible": partially hidden / turned faces are still found (7x partial -> full) |
| Photographic focus 80 % | 9 errors | garment worn vs model overlap (6) |

Tested and rejected (no net gain on calibration or held-out): leaving values without examples unpenalised in
the reference adjustment, equal-k reference scoring. A face-box-at-edge rule for "partial" (4 of 6) is too weak.

**Implemented (evidence-backed):** layout evidence (`ai/layout.py`, table `layout_evidence`, schema 11): the
largest full-length panel seam on the app-owned thumbnail. All 10 collage labels score >= 0.86, all other labelled
images <= 0.63 except one (0.92, not a collage prediction). Without a seam (< 0.75) collage evidence is discounted
(`HIERARCHY_VERSION` 3). Library impact: 4 images (175, 176, 178, 179) move from Marketing Compositions to Models in
Hand-Dyed Garments; nothing else changes. Challenge: Models in Hand-Dyed recall 25 -> 75 %, Marketing precision
69 -> 90 %; held-out unchanged.

**Florence-2:** captions exist for 29 images only (florence2-base). They describe collages as single photos and call
ice dye "tie dye"; they do not separate the failing distinctions, so no Florence verification step was added.

**Workflow:** error review (`GET /api/calibration/errors`), similar unlabelled candidates
(`GET /api/calibration/suggestions`, seeded from learning-example errors only unless held-out seeding is requested,
which is recorded), targeted learning examples (`POST /api/calibration/learning`, sample `targeted`, never moves a
held-out item) and a fresh independent held-out sample (`POST /api/calibration/fresh-holdout`, sample `fresh`,
reported separately as `fresh_holdout`). Because the seam threshold was chosen with all 88 labels in view, a fresh
30-image held-out sample was created for the next independent estimate.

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
