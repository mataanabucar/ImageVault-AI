# ImageVault AI v0.4.0: reference learning and organizational correctness

December 7, 2026. This document covers the work done after the second targeted calibration evaluation (38 human-verified learning examples). It needed no new labelling.

All figures below come from the 38 learning labels. Each label is predicted leave-one-out, so an image never sees its own example. These are **development diagnostics, not population accuracy**. Accuracy will be measured only on the 30 held-out images. Those images remain unlabelled and were not used for tuning.

## 1. Manual organizational precedence

A confirmed calibration label with a destination (`node`) is now authoritative. Every consumer applies it the same way through `ai/manual_decisions.py`:

- the organization resolver (Library, calibration, archive previews and plans, archive sync);
- export category selection (one-click consolidation);
- the review lanes;
- archive digests.

| Label | Effective destination |
|---|---|
| `node = <root>/<child>` | exactly that subcategory |
| `node = <root>` (default, including every legacy label) | the broad folder only. No inferred child is added. |
| `node = <root>`, `node_scope = "infer"` | the broad folder, plus a confident automatic child of that root. A child that depends on a field marked unknown, such as dye, is not inferred. |
| `node = "review"` (Needs category review) | no taxonomy folder, so the image goes to the archive fallback (Unsorted) |

Other behaviour:

- **Automatic predictions are preserved.** They stay in `hierarchy_results` and in the `hier` category rows. Calibration items show both `destination` (effective) and `automatic_destination`.
- **Relabelling** restores automatic rows that earlier versions overwrote.
- **Library overrides:** a manual Library override to a broad folder no longer gets an inferred subfolder.
- **Archive approvals:** for hierarchy-basis archives (explicit or inherited), the digest covers the decision node, its scope and the dye state. When an effective destination changes, a previewed plan becomes stale. Its execution is refused (`plan_stale`) until it is previewed again.
- **Filesystem safety** code is unchanged.

**Known cases:**

| Image | Before | Now |
|---|---|---|
| #64 (confirmed Needs Category Review) | Hand-Dyed Garments | Unsorted. The automatic prediction is still visible as Hand-Dyed. |
| #629 (confirmed broad Garment Product Photography) | Garment Product Photography/Hand-Dyed Garments | Garment Product Photography |

These two are the only effective-destination changes among the 2,256 images in the General library.

**Diamond Dyes impact (report only, nothing executed):**

- Library default and archive 1 (categories basis): unchanged.
- Archive 2 (hierarchy basis): 5 broad-only confirmed images (#179, #1014, #1059, #1221 People and Apparel; #1197 Garment Products) lose their inferred subfolder. Previewed plan 8 will show as stale.
- To keep the inferred subfolders, set those labels to "Allow a confident subfolder" and preview again.

## 2. Explicit label states

- **States:** `field_states = {field: "unknown" | "not_applicable"}` is stored apart from values. A field cannot have both a value and a state (HTTP 422). Saving a value clears that field's state.
- **Legacy blanks** stay *unset* and are never read as unknown.
- **Effect of a state:** the field never teaches, positively or negatively, and is never scored. Automatic values for it are not written or shown as facts.
- **Existing "can't tell" values** (image origin Unknown, environment Unknown, human representation Uncertain, text Uncertain, person presence uncertain, view angle other) are excluded from scoring and learning the same way. Stored data is not rewritten.
- **Person presence:** an unknown state drops the legacy person implication.

## 3–5. Learning changes (evaluated one at a time; adopted only with supporting evidence)

| Change | Result on the 38 labels (LOO) | Library effect | Decision |
|---|---|---|---|
| Absolute similarity gate 0.60–0.75 | no gain | lost the recovered cutouts #64/#160/#561/#764 | not adopted |
| Domain-local support weighting | no gain | moved 7 fabric swatches into Hand-Dyed Garments | not adopted |
| Bounded composition weight 0.25 / 0.5 | no gain | moved 6–8 swatches into Hand-Dyed Garments | not adopted (composition learning stays on at full weight) |
| Mapping: digital content type → screen/document children | no change | 104 images; visual check: settings panels, terminals and slicer screens become Screenshots | **adopted** |
| Mapping: taxonomy node → child scores | no change | removed Portrait/Casual/Illustration children from clear examples | not adopted |
| Mapping: human representation, garment visibility, product presentation, graphic subject (logo / marketing / texture) | no change | none, or none beyond the adopted set | available, not enabled |
| Mapping: graphic subject → art children | no change | removed Illustrations from cartoon illustrations | removed |
| Broad stage, support 1 | +#1346 | 63–112 changes, including about 10 Diamond Dyes logo/wallpaper images sent to Screens by a single example (#1598) | not adopted |
| Broad stage, support 2 | none | 21 plausible changes | basis of the adopted rule |
| **Broad stage: support 2, or one *typical* example** | **+#1346, no regressions** | **33 changes, no logo errors** | **adopted** |

**Adopted broad-domain stage** (universal profiles only):

- Confirmed examples of any domain may correct the broad domain only when **all** of these hold:
  - an example is close (cosine ≥ 0.75);
  - it is clearly closer than the best example of any other domain (margin ≥ 0.05; on conflict the stage abstains);
  - the domain has 2 or more such examples, **or** the single example is *typical*: its own zero-shot semantics agree with its label. A corrective example, whose label contradicts its look, needs a second example.
- The shift is bounded at 20 × margin. Zero-shot scoring, person detection and the hard exclusions still decide afterwards.
- The image itself and members of its duplicate group are excluded.
- It never assigns the nearest label by itself.
- A semantic plausibility floor was tested but did not separate good matches from bad ones, so it is off.

**Frozen configuration** (`ai/hierarchy.py`; part of the universal taxonomy digest):

```
KNN_MIN_SIM 0 · KNN_LOCAL_SUPPORT off · COMPOSITION_WEIGHT 1.0 · LEARNING_MAPPINGS (digital_type)
BROAD_LEARNING on · BROAD_MIN_SIM 0.75 · BROAD_MARGIN 0.05 · BROAD_SUPPORT 2 · BROAD_SCALE 20 · BROAD_TYPICAL_SINGLE on
```

The legacy fashion profile (Diamond Dyes) is untouched. A full re-classification reproduced all 1,388 stored predictions with 0 differences, and its digest inputs are unchanged.

### Positive-only matching (section 4)

`GET /api/calibration/correction-suggestions` (experimental; cosine ≥ 0.90 by default) lists unlabelled images that are very close to a verified example but currently organized differently.

- Possible mask-versus-person conflicts are listed first.
- Nothing changes until a person approves a suggestion. An approval saves an **AI-assisted** destination, which never teaches and is excluded from accuracy.
- Person detections are never overridden automatically.
- Contrastive learning stays as it was.

## 6. Validation (38 learning labels, LOO; stored runs vs frozen configuration)

| Run | Broad | Domain | Exact | Needs Review (library) | Person/mask conflicts |
|---|---|---|---|---|---|
| Universal baseline | 19/38 | 20 | 14 | 179 | 52 |
| 18 references | 19/38 | 19 | 14 | 185 | 52 |
| 38 references (Dec 7) | 19/38 | 20 | 14 | 187 | 52 |
| **v0.4.0 frozen** | **20/38** | **21** | **15** | **181** | **52** |

- **Agreement:** improved #1346 (personal → Vehicles, now Personal/Casual). No regressions.
- **Effective destinations:** additionally fixed by precedence: #64 and #629. These are saved manual corrections, not automatic improvements.
- **Not fixed:**
  - #1236 (emoji sheet → Animals), #1598 (desktop screenshot → Nature) and #452 (mask with an uncertain person box → Needs Review). Each is one corrective example with no close support. The stage abstains by design.
  - #1174 and #1609 have no learning label.
- **Recovered cutouts** #160/#561/#764 stay Hand-Dyed Garments. #64 is automatically Hand-Dyed and effectively Unsorted, by your decision.
- **Automatic destination changes vs the 38-reference run:** 136 images.
  - 99 Screen Reference/Screens → Screenshot (digital content type);
  - 7 tie-dye cutouts Art → Needs Review;
  - 6 fabric swatches Needs Review → Textures;
  - 3 selfies Needs Review → Portrait;
  - the rest are small groups.
- **Held-out:** 1 held-out image's automatic destination changed. It was not inspected.
- **Strict exclusions:** no image with a detected person left a people destination, and the 52 person/mask conflicts are unchanged.
- **Performance:** a full re-classification of 2,256 images from cached embeddings takes about 8 s.

The Needs Review count fell from 187 to 181. That figure was not an optimisation target.

## 7. Learning diagnostics

`GET /api/calibration/learning-diagnostics` and the **Learning diagnostics** mode in Calibration show:

- verified, eligible, contributing and excluded references, each exclusion with its reason;
- field-state counts;
- broad-stage changes with their supporting examples: the images where the learned examples changed the zero-shot domain (38 on the preview). They are counted separately from the 1,374 images where the examples only reinforced it;
- saved manual overrides as automatic → effective, with provenance, shown separately from automatic improvements;
- learning-set agreement history per evaluation;
- the frozen configuration.

## 8. Independent evaluation workflow

1. Re-evaluate the library: Calibration → Re-evaluate (cached evidence only).
2. Freeze: Learning diagnostics → *Freeze configuration for independent evaluation* (`POST /api/calibration/learning-freeze`). This records the configuration, the evaluation digest and the learning-label digest. If labels or the configuration change later, diagnostics show `frozen_matches = false`.
3. Label the 30 held-out images once each (Calibration → held-out split). Do not add learning labels before or during this step.
4. Read the held-out metrics from `/api/calibration/metrics`. Only these numbers estimate library accuracy.

## 9. Test status

- **Backend:** 475 tests pass, including the 15 new precedence and reference-learning tests.
- **Browser:** `frontend/e2e/ui-v040-reference-learning.mjs` passes 14/14 on 8784. Label writes and suggestion decisions are intercepted, so nothing is saved.
- **Outdated e2e:** `ui-v040-universal-calibration.mjs` still expects the 18 trial items to be pending, but all were confirmed in the Dec 7 round. That is a data assumption in the test, not a regression.
- **Frozen preview:** the General library was re-evaluated and its configuration frozen (`frozen_matches = true`). The 30 held-out images are unlabelled.
- **Evaluation history:** the first history row (18:27) predates the changed/reinforced split, so its "broad adjusted" figure of 1,412 counts reinforcement as well.
