# ImageVault AI v0.5.0: Hybrid Vision Intelligence (experimental)

Status: **implemented and evaluated on two isolated development libraries. Nothing is activated.** Branch `v0.5.0-dev`,
preview on port 8786 (`data-dev/v050-preview`). Pseudo-label training stays disabled (D-29). This doc records D-30.

## What it is

The existing fast layer (SigLIP 2 embeddings, detector, OCR, metadata, hierarchy taxonomy, reference examples)
remains the trusted classifier. A local vision-language model is added as a *separate evidence provider*:
official llama.cpp b13053 (CUDA) with Qwen3-VL-4B-Instruct Q4_K_M and its matching mmproj. It is checksum-verified,
bound to 127.0.0.1 only, uses a per-install API key and runs with `--cache-ram 0`. No new model was installed.
No classifier is trained.

- Modes:
  - **Fast:** the trusted classifier only; no vision calls.
  - **Balanced:** escalates images where the trusted classifier abstained, has no specific destination, has low
    margin, has a semantic candidate that differs, or has uncertain person evidence.
  - **Deep Intelligence:** analyses every eligible image.
- Bounded passes per image (`learning/hybrid.py` `Analyzer`):
  1. *staged*: independent observation of evidence, kind and broad domain, then attributes with the broad domain
     fixed.
  2. *focused*: a decision-tree pass, run only when the staged domain contradicts the trusted result or the trusted
     classifier abstained / is broad-only.
  3. *verification*: a pairwise check between competing destinations (both orders), plus a person check where
     person rules apply.
  4. *re-analysis*: if still unresolved, a 1024 px pass from the original, opened read-only. Cloud-only files are
     refused.
  5. *resolution*: a supported proposal or an abstention.
- Decisions:
  - `keep`: no change.
  - `confirm`: same broad domain; the existing destination is kept.
  - `refine`: broad-only becomes a specific sub-folder.
  - `fill`: the trusted classifier abstained and two independent passes agree.
  - `correct`: different domain, with staged, focused and pairwise verification all agreeing.
  - `unresolved`: queued for review.
  - `blocked`: would violate a strict person rule.
- What a proposal never relies on:
  - Self-reported model confidence. It is stored for audit only.
  - A teacher result overriding a strict person exclusion or any human decision.
  - Model agreement alone. A proposal is also rejected when it conflicts with the nearest human-labelled reference.
- Persistent cache:
  - `visual_observations` is keyed by (content hash, model, method, method version, resolution) and stored
    separately from manual and training labels.
  - Changing rules, taxonomy or preferences re-uses it. Only an image-content change or a new method/prompt version
    re-runs inference.
- Unattended job:
  - Extends the job system (`hybrid` kind): pause / resume / cancel, resumable checkpoints.
  - Budgets: images, verification passes, hi-res passes, runtime, RAM, minimum free RAM, VRAM.
  - Adaptive parallelism: halves workers under memory pressure and stops cleanly at one worker.
  - Never re-analyses unchanged images. No self-modification and no training.
- Proposals:
  - Stored per run in `hybrid_proposals`, separate from automatic, human and training data.
  - Group review groups by visual similarity and shared proposal. It shows representatives and exceptions, and
    supports approve / reject / correct / exclude / leave. It is recorded as a group decision; members are never
    described as individually verified.
- Activation is explicit only:
  - Allowed only for completed runs. Failed, cancelled and stopped runs are refused with 409.
  - Human decisions are re-checked at apply time and always win.
  - Archive previews become `plan_stale`.
  - Rollback restores the exact automatic results.
- UI: Learning Center, first tab **Analyze & Improve**. It covers mode, scope, budgets, vision-server status and
  start instructions, live progress, cached vs new, proposals, before/after folder tree, unresolved groups, and
  activation / rollback.

## Runtime (sustained soak, `tools/runtime_soak.py`, 5 min each, staged method, RTX 4060 Ti 8 GB, 16 GB RAM)

| Slots | Images/min | p50 latency | Failures | llama private MB start → end | Slope MB/min | GPU peak MB |
|---|---|---|---|---|---|---|
| 1 | 11.6 | 5.2 s | 0 | 5116 → 5403 | 5.9 | 5513 |
| 2 | 19.2 | 6.2 s | 0 | 5859 → 5984 | 1.9 | 6077 |
| 4 | 28.7 | 8.3 s | 0 | 6892 → 7161 | 0.7 | 7215 |

- **The earlier RAM growth is resolved.** Before, the prompt cache took private memory to 15.5 GB. With
  `--cache-ram 0`, growth is flat to within a few MB/min.
- `start_teacher_server.ps1 -Parallel auto` picks slots from free VRAM and RAM; it chose 3 here.
- The real constraint on this machine is system RAM. One full-library balanced run dipped to 1.5 GB free while the
  backend test suite ran alongside it; the adaptive limiter dropped to 1 worker and recovered to 2. No failures.
- ImageVault never launches executables: the user starts the server.

## Experiment 1: General Photo Organization library (development data; not independent accuracy)

- **Set:** the 38 human-verified examples, inside the fixed 100-image benchmark.
- **Why these numbers are not independent:** these examples were used while developing the methods in D-29, so read
  them as a development diagnostic.
- **Exclusions:** the 142 protected images (holdout, duplicate groups, near-duplicates) were excluded from every run
  and not used for tuning.

| Approach | Answered | Broad correct | Precision (answered) | Exact destination | Regressions (correct → wrong) | Corrections |
|---|---|---|---|---|---|---|
| A existing classifier | 29 | 20 | 69% | 15 | – | – |
| B vision model only | 38 | 29 | 76% | 16 | (not a proposal) | – |
| C balanced hybrid | 31 | 23 | 74% | 17 | **0** | 3 domain fixes + 3 refinements |
| D deep hybrid | 31 | 25 | **81%** | **19** | **0** | 5 domain fixes + 3 refinements |

- Abstentions: A 9, B 0, C 7, D 7.
- One wrong-to-wrong change in C and D: #1598, a screenshot that moves from "nature" to "marketing".
- By class, the deep hybrid fixed screenshots, renders and textures, and never scored below the existing classifier.
  Masks and templates stayed at 2 of 4: the vision model alone gets all 4, but the conservative rules did not accept
  those changes.
- **The vision model alone answers more (29 of 38), but it never abstains.** The hybrid trades 4 correct answers for
  0 regressions and higher precision. That is the intended conservative behaviour.
- **Staged vs focused on identical images** (all 100 images, focused forced on every one; a cached-observation run
  took 64 s):
  - On the 38 labelled examples: staged 29 correct, focused 27; both agree and are right on 26.
  - On all 100: the two methods agree on the broad domain for 73.
  - Staged therefore stays the primary pass, and focused is used as an independent check.
- **Cost on the 100 images:**
  - Balanced: 56 analysed, 192 calls, 338 s.
  - Deep: 44 new + 56 from the cache, 92 calls, 195 s.
  - Cache re-use was 100% for unchanged images.
- **Wider run:** deep, 250 diverse eligible images, 872 s.
  - 188 analysed and 62 from the cache; 0 failures; 17.2 images/min end to end with every pass.
  - 62 proposed changes: 27 corrections, 29 fills, 6 refinements. 41 unresolved, 6 blocked by person rules.
  - The proposed organization preview is run 5 in that library (`data-dev/v050-hybrid-general/library-250.json`).

## Experiment 2: iPhone Personal Photos – Hybrid AI Test (fresh, never-tuned library)

### Source preparation

- **Collection:** 485 files, 1.39 GB: 340 .jpg, 83 .jpeg, 62 .png. 470 have a capture time; 390 are from an
  iPhone 15 Pro.
- **Read-only checks:**
  - All files were local; 0 were cloud-only and nothing was hydrated.
  - 0 HEIC, 0 videos or Live Photo companions in this export, 0 decode errors.
  - EXIF orientation is applied in thumbnails and analysis only; source files and their EXIF are untouched.
- **Scan:** 78 s in total for scan, verify, classify, OCR (206 text-like images) and index.
- **Duplicates:**
  - Within the library: 0 exact; 1 uncertain visual group, not approved.
  - Against General: 0 exact.
  - 14 weak-to-moderate visual pairs involving 11 iPhone images. Distances: 2 at 0, 1 at 2, 1 at 10, 10 at 12.
  - Nothing was approved or excluded.
- **Profile:** general. No fashion or Diamond Dyes learning examples were imported.

### Independent evaluation set (frozen before any evaluation)

- **Sample:** 40 random images (`seed=20261208`), split `holdout`.
- **Separation from tuning:** together with their duplicate and near-duplicate members (60 protected in total),
  they are excluded from tuning and group review. They received frozen-configuration inference only, flagged
  `evaluation_only`.
- **Frozen configuration:** recorded at 2026-12-08T06:01:42Z (`hierarchy_learning_frozen`) before any hybrid run.
- **Independent accuracy is not yet measured:** the 40 images are unlabelled. Labelling them (broad + destination
  only, about 5 minutes) in Calibration gives the first independent accuracy figure; `tools/hybrid_report.py`
  computes it automatically.

### Analysis (all eligible images; runs 1–3 in that library)

| Approach | Needs Review | Changes vs existing | Images analysed | Vision calls | Wall time |
|---|---|---|---|---|---|
| A existing (trusted) | 64 | – | – | 0 | 10 s |
| B vision model only | 0 (never abstains) | – | 485 | (from D) | – |
| C balanced | 25 | – | 305 escalated | 1020 | 34 min |
| D deep | 24 | **131** | 485 (277 from cache) | 369 | 13.5 min |

- **Balanced escalation:** 240 images had a broad domain only, 64 had no answer, 1 had uncertain person evidence.
  Balanced used its whole 80-image hi-res budget.
- **Deep decisions:** 232 confirm, 71 correct, 40 fill, 20 refine, 117 unresolved, 5 blocked.
- **Speed:** 8.9 images/min with every pass and no cache (balanced); 36 images/min with the cache (deep).
- **Peak usage:** llama private 6.8 GB, GPU 6.75 GB, minimum free RAM 1.5 GB.
- **Failures:** 0.
- **Largest moves (deep vs existing):**
  - products → technology: 40 (LED strips, controllers, chargers).
  - personal → selfies/portraits: 12.
  - Needs Review → nature (night sky, sunsets): 9.
  - Needs Review → products / travel / technology / screenshots: 7, 6, 6 and 5.
  - Plus posters to documents, a fish tank to animals, and a garage bike to vehicles.
- **Lead's visual spot-check** of the first 48 of 131 changes: none clearly wrong; posters counted as "documents"
  are debatable. This is my inspection, not a labelled measurement.
- **Unresolved queue (117):**
  - Mostly e-bike repair close-ups: the vision model says vehicles, the trusted classifier says products.
  - Also home/DIY workbench shots, the night sky, and calibration-grid photos.
  - Many of the vision model's answers look right. The rules hold them because the methods disagree or
    verification did not settle a winner, which is conservative by design.
- **Category coverage:** Fashion categories are not forced.
  - The library does contain the user's own tie-dye leggings photos: 7 stay in garment folders and 5 of people
    wearing them move to apparel lifestyle.
  - `confirm` only confirms the broad domain. The "Hand-Dyed" sub-folder for those 7 comes from the existing
    classifier, while the vision model said "other garments". The hybrid does not assert a dye method.

### Review package (`data-dev/v050-iphone/report/index.html`)

- Contact sheets per proposed category.
- Existing vs deep side-by-side sheets of all 131 changes.
- Unresolved / blocked queue sheets.
- The evaluation-sample sheet.
- Before/after folder tree.
- `filename_preview.csv`: descriptive filename previews of the form `date_visible-content_original.ext`. These are
  previews only; nothing is renamed.
- `stats.json`: distributions per approach, transitions, run facts, scan timeline and overlap.

## Answer to the primary question

**Can ImageVault organize fresh everyday iPhone photos without extensive manual calibration? Partly yes.**

- With zero new labels on a never-tuned library, the deep hybrid:
  - cut Needs Review from 64 to 24;
  - moved 131 images (27% of the library), and those changes look right on inspection;
  - queued 117 images rather than guess.
- The remaining work is reviewing groups in that queue, not labelling. A large share of the queue looks like
  correct vision-model answers that one group approval would settle.
- The independent accuracy figure needs the 40-image evaluation set labelled. Until then the iPhone result is
  qualitative, and the General figures are a development diagnostic.

## Safety and integrity checks (2026-12-08)

- No hybrid run was activated in either library.
  - `hybrid_active_run` is absent and there are 0 overlay rows.
  - The automatic classification, human labels (General: 38 confirmed + 2 holdout) and duplicate decisions are
    unchanged.
- General's 142 protected images were excluded from every run.
- Production (`ImageVault-AI/data`), Diamond Dyes and the v0.4.0 worktree: no file modified.
- Source photographs: read-only access only.
  - No EXIF change, no rename, no deletion, no hydration.
  - No archive or consolidation execution.
- All inference is local on loopback. No photograph left the machine.

## Validation

- **Bug found by browser validation and fixed:** a cancel that landed just after a run's last image left the run row
  "completed" while its job was "cancelled", so the run could be activated. Activation now requires the linked job to
  have completed too (`hybrid.activation_block`). There is a regression test, and the API's `activatable` flag uses
  the same check.
- **Backend:** 521 tests pass in the full suite, plus the new regression test (19 hybrid tests in
  `test_v050_hybrid.py`). The hybrid tests cover:
  - resolution rules, confidence ignored, person blocks, reference conflicts and hi-res precedence;
  - cache reuse and invalidation;
  - budgets and memory pressure;
  - cancelled runs resumable and not activatable;
  - group review;
  - activation with human precedence, survival across re-evaluation, and exact rollback;
  - API status codes.
- **Frontend:** the build passes.
- **Browser:** `frontend/e2e/ui-v050-hybrid.mjs`, 33/33 passed on the disposable preview (8787). It covers:
  - a UI-started unattended run, with budget, no auto-activation and trusted/human data unchanged;
  - cache reuse;
  - group review wording;
  - pause / resume / cancel, with a cancelled run refused for activation;
  - explicit activation and exact rollback.

## How to use it

1. Start the vision server yourself: `tools\start_teacher_server.ps1 -Parallel auto`.
2. Open Learning Center → Analyze & Improve, choose **Deep Intelligence** (or **Balanced**), set the scope and
   budgets, and start the run.
3. Review the proposals, groups and the before/after tree.
4. Activate explicitly, or roll back.
